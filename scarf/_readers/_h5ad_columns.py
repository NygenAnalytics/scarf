"""Decoding of the obs and var columns of an H5AD file."""

from collections.abc import Callable
from typing import Any

import h5py
import numpy as np

from ._support.arguments import quoted_value
from ._text import as_text

# AnnData writes a dataframe column as a group when it needs more than one
# array: a categorical needs codes with categories, and a pandas nullable
# column (integer, boolean, or string) needs values with a missingness mask.
CATEGORICAL_KEYS = frozenset({"codes", "categories"})
NULLABLE_KEYS = frozenset({"values", "mask"})


def is_categorical(node: h5py.Group | h5py.Dataset) -> bool:
    return isinstance(node, h5py.Group) and CATEGORICAL_KEYS.issubset(node.keys())


def is_nullable(node: h5py.Group | h5py.Dataset) -> bool:
    return isinstance(node, h5py.Group) and NULLABLE_KEYS.issubset(node.keys())


def column_length(node: h5py.Group | h5py.Dataset) -> int | None:
    """Returns the number of rows of a decodable dataframe column."""
    if isinstance(node, h5py.Dataset):
        return int(node.shape[0]) if node.shape else None
    if is_categorical(node):
        return int(node["codes"].shape[0])
    if is_nullable(node):
        return int(node["values"].shape[0])
    return None


# How the refusal of a name that is not UTF-8 text starts.
_NAME_TEXT = "H5AD column names must be UTF-8 text"


def _table_place(table: h5py.Group) -> str:
    """Name a table of an H5AD file as refusals name it, such as ``the obs table of 'pbmc.h5ad'``."""
    name = str(table.name).strip("/")
    return f"the {name} table of {quoted_value(table.file.filename)}"


def _name_text(value: Any, refusal: Callable[[bytes], ValueError]) -> str:
    """Return a name that h5py read from an attribute or a link, as text.

    h5py gives a name whose bytes are not UTF-8 text as bytes, or, from a
    text attribute, as text that holds each such byte as a lone surrogate.

    Raises:
        ValueError: As ``refusal`` refuses the bytes of such a name.
    """
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            raise refusal(bytes(value)) from None
    text = str(value)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        # The escape gives back the bytes that the surrogates stand for.
        raise refusal(text.encode("utf-8", "surrogateescape")) from None
    return text


def index_key(table: Any) -> str | None:
    """Return the dataframe index name that AnnData records in ``_index``.

    Raises:
        ValueError: If the name is not UTF-8 text, naming the table and the
            name's bytes.
    """
    if not isinstance(table, h5py.Group):
        return None

    def refusal(name: bytes) -> ValueError:
        return ValueError(
            f"{_NAME_TEXT}; the _index attribute of {_table_place(table)} holds "
            f"{quoted_value(name)}"
        )

    value = table.attrs.get("_index")
    return None if value is None else _name_text(value, refusal)


def sparse_encoding(group: h5py.Group) -> str | None:
    """Return ``csr`` or ``csc`` for a sparse matrix group, or None.

    AnnData records the layout in ``encoding-type``; files written by the
    older h5sparse layout record it in ``h5sparse_format``.
    """
    encoding = group.attrs.get("encoding-type")
    if encoding is None:
        encoding = group.attrs.get("h5sparse_format")
    if encoding is None:
        return None
    normalized = as_text(encoding).lower()
    if normalized in {"csr", "csr_matrix"}:
        return "csr"
    if normalized in {"csc", "csc_matrix"}:
        return "csc"
    return None


def decode_text(values: np.ndarray) -> np.ndarray:
    """Returns text read from an H5AD file as fixed-width unicode.

    h5py reads text as byte strings, which are decoded as UTF-8.
    """
    if values.dtype.kind == "U":
        return values
    if values.dtype.kind == "S":
        if values.size == 0:
            # numpy.char.decode returns float64 for an empty array.
            return values.astype(str)
        return np.char.decode(values, "utf-8")
    return np.array(
        [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in values],
        dtype=str,
    )


def decode_non_ascii_text(values: np.ndarray) -> np.ndarray:
    """Returns byte strings that hold non-ASCII characters as unicode text.

    The writers store ASCII byte strings as text themselves and fail on any
    other byte, so only arrays with such bytes are decoded here, as UTF-8.
    Every other array is returned unchanged and keeps the dtype that it has
    always been stored with.
    """
    if values.dtype.kind == "S":
        raw = np.frombuffer(values.tobytes(), dtype=np.uint8)
        non_ascii = bool((raw > 127).any())
    elif values.dtype.kind == "O":
        non_ascii = any(isinstance(x, bytes) and not x.isascii() for x in values)
    else:
        non_ascii = False
    return decode_text(values) if non_ascii else values


def decode_categories(
    codes: np.ndarray, categories: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Maps category codes to their categories.

    A negative code, or one past the last category, marks a missing row.

    Returns:
        The category of each row, with the dtype of `categories`, and a
        boolean array that is True for the missing rows. A missing row holds
        a zero or an empty text.
    """
    missing = (codes < 0) | (codes >= categories.shape[0])
    if not missing.any():
        return categories[codes], missing
    values = np.zeros(codes.shape, dtype=categories.dtype)
    values[~missing] = categories[codes[~missing]]
    return values, missing


def present_column(values: np.ndarray, missing: np.ndarray) -> np.ndarray:
    """Returns `values` with the `missing` rows shown as the text `nan` or as NaN.

    Text stays text. Numbers and booleans keep their dtype when no row is
    missing and become float64 otherwise. Stores hold only these plain dtypes,
    which every 0.32 release reads.
    """
    if not missing.any():
        return values
    if values.dtype.kind == "U":
        shown = values.astype(f"U{max(values.dtype.itemsize // 4, 3)}")
        shown[missing] = "nan"
        return shown
    shown = values.astype(np.float64)
    shown[missing] = np.nan
    return shown


def _member_values(node: h5py.Group, key: str) -> np.ndarray:
    """Returns one array of a group-encoded column, with text as unicode.

    Raises:
        ValueError: If the array is not one dimension of text, numbers or
            booleans.
    """
    member = node[key]
    if isinstance(member, h5py.Group):
        # AnnData stores the categories of a nullable string column as a group.
        values = decode_column(member)
    else:
        values = np.asarray(member[()])
    if values.ndim != 1:
        raise ValueError(
            f"`{member.name}` has shape {values.shape}, expected one dimension"
        )
    if values.dtype.kind in "OSU":
        return decode_text(values)
    if values.dtype.kind not in "biuf":
        raise ValueError(
            f"`{member.name}` has dtype {values.dtype}, expected text, numbers "
            "or booleans"
        )
    return values


def read_column(node: h5py.Group) -> tuple[np.ndarray, np.ndarray]:
    """Returns the values of a column stored as a group, and its missing rows.

    A categorical column gives the category of each row, and a nullable
    column its stored values. Text is fixed-width unicode.

    Returns:
        The values, and a boolean array that is True for each missing row: a
        row whose code has no category, or a masked row.

    Raises:
        ValueError: If the group is neither a categorical nor a nullable
            column, or its arrays do not fit together.
    """
    if is_categorical(node):
        codes = _member_values(node, "codes")
        if codes.dtype.kind not in "iu":
            raise ValueError(
                f"`{node.name}/codes` has dtype {codes.dtype}, expected integers"
            )
        return decode_categories(codes, _member_values(node, "categories"))
    if is_nullable(node):
        values = _member_values(node, "values")
        missing = _member_values(node, "mask")
        if missing.dtype.kind != "b" or missing.shape != values.shape:
            raise ValueError(
                f"`{node.name}/mask` has dtype {missing.dtype} and shape "
                f"{missing.shape}, expected one boolean for each of the "
                f"{values.shape[0]} values"
            )
        return values, missing
    raise ValueError(
        f"`{node.name}` is a group with keys {sorted(node.keys())}, expected a "
        "categorical column (`codes`, `categories`) or a nullable column "
        "(`values`, `mask`)"
    )


def decode_column(node: h5py.Group) -> np.ndarray:
    """Returns a column that AnnData stores as a group as one plain array.

    Text is fixed-width unicode with `nan` for a missing value. Numbers and
    booleans keep their stored dtype, or are float64 with NaN when any value
    is missing.

    Raises:
        ValueError: If the group is neither a categorical nor a nullable
            column, or its arrays do not fit together.
    """
    return present_column(*read_column(node))
