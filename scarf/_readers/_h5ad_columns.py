"""Decoding of the obs and var columns of an H5AD file."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeAlias

import h5py
import numpy as np

from ._support.arguments import quoted_value
from ._text import as_text

# AnnData writes a dataframe column as a group when it needs more than one
# array: a categorical needs codes with categories, and a pandas nullable
# column (integer, boolean, or string) needs values with a missingness mask.
CATEGORICAL_KEYS = frozenset({"codes", "categories"})
NULLABLE_KEYS = frozenset({"values", "mask"})
SPARSE_KEYS = frozenset({"data", "indices", "indptr"})

H5adNode: TypeAlias = h5py.Group | h5py.Dataset


def column_encoding(node: H5adNode) -> str:
    """Return the AnnData ``encoding-type`` of a node, or ``unknown``."""
    encoding = node.attrs.get("encoding-type")
    return "unknown" if encoding is None else as_text(encoding)


def is_categorical(node: h5py.Group | h5py.Dataset) -> bool:
    return isinstance(node, h5py.Group) and CATEGORICAL_KEYS.issubset(node.keys())


def is_nullable(node: h5py.Group | h5py.Dataset) -> bool:
    return isinstance(node, h5py.Group) and NULLABLE_KEYS.issubset(node.keys())


def is_column(node: Any) -> bool:
    """Return whether a dataframe child holds values that can be decoded."""
    return isinstance(node, h5py.Dataset) or is_categorical(node) or is_nullable(node)


def column_place(path: str, table: str, key: str, *, index: bool) -> str:
    """Name a column of an H5AD table as refusals name it.

    For example ``the obs index '_index' of 'pbmc.h5ad'``.
    """
    kind = "index" if index else "column"
    return f"the {table} {kind} {key!r} of {quoted_value(path)}"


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


def _member_name(table: h5py.Group, name: Any, group: str = "") -> str:
    """Return the name of a member of a table, refusing one that is not UTF-8 text.

    Args:
        table: The table.
        name: The member's name as h5py gives it.
        group: The path, within the table, of the group that holds the
            member, or an empty string for the table itself.

    Raises:
        ValueError: If the name is not UTF-8 text, naming the table and the
            member's path within it.
    """

    def refusal(raw: bytes) -> ValueError:
        member = b"/".join([group.encode(), raw]) if group else raw
        return ValueError(
            f"{_NAME_TEXT}; {_table_place(table)} holds a member named "
            f"{quoted_value(member)}"
        )

    return _name_text(name, refusal)


@dataclass(frozen=True, slots=True)
class H5adTableMembers:
    """Children of an H5AD dataframe group, found without reading values.

    Attributes:
        members: Source name and node of each child. Names listed in
            ``column-order`` come first, in that order, followed by direct
            children the attribute does not list, such as the index.
        unresolved: Names listed in ``column-order`` that name no child.
    """

    members: tuple[tuple[str, H5adNode], ...]
    unresolved: tuple[str, ...]


def column_order(table: h5py.Group) -> tuple[str, ...] | None:
    """Return the column names an AnnData dataframe lists in ``column-order``.

    Reading the attribute touches no dataset values. AnnData stores an empty
    table's attribute as an empty array without a string dtype.

    Returns:
        The listed names without repeats, or None when the attribute is absent.

    Raises:
        ValueError: If the attribute holds values that are not text, or a
            name that is not UTF-8 text, naming the table and the name's
            bytes.
    """

    def refusal(name: bytes) -> ValueError:
        return ValueError(
            f"{_NAME_TEXT}; the column-order attribute of {_table_place(table)} "
            f"holds {quoted_value(name)}"
        )

    raw = table.attrs.get("column-order")
    if raw is None:
        return None
    values = np.asarray(raw).reshape(-1)
    names = []
    for value in values.tolist():
        if not isinstance(value, str | bytes):
            raise ValueError(
                f"H5AD table {table.name!r} has a column-order attribute that "
                "does not list column names"
            )
        names.append(_name_text(value, refusal))
    return tuple(dict.fromkeys(names))


def _is_member_path(name: str) -> bool:
    # h5py resolves a leading "/" from the file root and "." as the group itself.
    return not name.startswith("/") and all(
        part not in {"", ".", ".."} for part in name.split("/")
    )


def table_members(table: h5py.Group) -> H5adTableMembers:
    """Resolve the children of an AnnData dataframe group by source name.

    Old AnnData versions wrote a column whose name contains ``/`` as nested
    HDF5 groups, while ``column-order`` kept the full name. Resolving each
    listed name as an HDF5 path finds such a column. The index, which
    ``column-order`` leaves out, is resolved the same way through the
    ``_index`` attribute, with or without ``column-order``. Other direct
    children follow; a group that only holds the nested levels of a resolved
    name is not reported. This reads one attribute and each member's object
    header, never column values.

    Args:
        table: The dataframe group, such as ``obs`` or ``var``.

    Returns:
        The resolved members and the listed names that resolve to nothing.

    Raises:
        ValueError: If ``column-order`` does not list text, or it, the
            ``_index`` attribute or the name of a member is not UTF-8 text,
            naming the table and the attribute or the member.
    """
    order = column_order(table)
    listed: tuple[str, ...] = () if order is None else order
    members: list[tuple[str, H5adNode]] = []
    unresolved: list[str] = []
    for name in listed:
        node = table.get(name) if _is_member_path(name) else None
        if isinstance(node, h5py.Group | h5py.Dataset):
            members.append((name, node))
        else:
            unresolved.append(name)
    index = index_key(table)
    if index is not None and "/" in index and index not in listed:
        node = table.get(index) if _is_member_path(index) else None
        if isinstance(node, h5py.Group | h5py.Dataset):
            members.append((index, node))
            listed = (*listed, index)
    resolved = set(listed)
    levels = {
        name.rsplit("/", depth)[0]
        for name in resolved
        for depth in range(1, name.count("/") + 1)
    }
    for key in table.keys():
        name = _member_name(table, key)
        if name in resolved:
            continue
        node = table[name]
        # A decodable column keeps its place even when a listed path runs
        # through it. A group of nested levels is dropped only when resolved
        # names cover everything in it; otherwise the reader reports it.
        if name in levels and not is_column(node):
            if _holds_only(table, node, name, resolved, levels):
                continue
        members.append((name, node))
    return H5adTableMembers(tuple(members), tuple(unresolved))


def _holds_only(
    table: h5py.Group,
    group: h5py.Group,
    path: str,
    resolved: set[str],
    levels: set[str],
) -> bool:
    """Return whether resolved names cover every member under ``group`` of ``table``."""
    for key in group.keys():
        child = _member_name(table, key, path)
        child_path = f"{path}/{child}"
        if child_path in resolved:
            continue
        node = group[child]
        if child_path in levels and isinstance(node, h5py.Group):
            if not is_column(node) and _holds_only(
                table, node, child_path, resolved, levels
            ):
                continue
        return False
    return True


def is_table_column(node: Any) -> bool:
    """Return whether a dataframe member imports as one metadata column.

    A dataset holding more than one dimension decodes but is not imported.
    """
    if isinstance(node, h5py.Dataset):
        return int(node.ndim) == 1
    return is_column(node)


def table_column_names(table: Any) -> list[str]:
    """Return the source names of a dataframe's decodable columns.

    A compound dataset, as AnnData 0.6 wrote, lists its fields. A group lists
    the members that :func:`is_table_column` accepts, in :func:`table_members`
    order.
    """
    if isinstance(table, h5py.Dataset):
        return list(table.dtype.names or ())
    if not isinstance(table, h5py.Group):
        return []
    return [
        name for name, node in table_members(table).members if is_table_column(node)
    ]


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


def _element_problem(dtype: np.dtype[Any]) -> str | None:
    """Return what each value of ``dtype`` holds in place of one value, or None.

    The dtype is that of an HDF5 dataset or a Zarr array, whose values must
    each be one text value, number or boolean. h5py reads each value of an
    array dtype as a further dimension, of a compound dtype as a record, of
    an opaque dtype as raw bytes, of a reference dtype as an HDF5 reference,
    and of a variable-length dtype as an array, unless it is text, for which
    ``check_vlen_dtype`` names str or bytes. A dtype of no variable length,
    NumPy's ``StringDType`` among them before h5py 3.16, gives None.
    """
    if dtype.subdtype is not None:
        base, shape = dtype.subdtype
        return f"an array of shape {shape} of {base}"
    if dtype.names is not None:
        fields = ", ".join(map(repr, dtype.names))
        return f"a record of the fields {fields}"
    if dtype.kind == "V":
        return f"{dtype.itemsize} opaque bytes"
    if h5py.check_ref_dtype(dtype) is not None:
        return "an HDF5 reference"
    sequence = h5py.check_vlen_dtype(dtype)
    if sequence is None or sequence is str or sequence is bytes:
        return None
    return f"a variable-length array of {np.dtype(sequence)}"


def categories_problem(categories: Any) -> str | None:
    """Return why a categorical's categories are not one value each, or None.

    Only the shape and the dtype of the categories are read, of an HDF5
    dataset or a Zarr array: they must form one dimension of values that
    are each one text value, number or boolean, as
    :func:`_element_problem` checks the dtype.

    Returns:
        The reason, which reads after the name of the column, such as
        ``needs one text value, number or boolean per category; found
        categories of shape (3, 2) in '/obs/x/categories'``.
    """
    if not _is_array(categories):
        found = "a group"
    elif categories.shape is None:
        # An HDF5 dataset of a null dataspace, which h5py reads as h5py.Empty.
        found = "an empty dataset with no shape"
    elif len(categories.shape) != 1:
        found = f"categories of shape {categories.shape}"
    elif (element := _element_problem(categories.dtype)) is not None:
        found = f"{element} per category"
    else:
        return None
    return (
        "needs one text value, number or boolean per category; found "
        f"{found} in {categories.name!r}"
    )


def values_problem(dtype: np.dtype[Any]) -> str | None:
    """Return why a column of values of ``dtype`` holds no one value per row, or None.

    Each value must be one text value, number or boolean, as
    :func:`_element_problem` checks the dtype.

    Returns:
        The reason, which reads after the name of the column, such as
        ``needs one text value, number or boolean per row; found a
        variable-length array of int64 per row``.
    """
    element = _element_problem(dtype)
    if element is None:
        return None
    return f"needs one text value, number or boolean per row; found {element} per row"


def _refuse(problem: str | None, column: str) -> None:
    """Refuse ``column`` for ``problem``, which the two checks above find.

    Raises:
        ValueError: If there is a problem, naming the column.
    """
    if problem is not None:
        raise ValueError(f"Column {column!r} {problem}")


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


def _legacy_categories_node(
    h5: h5py.File,
    table: H5adNode,
    key: str,
    category_groups: tuple[str, ...],
) -> Any | None:
    """Return the node of categories that old AnnData files store apart from their codes.

    AnnData 0.7 kept them in a ``__categories`` group beside the columns and
    AnnData 0.6 in ``uns/<key>_categories``.
    """
    if isinstance(table, h5py.Group):
        for name in category_groups:
            group = table.get(name)
            if isinstance(group, h5py.Group) and key in group:
                return group[key]
    uns = h5.get("uns")
    if isinstance(uns, h5py.Group) and f"{key}_categories" in uns:
        return uns[f"{key}_categories"]
    return None


def read_table_column(
    h5: h5py.File,
    table: H5adNode,
    key: str,
    category_groups: tuple[str, ...],
    start: int = 0,
    stop: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read one column of a dataframe group or of an old compound dataset.

    A column stored as a group is decoded whole, as :func:`read_column`
    decodes it, before its rows are taken. Integer codes whose categories an
    old AnnData file stores apart from them, as
    :func:`_legacy_categories_node` finds them, are mapped as
    :func:`decode_categories` maps them, with text categories as unicode. Any
    other dataset, or field of a compound dataset, gives its values as h5py
    reads them, and none is missing.

    Returns:
        The values of rows ``[start, stop)``, and a boolean array that is
        True for each missing row. :func:`present_column` shows the two as
        the array that an import stores.

    Raises:
        KeyError: If ``table`` is a compound dataset without the field ``key``.
        ValueError: If the values are not one value per row, as
            :func:`values_problem` finds, the categories are not one value
            each, as :func:`categories_problem` finds, or :func:`read_column`
            refuses a column stored as a group.
    """
    rows = slice(start, stop)
    if isinstance(table, h5py.Dataset):
        fields = table.dtype.fields
        if fields is None or key not in fields:
            raise KeyError(f"Column {key!r} was not found in {table.name!r}")
        _refuse(values_problem(np.dtype(fields[key][0])), f"{table.name}/{key}")
        values = np.asarray(table.fields(key)[rows])
    else:
        node = table[key]
        if not isinstance(node, h5py.Dataset):
            values, missing = read_column(node)
            return values[rows], missing[rows]
        _refuse(values_problem(node.dtype), node.name)
        values = np.asarray(node[rows])
    if values.dtype.kind in "iu":
        categories = _legacy_categories_node(h5, table, key, category_groups)
        if categories is not None:
            _refuse(categories_problem(categories), f"{table.name}/{key}")
            labels = np.asarray(categories[:])
            return decode_categories(
                values, labels if labels.dtype.kind in "biuf" else decode_text(labels)
            )
    return values, np.zeros(values.shape, dtype=bool)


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


def sparse_shape(group: h5py.Group) -> tuple[int, int] | None:
    """Return the stored ``shape`` (or h5sparse ``h5sparse_shape``) attribute."""
    shape: Any = group.attrs.get("shape")
    if shape is None:
        shape = group.attrs.get("h5sparse_shape")
    if shape is None:
        return None
    values = np.asarray(shape).reshape(-1)
    if values.size != 2:
        return None
    return int(values[0]), int(values[1])


def _is_array(node: Any) -> bool:
    """Whether a node of an HDF5 file or a Zarr store holds an array."""
    return hasattr(node, "shape") and hasattr(node, "dtype")
