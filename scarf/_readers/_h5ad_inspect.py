"""Inspection of an H5AD file: its matrices, tables and the keys that read them."""

from dataclasses import dataclass
from typing import Any, TypeGuard

import h5py
import numpy as np

from ..utils import logger
from ._assay_names import (
    AUTO_ASSAY_NAMES,
    auto_name_feat_table,
    make_feat_table_from_types,
)
from ._h5ad_columns import (
    SPARSE_KEYS,
    column_length,
    column_order,
    column_place,
    index_key,
    is_column,
    is_table_column,
    present_column,
    read_table_column,
    sparse_encoding,
    sparse_shape,
    table_column_names,
)
from ._support.arguments import quoted_value
from ._support.arrays import assay_feature_ranges
from ._text import as_text as _as_text, check_utf8

_FEATURE_ID_KEYS = (
    "_index",
    "gene_ids",
    "gene_id",
    "ensembl_id",
    "feature_ids",
    "feature_id",
    "id",
    "index",
)
_FEATURE_NAME_KEYS = (
    "gene_symbol",
    "gene_symbols",
    "gene_name",
    "feature_name",
    "gene_short_name",
    "name",
    "index",
)
_CELL_ID_KEYS = (
    "_index",
    "index",
    "cell_id",
    "cell_ids",
    "barcode",
    "barcodes",
)
_LEGACY_CATEGORY_GROUPS = ("__categories", "categories")
# How inspection's refusal of text that is not UTF-8 starts.
_TABLE_TEXT = "H5AD tables must hold UTF-8 text"
_NON_MATRIX_PREFIXES = (
    "obs/",
    "var/",
    "obsm/",
    "varm/",
    "obsp/",
    "varp/",
    "uns/",
    "raw/var/",
    "raw/varm/",
    "raw.var/",
    "raw.varm/",
)
# AnnData keeps the features of raw/X in raw/var. Before 0.7 it wrote the two
# at the root of the file, as raw.X and raw.var.
_RAW_FEATURE_GROUPS = ("raw/var", "raw.var")


@dataclass(frozen=True)
class H5adInspectResult:
    """What :func:`inspect_h5ad` found in an H5AD file.

    Attributes:
        h5adFn: Path to the file.
        matrixKey: The chosen matrix, such as ``X``, ``raw/X`` or
            ``layers/counts``.
        matrixCandidates: Every matrix of the file, in ranked order.
        matrixEncoding: How the chosen matrix is stored: ``csr``, ``csc`` or
            ``dense``.
        integerLike: Whether the sampled values of the chosen matrix are
            counts. False for a file that holds only normalized values.
        cellAttrsKey: The cell table, ``obs``.
        cellIdsKey: The column of the cell table that holds the cell IDs.
        featureAttrsKey: The feature table that has one row for each column
            of the chosen matrix: ``var``, ``raw/var`` or ``raw.var``.
        featureIdsKey: The column of the feature table that holds the IDs.
        featureNameKey: The column of the feature table that holds the names.
        categoryNamesKey: The group that holds the categories of integer
            codes in files written before AnnData 0.8.
        assaySplitKey: The feature column that holds 10x feature types, or
            None.
        suggestedAssays: The number of features of each assay that
            ``assaySplitKey`` describes.
        layers: The names under ``layers``.
        title: The text of ``uns/title``, or None.
        description: The text of ``uns/description`` or ``uns/citation``, or
            None.
        nCells: Number of rows of the chosen matrix.
        nFeatures: Number of columns of the chosen matrix.
    """

    h5adFn: str
    matrixKey: str
    matrixCandidates: tuple[str, ...]
    matrixEncoding: str
    integerLike: bool
    cellAttrsKey: str
    cellIdsKey: str
    featureAttrsKey: str
    featureIdsKey: str
    featureNameKey: str
    categoryNamesKey: str
    assaySplitKey: str | None
    suggestedAssays: dict[str, int]
    layers: tuple[str, ...]
    title: str | None
    description: str | None
    nCells: int
    nFeatures: int

    def to_reader_kwargs(self) -> dict[str, Any]:
        """Return the arguments that open the file with ``H5adReader``."""
        return {
            "h5ad_fn": self.h5adFn,
            "cell_attrs_key": self.cellAttrsKey,
            "cell_ids_key": self.cellIdsKey,
            "feature_attrs_key": self.featureAttrsKey,
            "feature_ids_key": self.featureIdsKey,
            "feature_name_key": self.featureNameKey,
            "matrix_key": self.matrixKey,
            "category_names_key": self.categoryNamesKey,
        }


@dataclass(frozen=True)
class _MatrixCandidate:
    key: str
    encoding: str
    shape: tuple[int, int]
    integerLike: bool
    # Total of the matrix, estimated from the sampled values.
    estimatedTotal: float = 0.0

    @property
    def isSparse(self) -> bool:
        return self.encoding in {"csr", "csc"}


# The sample that decides whether a matrix holds counts: up to this many
# windows, spread evenly over its stored values, of up to this many values
# each. Reading a window decompresses at most the chunks that it overlaps, so
# inspection reads a bounded part of any file.
_SAMPLE_WINDOWS = 32
_SAMPLE_WINDOW_VALUES = 1024
# Matrices whose key names counts rank by these tiers, lowest first: raw
# counts, the canonical matrix, spliced counts, other matrices, and the
# unspliced and ambiguous counts of velocity data.
_COUNT_LAYER_NAMES = frozenset({"counts", "raw_counts"})
_SECONDARY_LAYER_NAMES = frozenset({"unspliced", "ambiguous"})


def _name_tier(key: str) -> int:
    """Return how conventional a name for a count matrix ``key`` is."""
    if key in {"raw/X", "raw.X"}:
        return 0
    layer = key.removeprefix("layers/").lower() if key.startswith("layers/") else None
    if layer in _COUNT_LAYER_NAMES:
        return 0
    if key == "X":
        return 1
    if layer == "spliced":
        return 2
    if layer in _SECONDARY_LAYER_NAMES:
        return 4
    return 3


def _sample_windows(size: int, width: int) -> list[slice]:
    """Return up to ``_SAMPLE_WINDOWS`` windows spread evenly over ``size`` items."""
    if size <= 0:
        return []
    width = max(1, min(width, size))
    # A matrix can store more values than a 32-bit integer counts, which is
    # what NumPy 1.26 converts to by default on Windows.
    starts = np.linspace(0, size - width, num=min(_SAMPLE_WINDOWS, size)).astype(
        np.int64
    )
    return [slice(start, start + width) for start in np.unique(starts).tolist()]


def _is_number(dtype: np.dtype[Any]) -> bool:
    """Return whether a matrix of ``dtype`` holds numbers or booleans."""
    return bool(np.issubdtype(dtype, np.number)) or dtype.kind == "b"


def _sampled_counts(sample: np.ndarray) -> bool:
    """Return whether sampled values are finite, non-negative, and whole, and not all zero.

    A value is whole only when it equals its integer part exactly, so a
    value a little off a whole number is no count. A sample without any
    value above zero holds no counts, so a matrix of zeros never ranks
    before one that holds counts. A boolean is the count 0 or 1.
    """
    if sample.size == 0 or not _is_number(sample.dtype):
        return False
    if sample.dtype.kind == "b":
        return bool(np.any(sample))
    if np.issubdtype(sample.dtype, np.integer):
        return bool(np.all(sample >= 0) and np.any(sample > 0))
    return bool(
        np.all(np.isfinite(sample))
        and np.all(sample >= 0)
        and np.any(sample > 0)
        and np.equal(sample, np.trunc(sample)).all()
    )


def _index_key(table: Any) -> str | None:
    """Return the index name that a table records, or None for no name or one that is not UTF-8 text.

    ``H5adReader`` ignores a name that is not UTF-8 text and finds the IDs
    without it, so inspection does the same. :func:`_warn_of_ignored_names`
    warns of such a name.
    """
    try:
        return index_key(table)
    except ValueError:
        return None


def _column_names(table: Any) -> list[str]:
    """Return the source names of a table's columns, as :func:`table_column_names` lists them.

    ``H5adReader`` never reads ``column-order`` and ignores an ``_index``
    attribute that is not UTF-8 text, so a table whose attributes cannot be
    read lists its direct members here. :func:`_warn_of_ignored_names` warns
    of such an attribute.

    Raises:
        ValueError: If a direct member of the table has a name that is not
            UTF-8 text, which no import can store as a column.
    """
    try:
        return table_column_names(table)
    except ValueError:
        if any(not isinstance(key, str) for key in table):
            raise
        return [key for key in table if is_table_column(table[key])]


def _warn_of_ignored_names(table: Any) -> None:
    """Warn of an ``_index`` or ``column-order`` attribute of a table that cannot be read."""
    if not isinstance(table, h5py.Group):
        return
    for read in (index_key, column_order):
        try:
            read(table)
        except ValueError as error:
            logger.warning(
                f"{error}. Inspection ignores the attribute, as H5adReader does"
            )


def _node_length(node: h5py.Group | h5py.Dataset | None) -> int | None:
    if node is None:
        return None
    if isinstance(node, h5py.Dataset):
        return int(node.shape[0]) if node.shape else None

    for key in (_index_key(node), "_index", "index"):
        if key is not None and key in node:
            length = column_length(node[key])
            if length is not None:
                return length
    for values in node.values():
        length = column_length(values)
        if length is not None:
            return length
    return None


def _sparse_counts(dataset: h5py.Dataset) -> tuple[bool, float]:
    """Sample the stored values of a sparse matrix.

    Returns whether every sampled value is a count, and the matrix total
    that the sampled mean estimates.
    """
    size = int(dataset.shape[0])
    windows = _sample_windows(size, _SAMPLE_WINDOW_VALUES)
    if not windows:
        return False, 0.0
    sample = np.concatenate([np.asarray(dataset[window]) for window in windows])
    if not _sampled_counts(sample):
        return False, 0.0
    return True, float(np.mean(sample, dtype=np.float64)) * size


def _dense_counts(dataset: h5py.Dataset) -> tuple[bool, float]:
    """Sample whole rows of a dense matrix, as :func:`_sparse_counts` samples."""
    n_rows, n_columns = (int(extent) for extent in dataset.shape)
    rows = max(1, _SAMPLE_WINDOW_VALUES // max(1, n_columns))
    windows = _sample_windows(n_rows, rows)
    if not windows or n_columns == 0:
        return False, 0.0
    sample = np.concatenate([np.asarray(dataset[window]) for window in windows])
    if not _sampled_counts(sample):
        return False, 0.0
    return True, float(np.mean(sample, dtype=np.float64)) * n_rows * n_columns


def _is_matrix_path(key: str) -> bool:
    return not key.startswith(_NON_MATRIX_PREFIXES)


# What the warning of a sparse group that inspection leaves out ends with:
# H5adReader takes the shape of a matrix from the tables and reads a group
# that names no layout by rows.
_STILL_READ = "H5adReader still reads the matrix when matrix_key names it"


def _unnamed_matrix(key: str | bytes) -> TypeGuard[bytes]:
    """Return whether a matrix's path is not UTF-8 text, warning that it is ignored.

    h5py gives such a path as bytes, which no reader argument can name.
    """
    if isinstance(key, str):
        return False
    logger.warning(
        f"Ignoring matrix candidate {quoted_value(key)}: its path is not UTF-8 text"
    )
    return True


def _matrix_candidates(h5: h5py.File) -> list[_MatrixCandidate]:
    candidates: list[_MatrixCandidate] = []

    def visit(key: str | bytes, node: h5py.Group | h5py.Dataset) -> None:
        path = key if isinstance(key, str) else key.decode("utf-8", "backslashreplace")
        if not _is_matrix_path(path):
            return
        if isinstance(node, h5py.Group) and SPARSE_KEYS.issubset(node.keys()):
            if _unnamed_matrix(key):
                return
            encoding = sparse_encoding(node)
            if encoding is None:
                logger.warning(
                    f"Ignoring sparse matrix candidate with unknown encoding: {key}. "
                    f"{_STILL_READ}"
                )
                return
            shape = sparse_shape(node)
            if shape is None:
                logger.warning(
                    f"Ignoring sparse matrix candidate without a shape attribute: "
                    f"{key}. {_STILL_READ}"
                )
                return
            integer_like, total = _sparse_counts(node["data"])
            candidates.append(
                _MatrixCandidate(
                    key=key,
                    encoding=encoding,
                    shape=shape,
                    integerLike=integer_like,
                    estimatedTotal=total,
                )
            )
        elif (
            isinstance(node, h5py.Dataset)
            # A null dataspace, as anndata before 0.13 writes ``X=None``, has
            # no shape.
            and node.shape is not None
            and len(node.shape) == 2
        ):
            if not _is_number(node.dtype) or _unnamed_matrix(key):
                return
            integer_like, total = _dense_counts(node)
            candidates.append(
                _MatrixCandidate(
                    key=key,
                    encoding="dense",
                    shape=(int(node.shape[0]), int(node.shape[1])),
                    integerLike=integer_like,
                    estimatedTotal=total,
                )
            )

    h5.visititems(visit)

    def rank(candidate: _MatrixCandidate) -> tuple[int, int, float, int, str]:
        # Counts take priority over storage layout, so a dense count matrix
        # outranks a sparse transformed layer. Among counts, a conventional
        # name, such as layers/counts or raw/X, outranks X, which outranks
        # spliced, other, and then unspliced or ambiguous counts; matrices of
        # one tier rank by their estimated total, so the matrix that holds
        # the most reads wins, and then by layout and key.
        integer = 0 if candidate.integerLike else 1
        total = -candidate.estimatedTotal if candidate.integerLike else 0.0
        sparse = 0 if candidate.isSparse else 1
        return integer, _name_tier(candidate.key), total, sparse, candidate.key

    return sorted(candidates, key=rank)


def _warn_competing_counts(
    chosen: _MatrixCandidate,
    candidates: list[_MatrixCandidate],
    obs_length: int | None,
) -> None:
    """Warn when other matrices of the same cells also hold counts."""
    if not chosen.integerLike:
        return
    others = [
        candidate
        for candidate in candidates
        if candidate is not chosen
        and candidate.integerLike
        and (obs_length is None or candidate.shape[0] == obs_length)
    ]
    if not others:
        return
    described = ", ".join(
        f"{candidate.key} (about {candidate.estimatedTotal:.3g} counts)"
        for candidate in (chosen, *others)
    )
    logger.warning(
        f"Several matrices hold integer counts: {described}. inspect_h5ad chose "
        f"{chosen.key}; review the choice and pass matrix_key to choose another"
    )


def _read_column(
    node: h5py.Group | h5py.Dataset,
    key: str,
) -> np.ndarray | None:
    """Return a column of a table, or None when it cannot be read.

    A missing text value is None and a missing number is NaN. A column that
    AnnData stores as a group cannot be read when its text is not UTF-8,
    and an import skips such a column, or fails when the column holds the
    IDs.

    Raises:
        ValueError: If a column stored as a dataset holds bytes that are not
            UTF-8 text, on which an import fails in every column, as IDs,
            names or metadata.
    """
    if isinstance(node, h5py.Dataset):
        if node.dtype.names is None or key not in node.dtype.names:
            return None
    elif key not in node or not is_column(node[key]):
        return None
    try:
        values, missing = read_table_column(
            node.file, node, key, _LEGACY_CATEGORY_GROUPS
        )
    except (TypeError, ValueError):
        return None
    if values.dtype.kind == "U":
        # Decoded text, of a group or of categories. present_column would
        # show a missing value as the text nan, which the search for IDs
        # could not tell from an ID.
        if missing.any():
            values = values.astype(object)
            values[missing] = None
        return values
    values = present_column(values, missing)
    if values.dtype.kind in "OS":
        place = column_place(
            node.file.filename,
            node.name.strip("/"),
            key,
            index=key == _table_index(node, _column_names(node)),
        )
        check_utf8(values, _TABLE_TEXT, place)
    return values


def _matching_key(names: list[str], preferences: tuple[str, ...]) -> str | None:
    normalized = {name.lower(): name for name in names}
    for preferred in preferences:
        if preferred in normalized:
            return normalized[preferred]
    return None


def _is_string_column(values: np.ndarray) -> bool:
    if values.dtype.kind in {"S", "U"}:
        return True
    if values.dtype.kind != "O":
        return False
    return all(
        value is None or isinstance(value, str | bytes | np.str_ | np.bytes_)
        for value in values[:100]
    )


def _distinct_count(values: np.ndarray) -> int:
    return len({None if value is None else _as_text(value) for value in values})


def _is_unique(values: np.ndarray, expected_length: int) -> bool:
    if values.ndim != 1 or len(values) != expected_length:
        return False
    return _distinct_count(values) == expected_length


def _table_index(node: h5py.Group | h5py.Dataset, names: list[str]) -> str | None:
    """Return the column that holds the dataframe index, if it has one."""
    for key in (_index_key(node), "_index", "index"):
        if key is not None and key in names:
            return key
    return None


def _is_identifier_column(values: np.ndarray | None, n_cells: int) -> bool:
    """Return whether a column holds unique text or integers, one per cell.

    Floating-point values, such as scores, are never identifiers, even when
    every value differs.
    """
    if values is None or not _is_unique(values, n_cells):
        return False
    return values.dtype.kind in "iu" or _is_string_column(values)


# What an import does with IDs that are missing or blank, which the warnings
# of such IDs end with.
_MISSING_IDS_STORED = "An import stores a blank ID as it is and a missing ID as nan"
# What the warning about an index of IDs calls its values, by dtype kind.
_VALUE_KINDS = {
    "b": "booleans",
    "i": "integers",
    "u": "integers",
    "f": "floating-point numbers",
    "c": "complex numbers",
}


def _first_missing_id(values: np.ndarray) -> int | None:
    """Return the first row, from 0, whose ID is missing or blank, or None.

    A missing ID is None or NaN, and a blank one is text that is empty or
    only whitespace. The values' text is UTF-8, which reading them checked.
    """
    if values.dtype.kind in "biu":
        return None
    # One loop with its tests inline: a call per value took several times as
    # long.
    for row, value in enumerate(values.tolist()):
        if value is None or value != value:
            return row
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        if isinstance(value, str) and not value.strip():
            return row
    return None


def _warn_of_missing_ids(
    values: np.ndarray | None, key: str, *, table: str, item: str, index: bool
) -> None:
    """Warn of the missing or blank IDs of the column that inspection chose.

    A column whose IDs are unique but for one missing value, or that holds
    blank values that differ, passes the search for unique IDs.
    """
    row = None if values is None else _first_missing_id(values)
    if row is not None:
        kind = "index" if index else "column"
        logger.warning(
            f"The {item} IDs in the {table} {kind} {key!r} include missing or "
            f"blank values, the first in row {row + 1}. {_MISSING_IDS_STORED}"
        )


def _warn_of_numeric_cell_ids(
    values: np.ndarray | None, key: str, *, table: str, index: bool
) -> None:
    """Warn that the cell IDs that inspection chose are integers.

    An import stores the cell IDs as the file holds them, so a store of such
    IDs holds numbers where cell IDs are text in other stores.
    """
    if values is not None and values.dtype.kind in "iu":
        kind = "index" if index else "column"
        logger.warning(
            f"The cell IDs in the {table} {kind} {key!r} are integers. An import "
            "stores them as numbers, not as text"
        )


def _index_warning(
    values: np.ndarray | None,
    index: str,
    *,
    table: str,
    item: str,
    others: str,
    stored: str,
    repeated: str,
) -> str:
    """Return the warning that says what an import does with the IDs of an index.

    Inspection names a table's index when no column holds IDs, and an
    import reads the index as the IDs: it stores a blank ID as it is and a
    missing one as nan, and treats repeated IDs and values that are not
    text, such as floating-point numbers, as ``repeated`` and ``stored``
    say.

    Args:
        values: The values of the index, or None when they cannot be read.
        index: The name of the index.
        table: The table, such as ``"obs"``.
        item: What a row is, such as ``"cell"``.
        others: Why inspection names the index, such as ``"no other column
            holds unique text IDs"``.
        stored: What an import stores of values that are not text, as a
            sentence.
        repeated: What an import does with repeated IDs, as a sentence.
    """
    subject = f"The {item} IDs in the {table} index {index!r}"
    if values is None:
        return f"{subject} cannot be read, and {others}. An import of the file fails"
    # The values as Python objects, such as floats.
    held = values.astype(object).tolist()
    missing = _first_missing_id(values)
    if missing is not None:
        return (
            f"{subject} include missing or blank values, the first in row "
            f"{missing + 1}, and {others}. {_MISSING_IDS_STORED}"
        )
    texts = [_as_text(value) for value in held]
    if len(set(texts)) < len(texts):
        return f"{subject} repeat values, and {others}. {repeated}"
    kind = _VALUE_KINDS.get(values.dtype.kind, "values that are not text")
    return f"{subject} are {kind}, and {others}. {stored}"


def _find_cell_ids(
    node: h5py.Group | h5py.Dataset | None,
    n_cells: int,
) -> str:
    if node is None:
        return "_index"
    names = _column_names(node)
    index = _table_index(node, names)
    table = node.name.strip("/")
    index_values = None if index is None else _read_column(node, index)
    if index is not None and _is_identifier_column(index_values, n_cells):
        _warn_of_missing_ids(index_values, index, table=table, item="cell", index=True)
        _warn_of_numeric_cell_ids(index_values, index, table=table, index=True)
        return index
    normalized = {name.lower(): name for name in names}
    for preferred in _CELL_ID_KEYS:
        name = normalized.get(preferred)
        values = None if name is None else _read_column(node, name)
        if name is not None and _is_identifier_column(values, n_cells):
            _warn_of_missing_ids(
                values, name, table=table, item="cell", index=name == index
            )
            _warn_of_numeric_cell_ids(values, name, table=table, index=name == index)
            return name

    # Other columns hold IDs only as text: a column of distinct numbers, such
    # as a count per cell, is not one.
    for name in sorted(names):
        values = _read_column(node, name)
        if _is_unique_text(values, n_cells):
            _warn_of_missing_ids(
                values, name, table=table, item="cell", index=name == index
            )
            return name

    if index is not None:
        logger.warning(
            _index_warning(
                index_values,
                index,
                table=table,
                item="cell",
                others="no other column holds unique text IDs",
                stored="An import stores the values as they are, not as text",
                repeated="An import stores repeated cell IDs as they are",
            )
        )
        return index
    logger.warning("No cell ID column found; generated IDs will be used")
    return "_index"


def _is_unique_text(values: np.ndarray | None, n_cells: int) -> bool:
    return (
        values is not None and _is_string_column(values) and _is_unique(values, n_cells)
    )


def _mean_text_length(values: np.ndarray) -> float:
    sample = [
        _as_text(value)
        for value in values[: min(100, len(values))]
        if value is not None
    ]
    if not sample:
        return 0
    return float(np.mean([len(value) for value in sample]))


class _FeatureColumns:
    """Read each candidate feature column once and classify it."""

    def __init__(self, node: h5py.Group | h5py.Dataset, n_features: int) -> None:
        self._node = node
        self._n = n_features
        self._values: dict[str, np.ndarray | None] = {}

    def values(self, name: str) -> np.ndarray | None:
        if name not in self._values:
            self._values[name] = _read_column(self._node, name)
        return self._values[name]

    def text(self, name: str) -> np.ndarray | None:
        values = self.values(name)
        if (
            values is None
            or values.ndim != 1
            or len(values) != self._n
            or not _is_string_column(values)
        ):
            return None
        return values

    def unique_text(self, name: str) -> bool:
        values = self.text(name)
        return values is not None and _is_unique(values, self._n)

    def mean_length(self, name: str) -> float:
        values = self.text(name)
        return 0.0 if values is None else _mean_text_length(values)

    def varied(self, name: str) -> bool:
        # Display names are nearly unique; feature types and genome names are
        # repeated labels.
        values = self.text(name)
        return values is not None and 2 * _distinct_count(values) > self._n


def _find_features(
    node: h5py.Group | h5py.Dataset,
    n_features: int,
) -> tuple[str, str]:
    names = _column_names(node)
    columns = _FeatureColumns(node, n_features)
    index = _table_index(node, names)
    explicit_ids = [
        name
        for preferred in _FEATURE_ID_KEYS
        for name in names
        if name.lower() == preferred and name != index and columns.unique_text(name)
    ]
    id_key: str | None = None
    if index is not None and columns.unique_text(index):
        # AnnData files often hold display symbols in the index next to an
        # identifier column such as ``gene_ids``; the identifiers win then.
        id_key = explicit_ids[0] if explicit_ids else index
    elif explicit_ids:
        id_key = explicit_ids[0]
    else:
        unique_columns = [name for name in names if columns.unique_text(name)]
        if unique_columns:
            id_key = max(
                unique_columns,
                key=lambda name: (columns.mean_length(name), name),
            )

    name_key = _matching_key(names, _FEATURE_NAME_KEYS)
    if name_key is not None and columns.text(name_key) is None:
        name_key = None
    if (
        name_key is None
        and index is not None
        and id_key not in {None, index}
        and columns.text(index) is not None
    ):
        name_key = index
    if name_key is None:
        alternatives = [
            name for name in names if name != id_key and columns.varied(name)
        ]
        if alternatives:
            name_key = min(
                alternatives,
                key=lambda name: (columns.mean_length(name), name),
            )

    if id_key is None and name_key is None:
        # The reader reads the table's index, when it has one, as the IDs and
        # the names.
        if index is None:
            logger.warning(
                "No feature ID or name column found; generated IDs will be used"
            )
        else:
            logger.warning(
                _index_warning(
                    columns.values(index),
                    index,
                    table=node.name.strip("/"),
                    item="feature",
                    others="no other column holds text feature IDs or names",
                    stored=(
                        "An import stores the text of each as the feature's ID and name"
                    ),
                    repeated="An import renames each repeated feature ID",
                )
            )
        return "_index", "_index"
    if id_key is None:
        id_key = name_key
    if name_key is None:
        name_key = id_key
    assert id_key is not None
    assert name_key is not None
    _warn_of_missing_ids(
        columns.values(id_key),
        id_key,
        table=node.name.strip("/"),
        item="feature",
        index=id_key == index,
    )
    return id_key, name_key


def _category_names_key(
    *nodes: h5py.Group | h5py.Dataset | None,
) -> str:
    for node in nodes:
        if isinstance(node, h5py.Group) and "categories" in node:
            categories = node["categories"]
            # A categorical column named 'categories' is a group too, and a
            # reader that took it for the categories of the other columns
            # would skip it.
            if isinstance(categories, h5py.Group) and not is_column(categories):
                return "categories"
    return "__categories"


def _read_text_scalar(
    h5: h5py.File,
    key: str,
    max_length: int,
) -> str | None:
    """Return a scalar or one-element text dataset, or None for any other node.

    An import never reads such a dataset, so bytes that are not UTF-8 text
    are left out with a warning that names the dataset and the file, and
    None is returned, as for a file without the dataset.
    """
    node = h5.get(key)
    if not isinstance(node, h5py.Dataset) or node.shape not in {(), (1,)}:
        return None
    value = node[()] if node.shape == () else node[0]
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8")
        except UnicodeDecodeError:
            logger.warning(
                f"Leaving out {key} of {quoted_value(h5.filename)}: it holds "
                f"{quoted_value(bytes(value))}, which is not UTF-8 text"
            )
            return None
    return _as_text(value)[:max_length]


def _feature_group_for(key: str) -> str:
    if key == "raw.X":
        return "raw.var"
    return "raw/var" if key.startswith("raw/") else "var"


def _select_matrix(
    h5: h5py.File,
    candidates: list[_MatrixCandidate],
) -> tuple[_MatrixCandidate, str]:
    obs_length = _node_length(h5.get("obs"))
    lengths = {key: _node_length(h5.get(key)) for key in ("var", *_RAW_FEATURE_GROUPS)}

    for candidate in candidates:
        n_cells, n_features = candidate.shape
        if obs_length is not None and obs_length != n_cells:
            logger.warning(
                f"Ignoring matrix candidate {candidate.key}: "
                f"{n_cells} rows do not match obs length {obs_length}"
            )
            continue

        own_key = _feature_group_for(candidate.key)
        own_length = lengths[own_key]
        if own_length == n_features:
            return candidate, own_key
        if own_length is not None:
            logger.warning(
                f"Ignoring matrix candidate {candidate.key}: feature metadata "
                f"group `{own_key}` length {own_length} does not match feature "
                f"count {n_features}"
            )
            continue

        # The conventional feature group for this matrix is absent. Fall back to
        # a dimension-matched group, otherwise keep the conventional key rather
        # than borrowing an unrelated table.
        other_keys = ("var",) if own_key != "var" else _RAW_FEATURE_GROUPS
        for other_key in other_keys:
            if lengths[other_key] == n_features:
                return candidate, other_key
        if all(lengths[other_key] is None for other_key in other_keys):
            return candidate, own_key
        logger.warning(
            f"Ignoring matrix candidate {candidate.key}: no feature metadata "
            f"group has {n_features} rows"
        )

    raise ValueError("No matrix candidate matches the obs and var dimensions")


def _suggested_assays(feature_types: list[str]) -> dict[str, int]:
    ranges = assay_feature_ranges(
        auto_name_feat_table(make_feat_table_from_types(feature_types))
    )
    return {
        name: sum(end - start for start, end in spans) for name, spans in ranges.items()
    }


def inspect_h5ad(
    h5ad_fn: str,
    *,
    matrix_key: str | None = None,
) -> H5adInspectResult:
    """Find the count matrix of an H5AD file and the keys that read it.

    The file can hold several matrices: ``X``, ``raw/X`` and those under
    ``layers``. Inspection lists every sparse matrix and every numeric
    two-dimensional dataset outside the annotation groups (``obs``, ``var``,
    ``obsm``, ``varm``, ``obsp``, ``varp``, ``uns``) and ranks them so that
    the counts come first. Pass the result to
    :meth:`~scarf.readers.H5adReader.from_inspect` to read the chosen matrix.

    A matrix holds counts when a sample of its stored values, up to 32
    windows of 1,024 values spread over the whole matrix, is finite,
    non-negative and whole, with at least one value above zero. Among
    counts, a conventional name wins: ``raw/X``, ``layers/counts`` and
    ``layers/raw_counts`` first, then ``X``, ``layers/spliced``, other
    matrices, and the ``unspliced`` and ``ambiguous`` layers of velocity
    data last. Matrices of one tier rank by their total, estimated from the
    sample, so the one that holds the most reads wins. A file without
    counts ranks its matrices by name alone, and ``integerLike`` is False.

    The first ranked matrix whose shape fits the tables is chosen: one row
    for each row of ``obs``, and one column for each row of its feature
    table, which is ``raw/var`` for ``raw/X`` and ``var`` for every other
    matrix. Files written before AnnData 0.7 keep the two as ``raw.X`` and
    ``raw.var``, and their tables as compound datasets; both are read. A
    matrix whose shape does not fit the tables is left out with a warning,
    and so is a sparse group that names no CSR or CSC layout or no shape.
    When other matrices of the same cells also hold counts, a warning lists
    them with their estimated totals; review ``matrixKey`` and
    ``matrixCandidates`` and pass ``matrix_key`` to choose another.

    The cell IDs are the index of ``obs`` when its values are unique, or else
    a column of unique IDs. The feature IDs are a column such as
    ``gene_ids`` when one holds unique text, or else the index of the
    feature table, and the feature names are a column such as
    ``gene_symbol`` or the index. When no column holds IDs, inspection names
    the table's index anyway, and a warning says what an import stores for
    missing, blank or repeated IDs and for IDs that are not text. A table
    without an index and without a column of IDs gets generated IDs.

    Args:
        h5ad_fn: Path to the H5AD file.
        matrix_key: The matrix to use instead of the first ranked one, such
            as ``X`` or ``raw/X``. The matrix must be among the candidates
            and fit the tables.

    Returns:
        The chosen matrix, the ranked candidates, whether the chosen matrix
        holds counts, and the keys that :class:`~scarf.readers.H5adReader`
        takes.

    Raises:
        ValueError: If the file holds no matrix, no matrix fits the tables,
            ``matrix_key`` names no candidate, a column that inspection
            reads to find the IDs and names holds bytes that are not UTF-8
            text, or a member of a table has a name that is not UTF-8 text.
            An import fails on such text and on such a name.
    """
    with h5py.File(h5ad_fn, mode="r") as h5:
        candidates = _matrix_candidates(h5)
        if not candidates:
            raise ValueError("No sparse or numeric 2D matrix found in the H5AD file")

        if matrix_key is not None:
            forced = [
                candidate for candidate in candidates if candidate.key == matrix_key
            ]
            if not forced:
                available = ", ".join(candidate.key for candidate in candidates)
                raise ValueError(
                    f"matrix_key {matrix_key!r} not found. Available: {available}"
                )
            matrix, feature_attrs_key = _select_matrix(h5, forced)
        else:
            matrix, feature_attrs_key = _select_matrix(h5, candidates)
            _warn_competing_counts(matrix, candidates, _node_length(h5.get("obs")))
        n_cells, n_features = matrix.shape
        cell_node = h5.get("obs")
        feature_node = h5.get(feature_attrs_key)
        _warn_of_ignored_names(cell_node)
        _warn_of_ignored_names(feature_node)
        if feature_node is None or not isinstance(
            feature_node, h5py.Group | h5py.Dataset
        ):
            feature_ids_key = "_index"
            feature_name_key = "_index"
        else:
            feature_ids_key, feature_name_key = _find_features(feature_node, n_features)

        cell_ids_key = _find_cell_ids(
            cell_node if isinstance(cell_node, h5py.Group | h5py.Dataset) else None,
            n_cells,
        )
        category_names_key = _category_names_key(
            cell_node if isinstance(cell_node, h5py.Group | h5py.Dataset) else None,
            feature_node
            if isinstance(feature_node, h5py.Group | h5py.Dataset)
            else None,
        )

        assay_split_key = None
        suggested_assays: dict[str, int] = {}
        if isinstance(feature_node, h5py.Group | h5py.Dataset):
            feature_columns = _column_names(feature_node)
            assay_split_key = _matching_key(
                feature_columns, ("feature_types", "feature_type")
            )
            if assay_split_key is not None:
                values = _read_column(feature_node, assay_split_key)
                if values is None or len(values) != n_features:
                    assay_split_key = None
                else:
                    feature_types = [_as_text(value) for value in values]
                    # CELLxGENE stores Ensembl biotypes in feature_type. Those are
                    # not assay modalities; splitting on them invents thousands of
                    # ASSAY* spans. Require at least one known modality label.
                    if not any(
                        feature_type in AUTO_ASSAY_NAMES
                        for feature_type in feature_types
                    ):
                        assay_split_key = None
                    else:
                        suggested_assays = _suggested_assays(feature_types)

        layers_node = h5.get("layers")
        # h5py gives a name that is not UTF-8 text as bytes, which no reader
        # argument can name; the search for matrices warns of such a layer
        # when it holds a matrix.
        layers = (
            tuple(sorted(key for key in layers_node.keys() if isinstance(key, str)))
            if isinstance(layers_node, h5py.Group)
            else ()
        )
        title = _read_text_scalar(h5, "uns/title", 500)
        description = _read_text_scalar(h5, "uns/description", 10_000)
        if description is None:
            description = _read_text_scalar(h5, "uns/citation", 10_000)

    return H5adInspectResult(
        h5adFn=h5ad_fn,
        matrixKey=matrix.key,
        matrixCandidates=tuple(candidate.key for candidate in candidates),
        matrixEncoding=matrix.encoding,
        integerLike=matrix.integerLike,
        cellAttrsKey="obs",
        cellIdsKey=cell_ids_key,
        featureAttrsKey=feature_attrs_key,
        featureIdsKey=feature_ids_key,
        featureNameKey=feature_name_key,
        categoryNamesKey=category_names_key,
        assaySplitKey=assay_split_key,
        suggestedAssays=suggested_assays,
        layers=layers,
        title=title,
        description=description,
        nCells=n_cells,
        nFeatures=n_features,
    )


def raw_feature_table(h5: h5py.File, matrix_key: str) -> str | None:
    """Return the raw feature table of a matrix under ``raw`` when ``var`` does not describe the matrix.

    AnnData keeps the features of ``raw/X`` in ``raw/var``, and wrote the two
    as ``raw.X`` and ``raw.var`` before 0.7. ``raw`` can hold more features
    than ``X``, and ``var`` then has no row for some columns of the matrix.
    ``H5adReader`` reads ``var`` unless its caller names another table.

    Returns:
        ``raw/var`` or ``raw.var`` when that table has one row for each
        column of the matrix and ``var`` has not. None for a matrix outside
        ``raw``, when ``var`` fits, when the raw table does not fit either,
        and when the matrix records no shape.
    """
    table = _feature_group_for(matrix_key)
    if table == "var":
        return None
    var_length, table_length = (
        _node_length(node) if isinstance(node, h5py.Group | h5py.Dataset) else None
        for node in (h5.get("var"), h5.get(table))
    )
    # Tables of one length describe the matrix equally well, so the shape of
    # the matrix is read only when they differ.
    if table_length is None or table_length == var_length:
        return None
    matrix = h5.get(matrix_key)
    if isinstance(matrix, h5py.Group):
        shape = sparse_shape(matrix)
    elif isinstance(matrix, h5py.Dataset) and matrix.shape is not None:
        shape = tuple(int(extent) for extent in matrix.shape)
    else:
        shape = None
    if shape is None or len(shape) != 2:
        return None
    return table if shape[1] == table_length else None
