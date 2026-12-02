"""Read a Matrix Market count matrix and its tables of features and barcodes.

A count matrix in Matrix Market format comes with two tables: one names the
features and one the barcodes. ``matrix_triplets`` finds the three files in a
directory by the names that 10x Genomics and Parse Biosciences give them,
``read_tables`` reads the two tables, and ``MtxEngine`` reads the matrix as
rows of cells, whatever the order of its entries.

The entries of most files are grouped by cell, and such a file is read
straight into batches of cells. Entries in any other order, such as the
order by feature that ``scipy.io.mmwrite`` writes, are first sorted into rows
of cells in temporary files. Entries that repeat a coordinate are summed.
"""

import csv
import gc
import io
import os
import shutil
import tempfile
import weakref
from collections.abc import Generator, Hashable, Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
from typing import Any, Literal, TypeAlias

import numpy as np
from scipy.sparse import coo_matrix

from ..utils import logger, tqdmbar
from ._matrix_market import (
    _CORRUPT,
    MatrixMarketHeader,
    matrix_market_entries,
    matrix_market_header,
    matrix_size,
)
from ._support.arguments import quoted_value
from ._support.arrays import cumulative_nnz
from ._support.files import open_binary, open_text
from ._text import utf8_refusal

MatrixOrientation: TypeAlias = Literal["featuresByCells", "cellsByFeatures"]

# What refusals call the IDs and names that an import stores.
_CELL_IDS = "Barcodes"
_FEATURE_IDS = "Feature IDs"
_FEATURE_NAMES = "Feature names"
# What refusals call the values of the other columns of a table.
_TABLE_VALUES = "The tables of a Matrix Market matrix"
# The columns of a Parse gene table that hold the feature IDs and names, and
# of a Parse cell table that hold the cell IDs, in order of preference.
_PARSE_ID_COLUMNS = ("gene_id", "feature_id", "id", "gene")
_PARSE_NAME_COLUMNS = ("gene_name", "feature_name", "name", "gene_symbol")
_PARSE_CELL_ID_COLUMNS = ("bc_wells", "bc_index")
# What refusals call the values of each column of a table: by position in a
# table without a header, as 10x Genomics writes them, and by name in lower
# case in one with a header.
_FEATURE_SUBJECTS: dict[Hashable, str] = {
    0: _FEATURE_IDS,
    1: _FEATURE_NAMES,
    2: "Feature types",
}
_PEAK_SUBJECTS: dict[Hashable, str] = {0: _FEATURE_IDS}
_CELL_SUBJECTS: dict[Hashable, str] = {0: _CELL_IDS}
_PARSE_FEATURE_SUBJECTS: dict[Hashable, str] = {
    **dict.fromkeys(_PARSE_ID_COLUMNS, _FEATURE_IDS),
    **dict.fromkeys(_PARSE_NAME_COLUMNS, _FEATURE_NAMES),
}
# The entries that the scan of a matrix parses at a time.
_SCAN_LINES = 1_000_000
# Whether a file that is still memory-mapped cannot be removed, as on Windows.
_MAPPED_FILES_STAY = os.name == "nt"
# What stands for no feature where a cell holds the position of a feature.
_NO_FEATURE = np.iinfo(np.int64).min

_CHANGED_MESSAGE = (
    "The entries of {path} differ from the ones that the reader scanned; the "
    "file changed"
)


@dataclass(frozen=True, slots=True)
class MtxTriplet:
    """A matrix and its two tables.

    Attributes:
        matrix: The Matrix Market file.
        features: The table of features.
        cells: The table of barcodes.
        parseLayout: Whether Parse Biosciences names the files: the tables
            are comma-separated with a header, and the rows of the matrix are
            cells.
    """

    matrix: str
    features: str
    cells: str
    parseLayout: bool


def _without_gzip(name: str) -> str:
    return name[:-3] if name.lower().endswith(".gz") else name


def _matrix_basename(name: str) -> str:
    return PurePosixPath(_without_gzip(name)).name.lower()


def _is_matrix_path(name: str) -> bool:
    lowered = name.lower()
    return lowered.endswith(".mtx") or lowered.endswith(".mtx.gz")


def _is_parse_matrix(name: str) -> bool:
    return _matrix_basename(name) in {"count_matrix.mtx", "dge.mtx"}


def _is_bed_sidecar(name: str) -> bool:
    return PurePosixPath(_without_gzip(name)).name.lower().endswith(".bed")


def _matrix_prefix(name: str) -> str:
    stem = PurePosixPath(_without_gzip(name)).stem
    return stem[: -len("matrix")] if stem.lower().endswith("matrix") else ""


def _same_parent_names(
    names: tuple[str, ...],
    matrix_name: str,
) -> dict[str, str]:
    parent = PurePosixPath(matrix_name).parent
    return {
        PurePosixPath(name).name.lower(): name
        for name in names
        if PurePosixPath(name).parent == parent
    }


def _first_name(
    available: dict[str, str],
    names: tuple[str, ...],
) -> str | None:
    for name in names:
        match = available.get(name.lower())
        if match is not None:
            return match
    return None


def _resolve_triplet(
    names: tuple[str, ...],
    matrix_name: str,
) -> MtxTriplet | None:
    available = _same_parent_names(names, matrix_name)
    parse_layout = _is_parse_matrix(matrix_name)
    if parse_layout:
        features = _first_name(
            available,
            (
                "all_genes.csv.gz",
                "all_genes.csv",
                "genes.csv.gz",
                "genes.csv",
            ),
        )
        cells = _first_name(
            available,
            ("cell_metadata.csv.gz", "cell_metadata.csv"),
        )
        if features is None or cells is None:
            return None
        return MtxTriplet(
            matrix=matrix_name, features=features, cells=cells, parseLayout=True
        )

    prefix = _matrix_prefix(matrix_name).lower()
    features = _first_name(
        available,
        tuple(
            f"{prefix}{suffix}"
            for suffix in (
                "features.tsv.gz",
                "features.tsv",
                "genes.tsv.gz",
                "genes.tsv",
                "peaks.bed.gz",
                "peaks.bed",
            )
        ),
    )
    cells = _first_name(
        available,
        (f"{prefix}barcodes.tsv.gz", f"{prefix}barcodes.tsv"),
    )
    if features is None or cells is None:
        return None
    return MtxTriplet(
        matrix=matrix_name, features=features, cells=cells, parseLayout=False
    )


def matrix_triplets(directory: str) -> tuple[MtxTriplet, ...]:
    """Return each matrix of a directory that comes with both of its tables.

    A matrix is a file whose name ends in ``.mtx`` or ``.mtx.gz``. The tables
    of ``<prefix>matrix.mtx`` are ``<prefix>features.tsv``,
    ``<prefix>genes.tsv`` or ``<prefix>peaks.bed`` and
    ``<prefix>barcodes.tsv``, and the tables of ``count_matrix.mtx`` and
    ``DGE.mtx``, which Parse Biosciences writes, are ``all_genes.csv`` or
    ``genes.csv`` and ``cell_metadata.csv``. Each file may be gzip-compressed,
    and upper and lower case in a name are the same. Files whose names start
    with ``._``, which macOS writes beside the files it copies, are left out.

    Args:
        directory: The directory. Only its own files are looked at.

    Returns:
        The paths of each matrix and its tables, sorted by the name of the
        matrix.
    """
    # macOS writes the resource fork of each file it copies to a volume that
    # cannot hold one, such as a ZIP archive, as a file named ._<name>.
    names = tuple(
        sorted(
            entry.name
            for entry in os.scandir(directory)
            if entry.is_file() and not entry.name.startswith("._")
        )
    )
    triplets = (
        _resolve_triplet(names, name) for name in names if _is_matrix_path(name)
    )
    return tuple(
        MtxTriplet(
            matrix=os.path.join(directory, triplet.matrix),
            features=os.path.join(directory, triplet.features),
            cells=os.path.join(directory, triplet.cells),
            parseLayout=triplet.parseLayout,
        )
        for triplet in triplets
        if triplet is not None
    )


def _first_line_fields(path: str) -> tuple[str, ...]:
    """Return the fields of the first line of a table, read as comma-separated
    text, stripped and in lower case.

    A table whose first line cannot be read as such gives no fields; reading
    the table later names what is wrong with it.
    """
    try:
        with open_text(path) as handle:
            fields = next(csv.reader(handle), [])
    except (UnicodeDecodeError, csv.Error, *_CORRUPT):
        return ()
    return tuple(field.strip().lower() for field in fields)


def _parse_tables(feature_path: str, cell_path: str, cell_id_key: str | None) -> bool:
    """Decide from their first lines whether two tables are those of Parse
    Biosciences.

    A Parse gene table is comma-separated and names its columns in its first
    line, one of them a column of gene IDs such as ``gene_id``. A Parse cell
    table names a column of cell IDs, ``bc_wells`` or ``bc_index``, or the
    column that ``cell_id_key`` names. A table of 10x Genomics names no
    columns.

    Raises:
        ValueError: If one table is a Parse table and the other is not.
    """
    gene_fields = _first_line_fields(feature_path)
    genes = len(gene_fields) > 1 and any(
        name in gene_fields for name in _PARSE_ID_COLUMNS
    )
    keys = _PARSE_CELL_ID_COLUMNS
    if cell_id_key is not None:
        keys += (cell_id_key.lower(),)
    cell_fields = _first_line_fields(cell_path)
    cells = any(key in cell_fields for key in keys)
    if genes != cells:
        parse_table, other = (
            (feature_path, cell_path) if genes else (cell_path, feature_path)
        )
        raise ValueError(
            f"{quoted_value(parse_table)} names its columns as a table of Parse "
            f"Biosciences, but {quoted_value(other)} does not. A Parse gene table "
            f"names a column of gene IDs, one of {', '.join(_PARSE_ID_COLUMNS)}, "
            "and a Parse cell table the column of its cell IDs, bc_wells or "
            "bc_index, or the one that cell_id_key names"
        )
    return genes


def explicit_triplet(
    matrix_path: str | os.PathLike[str],
    feature_path: str | os.PathLike[str],
    cell_path: str | os.PathLike[str],
    *,
    cell_id_key: str | None = None,
) -> MtxTriplet:
    """Return a matrix and its two tables that the caller names.

    The files are those of Parse Biosciences when the first lines of both
    tables name their columns as Parse Biosciences writes them, whatever the
    names of the files.

    Args:
        matrix_path: The Matrix Market file.
        feature_path: The table of features.
        cell_path: The table of barcodes.
        cell_id_key: The column of a Parse cell table that holds the cell IDs.

    Raises:
        FileNotFoundError: If one of the three is not a file.
        ValueError: If one table is a Parse table and the other is not.
    """
    paths = [os.fspath(path) for path in (matrix_path, feature_path, cell_path)]
    for path in paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{quoted_value(path)} is not a file")
    return MtxTriplet(
        matrix=paths[0],
        features=paths[1],
        cells=paths[2],
        parseLayout=_parse_tables(paths[1], paths[2], cell_id_key),
    )


def _column_place(column: Hashable, name: str) -> str:
    """Name a column of a table as refusals name it.

    A table without a header names its columns by position, counting from 1,
    such as ``column 2 of 'features.tsv'``, and one with a header by name,
    such as ``the column 'gene_name' of 'all_genes.csv'``.
    """
    if isinstance(column, int):
        return f"column {column + 1} of {name}"
    return f"the column {column!r} of {name}"


def _column_subject(
    column: Hashable, subjects: Mapping[Hashable, str], other: str
) -> str:
    """Return what refusals call the values of a table's column.

    Args:
        column: The column's position, or its name.
        subjects: What refusals call the values of columns, by position or
            by name in lower case.
        other: What refusals call the values of the other columns.
    """
    key = column.lower() if isinstance(column, str) else column
    return subjects.get(key, other)


def _text_refusal(
    path: str,
    name: str,
    subjects: Mapping[Hashable, str],
    other: str,
    *,
    sep: str,
    header: bool,
) -> ValueError:
    """Return the refusal of a table that holds bytes that are not UTF-8.

    The table is read again as bytes, a line at a time, to find the first
    field that holds such bytes, its row and its column.

    Args:
        path: The file.
        name: The file as refusals name it.
        subjects: What refusals call the values of columns, as
            :func:`_column_subject` takes them.
        other: What refusals call the values of the other columns.
        sep: The delimiter of the fields.
        header: Whether the first row names the columns.
    """
    delimiter = sep.encode("utf-8")
    names: list[str] = []
    with open_binary(path) as handle:
        for row, line in enumerate(handle):
            fields = line.rstrip(b"\r\n").split(delimiter)
            if header and not row:
                names = [field.decode("utf-8", "replace").strip() for field in fields]
            for position, field in enumerate(fields):
                try:
                    field.decode("utf-8")
                except UnicodeDecodeError:
                    pass
                else:
                    continue
                if header and not row:
                    return ValueError(
                        f"{other} must be UTF-8 text; the header of {name} holds "
                        f"{quoted_value(field)}"
                    )
                column: Hashable = (
                    names[position] if header and position < len(names) else position
                )
                return utf8_refusal(
                    field,
                    row - 1 if header else row,
                    f"{_column_subject(column, subjects, other)} must be UTF-8 text",
                    _column_place(column, name),
                )
    return ValueError(f"{other} must be UTF-8 text, but {name} is not")


def _table_lines(path: str, name: str, subjects: Mapping[Hashable, str]) -> list[str]:
    """Return the lines of a tab-separated table without a header.

    Every line counts as a row, a blank one too, and white space at the end
    of a line is not part of its last field, as ``CrDirReader`` has always
    read these tables.

    Raises:
        ValueError: If the table holds bytes that are not UTF-8, naming the
            first field that holds them, or a gzip file is cut short or
            corrupt.
    """
    try:
        with io.TextIOWrapper(open_binary(path), encoding="utf-8") as handle:
            return [line.rstrip() for line in handle]
    except UnicodeDecodeError:
        pass
    except _CORRUPT as error:
        raise ValueError(f"{name} is cut short or corrupt: {error}") from None
    raise _text_refusal(path, name, subjects, _TABLE_VALUES, sep="\t", header=False)


def _table_column(
    rows: list[list[str]], position: int, key: str, file_name: str
) -> list[str] | None:
    """Return a column of a table without a header, or None when a row lacks it."""
    try:
        return [row[position] for row in rows]
    except IndexError:
        logger.warning(f"{key} extraction failed from {file_name} in column {position}")
        return None


def _read_bed_features(path: str, name: str) -> list[str]:
    """Return ``chrom:start-end`` identifiers for the rows of a peak BED table.

    Args:
        path: The file.
        name: The file as refusals name it.

    Raises:
        ValueError: If a row holds fewer than three fields, or its start or
            end is not a whole number.
    """
    ids: list[str] = []
    for row, line in enumerate(_table_lines(path, name, _PEAK_SUBJECTS)):
        if not line:
            continue
        fields = line.split("\t")
        if len(fields) < 3:
            raise ValueError(
                f"A peak table holds a chromosome, a start and an end in each "
                f"row, but row {row + 1} of {name} holds {quoted_value(line)}"
            )
        try:
            start, end = int(fields[1]), int(fields[2])
        except ValueError:
            raise ValueError(
                f"The start and the end of a peak must be whole numbers, but row "
                f"{row + 1} of {name} holds {quoted_value(line)}"
            ) from None
        ids.append(f"{fields[0]}:{start}-{end}")
    return ids


def _column_name(values: tuple[str, ...], preferences: tuple[str, ...]) -> str | None:
    normalized = {str(value).lower(): str(value) for value in values}
    for preference in preferences:
        if preference in normalized:
            return normalized[preference]
    return None


def _csv_columns(
    path: str,
    name: str,
    subjects: Mapping[Hashable, str],
    wanted: tuple[tuple[str, ...], ...],
) -> tuple[tuple[str, ...], list[str | None], list[list[str]]]:
    """Read columns of a comma-separated table with a header.

    Args:
        path: The file.
        name: The file as refusals name it.
        subjects: What refusals call the values of columns, as
            :func:`_column_subject` takes them.
        wanted: For each column to read, the names that it may have, in
            order of preference and in lower case.

    Returns:
        The names of the table's columns, the name of each column read, None
        where the table has none of its names, and the values of each column
        read, as text. Blank rows hold no values.

    Raises:
        ValueError: If the table holds no header or bytes that are not
            UTF-8, a row holds fewer fields than a column read needs, or a
            gzip file is cut short or corrupt.
    """
    found: list[str | None] = []
    columns: list[list[str]] = []
    labels: tuple[str, ...] = ()
    try:
        with open_text(path) as handle:
            rows = csv.reader(handle)
            labels = tuple(value.strip() for value in next(rows, ()))
            if not labels:
                raise ValueError(f"{name} holds no header that names its columns")
            found = [_column_name(labels, names) for names in wanted]
            positions = [
                None if label is None else labels.index(label) for label in found
            ]
            columns = [[] for _ in wanted]
            for row, fields in enumerate(rows):
                if not fields:
                    continue
                for position, values in zip(positions, columns, strict=True):
                    if position is None:
                        continue
                    if position >= len(fields):
                        raise ValueError(
                            f"Row {row + 1} of {name} holds {len(fields)} fields, "
                            f"fewer than its header names"
                        )
                    values.append(fields[position])
    except UnicodeDecodeError:
        pass
    except _CORRUPT as error:
        raise ValueError(f"{name} is cut short or corrupt: {error}") from None
    except csv.Error as error:
        raise ValueError(
            f"{name} could not be read as a comma-separated table: {error}"
        ) from None
    else:
        return labels, found, columns
    raise _text_refusal(path, name, subjects, _TABLE_VALUES, sep=",", header=True)


@dataclass(frozen=True, slots=True)
class MtxTables:
    """The tables of features and barcodes of a count matrix, as text.

    Attributes:
        featureIds: The ID of each feature.
        featureNames: The name of each feature, or None when the table holds
            no names for every feature.
        featureTypes: The type of each feature, such as ``Gene Expression``,
            or None when the table holds no types for every feature.
        cellNames: Each barcode.
        featureIdPlace: Where the feature IDs are, as warnings and refusals
            name the place.
        cellIdPlace: Where the barcodes are.
        columns: The file name and the column of the feature IDs, the feature
            names, the feature types and the barcodes, by their ``grpNames``
            key.
    """

    featureIds: list[str]
    featureNames: list[str] | None
    featureTypes: list[str] | None
    cellNames: list[str]
    featureIdPlace: str
    cellIdPlace: str
    columns: dict[str, tuple[str, Hashable]]


def read_tables(
    feature_path: str,
    cell_path: str,
    *,
    parse_layout: bool = False,
    cell_id_key: str | None = None,
) -> MtxTables:
    """Read the tables of features and barcodes of a count matrix.

    A table of 10x Genomics is tab-separated without a header: the features
    hold an ID, a name and a type, of which the name and the type may be
    absent, and the barcodes one barcode in each row. A peak table, whose
    name ends in ``.bed``, holds a chromosome, a start and an end, and each
    peak takes the ID and name ``chrom:start-end`` and the type ``Peaks``. A
    table of Parse Biosciences is comma-separated with a header: the genes
    hold ``gene_id`` and ``gene_name``, and the cells hold their IDs in
    ``bc_wells`` or ``bc_index``.

    Args:
        feature_path: The table of features.
        cell_path: The table of barcodes.
        parse_layout: Whether the tables are those of Parse Biosciences.
        cell_id_key: The column of a Parse cell table that holds the cell
            IDs. By default the one of ``bc_wells`` and ``bc_index`` that the
            table holds.

    Raises:
        ValueError: If a table holds bytes that are not UTF-8, a peak table
            holds a row that is no peak, or a Parse table lacks the column of
            its IDs or holds both ``bc_wells`` and ``bc_index`` without a
            ``cell_id_key``.
    """
    feature_file = os.path.basename(feature_path)
    cell_file = os.path.basename(cell_path)
    feature_name = quoted_value(feature_path)
    cell_name = quoted_value(cell_path)
    names: list[str] | None
    types: list[str] | None
    feature_columns: tuple[Hashable, Hashable, Hashable] = (0, 1, 2)
    if _is_bed_sidecar(feature_file):
        ids = _read_bed_features(feature_path, feature_name)
        names = list(ids)
        types = ["Peaks"] * len(ids)
    elif parse_layout:
        labels, found, columns = _csv_columns(
            feature_path,
            feature_name,
            _PARSE_FEATURE_SUBJECTS,
            (_PARSE_ID_COLUMNS, _PARSE_NAME_COLUMNS),
        )
        if found[0] is None:
            raise ValueError(
                f"A Parse gene table holds its gene IDs in one of the columns "
                f"{', '.join(_PARSE_ID_COLUMNS)}, but {feature_name} holds the "
                f"columns {', '.join(labels)}"
            )
        ids = columns[0]
        names = None if found[1] is None else columns[1]
        types = None
        feature_columns = (found[0], found[1], None)
    else:
        rows = [
            line.split("\t")
            for line in _table_lines(feature_path, feature_name, _FEATURE_SUBJECTS)
        ]
        ids = [row[0] for row in rows]
        names = _table_column(rows, 1, "feature_names", feature_file)
        types = _table_column(rows, 2, "feature_types", feature_file)

    cell_column: Hashable = 0
    if parse_layout:
        wanted = _PARSE_CELL_ID_COLUMNS if cell_id_key is None else (cell_id_key,)
        labels, found, columns = _csv_columns(
            cell_path,
            cell_name,
            {key.lower(): _CELL_IDS for key in wanted},
            tuple((key.lower(),) for key in wanted),
        )
        present = [
            (label, values)
            for label, values in zip(found, columns, strict=True)
            if label is not None
        ]
        if len(present) != 1:
            if cell_id_key is not None:
                raise ValueError(
                    f"{cell_name} holds no column {cell_id_key!r} for the cell "
                    f"IDs; its columns are {', '.join(labels)}"
                )
            held = "both" if present else "neither"
            raise ValueError(
                f"A Parse cell table holds its cell IDs in the column 'bc_wells' "
                f"or 'bc_index', but {cell_name} holds {held}; name the column "
                "with the argument cell_id_key of MtxReader"
            )
        cell_column, cells = present[0]
    else:
        cells = [
            line.split("\t")[0]
            for line in _table_lines(cell_path, cell_name, _CELL_SUBJECTS)
        ]
    return MtxTables(
        featureIds=ids,
        featureNames=names,
        featureTypes=types,
        cellNames=cells,
        featureIdPlace=_column_place(feature_columns[0], feature_name),
        cellIdPlace=_column_place(cell_column, cell_name),
        columns={
            "feature_ids": (feature_file, feature_columns[0]),
            "feature_names": (feature_file, feature_columns[1]),
            "feature_types": (feature_file, feature_columns[2]),
            "cell_names": (cell_file, cell_column),
        },
    )


def _numbers_header(
    path: str, separator: str, pattern: bool
) -> tuple[MatrixMarketHeader, bool] | None:
    """Read the dimensions of a matrix as Scarf 0.32 read them.

    Scarf 0.32 read the first line as a comment whatever it held, and the
    first line after the comments as the dimensions, in which ``separator``
    may stand between the numbers. A file is read that way when its entries
    can hold a row, a column and a number: not when its banner declares an
    array or complex values, nor when it declares a pattern unless
    ``pattern`` reads one.

    Returns:
        The header and whether the banner is the one of a matrix that is
        read, or None when the entries of the file cannot be read that way.
        The header declares a pattern when the banner does, and real values
        when the banner is not the one of a matrix that is read.
    """
    fields = ("integer", "real", "pattern") if pattern else ("integer", "real")
    dimensions = None
    header_lines = 0
    field = None
    whole_banner = False
    try:
        with open_text(path) as handle:
            for line in handle:
                header_lines += 1
                stripped = line.strip()
                banner = stripped.lower().split()
                if header_lines == 1 and banner[:1] == ["%%matrixmarket"]:
                    if banner[2:3] not in ([], ["coordinate"]):
                        return None
                    if banner[3:4] == ["complex"]:
                        return None
                    if banner[3:4] == ["pattern"] and not pattern:
                        return None
                    whole_banner = (
                        len(banner) == 5
                        and banner[1] == "matrix"
                        and banner[3] in fields
                        and banner[4] == "general"
                    )
                    if whole_banner or banner[3:4] == ["pattern"]:
                        field = banner[3]
                if stripped and not stripped.startswith("%"):
                    dimensions = stripped
                    break
    except (UnicodeDecodeError, *_CORRUPT):
        return None
    if dimensions is None:
        return None
    sizes = None
    for numbers in (dimensions.split(), dimensions.split(separator)):
        try:
            n_rows, n_columns, n_entries = (matrix_size(value) for value in numbers)
        except ValueError:
            continue
        sizes = (n_rows, n_columns, n_entries)
        break
    if sizes is None or min(sizes) < 0:
        return None
    header = MatrixMarketHeader(
        path=path,
        field=field or "real",
        n_rows=sizes[0],
        n_columns=sizes[1],
        n_entries=sizes[2],
        header_lines=header_lines,
    )
    return header, whole_banner


def count_matrix_header(
    path: str, separator: str = " ", *, pattern: bool = False
) -> MatrixMarketHeader:
    """Read the banner and the dimensions of a Matrix Market count matrix.

    A count matrix is a general coordinate matrix of integer or real values.
    A file whose banner is missing or declares something else, but whose
    entries still hold a row, a column and a number, is read with a warning,
    since Scarf 0.32 read such a file. The numbers of the dimensions line may
    be separated as the entries are.

    Args:
        path: The file, plain or gzip-compressed.
        separator: The delimiter of an entry's fields.
        pattern: Whether a pattern matrix, whose entries hold a row and a
            column without a value, is read too.

    Raises:
        ValueError: If the file is no Matrix Market coordinate matrix of
            numbers, as :func:`matrix_market_header` refuses it.
    """
    fields = ("integer", "real", "pattern") if pattern else ("integer", "real")
    try:
        return matrix_market_header(path, fields=fields)
    except ValueError as refusal:
        found = _numbers_header(path, separator, pattern)
        if found is None:
            raise
        header, whole_banner = found
        if not whole_banner:
            logger.warning(
                f"{refusal}. Each entry of the file is read as a row, a column "
                "and a value, and no entry is added for symmetry."
            )
        return header


def _declared_barcodes(header: MatrixMarketHeader, n_features: int) -> int:
    """Return the barcodes that a matrix declares: its columns, or its rows
    when only the rows are as many as the features of the table."""
    if n_features != header.n_rows and n_features == header.n_columns:
        return header.n_rows
    return header.n_columns


def listed_barcodes(
    header: MatrixMarketHeader,
    n_features: int,
    barcodes: list[str],
    *,
    cell_path: str,
    is_filtered: bool,
) -> int:
    """Return how many barcodes of the table a matrix read as Scarf 0.32 read
    it holds.

    Blank lines at the end of the table, past the barcodes that the matrix
    declares, hold no barcode: Scarf 0.32 left them out when it kept the
    barcodes above a cutoff, and refused the table when it read every
    barcode. Any other line past them is read above a cutoff, as Scarf 0.32
    read it, and :func:`matrix_orientation` warns of it. The table is left as
    it is when the matrix declares no barcodes, for the checks that Scarf
    0.32 made of such a matrix, and when the first line of the file is its
    dimensions line: such a file has no banner, and its first line may be an
    entry, which Scarf 0.32 read as the line of names of a table.

    Args:
        header: The matrix's header.
        n_features: The features that the table of features lists.
        barcodes: Each barcode of the table, in its order.
        cell_path: The table of barcodes, as messages name it.
        is_filtered: Whether every barcode is read, rather than the ones
            above a cutoff.

    Raises:
        ValueError: If every barcode is read, the table lists more barcodes
            than the matrix declares and a line past them is not blank. A
            header line in the table gives that count, and Scarf 0.32 then
            refused the table.
    """
    declared = _declared_barcodes(header, n_features)
    if len(barcodes) <= declared or declared == 0 or header.header_lines == 1:
        return len(barcodes)
    if all(not barcode.strip() for barcode in barcodes[declared:]):
        return declared
    if not is_filtered:
        return len(barcodes)
    raise ValueError(
        f"{quoted_value(cell_path)} lists {len(barcodes):,} barcodes, but "
        f"{header.path} declares {declared:,}. The table may hold a header "
        "line, which would shift every barcode by one: a table of barcodes "
        "holds one barcode in each line and no header"
    )


def matrix_orientation(
    header: MatrixMarketHeader,
    n_features: int,
    n_cells: int,
    *,
    parse_layout: bool,
    feature_path: str,
    cell_path: str,
    as_listed: bool,
) -> MatrixOrientation:
    """Decide whether the rows of a matrix are its features or its cells.

    The rows of a 10x Genomics matrix are features, and the rows of a Parse
    Biosciences matrix are cells. The other orientation is chosen when only
    that one fits the number of features and barcodes that the tables list,
    with a warning when the files are not those of Parse Biosciences, since
    Scarf 0.32 read the rows of every matrix as features.

    Args:
        header: The matrix's header.
        n_features: The features that the table of features lists.
        n_cells: The barcodes that the table of barcodes lists.
        parse_layout: Whether the files are those of Parse Biosciences.
        feature_path: The table of features, as messages name it.
        cell_path: The table of barcodes, as messages name it.
        as_listed: What to do when the dimensions fit neither orientation:
            True reads the rows as features with a warning, as Scarf 0.32
            read every matrix, and False refuses the matrix.

    Raises:
        ValueError: If the dimensions fit neither orientation and
            ``as_listed`` is False.
    """
    features_by_cells = n_features == header.n_rows and n_cells == header.n_columns
    cells_by_features = n_cells == header.n_rows and n_features == header.n_columns
    if features_by_cells and not (parse_layout and cells_by_features):
        return "featuresByCells"
    if cells_by_features:
        if not parse_layout:
            logger.warning(
                f"{header.path} declares {header.n_rows} rows and "
                f"{header.n_columns} columns, which are the {n_cells} barcodes "
                f"of {quoted_value(cell_path)} and the {n_features} features of "
                f"{quoted_value(feature_path)}. The rows are read as barcodes "
                "and the columns as features."
            )
        return "cellsByFeatures"
    message = (
        f"{header.path} declares {header.n_rows} rows and {header.n_columns} "
        f"columns, but {quoted_value(feature_path)} lists {n_features} features "
        f"and {quoted_value(cell_path)} lists {n_cells} barcodes"
    )
    if not as_listed:
        raise ValueError(message)
    shifted = ""
    if n_cells > _declared_barcodes(header, n_features):
        shifted = (
            f" {quoted_value(cell_path)} may hold a header line, in which case "
            "every cell ID is shifted by one."
        )
    logger.warning(
        f"{message}. The rows are read as the listed features and the columns "
        f"as the listed barcodes, in the order of the tables.{shifted}"
    )
    return "featuresByCells"


def _summed_duplicates(
    rows: np.ndarray, columns: np.ndarray, values: np.ndarray, width: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sort entries by row and column and sum the ones that share both.

    Entries that are sorted already, without a repeat, are returned as they
    are.

    Args:
        rows: The row of each entry, as int64.
        columns: The column of each entry, as int64.
        values: The value of each entry.
        width: The number of columns, at least 1.
    """
    keys = rows * width + columns
    if keys.size < 2 or bool(np.all(keys[1:] > keys[:-1])):
        return rows, columns, values
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    heads = np.flatnonzero(np.concatenate((np.array([True]), keys[1:] != keys[:-1])))
    sums = np.add.reduceat(values[order], heads)
    keys = keys[heads]
    rows = keys // width
    return rows, keys - rows * width, sums


def _cast_values(values: np.ndarray, dtype: Any) -> np.ndarray:
    """Cast the values of a batch to the dtype that the caller asked for.

    A fraction is cut and a negative number wraps in an unsigned dtype, as
    the integers that Scarf 0.32 parsed did.
    """
    target = np.dtype(dtype)
    if target.kind in "iu" and values.dtype.kind == "f":
        with np.errstate(invalid="ignore"):
            return values.astype(np.int64).astype(target)
    return values.astype(target, copy=False)


def _close_array(array: np.ndarray | np.memmap | None) -> None:
    # Only a memory map holds a file mapping to close.
    mmap = getattr(array, "_mmap", None)
    if mmap is not None:
        mmap.close()


def _remove_prepared_rows(
    directory: str,
    arrays: tuple[np.ndarray | np.memmap, ...],
) -> None:
    """Remove the prepared rows of an engine that was never released.

    POSIX systems remove files that are still memory-mapped, but Windows does
    not, so only when the first removal fails are the maps closed, as
    ``release`` closes them, and the removal tried again.
    """
    try:
        shutil.rmtree(directory)
    except OSError:
        for array in arrays:
            _close_array(array)
        shutil.rmtree(directory, ignore_errors=True)


def _counted(count: int) -> str:
    """Return a number of entries as messages name it, such as ``1 entry``."""
    return f"{count:,} {'entry' if count == 1 else 'entries'}"


@dataclass(slots=True)
class _Findings:
    """What a scan finds in a matrix that it reads on from.

    Attributes:
        entries: The entries that the file holds.
        withoutNumber: The entries that hold no number for a value.
        unlistedBarcodes: The entries of a barcode that the table of barcodes
            does not list.
        largestBarcode: The largest barcode that such an entry names, as the
            file holds it, or None without such an entry.
        unlistedFeature: For each barcode of the table, the position of a
            feature that one of its entries names and the table of features
            does not list, or ``_NO_FEATURE``; None until an entry names one.
    """

    entries: int = 0
    withoutNumber: int = 0
    unlistedBarcodes: int = 0
    largestBarcode: int | None = None
    unlistedFeature: np.ndarray | None = None


class MtxEngine:
    """Read the entries of a Matrix Market count matrix as rows of cells.

    Construction reads the file once. The scan checks every entry, finds
    whether the entries are grouped by cell, and adds up the total of each
    cell, from which it chooses the cells to keep. ``consume`` reads the file
    again: a matrix grouped by cell goes straight into batches, and any other
    matrix is first sorted into rows of cells in temporary files, which are
    removed when the batches end.

    Args:
        matrix_path: The Matrix Market file, plain or gzip-compressed.
        header: Its header, from :func:`count_matrix_header`. A header that
            declares a pattern is read with ``lenient`` alone: each entry
            without a value is a count of 1.
        n_features: The features that the table of features lists.
        n_cells: The barcodes that the table of barcodes lists.
        orientation: Whether the rows of the matrix are features or cells.
        lenient: Whether to read on, with one warning for each kind, where
            Scarf 0.32 read on: when the file holds another number of entries
            than it declares, when an entry holds no number, which is then
            left out, and when an entry names a barcode that the table does
            not list, which is left out too. The entries are then held
            against the tables and not against the dimensions that the file
            declares, and an entry may name a feature that the table does not
            list when its cell is not kept. When False, each of them raises a
            ValueError.
        separator: The delimiter of an entry's fields; a space stands for any
            white space.
        index_offset: The value added to each coordinate.
        is_filtered: Whether to keep every cell. When False, the cells whose
            total exceeds ``filtering_cutoff`` are kept.
        filtering_cutoff: The total that a cell must exceed to be kept.

    Attributes:
        validCellIndexes: The position in the table of barcodes of each kept
            cell, in order.
        nCells: The number of kept cells.
        cellMajor: Whether the entries are grouped by cell, in the order of
            the cells.
        temporaryDiskBytes: The bytes of the temporary rows that the engine
            prepared most recently.

    Raises:
        ValueError: If an entry cannot be parsed or holds more than three
            fields, an entry of a kept cell names a feature that the table
            does not list, the file declares entries and holds none, or a
            gzip file is cut short or corrupt. Without ``lenient``, also if
            an entry lies outside the matrix or holds no number, or the file
            holds another number of entries than it declares.
    """

    def __init__(
        self,
        matrix_path: str,
        header: MatrixMarketHeader,
        *,
        n_features: int,
        n_cells: int,
        orientation: MatrixOrientation,
        lenient: bool,
        separator: str,
        index_offset: int,
        is_filtered: bool,
        filtering_cutoff: float,
    ) -> None:
        self.matrixPath = matrix_path
        self.header = header
        self.nFeatures = int(n_features)
        self.rawCellCount = int(n_cells)
        self.orientation: MatrixOrientation = orientation
        self.lenient = bool(lenient)
        self.separator = separator
        self.indexOffset = int(index_offset)
        self.temporaryDiskBytes = 0
        # The entries of a pattern matrix are parsed as those of a matrix of
        # real values, so that a value that an entry holds anyway is read.
        self._patternEntries = header.field == "pattern"
        self._entryHeader = (
            replace(header, field="real") if self._patternEntries else header
        )
        self._rowDirectory: str | None = None
        self._rowFinalizer: weakref.finalize | None = None
        self._rowData: np.ndarray | np.memmap | None = None
        self._rowIndices: np.ndarray | np.memmap | None = None
        self._rowPointers: np.ndarray | None = None

        row_nnz, cell_totals, unlisted_feature = self._scan_matrix(
            _SCAN_LINES,
            "Scanning the matrix"
            if is_filtered
            else "Filtering out background barcodes",
        )
        if is_filtered:
            valid = np.arange(self.rawCellCount, dtype=np.int64)
        else:
            # A cell without entries is never kept, whatever the cutoff.
            valid = np.flatnonzero(
                (cell_totals > filtering_cutoff) & (row_nnz > 0)
            ).astype(np.int64, copy=False)
        if unlisted_feature is not None:
            named = np.flatnonzero(unlisted_feature[valid] != _NO_FEATURE)
            if named.size:
                # The coordinates as the file holds them, before the offset
                # is added.
                cell = int(valid[named[0]])
                feature = int(unlisted_feature[cell])
                raise ValueError(
                    f"An entry of {self.header.path} names feature "
                    f"{feature - self.indexOffset} of barcode "
                    f"{cell - self.indexOffset}, but the table of features "
                    f"lists {self.nFeatures} features"
                )
        self.validCellIndexes = valid
        self.nCells = int(valid.size)
        # One slot for each entry that the file holds of a kept cell, in which
        # the entries are sorted and summed.
        self._slotPointers = None if self.cellMajor else cumulative_nnz(row_nnz[valid])
        # The largest total of a kept cell bounds every count and every sum
        # of counts that share a coordinate.
        self._rowLimit = float(cell_totals[valid].max(initial=0))

    def _raw_chunks(
        self,
        lines_in_mem: int,
        findings: _Findings | None = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Yield the feature, the cell and the value of each entry, in chunks.

        The values are float64 whatever the matrix declares, so that the
        ``5.0`` of a matrix that declares integers is read. With ``lenient``,
        the entries without a number and the entries of barcodes that the
        table does not list are left out, and a chunk without another entry
        is not yielded.

        Args:
            lines_in_mem: The entries that are parsed at a time.
            findings: Where the scan counts what is left out.

        Raises:
            ValueError: As :func:`matrix_market_entries` raises, or, without
                ``lenient``, if an entry holds no number, as a line that is
                cut short does.
        """
        seen = 0
        for axis1, axis2, values in matrix_market_entries(
            self._entryHeader,
            lines_in_mem,
            source=self.matrixPath,
            separator=self.separator,
            index_offset=self.indexOffset,
            value_dtype=np.float64,
            checks=not self.lenient,
        ):
            assert values is not None
            if self.orientation == "featuresByCells":
                features, cells = axis1, axis2
            else:
                cells, features = axis1, axis2
            missing = np.isnan(values)
            if missing.any():
                if self._patternEntries:
                    values = np.where(missing, 1.0, values)
                elif not self.lenient:
                    raise ValueError(
                        "Each entry of a count matrix holds a row, a column and a "
                        f"number, but entry {seen + int(np.argmax(missing)) + 1} of "
                        f"{self.header.path} holds no number"
                    )
                else:
                    if findings is not None:
                        findings.withoutNumber += int(missing.sum())
                    held = ~missing
                    features, cells, values = features[held], cells[held], values[held]
            seen += int(axis1.size)
            if findings is not None:
                findings.entries = seen
            if self.lenient:
                unlisted = (cells < 0) | (cells >= self.rawCellCount)
                if unlisted.any():
                    if findings is not None:
                        findings.unlistedBarcodes += int(unlisted.sum())
                        # The barcode as the file holds it, before the offset
                        # is added.
                        largest = int(cells[unlisted].max()) - self.indexOffset
                        if (
                            findings.largestBarcode is None
                            or largest > findings.largestBarcode
                        ):
                            findings.largestBarcode = largest
                    listed = ~unlisted
                    features, cells, values = (
                        features[listed],
                        cells[listed],
                        values[listed],
                    )
                if findings is not None:
                    other = (features < 0) | (features >= self.nFeatures)
                    if other.any():
                        if findings.unlistedFeature is None:
                            findings.unlistedFeature = np.full(
                                self.rawCellCount, _NO_FEATURE, dtype=np.int64
                            )
                        findings.unlistedFeature[cells[other]] = features[other]
            if cells.size:
                yield features, cells, values

    def _scan_matrix(
        self, lines_in_mem: int, description: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Return the entries and the total of each cell of the file, and
        what :class:`_Findings` holds of entries that name a feature outside
        the table.

        The scan also finds whether the entries are grouped by cell and
        whether every value is a count, and warns about what it reads on
        from. Entries that repeat a coordinate count as separate entries
        here, and their values add to the total as they do once they are
        summed.
        """
        row_nnz = np.zeros(self.rawCellCount, dtype=np.int64)
        cell_totals = np.zeros(self.rawCellCount, dtype=np.float64)
        cell_major = True
        last_cell = -1
        other_value: float | None = None
        findings = _Findings()
        chunks = tqdmbar(
            self._raw_chunks(lines_in_mem, findings),
            total=-(-self.header.n_entries // lines_in_mem),
            desc=description,
        )
        for _, cells, values in chunks:
            if cell_major:
                cell_major = int(cells[0]) >= last_cell and not bool(
                    np.any(cells[1:] < cells[:-1])
                )
                last_cell = int(cells[-1])
            np.add.at(row_nnz, cells, 1)
            np.add.at(cell_totals, cells, values)
            if other_value is None:
                counts = (
                    np.isfinite(values) & (values >= 0) & (values == np.floor(values))
                )
                if not counts.all():
                    other_value = values[~counts][0].item()
        self.cellMajor = cell_major
        self._countValues = other_value is None
        path = self.header.path
        if findings.entries == 0 and self.header.n_entries > 0:
            # Without lenient the parser refuses such a file. Scarf 0.32
            # failed on it too, so it is refused rather than stored without
            # counts.
            raise ValueError(
                f"{path} declares {self.header.n_entries:,} entries, but holds "
                "none, so it holds no counts to import"
            )
        if self._patternEntries:
            logger.warning(
                f"{path} declares a pattern matrix, whose entries hold no value. "
                "Each entry without a value is read as a count of 1."
            )
        if findings.entries != self.header.n_entries:
            # Without lenient the parser refuses such a file.
            logger.warning(
                f"{path} declares {self.header.n_entries:,} entries, but holds "
                f"{findings.entries:,}. The entries that it holds are read."
            )
        if findings.withoutNumber:
            logger.warning(
                f"{path} holds {_counted(findings.withoutNumber)} without a "
                "number for a value. No count is stored for such an entry."
            )
        if findings.unlistedBarcodes:
            logger.warning(
                f"{path} holds {_counted(findings.unlistedBarcodes)} of barcodes "
                f"outside the {self.rawCellCount:,} barcodes that the table "
                f"lists, up to barcode {findings.largestBarcode}. No such entry "
                "is read."
            )
        if other_value is not None:
            logger.warning(
                f"{path} holds values that are not counts, such as "
                f"{other_value!r}: a count is a whole number of at least 0. Each "
                "value is cast to the dtype that the matrix is read in, uint32 "
                "unless another is asked for, which cuts a fraction and does "
                "not hold a negative number."
            )
        return row_nnz, cell_totals, findings.unlistedFeature

    def _cell_map(self) -> np.ndarray:
        """Return the kept position of each cell of the file, -1 for a dropped one."""
        cell_map = np.full(self.rawCellCount, -1, dtype=np.int64)
        cell_map[self.validCellIndexes] = np.arange(self.nCells, dtype=np.int64)
        return cell_map

    def _changed(self) -> RuntimeError:
        return RuntimeError(_CHANGED_MESSAGE.format(path=self.header.path))

    def _prepare_rows(self, lines_in_mem: int) -> None:
        """Sort the entries of the kept cells into temporary rows of cells.

        Each kept cell's entries are written to the slots that the scan
        counted for it. Each row is then sorted by feature, its entries that
        share a feature are summed, and it is moved down over the slots that
        the sums freed, so the rows end up packed in the order of the kept
        cells. The rows hold the narrowest unsigned dtype that holds the
        largest total of a kept cell, or float64 when a value is not a count.

        Raises:
            OSError: If the temporary directory lacks room for the rows.
            RuntimeError: If the file changed since the scan.
        """
        if self._rowPointers is not None:
            return
        assert self._slotPointers is not None
        slot_nnz = int(self._slotPointers[-1])
        value_dtype = (
            np.min_scalar_type(int(self._rowLimit))
            if self._countValues and self._rowLimit <= np.iinfo(np.uint64).max
            else np.dtype(np.float64)
        )
        index_dtype = np.dtype(
            np.int32 if self.nFeatures <= np.iinfo(np.int32).max else np.int64
        )
        parent = tempfile.gettempdir()
        required = slot_nnz * (value_dtype.itemsize + index_dtype.itemsize)
        self.temporaryDiskBytes = required
        free = shutil.disk_usage(parent).free
        if required > free:
            raise OSError(
                f"Sorting the entries of {self.header.path} into rows of cells "
                f"needs {required} temporary bytes, but {free} bytes are free in "
                f"{parent}"
            )
        directory = tempfile.mkdtemp(prefix="scarf-mtx-rows-", dir=parent)
        data: np.ndarray | np.memmap = np.empty(0, dtype=value_dtype)
        indices: np.ndarray | np.memmap = np.empty(0, dtype=index_dtype)
        try:
            if slot_nnz:
                data = np.memmap(
                    os.path.join(directory, "data.bin"),
                    mode="w+",
                    dtype=value_dtype,
                    shape=(slot_nnz,),
                )
                indices = np.memmap(
                    os.path.join(directory, "indices.bin"),
                    mode="w+",
                    dtype=index_dtype,
                    shape=(slot_nnz,),
                )
            self._scatter_entries(lines_in_mem, data, indices)
            row_counts = self._sort_rows(lines_in_mem, data, indices)
        except BaseException:
            for array in (data, indices):
                _close_array(array)
            del data, indices
            shutil.rmtree(directory, ignore_errors=True)
            raise
        self._rowDirectory = directory
        # The finalizer holds the arrays, never the engine, so that it can
        # close their maps where mapped files cannot be removed.
        self._rowFinalizer = weakref.finalize(
            self, _remove_prepared_rows, directory, (data, indices)
        )
        self._rowData = data
        self._rowIndices = indices
        self._rowPointers = cumulative_nnz(row_counts)

    def _scatter_entries(
        self,
        lines_in_mem: int,
        data: np.ndarray | np.memmap,
        indices: np.ndarray | np.memmap,
    ) -> None:
        """Write each kept cell's entries into the slots counted for it."""
        assert self._slotPointers is not None
        cell_map = self._cell_map()
        cursor = self._slotPointers[:-1].copy()
        ends = self._slotPointers[1:]
        for features, cells, values in self._raw_chunks(lines_in_mem):
            output_cells = cell_map[cells]
            selected = output_cells >= 0
            if not selected.any():
                continue
            output_cells = output_cells[selected]
            selected_features = features[selected]
            selected_values = values[selected]
            # A count above every kept total can only come from a changed file.
            if self._countValues and not bool(
                np.all((selected_values >= 0) & (selected_values <= self._rowLimit))
            ):
                raise self._changed()
            order = np.argsort(output_cells, kind="stable")
            grouped_cells = output_cells[order]
            edges = np.concatenate(
                (
                    np.array([0], dtype=np.int64),
                    np.flatnonzero(grouped_cells[1:] != grouped_cells[:-1]).astype(
                        np.int64
                    )
                    + 1,
                    np.array([grouped_cells.size], dtype=np.int64),
                )
            )
            widths = np.diff(edges)
            first_cells = grouped_cells[edges[:-1]]
            starts = cursor[first_cells]
            if bool(np.any(starts + widths > ends[first_cells])):
                raise self._changed()
            positions = np.repeat(starts - edges[:-1], widths)
            positions += np.arange(grouped_cells.size, dtype=np.int64)
            cursor[first_cells] += widths
            data[positions] = selected_values[order]
            indices[positions] = selected_features[order]
        if not np.array_equal(cursor, ends):
            raise self._changed()

    def _sort_rows(
        self,
        lines_in_mem: int,
        data: np.ndarray | np.memmap,
        indices: np.ndarray | np.memmap,
    ) -> np.ndarray:
        """Sort each row by feature, sum its repeats, and pack the rows.

        Rows are read in blocks of at most ``lines_in_mem`` slots, or of one
        row when it holds more. A row never grows, so each block is written
        at or before the slots it was read from, and never over slots that
        are still to be read.

        Returns:
            The number of distinct features of each kept cell.
        """
        assert self._slotPointers is not None
        slots = self._slotPointers
        row_counts = np.zeros(self.nCells, dtype=np.int64)
        width = max(1, self.nFeatures)
        # A block's keys, its local row times the feature count plus the
        # feature, must fit int64.
        max_block_rows = int(np.iinfo(np.int64).max // width)
        sum_dtype = np.uint64 if data.dtype.kind == "u" else np.float64
        written = 0
        row = 0
        while row < self.nCells:
            start = int(slots[row])
            stop_row = int(np.searchsorted(slots, start + lines_in_mem, side="right"))
            stop_row = min(
                self.nCells, max(row + 1, stop_row - 1), row + max_block_rows
            )
            stop = int(slots[stop_row])
            if stop > start:
                local_rows = np.repeat(
                    np.arange(stop_row - row, dtype=np.int64),
                    np.diff(slots[row : stop_row + 1]),
                )
                rows, columns, sums = _summed_duplicates(
                    local_rows,
                    np.array(indices[start:stop], dtype=np.int64),
                    np.array(data[start:stop], dtype=sum_dtype),
                    width,
                )
                row_counts[row:stop_row] = np.bincount(rows, minlength=stop_row - row)
                end = written + int(sums.size)
                data[written:end] = sums
                indices[written:end] = columns
                written = end
            row = stop_row
        return row_counts

    def release(self) -> None:
        """Remove the temporary rows, closing their files first."""
        prepared = self._rowDirectory is not None
        for array in (self._rowData, self._rowIndices):
            _close_array(array)
        self._rowData = None
        self._rowIndices = None
        self._rowPointers = None
        if prepared and _MAPPED_FILES_STAY:
            # A view of the prepared rows that a reference cycle still holds
            # keeps its file mapped. A full collection walks every object of
            # the process, so it runs only where such a file cannot be
            # removed, and only when rows were prepared.
            gc.collect()
        if self._rowFinalizer is not None:
            self._rowFinalizer.detach()
            self._rowFinalizer = None
        if self._rowDirectory is not None:
            shutil.rmtree(self._rowDirectory, ignore_errors=True)
            if os.path.isdir(self._rowDirectory):
                logger.warning(
                    f"The temporary rows in {self._rowDirectory} could not be removed"
                )
            self._rowDirectory = None

    def consume(
        self, batch_size: int, lines_in_mem: int, dtype: Any = np.uint32
    ) -> Generator[coo_matrix, None, None]:
        """Yield the kept cells in batches of rows, in order.

        Args:
            batch_size: The cells of each batch; the last batch holds the
                rest.
            lines_in_mem: The entries of the file that are parsed at a time.
            dtype: The dtype of the values of each batch.

        Yields:
            Batches of cells by features, in which no coordinate repeats.
        """
        try:
            if self.cellMajor:
                source = self._consume_cell_major(batch_size, lines_in_mem, dtype)
            else:
                self._prepare_rows(lines_in_mem)
                source = self._consume_rows(batch_size, dtype)
            yield from source
        finally:
            self.release()

    def _consume_rows(
        self, batch_size: int, dtype: Any
    ) -> Generator[coo_matrix, None, None]:
        """Yield batches of the rows that ``_prepare_rows`` sorted.

        Raises:
            RuntimeError: If the rows were removed before the last batch.
        """
        for start in range(0, self.nCells, batch_size):
            if (
                self._rowData is None
                or self._rowIndices is None
                or self._rowPointers is None
            ):
                raise RuntimeError(
                    f"The temporary rows of {self.header.path} were removed "
                    "while they were read: the reader was closed, or another "
                    "loop over its batches ended"
                )
            end = min(start + batch_size, self.nCells)
            pointers = self._rowPointers[start : end + 1]
            value_start = int(pointers[0])
            value_end = int(pointers[-1])
            # Copies, so that no batch keeps the temporary files mapped.
            values = np.array(self._rowData[value_start:value_end], copy=True)
            columns = np.array(self._rowIndices[value_start:value_end], copy=True)
            rows = np.repeat(np.arange(end - start, dtype=np.int64), np.diff(pointers))
            yield coo_matrix(
                (_cast_values(values, dtype), (rows, columns)),
                shape=(end - start, self.nFeatures),
            )

    def _consume_cell_major(
        self, batch_size: int, lines_in_mem: int, dtype: Any
    ) -> Generator[coo_matrix, None, None]:
        """Yield batches of a matrix whose entries are grouped by cell."""
        cell_map = self._cell_map()
        batch_count = (self.nCells + batch_size - 1) // batch_size
        current_batch = 0
        last_cell = -1
        width = max(1, self.nFeatures)
        row_parts: list[np.ndarray] = []
        column_parts: list[np.ndarray] = []
        value_parts: list[np.ndarray] = []

        def matrix_for(batch_index: int) -> coo_matrix:
            start = batch_index * batch_size
            end = min(start + batch_size, self.nCells)
            if row_parts:
                rows, columns, values = _summed_duplicates(
                    np.concatenate(row_parts),
                    np.concatenate(column_parts),
                    np.concatenate(value_parts),
                    width,
                )
            else:
                rows = columns = np.empty(0, dtype=np.int64)
                values = np.empty(0, dtype=np.float64)
            row_parts.clear()
            column_parts.clear()
            value_parts.clear()
            return coo_matrix(
                (_cast_values(values, dtype), (rows, columns)),
                shape=(end - start, self.nFeatures),
            )

        for features, cells, values in self._raw_chunks(lines_in_mem):
            # The scan found the cells in order; a file that changed since
            # then would put entries into batches that are already yielded.
            if int(cells[0]) < last_cell or bool(np.any(cells[1:] < cells[:-1])):
                raise self._changed()
            last_cell = int(cells[-1])
            output_cells = cell_map[cells]
            selected = output_cells >= 0
            output_cells = output_cells[selected]
            if output_cells.size == 0:
                continue
            features = features[selected]
            values = values[selected]
            batch_ids = output_cells // batch_size
            position = 0
            while position < output_cells.size:
                batch_id = int(batch_ids[position])
                while current_batch < batch_id:
                    yield matrix_for(current_batch)
                    current_batch += 1
                end = int(np.searchsorted(batch_ids, batch_id, side="right"))
                row_parts.append(
                    output_cells[position:end] - current_batch * batch_size
                )
                column_parts.append(features[position:end])
                value_parts.append(values[position:end])
                position = end
        while current_batch < batch_count:
            yield matrix_for(current_batch)
            current_batch += 1
