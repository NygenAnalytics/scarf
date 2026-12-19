"""A collection of classes for reading in different data formats.

- Classes:
    - CrH5Reader: A class to read in CellRanger (Cr) data, in the form of an H5 file.
    - CrDirReader: A class to read in CellRanger (Cr) data, in the form of a directory.
    - MtxReader: A class to read in a Matrix Market count matrix and its tables of features and barcodes.
    - CrReader: A class to read in CellRanger (Cr) data.
    - H5adReader: A class to read in data in the form of a H5ad file (h5 file with AnnData information).
    - H5adInspectResult: The count matrix of a H5ad file and the keys that read it, as the function inspect_h5ad finds them.
    - NaboH5Reader: A class to read in data in the form of a Nabo H5 file.
    - LoomReader: A class to read in data in the form of a Loom file.
"""

import os
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable
from typing import IO, Dict, Generator, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix

from ._readers._h5ad_columns import (
    column_length,
    decode_categories,
    decode_column,
    decode_non_ascii_text,
    decode_text,
    index_key,
    present_column,
    read_column,
    sparse_encoding,
)
from ._readers._h5ad_inspect import (
    H5adInspectResult,
    inspect_h5ad,
    raw_feature_table,
)
from ._readers._sparse import ROW_BYTES, SparseRowStore
from ._readers._text import check_identifiers, dataset_place, utf8_texts
from ._readers.mtx import (
    MtxEngine,
    MtxTriplet,
    count_matrix_header,
    explicit_triplet,
    listed_barcodes,
    matrix_orientation,
    matrix_triplets,
    read_tables,
)
from ._readers.seurat import (
    SeuratInspectResult,
    SeuratReader,
    inspect_seurat,
)
from .utils import logger, tqdmbar

__all__ = [
    "CrH5Reader",
    "CrDirReader",
    "MtxReader",
    "CrReader",
    "H5adReader",
    "H5adInspectResult",
    "inspect_h5ad",
    "NaboH5Reader",
    "LoomReader",
    "CSVReader",
    "SeuratReader",
    "inspect_seurat",
    "SeuratInspectResult",
]

# The most bytes that H5adReader holds, beside 32 for each cell and 8 for each
# feature, while it reads a matrix stored by columns (CSC): one window of
# entries and the write buffers of the row store while the entries are grouped
# by cell, then one bucket of cells while the batches are read.
_CSC_MEMORY_BYTES = 1024**3
# The bytes held for each entry of a window of a CSC matrix while the window
# is read and its entries are sent to the buckets of their cells.
_CSC_ENTRY_BYTES = 384


def get_file_handle(fn: str) -> IO:
    """Returns a file object for the given file name.

    Args:
        fn: The path to the file (file name).
    """
    import gzip

    try:
        if fn.rsplit(".", 1)[-1] == "gz":
            return gzip.open(fn, mode="rt")
        else:
            return open(fn, "r")
    except (OSError, IOError, FileNotFoundError):
        raise FileNotFoundError("ERROR: FILE NOT FOUND: %s" % fn)


def read_file(fn: str):
    """Yields the lines from the file the given file name points to.

    Args:
        fn: The path to the file (file name).
    """
    fh = get_file_handle(fn)
    for line in fh:
        yield line.rstrip()


# What messages call the values of each dataset of a 10x HDF5 file, by its
# `grpNames` key.
_H5_VALUES = {
    "cell_names": "Cell Ranger barcodes",
    "feature_ids": "Cell Ranger feature IDs",
    "feature_names": "Cell Ranger feature names",
    "feature_types": "Cell Ranger feature types",
}


def _warn_about_ids(
    label: str, place: str, ids: list[str], unique: list[str] | None = None
) -> None:
    """Warns about IDs that are blank, and about IDs that repeat.

    An import stores such IDs as the file holds them, as it always has, so
    they are reported and not refused.

    Args:
        label: What the IDs are, such as `Cell Ranger barcodes`.
        place: Where the IDs are, such as a dataset of a file.
        ids: Every ID, in the order of the file. One that is empty or holds
             only white space is reported with its row.
        unique: The IDs that are checked for repeats: the barcodes that are
                read. No ID is checked without them.
    """
    if not all(map(str.strip, ids)):
        try:
            check_identifiers(np.asarray(ids, dtype=object), label, place)
        except ValueError as refusal:
            logger.warning(f"{refusal}. An import stores them as they are.")
    if unique is not None and len(set(unique)) < len(unique):
        repeated = [str(x) for x, count in Counter(unique).items() if count > 1]
        logger.warning(
            f"{label} must be unique, but {place} repeats {len(repeated)} of "
            f"them, such as {repeated[0]!r}. An import stores them as they "
            "are, so several cells have the same ID."
        )


class CrReader(ABC):
    """A class to read in CellRanger (Cr) data.

    Args:
        grp_names (Dict): A dictionary that specifies where to find the matrix, features and barcodes.

    Attributes:
        autoNames: Specifies if the data is from RNA or ATAC sequencing.
        grpNames: A dictionary that specifies where to find the matrix, features and barcodes.
        nFeatures: Number of features in dataset.
        nCells: Number of cells in dataset.
        assayFeats: A DataFrame with information about the features in the assay.
    """

    def __init__(self, grp_names):
        self.autoNames = {
            "Gene Expression": "RNA",
            "Peaks": "ATAC",
            "Antibody Capture": "ADT",
            "RNA": "RNA",
            "ADT": "ADT",
            "HTO": "HTO",
        }
        self.grpNames: Dict = grp_names
        self.nFeatures: int = len(self.feature_names())
        self.nCells: int = len(self.cell_names())
        self.assayFeats = self._make_feat_table()
        self._auto_rename_assay_names()

    @abstractmethod
    def _handle_version(self):
        pass

    @abstractmethod
    def _read_dataset(self, key: Optional[str] = None) -> List:
        pass

    @abstractmethod
    def consume(self, batch_size: int, lines_in_mem: int):
        """Returns a generator that yield chunks of data."""
        pass

    def _subset_by_assay(self, v, assay) -> List:
        if assay is None:
            return v
        elif assay not in self.assayFeats:
            raise ValueError(f"ERROR: Assay ID {assay} is not valid")
        if len(self.assayFeats[assay].shape) == 2:
            ret_val = []
            for i in self.assayFeats[assay].values[1:3].T:
                ret_val.extend(list(v[i[0] : i[1]]))
            return ret_val
        elif len(self.assayFeats[assay].shape) == 1:
            idx = self.assayFeats[assay]
            return v[idx.start : idx.end]
        else:
            raise ValueError(
                "ERROR: assay feats is 3D. Something went really wrong. Create a github issue"
            )

    def _make_feat_table(self) -> pd.DataFrame:
        s = self.feature_types()
        span: List[Tuple] = []
        last = s[0]
        last_n: int = 0
        for n, i in enumerate(s[1:], 1):
            if i != last:
                span.append((last, last_n, n))
                last_n = n
            elif n == len(s) - 1:
                span.append((last, last_n, n + 1))
            last = i
        df = pd.DataFrame(span, columns=["type", "start", "end"])
        df.index = ["ASSAY%s" % str(x + 1) for x in df.index]
        df["nFeatures"] = df.end - df.start
        return df.T

    def _auto_rename_assay_names(self):
        new_names = []
        for k, v in self.assayFeats.T["type"].to_dict().items():
            if v in self.autoNames:
                new_names.append(self.autoNames[v])
            else:
                new_names.append(k)
        self.assayFeats.columns = new_names

    def rename_assays(self, name_map: Dict[str, str]) -> None:
        """Renames specified assays in the Reader.

        Args:
            name_map: A Dictionary containing current name as key and new name as value.
        """
        self.assayFeats.rename(columns=name_map, inplace=True)

    def feature_ids(self, assay: str = None) -> List[str]:
        """Returns a list of feature IDs in a specified assay.

        Args:
            assay: Select which assay to retrieve feature IDs from.
        """
        return self._subset_by_assay(self._read_dataset("feature_ids"), assay)

    def feature_names(self, assay: str = None) -> List[str]:
        """Returns a list of features in the dataset.

        Args:
            assay: Select which assay to retrieve features from.
        """
        vals = self._read_dataset("feature_names")
        if vals is None:
            logger.warning("Feature names extraction failed using feature IDs")
            vals = self._read_dataset("feature_ids")
        return self._subset_by_assay(vals, assay)

    def feature_types(self) -> List[str]:
        """Returns a list of feature types in the dataset."""
        if self.grpNames["feature_types"] is not None:
            ret_val = self._read_dataset("feature_types")
            if ret_val is not None:
                return ret_val
        default_name = list(self.autoNames.keys())[0]
        return [default_name for _ in range(self.nFeatures)]

    def cell_names(self) -> List[str]:
        """Returns a list of names of the cells in the dataset."""
        return self._read_dataset("cell_names")


class CrH5Reader(CrReader):
    # noinspection PyUnresolvedReferences
    """A class to read in CellRanger (Cr) data, in the form of an H5 file.

    Subclass of CrReader.

    Barcodes and feature IDs that are blank, and barcodes that repeat, are
    reported in a warning and read as the file holds them.

    Args:
        h5_fn: File name for the h5 file.

    Attributes:
        autoNames: Specifies if the data is from RNA or ATAC sequencing.
        grpNames: A dictionary that specifies where to find the matrix, features and barcodes.
        nFeatures: Number of features in dataset.
        nCells: Number of cells in dataset.
        assayFeats: A DataFrame with information about the features in the assay.
        h5obj: A File object from the h5py package.
        grp: Current active group in the hierarchy.

    Raises:
        ValueError: If a barcode, or the ID, name or type of a feature, is
                    not UTF-8 text. The message names the dataset and the row.
    """

    def __init__(self, h5_fn, is_filtered: bool = True, filtering_cutoff: int = 500):
        self.h5obj = h5py.File(h5_fn, mode="r")
        self.grp = None
        self.validBarcodeIdx = None
        try:
            super().__init__(self._handle_version())
            if is_filtered:
                self.validBarcodeIdx = np.array(range(self.nCells))
            else:
                self.validBarcodeIdx = self._get_valid_barcodes(filtering_cutoff)
            self.nCells = len(self.validBarcodeIdx)
            self._warn_about_ids()
        except BaseException:
            # A reader that is not created leaves no open file behind.
            self.h5obj.close()
            raise

    def _handle_version(self):
        root_key = list(self.h5obj.keys())[0]
        self.grp = self.h5obj[root_key]
        if root_key == "matrix":
            grps = {
                "feature_ids": "features/id",
                "feature_names": "features/name",
                "feature_types": "features/feature_type",
                "cell_names": "barcodes",
            }
        else:
            grps = {
                "feature_ids": "genes",
                "feature_names": "gene_names",
                "feature_types": None,
                "cell_names": "barcodes",
            }
        return grps

    def _get_valid_barcodes(
        self, filtering_cutoff: int, batch_size: int = 1000
    ) -> np.ndarray:
        valid_idx = []
        test_counter = 0
        indptr = self.grp["indptr"][:]
        for s in tqdmbar(
            range(0, len(indptr) - 1, batch_size),
            desc=f"Filtering out background barcodes",  # noqa: F541
        ):
            idx = indptr[s : s + batch_size + 1]
            data = self.grp["data"][idx[0] : idx[-1]]
            indices = self.grp["indices"][idx[0] : idx[-1]]
            cell_idx = np.repeat(range(len(idx) - 1), np.diff(idx))
            mat = coo_matrix(
                (data, (cell_idx, indices)), shape=(len(idx) - 1, self.nFeatures)
            )
            valid_idx.append(np.array(mat.sum(axis=1)).T[0] > filtering_cutoff)
            test_counter += data.shape[0]
        assert test_counter == self.grp["data"].shape[0]
        assert len(indptr) == (s + len(idx))
        return np.where(np.hstack(valid_idx))[0]

    def _read_dataset(self, key: Optional[str] = None):
        return utf8_texts(
            self.grp[self.grpNames[key]][:],
            f"{_H5_VALUES[key]} must be UTF-8 text",
            self._dataset_place(key),
        )

    def _dataset_place(self, key: str) -> str:
        """Names the dataset of a `grpNames` key as messages name it."""
        name = self.grp[self.grpNames[key]].name
        return dataset_place(self.h5obj.filename, name.lstrip("/"))

    def _warn_about_ids(self) -> None:
        """Warns about blank feature IDs, and about barcodes that are blank
        or that repeat among the ones that are read."""
        _warn_about_ids(
            _H5_VALUES["feature_ids"],
            self._dataset_place("feature_ids"),
            self._read_dataset("feature_ids"),
        )
        barcodes = self._read_dataset("cell_names")
        kept = barcodes
        if len(self.validBarcodeIdx) != len(barcodes):
            kept = [barcodes[x] for x in self.validBarcodeIdx]
        _warn_about_ids(
            _H5_VALUES["cell_names"],
            self._dataset_place("cell_names"),
            barcodes,
            unique=kept,
        )

    def cell_names(self) -> List[str]:
        """Returns a list of names of the cells in the dataset."""
        vals = np.array(self._read_dataset("cell_names"))
        if self.validBarcodeIdx is not None:
            vals = vals[self.validBarcodeIdx]
        return list(vals)

    # noinspection DuplicatedCode
    def consume(
        self, batch_size: int, lines_in_mem: int = None
    ) -> Generator[coo_matrix, None, None]:
        indptr = self.grp["indptr"][:]
        for s in range(0, len(self.validBarcodeIdx), batch_size):
            v_pos = self.validBarcodeIdx[s : s + batch_size]
            idx = [np.arange(x, y) for x, y in zip(indptr[v_pos], indptr[v_pos + 1])]
            cell_idx = np.repeat(np.arange(len(idx)), [len(x) for x in idx])
            idx = np.hstack(idx)
            # A batch can consist of cells without counts
            span = slice(idx[0], idx[-1] + 1) if len(idx) > 0 else slice(0, 0)
            data = self.grp["data"][span][idx - span.start]
            indices = self.grp["indices"][span][idx - span.start]
            yield coo_matrix(
                (data, (cell_idx, indices)), shape=(len(v_pos), self.nFeatures)
            )

    def close(self) -> None:
        """Closes file connection."""
        self.h5obj.close()


class MtxReader(CrReader):
    """A class to read in a count matrix in Matrix Market format, with its
    tables of features and barcodes.

    Subclass of CrReader.

    The entries of the matrix may come in any order. A matrix whose entries
    are grouped by barcode, as Cell Ranger writes them, is read straight from
    the file. Any other matrix, such as one that `scipy.io.mmwrite` wrote, is
    first sorted by barcode into temporary files in the temporary directory
    of the system, which are removed when reading ends. Entries that repeat a
    coordinate are summed, and a barcode without entries is a cell without
    counts.

    The rows of the matrix are its features and its columns the barcodes. A
    matrix whose rows are the barcodes is read as such when only that fits
    the number of features and barcodes of the two tables. Creating the
    reader reads the matrix once, to check its entries and their order.

    The tables are tab-separated without a header. The table of features
    holds an ID, a name and a type in each row; without names the IDs are
    used, and without types every feature is `Gene Expression`. A table of
    features whose name ends in `.bed` holds a chromosome, a start and an end
    in each row, and each peak is named `chrom:start-end` with the type
    `Peaks`. Tables whose first lines name their columns, as Parse
    Biosciences writes them, are read as comma-separated tables with a
    header: the genes in the columns `gene_id` and `gene_name` and the cell
    IDs in `bc_wells` or `bc_index`. The names of the files do not matter.
    Each file may be gzip-compressed, whatever its name.

    Barcodes and feature IDs that are blank, and barcodes that repeat, are
    reported in a warning and read as the tables hold them.

    Args:
        matrix_path: Path of the Matrix Market file. It must hold a general
                     matrix of integer or real values, the number of entries
                     that it declares, and no entry outside the features and
                     barcodes of the two tables.
        feature_path: Path of the table of features.
        cell_path: Path of the table of barcodes.
        cell_id_key: Column of a Parse cell table that holds the cell IDs.
                     Needed only when the table holds both `bc_wells` and
                     `bc_index`.
        mtx_separator (str): Column delimiter in the MTX file. A space stands
                             for any white space. (Default value: ' ')
        index_offset (int): This value is added to each feature index and
                            each barcode index (Default value: -1)
        is_filtered: Whether to read every barcode. When False, only the
                     barcodes whose total count is above `filtering_cutoff`
                     are read. (Default value: True)
        filtering_cutoff: The total count that a barcode must exceed to be
                          read when `is_filtered` is False.
                          (Default value: 500)

    Attributes:
        matFn: The file name for the matrix file.
        sep (str): Column delimiter in the MTX file (Default value: ' ')
        indexOffset (int): This value is added to each feature index (Default value: -1)
        validBarcodeIdx: The number, in the matrix file, of each barcode that is read.
    """

    def __init__(
        self,
        matrix_path,
        feature_path,
        cell_path,
        *,
        cell_id_key: str | None = None,
        mtx_separator: str = " ",
        index_offset: int = -1,
        is_filtered: bool = True,
        filtering_cutoff: int = 500,
    ):
        self._open(
            explicit_triplet(
                matrix_path, feature_path, cell_path, cell_id_key=cell_id_key
            ),
            cell_id_key=cell_id_key,
            mtx_separator=mtx_separator,
            index_offset=index_offset,
            is_filtered=is_filtered,
            filtering_cutoff=filtering_cutoff,
            lenient=False,
        )

    def _open(
        self,
        triplet: MtxTriplet,
        *,
        cell_id_key: str | None,
        mtx_separator: str,
        index_offset: int,
        is_filtered: bool,
        filtering_cutoff: int,
        lenient: bool,
    ) -> None:
        """Reads the tables and scans the matrix.

        Args:
            triplet: The matrix and its two tables.
            lenient: What to do with a matrix that is not what it declares
                     and that earlier releases read anyway: True reads what
                     it holds with a warning, and False refuses it.
        """
        self.matFn = triplet.matrix
        self.sep = mtx_separator
        self.indexOffset = index_offset
        self.validBarcodeIdx = None
        self._engine = None
        tables = read_tables(
            triplet.features,
            triplet.cells,
            parse_layout=triplet.parseLayout,
            cell_id_key=cell_id_key,
        )
        self._header = count_matrix_header(self.matFn, self.sep, pattern=lenient)
        cell_names = tables.cellNames
        if lenient:
            listed = listed_barcodes(
                self._header,
                len(tables.featureIds),
                cell_names,
                cell_path=triplet.cells,
                is_filtered=bool(is_filtered),
            )
            if listed < len(cell_names):
                cell_names = cell_names[:listed]
        self._featureColumns = {
            "feature_ids": tables.featureIds,
            "feature_names": tables.featureNames,
            "feature_types": tables.featureTypes,
        }
        self._tableColumns = tables.columns
        # Every barcode of the table until the matrix is scanned, then the
        # ones that are read.
        self._cellNames = np.asarray(cell_names, dtype=str)
        _warn_about_ids("Feature IDs", tables.featureIdPlace, tables.featureIds)
        _warn_about_ids("Barcodes", tables.cellIdPlace, cell_names)
        cell_id_place = tables.cellIdPlace
        # The array holds the barcodes from here on, and the lists are let go.
        del tables, cell_names
        super().__init__(self._handle_version())
        self._orientation = matrix_orientation(
            self._header,
            self.nFeatures,
            self.nCells,
            parse_layout=triplet.parseLayout,
            feature_path=triplet.features,
            cell_path=triplet.cells,
            as_listed=lenient,
        )
        if not is_filtered:
            self.read_header()
        self._engine = MtxEngine(
            self.matFn,
            self._header,
            n_features=self.nFeatures,
            n_cells=self.nCells,
            orientation=self._orientation,
            lenient=lenient,
            separator=self.sep,
            index_offset=self.indexOffset,
            is_filtered=bool(is_filtered),
            filtering_cutoff=filtering_cutoff,
        )
        self.validBarcodeIdx = self._engine.validCellIndexes - self.indexOffset
        self._cellNames = self._cellNames[self._engine.validCellIndexes]
        self.nCells = self._engine.nCells
        _warn_about_ids("Barcodes", cell_id_place, [], unique=self._cellNames.tolist())

    def _handle_version(self):
        return dict(self._tableColumns)

    def _read_dataset(self, key: str | None = None):
        if key == "cell_names":
            return list(self._cellNames)
        vals = self._featureColumns[key]
        return None if vals is None else list(vals)

    def read_header(self) -> pd.DataFrame:
        """Returns the number of features, barcodes and entries that the
        matrix file declares.

        Raises:
            ValueError: If the matrix file declares no barcodes, or the
                        reader reads none.
        """
        n_features, n_cells = self._header.n_rows, self._header.n_columns
        if self._orientation == "cellsByFeatures":
            n_features, n_cells = n_cells, n_features
        header = pd.DataFrame(
            {
                "nFeatures": [n_features],
                "nCells": [n_cells],
                "nCounts": [self._header.n_entries],
            }
        )
        if header["nCells"][0] == 0 and self.nCells > 0:
            raise ValueError(
                "ERROR: Barcode count in MTX header is 0 but barcodes are present in the barcodes file"
            )
        if header["nCells"][0] > 0 and self.nCells == 0:
            raise ValueError(
                "ERROR: Barcode count in MTX header is greater than 0 but no barcodes are present in the barcodes file"
            )
        if header["nCells"][0] == 0 and self.nCells == 0:
            raise ValueError(
                "ERROR: Barcode count in MTX header and barcodes file is 0. No data to read"
            )
        return header

    def consume(
        self,
        batch_size: int,
        lines_in_mem: int = int(1e5),
        dtype=np.uint32,
    ) -> Generator[coo_matrix, None, None]:
        """Yields chunks of data from the MTX file.

        Each chunk holds the next `batch_size` cells as rows, in the order of
        `cell_names`, and the last chunk holds the rest.

        Args:
            batch_size: The number of barcodes to process in each batch.
            lines_in_mem: The number of lines to read into memory.
            dtype: The data type of the matrix.
        """
        batch_size, lines_in_mem = int(batch_size), int(lines_in_mem)
        if batch_size < 1:
            raise ValueError(
                f"batch_size must be a number of cells of at least 1, not {batch_size}"
            )
        if lines_in_mem < 1:
            raise ValueError(
                f"lines_in_mem must be a number of lines of at least 1, not {lines_in_mem}"
            )
        return self._engine.consume(batch_size, lines_in_mem, dtype)

    def close(self) -> None:
        """Removes the temporary files of a matrix that is still being read."""
        self._engine.release()


class CrDirReader(MtxReader):
    """A class to read in CellRanger (Cr) data, in the form of a directory.

    Subclass of MtxReader, which reads the matrix and its tables, and of
    CrReader.

    The directory holds a count matrix in Matrix Market format with its
    tables of features and barcodes. The names that Cell Ranger gives the
    three files are looked for first: `matrix.mtx`, then `features.tsv`,
    `genes.tsv` or `peaks.bed`, and `barcodes.tsv`, each plain or with `.gz`.
    Other files in the directory are ignored.

    Only when one of the three is absent does the reader look for a matrix
    under another name: `<prefix>matrix.mtx` with `<prefix>features.tsv`,
    `<prefix>genes.tsv` or `<prefix>peaks.bed` and `<prefix>barcodes.tsv`, or
    the files of Parse Biosciences, `count_matrix.mtx` or `DGE.mtx` with
    `all_genes.csv` and `cell_metadata.csv`. The directory must then hold
    exactly one such matrix; MtxReader reads a matrix that is named.

    A matrix under the names of Cell Ranger that is not what it declares is
    read, since earlier releases read it too, with a warning for each of
    these: a number of entries other than the declared one, entries without a
    value and entries of barcodes that the table does not list, which are
    left out, and a pattern matrix, whose entries are read as counts of 1. A
    matrix under another name raises a ValueError for each of them. A matrix
    that declares entries and holds none raises a ValueError under any name.
    Blank lines at the end of `barcodes.tsv`, past the barcodes that the
    matrix declares, are left out. A table that lists more barcodes than
    that otherwise raises a ValueError when every barcode is read, since a
    header line in it would shift every barcode by one; above a cutoff it is
    read with a warning, as earlier releases read it.

    Args:
        loc (str): Path for the directory containing the cellranger output.
        mtx_separator (str): Column delimiter in the MTX file. A space stands
                             for any white space. (Default value: ' ')
        index_offset (int): This value is added to each feature index and
                            each barcode index (Default value: -1)
        is_filtered: Whether to read every barcode. When False, only the
                     barcodes whose total count is above `filtering_cutoff`
                     are read. (Default value: True)
        filtering_cutoff: The total count that a barcode must exceed to be
                          read when `is_filtered` is False.
                          (Default value: 500)

    Attributes:
        loc: Path for the directory containing the cellranger output.
        matFn: The file name for the matrix file.
        sep (str): Column delimiter in the MTX file (Default value: ' ')
        indexOffset (int): This value is added to each feature index (Default value: -1)
    """

    def __init__(
        self,
        loc,
        mtx_separator: str = " ",
        index_offset: int = -1,
        is_filtered: bool = True,
        filtering_cutoff: int = 500,
    ):
        self.loc: str = loc.rstrip("/") + "/"
        triplet, named_by_cellranger = self._find_files()
        self._open(
            triplet,
            cell_id_key=None,
            mtx_separator=mtx_separator,
            index_offset=index_offset,
            is_filtered=is_filtered,
            filtering_cutoff=filtering_cutoff,
            lenient=named_by_cellranger,
        )

    def _find_files(self) -> tuple[MtxTriplet, bool]:
        """Finds the matrix and its two tables in the directory.

        Returns:
            The three files, and whether they have the names that Cell Ranger
            gives them.
        """
        found = [
            next((x for x in names if os.path.isfile(self.loc + x)), None)
            for names in (
                ("matrix.mtx.gz", "matrix.mtx"),
                (
                    "features.tsv.gz",
                    "features.tsv",
                    "genes.tsv.gz",
                    "genes.tsv",
                    "peaks.bed",
                    "peaks.bed.gz",
                ),
                ("barcodes.tsv.gz", "barcodes.tsv"),
            )
        ]
        if None not in found:
            return (
                MtxTriplet(
                    matrix=self.loc + found[0],
                    features=self.loc + found[1],
                    cells=self.loc + found[2],
                    parseLayout=False,
                ),
                True,
            )
        triplets = matrix_triplets(self.loc) if os.path.isdir(self.loc) else ()
        if len(triplets) == 1:
            return triplets[0], False
        if len(triplets) > 1:
            raise ValueError(
                f"{self.loc} holds {len(triplets)} matrices with their tables: "
                f"{', '.join(os.path.basename(x.matrix) for x in triplets)}. "
                "Read one of them with MtxReader."
            )
        raise OSError(
            f"No count matrix with its tables of features and barcodes was found in {self.loc}. "
            "The reader looks for matrix.mtx with features.tsv, genes.tsv or peaks.bed and barcodes.tsv, "
            "for the same names after a shared prefix, and for count_matrix.mtx or DGE.mtx with "
            "all_genes.csv and cell_metadata.csv. Each file may end in .gz."
        )


class H5adReader:
    """A class to read in data from a H5ad file (h5 file with AnnData
    information).

    The reader reads the matrix that `matrix_key` names, which is `X` by
    default. `H5adReader.from_inspect(inspect_h5ad(h5ad_fn))` opens a reader
    on the matrix that holds the counts instead, which can be `raw/X` or a
    layer.

    Args:
        h5ad_fn: Path to H5AD file
        cell_attrs_key: H5 group under which cell attributes are saved.(Default value: 'obs')
        feature_attrs_key: H5 group under which feature attributes are saved.(Default value: 'var')
                           With the default and a matrix under `raw` (`raw/X`, or `raw.X` in files written
                           before anndata 0.7), `raw/var` (`raw.var`) is read when it has one row for each
                           column of the matrix and `var` has not.
        cell_ids_key: Key in `obs` group that contains unique cell IDs. By default the index will be used.
        feature_ids_key: Key in `var` group that contains unique feature IDs. By default the index will be used.
        feature_name_key: Key in `var` group that contains feature names. (Default: gene_short_name)
        matrix_key: Group where in the sparse matrix resides (default: 'X')
        category_names_key: Looks up this group and replaces the values in `var` and 'obs' child datasets with the
                            corresponding index value within this group.
        dtype: Numpy dtype of the matrix data. This dtype is enforced when streaming the data through `consume`
               method. (Default value: Automatically determined)

    Attributes:
        h5: A File object from the h5py package.
        matrixKey: Group where in the sparse matrix resides (default: 'X')
        cellAttrsKey: Group wherein the cell attributes are present
        featureAttrsKey: Group wherein the feature attributes are present
        groupCodes: Used to ensure compatibility with different AnnData versions.
        nFeatures: Number of features in dataset.
        nCells: Number of cells in dataset.
        cellIdsKey: Key in `obs` group that contains unique cell IDs. By default the index will be used.
        featIdsKey: Key in `var` group that contains unique feature IDs. By default the index will be used.
        featNamesKey: Key in `var` group that contains feature names. (Default: gene_short_name)
        catNamesKey: Looks up this group and replaces the values in `var` and 'obs' child datasets with the
                     corresponding index value within this group.
        matrixDtype: dtype of the matrix containing the data (as indicated by matrix_key)
        matrixOrientation: How the matrix is stored: 'dense', 'csr' (by cell) or 'csc' (by feature).
                           None when the file has no matrix at `matrix_key`.
    """

    def __init__(
        self,
        h5ad_fn: str,
        cell_attrs_key: str = "obs",
        cell_ids_key: str = "_index",
        feature_attrs_key: str = "var",
        feature_ids_key: str = "_index",
        feature_name_key: str = "gene_short_name",
        matrix_key: str = "X",
        obsm_attrs_key: str = "obsm",
        category_names_key: str = "__categories",
        dtype: str = None,
    ):
        self.h5 = h5py.File(h5ad_fn, mode="r")
        self.matrixKey = matrix_key
        self.cellAttrsKey, self.featureAttrsKey, self.obsmAttrsKey = (
            cell_attrs_key,
            feature_attrs_key,
            obsm_attrs_key,
        )
        if feature_attrs_key == "var":
            raw_table = raw_feature_table(self.h5, matrix_key)
            if raw_table is not None:
                # `raw` can hold more features than `X`, and `var` then has
                # no row for some columns of a matrix under `raw`.
                logger.info(
                    f"`var` does not hold one row for each column of the matrix "
                    f"`{matrix_key}`, and `{raw_table}` does. The feature "
                    f"attributes are read from `{raw_table}`."
                )
                self.featureAttrsKey = raw_table
        self.groupCodes = {
            self.cellAttrsKey: self._validate_group(self.cellAttrsKey),
            self.featureAttrsKey: self._validate_group(self.featureAttrsKey),
            self.obsmAttrsKey: self._validate_group(self.obsmAttrsKey),
            self.matrixKey: self._validate_group(self.matrixKey),
        }
        self.nCells, self.nFeatures = (
            self._get_n(self.cellAttrsKey),
            self._get_n(self.featureAttrsKey),
        )
        self.cellIdsKey = self._fix_name_key(self.cellAttrsKey, cell_ids_key)
        self.featIdsKey = self._fix_name_key(self.featureAttrsKey, feature_ids_key)
        self.featNamesKey = feature_name_key
        self.catNamesKey = category_names_key
        self.matrixDtype = self._get_matrix_dtype() if dtype is None else dtype
        try:
            self.matrixOrientation = self._get_matrix_orientation()
        except ValueError:
            # A file that the reader refuses is closed, so it can be replaced.
            self.h5.close()
            raise

    @classmethod
    def from_inspect(cls, inspection: H5adInspectResult, **overrides) -> "H5adReader":
        """Opens a reader on the matrix and with the keys that `inspect_h5ad` found.

        `inspect_h5ad` chooses the matrix that holds the counts, which can be
        `X`, `raw/X` or a layer, and finds the feature table and the columns
        of IDs and names that belong to it. `H5adReader(h5ad_fn)` reads `X`.

        Args:
            inspection: The result of `inspect_h5ad`.
            **overrides: Arguments of `H5adReader` that replace the inspected
                         ones or add to them, such as `dtype`. To read another
                         matrix, pass `matrix_key` to `inspect_h5ad` instead,
                         so that the feature table and the keys are found for
                         that matrix.
        """
        reader_kwargs = inspection.to_reader_kwargs()
        reader_kwargs.update(overrides)
        return cls(**reader_kwargs)

    def _validate_group(self, group: str) -> int:
        if group not in self.h5:
            logger.warning(f"`{group}` group not found in the H5ad file")
            ret_val = 0
        elif isinstance(self.h5[group], h5py.Dataset):
            ret_val = 1
        elif isinstance(self.h5[group], h5py.Group):
            ret_val = 2
        else:
            logger.warning(
                f"`{group}` slot in H5ad file is not of Dataset or Group type. "
                f"Due to this, no information in `{group}` can be used"
            )
            ret_val = 0
        if ret_val == 2:
            if len(self.h5[group].keys()) == 0:
                logger.warning(f"`{group}` slot in H5ad file is empty.")
                ret_val = 0
            elif (
                len(
                    set(
                        [
                            self.h5[group][x].shape[0]
                            for x in self.h5[group].keys()
                            if isinstance(self.h5[group][x], h5py.Dataset)
                        ]
                    )
                )
                > 1
            ):
                if sorted(self.h5[group].keys()) != ["data", "indices", "indptr"]:
                    logger.info(
                        f"`{group}` slot in H5ad file has unequal sized child groups"
                    )
        return ret_val

    def _get_matrix_dtype(self):
        if self.groupCodes[self.matrixKey] == 1:
            return self.h5[self.matrixKey].dtype
        elif self.groupCodes[self.matrixKey] == 2:
            return self.h5[self.matrixKey]["data"].dtype
        else:
            raise ValueError(
                f"ERROR: {self.matrixKey} is neither Dataset or Group type. Will not consume data"
            )

    def _get_matrix_orientation(self) -> str | None:
        """Returns how the matrix is stored: `dense`, `csr` or `csc`.

        A sparse matrix is a group of `data`, `indices` and `indptr`. Stored by
        rows (CSR), `indptr` holds one entry for each cell and one more. Stored
        by columns (CSC), it holds one entry for each feature and one more.
        AnnData names the layout in the `encoding-type` attribute of the
        group, and files written before anndata 0.7 name it in
        `h5sparse_format`. A group that names no layout, or an encoding other
        than CSR and CSC, is read by rows, unless the length of its `indptr`
        fits the features and not the cells. A group that names CSC while its
        `indptr` fits the cells and not the features is read by rows, as
        earlier releases read every sparse group. Both cases log a warning.

        Raises:
            ValueError: If the group names CSC and its `indptr` fits neither
                the features nor the cells.
        """
        code = self.groupCodes[self.matrixKey]
        if code != 2:
            return "dense" if code == 1 else None
        group = self.h5[self.matrixKey]
        encoding = sparse_encoding(group)
        if encoding == "csr":
            return "csr"
        indptr = group.get("indptr")
        n_pointers = (
            int(indptr.shape[0])
            if isinstance(indptr, h5py.Dataset) and indptr.ndim == 1
            else None
        )
        if encoding == "csc":
            if n_pointers == self.nFeatures + 1:
                return "csc"
            if n_pointers == self.nCells + 1:
                # The arrays are laid out by rows under the name of the CSC
                # layout. Earlier releases read such a file by rows.
                logger.warning(
                    f"The matrix `{self.matrixKey}` names the CSC layout, but its "
                    f"`indptr` of {n_pointers} entries fits the {self.nCells} cells "
                    f"and not the {self.nFeatures} features. It is read by rows "
                    f"(CSR)."
                )
                return "csr"
            found = (
                "no `indptr` array"
                if n_pointers is None
                else f"an `indptr` of {n_pointers} entries"
            )
            raise ValueError(
                f"The matrix `{self.matrixKey}` is stored by columns (CSC) and has "
                f"{found}. Expected an `indptr` of {self.nFeatures + 1} entries, "
                f"one more than the {self.nFeatures} features of "
                f"`{self.featureAttrsKey}`."
            )
        declared = group.attrs.get(
            "encoding-type", group.attrs.get("h5sparse_format")
        )
        if declared is not None:
            if isinstance(declared, bytes):
                declared = declared.decode("utf-8", "replace")
            logger.warning(
                f"The matrix `{self.matrixKey}` names the encoding `{declared}`, "
                f"which is neither CSR nor CSC. Its layout is taken from the "
                f"length of its `indptr`."
            )
        if n_pointers is None or n_pointers == self.nCells + 1:
            return "csr"
        if n_pointers == self.nFeatures + 1:
            return "csc"
        logger.warning(
            f"The matrix `{self.matrixKey}` names no encoding, and its `indptr` of "
            f"{n_pointers} entries fits neither the {self.nCells} cells nor the "
            f"{self.nFeatures} features. It is read by rows (CSR)."
        )
        return "csr"

    def _check_exists(self, group: str, key: str) -> bool:
        if group in self.groupCodes:
            group_code = self.groupCodes[group]
        else:
            group_code = self._validate_group(group)
            self.groupCodes[group] = group_code
        if group_code == 1:
            if key in list(self.h5[group].dtype.names):
                return True
        if group_code == 2:
            if key in self.h5[group].keys():
                return True
        return False

    def _fix_name_key(self, group: str, key: str) -> str:
        if self._check_exists(group, key) is False:
            if key == "_index" and self.groupCodes[group] == 2:
                # AnnData stores a named index under its name and records
                # that name in the `_index` attribute of the table.
                try:
                    named = index_key(self.h5[group])
                    if named is not None:
                        # h5py gives text that is not UTF-8 as lone surrogates.
                        named.encode("utf-8")
                except ValueError:
                    # A name that is not UTF-8 text names no column that can
                    # be read. Earlier releases never read the attribute.
                    logger.warning(
                        f"The `_index` attribute of `{group}` is not UTF-8 text "
                        f"and is ignored."
                    )
                    named = None
                if named is not None and self._is_index_column(group, named):
                    return named
            if key.startswith("_"):
                temp_key = key[1:]
                if self._check_exists(group, temp_key):
                    return temp_key
        return key

    def _is_index_column(self, group: str, name: str) -> bool:
        """Returns whether `name` is a column of `group` that can hold its ids.

        The `_index` attribute names a member of the table. A name that is a
        path, a group of nested levels, or a column of another length names no
        ids; such a name is ignored with a warning, as earlier releases never
        read the attribute.
        """
        table = self.h5[group]
        # The names of the members themselves, so that `/`, `.` or a path
        # is not resolved to another node of the file.
        if name not in list(table.keys()):
            return False
        n_rows = self.nCells if group == self.cellAttrsKey else self.nFeatures
        node = table[name]
        one_value_per_row = not isinstance(node, h5py.Dataset) or node.ndim == 1
        if one_value_per_row and column_length(node) == n_rows:
            return True
        logger.warning(
            f"The `_index` attribute of `{group}` names '{name}', which is not a "
            f"column of {n_rows} values, and is ignored."
        )
        return False

    def _get_n(self, group: str) -> int:
        if self.groupCodes[group] == 0:
            if self._check_exists(self.matrixKey, "shape"):
                return self.h5[self.matrixKey]["shape"][0]
            else:
                raise KeyError(
                    f"ERROR: `{group}` not found and `shape` key is missing in the {self.matrixKey} group. "
                    f"Aborting read process."
                )
        elif self.groupCodes[group] == 1:
            return self.h5[group].shape[0]
        else:
            for i in self.h5[group].keys():
                if isinstance(self.h5[group][i], h5py.Dataset):
                    return self.h5[group][i].shape[0]
            # AnnData stores categorical columns and columns of the pandas
            # string dtype as groups, and a table can hold nothing else.
            for i in self.h5[group]:
                n = column_length(self.h5[group][i])
                if n is not None:
                    return n
            raise KeyError(
                f"ERROR: `{group}` holds no column that gives its number of rows. "
                f"Expected a dataset, a categorical group (`codes`, `categories`) "
                f"or a nullable group (`values`, `mask`)."
            )

    def _read_ids(self, group: str, key: str) -> np.ndarray:
        if self.groupCodes[group] == 1:
            ids = self.h5[group][key]
        else:
            node = self.h5[group][key]
            if isinstance(node, h5py.Group):
                # AnnData stores an index of the pandas string dtype as a group.
                ids = decode_column(node)
            else:
                ids = node[:]
        return decode_non_ascii_text(ids)

    def cell_ids(self) -> np.ndarray:
        """Returns a list of cell IDs."""
        if self._check_exists(self.cellAttrsKey, self.cellIdsKey):
            return self._read_ids(self.cellAttrsKey, self.cellIdsKey)
        logger.warning(f"Could not find cells ids key: {self.cellIdsKey} in `obs`.")
        return np.array([f"cell_{x}" for x in range(self.nCells)])

    # noinspection DuplicatedCode
    def feat_ids(self) -> np.ndarray:
        """Returns a list of feature IDs."""
        if self._check_exists(self.featureAttrsKey, self.featIdsKey):
            return self._read_ids(self.featureAttrsKey, self.featIdsKey)
        logger.warning(
            f"Could not find feature ids key: {self.featIdsKey} in {self.featureAttrsKey}."
        )
        return np.array([f"feature_{x}" for x in range(self.nFeatures)])

    # noinspection DuplicatedCode
    def feat_names(self) -> np.ndarray:
        """Returns a list of feature names."""
        if self._check_exists(self.featureAttrsKey, self.featNamesKey):
            values = self.h5[self.featureAttrsKey][self.featNamesKey]
            return decode_non_ascii_text(
                self._replace_category_values(
                    values,
                    self.featNamesKey,
                    self.featureAttrsKey,
                    show_missing=self._names_or_ids,
                )
            ).astype(object)
        logger.warning(
            f"Could not find feature names key: {self.featNamesKey} in self.featureAttrsKey."
        )
        return self.feat_ids()

    def _names_or_ids(self, names: np.ndarray, missing: np.ndarray) -> np.ndarray:
        """Returns feature names in which each missing name is the feature's id."""
        if not missing.any():
            return names
        filled = decode_text(np.asarray(self.feat_ids())).astype(object)
        filled[~missing] = names[~missing]
        return filled

    def _replace_category_values(
        self,
        v: np.ndarray | h5py.Group | h5py.Dataset,
        key: str,
        group: str,
        show_missing: Callable[[np.ndarray, np.ndarray], np.ndarray] = present_column,
    ) -> np.ndarray:
        # check if v is a Group with codes + categories structure
        if isinstance(v, h5py.Group):
            if (
                "codes" in v
                and "categories" in v
                and isinstance(v["codes"], h5py.Dataset)
                and isinstance(v["categories"], h5py.Dataset)
            ):
                codes = v["codes"][:]
                categories = v["categories"][:]
                # A negative code marks a missing name. Used as an index, it
                # would return the last category.
                named = codes >= 0
                try:
                    names = np.array([categories[x] for x in codes[named]])
                except (IndexError, TypeError):
                    logger.warning(f"Failed to decode categorical data for {key}")
                    return np.array([f"feature_{x}" for x in range(len(codes))])
                if named.all():
                    return names
                # A feature without a name is named by its id.
                filled = np.asarray(self.feat_ids()).astype(object)
                filled[named] = names
                return filled
            # AnnData stores text of the pandas string dtype as a group of
            # `values` and `mask`, and the categories of such text as well.
            try:
                names, missing = read_column(v)
            except ValueError as e:
                raise ValueError(
                    f"Could not read the feature names from `{group}/{key}`: {e}"
                ) from e
            return show_missing(names, missing)

        # if v is a Dataset
        if isinstance(v, h5py.Dataset):
            v = v[:]
        
        if self.catNamesKey is not None:
            if self._check_exists(group, self.catNamesKey):
                cat_g = self.h5[group][self.catNamesKey]
                if isinstance(cat_g, h5py.Group):
                    if key in cat_g:
                        return self._categories_of_codes(
                            v, cat_g[key][:], show_missing
                        )
        if "uns" in self.h5:
            if key + "_categories" in self.h5["uns"]:
                return self._categories_of_codes(
                    v, self.h5["uns"][key + "_categories"][:], show_missing
                )
        return v

    @staticmethod
    def _categories_of_codes(
        v: np.ndarray,
        c: np.ndarray,
        show_missing: Callable[[np.ndarray, np.ndarray], np.ndarray] = present_column,
    ) -> np.ndarray:
        """Returns the category of each code in `v`, or `v` itself when its
        values do not index the categories `c`.

        A negative code marks a missing value. `show_missing` takes the
        categories of all rows and the missing rows, and returns the column.
        By default a missing value becomes the text `nan` among text
        categories and NaN among numeric ones.
        """
        missing = v.dtype.kind == "i" and bool((v < 0).any())
        try:
            decoded = np.array([c[x] for x in (v[v >= 0] if missing else v)])
        except (IndexError, TypeError):
            return v
        if not missing:
            return decoded
        categories = c if c.dtype.kind in "biuf" else decode_text(c)
        return show_missing(*decode_categories(v, categories))

    def _get_col_data(
        self, group: str, ignore_keys: list[str], n_rows: int
    ) -> Generator[Tuple[str, np.ndarray], None, None]:
        if self.groupCodes[group] == 1:
            for i in tqdmbar(
                self.h5[group].dtype.names,
                desc=f"Reading attributes from group {group}",
            ):
                if i in ignore_keys:
                    continue
                yield (
                    i,
                    decode_non_ascii_text(
                        self._replace_category_values(self.h5[group][i][:], i, group)
                    ),
                )
        if self.groupCodes[group] == 2:
            for i in tqdmbar(
                self.h5[group].keys(), desc=f"Reading attributes from group {group}"
            ):
                if i in ignore_keys:
                    continue
                node = self.h5[group][i]
                if isinstance(node, h5py.Dataset):
                    values = decode_non_ascii_text(
                        self._replace_category_values(node[:], i, group)
                    )
                elif i == self.catNamesKey or not isinstance(node, h5py.Group):
                    # The categories of other columns, or a member such as a
                    # committed datatype, which holds no column.
                    continue
                else:
                    try:
                        values = decode_column(node)
                    except Exception as e:
                        # Releases up to 0.32.5 skipped every group column, so
                        # a group that cannot be decoded is skipped, not fatal.
                        logger.warning(
                            f"Skipping column '{i}' of `{group}`: "
                            f"{type(e).__name__}: {e}"
                        )
                        continue
                if values.shape[0] != n_rows:
                    logger.warning(
                        f"Skipping column '{i}' of `{group}`: it holds "
                        f"{values.shape[0]} values, expected {n_rows}"
                    )
                    continue
                yield i, values

    def _get_obsm_data(
        self, group: str
    ) -> Generator[Tuple[str, np.ndarray], None, None]:
        if self.groupCodes[group] == 2:
            for i in tqdmbar(
                self.h5[group].keys(), desc=f"Reading attributes from group {group}"
            ):
                g = self.h5[group][i]
                if not isinstance(g, h5py.Dataset):
                    reason = (
                        f"it is stored as a group with keys {sorted(g.keys())}, "
                        "as sparse matrices and dataframes are"
                    )
                elif g.ndim != 2:
                    reason = f"it has shape {g.shape}"
                elif g.shape[0] != self.nCells:
                    reason = f"it has {g.shape[0]} rows for {self.nCells} cells"
                else:
                    reason = None
                if reason is not None:
                    logger.warning(
                        f"Skipping `{group}` entry '{i}': {reason}. Only dense "
                        f"2-D arrays with one row per cell are imported."
                    )
                    continue
                for j in range(g.shape[1]):
                    yield f"{i}{j+1}", g[:, j]
        else:
            logger.warning(
                f"Reading of obsm failed because it either does not exist or is not in expected format"  # noqa: F541
            )

    def get_cell_columns(self) -> Generator[Tuple[str, np.ndarray], None, None]:
        """Creates a Generator that yields the cell columns."""
        for i, j in self._get_col_data(
            self.cellAttrsKey, [self.cellIdsKey], self.nCells
        ):
            yield i, j
        for i, j in self._get_obsm_data(self.obsmAttrsKey):
            yield i, j

    def get_feat_columns(self) -> Generator[Tuple[str, np.ndarray], None, None]:
        """Creates a Generator that yields the feature columns."""
        for i, j in self._get_col_data(
            self.featureAttrsKey, [self.featIdsKey, self.featNamesKey], self.nFeatures
        ):
            yield i, j

    # noinspection DuplicatedCode
    def consume_dataset(
        self, batch_size: int = 1000
    ) -> Generator[coo_matrix, None, None]:
        """Returns a generator that yield chunks of data."""
        dset = self.h5[self.matrixKey]
        s = 0
        for e in range(batch_size, dset.shape[0] + batch_size, batch_size):
            if e > dset.shape[0]:
                e = dset.shape[0]
            yield coo_matrix(dset[s:e])
            s = e

    def consume_group(self, batch_size: int) -> Generator[coo_matrix, None, None]:
        """Returns a generator that yield chunks of data.

        A matrix stored by columns (CSC) gives the batches of the same matrix
        stored by rows (CSR), as `scipy.sparse.csc_matrix.tocsr` converts it.
        The entries of each cell are ordered by feature. Entries that repeat
        a coordinate are kept as separate entries, in the order the file
        stores them, so `H5adToZarr` writes the same store for both layouts.
        """
        if self.matrixOrientation == "csc":
            yield from self._consume_csc_group(batch_size)
            return
        grp = self.h5[self.matrixKey]
        # HDF5 caches decompressed chunks per open dataset. Opening the datasets
        # once lets consecutive batches reuse the chunks they share.
        data, indices, indptr = grp["data"], grp["indices"], grp["indptr"]
        for start in range(0, self.nCells, batch_size):
            # A batch needs one more `indptr` entry than it has rows: the
            # entry where its last row ends.
            idx = indptr[start : start + batch_size + 1].astype(np.int64)
            s, e = idx[0], idx[-1]
            n = idx.shape[0] - 1
            nidx = np.repeat(np.arange(n), np.diff(idx))
            yield coo_matrix(
                (data[s:e], (nidx, indices[s:e])),
                shape=(n, self.nFeatures),
            )

    def _consume_csc_group(self, batch_size: int) -> Generator[coo_matrix, None, None]:
        """Yields a matrix stored by columns (CSC) in batches of `batch_size` cells.

        The entries are read in windows of consecutive entries, in the order
        the file stores them, and written to a `SparseRowStore` in a temporary
        folder, which groups them by cell. The batches are then read from the
        store. The folder is removed when the generator is exhausted, is
        closed or fails.

        Memory does not grow with the number of entries. Beside 32 bytes for
        each cell and 8 for each feature, the conversion holds at most
        `_CSC_MEMORY_BYTES`: a window takes as many entries as half of that
        holds at `_CSC_ENTRY_BYTES` each, whatever the number of features they
        span, and the store keeps its buffers and each bucket of cells that it
        reads within the same limit. The temporary files hold every entry
        once, compressed.

        Raises:
            ValueError: If `batch_size` is below 1, the `indptr` of the matrix
                does not rise within its entries, or an entry names a cell
                outside the matrix.
            MemoryError: If one cell holds more entries than the limit can read.
            OSError: If the temporary folder lacks the free space that the
                entries may need.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, not {batch_size}")
        grp = self.h5[self.matrixKey]
        data, indices = grp["data"], grp["indices"]
        indptr = grp["indptr"][:].astype(np.int64)
        first, last = int(indptr[0]), int(indptr[-1])
        if (
            first < 0
            or bool(np.any(np.diff(indptr) < 0))
            or last > min(data.shape[0], indices.shape[0])
        ):
            raise ValueError(
                f"The `indptr` of the CSC matrix `{self.matrixKey}` must rise from 0 "
                f"or more to at most the {min(data.shape[0], indices.shape[0])} "
                f"entries of `data` and `indices`. Found values from {first} to "
                f"{last} that do not; the file is corrupted."
            )
        shape = (self.nCells, self.nFeatures)
        max_bytes = _CSC_MEMORY_BYTES + (self.nCells + 1) * ROW_BYTES
        window = SparseRowStore.chunk_entries(max_bytes, self.nCells, _CSC_ENTRY_BYTES)

        def windows() -> Generator[coo_matrix, None, None]:
            for start in range(first, last, window):
                stop = min(last, start + window)
                cells = indices[start:stop]
                if int(cells.min()) < 0 or int(cells.max()) >= self.nCells:
                    raise ValueError(
                        f"The CSC matrix `{self.matrixKey}` holds entries for the "
                        f"cells {int(cells.min())} to {int(cells.max())} among its "
                        f"entries {start} to {stop - 1}. Expected cells from 0 to "
                        f"{self.nCells - 1}, the cells of `{self.cellAttrsKey}`."
                    )
                # The feature of an entry is the last one whose entries start
                # at or before it.
                features = (
                    np.searchsorted(indptr, np.arange(start, stop), side="right") - 1
                )
                yield coo_matrix((data[start:stop], (cells, features)), shape=shape)

        try:
            store = SparseRowStore.from_entries(
                windows(),
                shape,
                data.dtype,
                operation=f"conversion of the CSC matrix `{self.matrixKey}` to rows",
                max_bytes=max_bytes,
                entry_bytes=_CSC_ENTRY_BYTES,
                entries=last - first,
                sum_duplicates=False,
            )
        except OSError as error:
            error.add_note(
                "H5adReader groups the entries of a CSC matrix by cell in temporary "
                "files, in the folder that Python's tempfile module chooses. Set the "
                "TMPDIR environment variable to use a folder on another disk."
            )
            raise
        batches = store.iter_rows(0, self.nCells, batch_size)
        try:
            for rows in batches:
                n = rows.shape[0]
                nidx = np.repeat(np.arange(n), np.diff(rows.indptr))
                yield coo_matrix(
                    (rows.data, (nidx, rows.indices)),
                    shape=(n, self.nFeatures),
                )
        finally:
            # The store's files are closed before its folder is removed.
            batches.close()
            store.close()

    def consume(self, batch_size: int):
        """Returns a generator that yield chunks of data."""
        if self.groupCodes[self.matrixKey] == 1:
            return self.consume_dataset(batch_size)
        elif self.groupCodes[self.matrixKey] == 2:
            return self.consume_group(batch_size)


class NaboH5Reader:
    """A class to read in data in the form of a Nabo H5 file.

    Args:
        h5_fn: Path to H5 file.

    Attributes:
        h5: A File object from the h5py package.
        nCells: Number of cells in dataset.
        nFeatures: Number of features in dataset.
    """

    def __init__(self, h5_fn: str):
        self.h5 = h5py.File(h5_fn, mode="r")
        self._check_integrity()
        self.nCells = self.h5["names"]["cells"].shape[0]
        self.nFeatures = self.h5["names"]["genes"].shape[0]

    def _check_integrity(self) -> bool:
        for i in ["cell_data", "gene_data", "names"]:
            if i not in self.h5:
                raise KeyError(f"ERROR: Expected group: {i} is missing in the H5 file")
        return True

    def cell_ids(self) -> List[str]:
        """Returns a list of cell IDs."""
        return [x.decode("UTF-8") for x in self.h5["names"]["cells"][:]]

    def feat_ids(self) -> np.ndarray:
        """Returns a list of feature IDs."""
        return np.array([f"feature_{x}" for x in range(self.nFeatures)])

    def feat_names(self) -> List[str]:
        """Returns a list of feature names."""
        return [
            x.decode("UTF-8").rsplit("_", 1)[0] for x in self.h5["names"]["genes"][:]
        ]

    def consume(self, batch_size: int = 100) -> Generator[np.ndarray, None, None]:
        """Returns a generator that yield chunks of data."""
        batch = []
        for i in self.h5["cell_data"]:
            a = np.zeros(self.nFeatures).astype(int)
            v = self.h5["cell_data"][i][:][::-1]
            a[v["idx"]] = v["val"]
            batch.append(a)
            if len(batch) >= batch_size:
                yield np.array(batch)
                batch = []
        if len(batch) > 0:
            yield np.array(batch)


class LoomReader:
    """A class to read in data in the form of a Loom file.

    Args:
        loom_fn: Path to loom format file.
        matrix_key: Child node under HDF5 file root wherein the chunked matrix is stored. (Default value: matrix).
                    This matrix is expected to be of form (nFeatures x nCells)
        cell_attrs_key: Child node under the HDF5 file wherein the cell attributes are stored.
                        (Default value: col_attrs)
        cell_names_key: Child node under the `cell_attrs_key` wherein the cell names are stored.
                        (Default value: obs_names)
        feature_attrs_key: Child node under the HDF5 file wherein the feature/gene attributes are stored.
                           (Default value: row_attrs)
        feature_names_key: Child node under the `feature_attrs_key` wherein the feature/gene names are stored.
                           (Default value: var_names)
        feature_ids_key: Child node under the `feature_attrs_key` wherein the feature/gene ids are stored.
                         (Default value: None)
        dtype: Numpy dtype of the matrix data. This dtype is enforced when streaming the data through `consume`
               method. (Default value: Automatically determined)

    Attributes:
        h5: A File object from the h5py package.
        matrixKey: Child node under HDF5 file root wherein the chunked matrix is stored.
        cellAttrsKey: Child node under the HDF5 file wherein the cell attributes are stored.
        featureAttrsKey: Child node under the HDF5 file wherein the feature/gene attributes are stored.
        cellNamesKey: Child node under the `cell_attrs_key` wherein the cell names are stored.
        featureNamesKey: Child node under the `feature_attrs_key` wherein the feature/gene names are stored.
        featureIdsKey: Child node under the `feature_attrs_key` wherein the feature/gene ids are stored.
        matrixDtype: Numpy dtype of the matrix data.
        nFeatures: Number of features in dataset.
        nCells: Number of cells in dataset.
    """

    def __init__(
        self,
        loom_fn: str,
        matrix_key: str = "matrix",
        cell_attrs_key="col_attrs",
        cell_names_key: str = "obs_names",
        feature_attrs_key: str = "row_attrs",
        feature_names_key: str = "var_names",
        feature_ids_key: str = None,
        dtype: str = None,
    ) -> None:
        self.h5 = h5py.File(loom_fn, mode="r")
        self.matrixKey = matrix_key
        self.cellAttrsKey, self.featureAttrsKey = cell_attrs_key, feature_attrs_key
        self.cellNamesKey, self.featureNamesKey = cell_names_key, feature_names_key
        self.featureIdsKey = feature_ids_key
        self.matrixDtype = self.h5[self.matrixKey].dtype if dtype is None else dtype
        self._check_integrity()
        self.nFeatures, self.nCells = self.h5[self.matrixKey].shape

    def _check_integrity(self) -> bool:
        if self.matrixKey not in self.h5:
            raise KeyError(
                f"ERROR: Matrix key (location): {self.matrixKey} is missing in the H5 file"
            )
        if self.cellAttrsKey not in self.h5:
            logger.warning(
                f"Cell attributes are missing. Key {self.cellAttrsKey} was not found"
            )
        if self.featureAttrsKey not in self.h5:
            logger.warning(
                f"Feature attributes are missing. Key {self.featureAttrsKey} was not found"
            )
        return True

    def cell_names(self) -> List[str]:
        """Returns a list of names of the cells in the dataset."""
        if self.cellAttrsKey not in self.h5:
            pass
        elif self.cellNamesKey not in self.h5[self.cellAttrsKey]:
            logger.warning(
                f"Cell names/ids key ({self.cellNamesKey}) is missing in attributes"
            )
        else:
            return self.h5[self.cellAttrsKey][self.cellNamesKey][:]
        return [f"cell_{x}" for x in range(self.nCells)]

    def cell_ids(self) -> List[str]:
        """Returns a list of cell IDs."""
        return self.cell_names()

    def _stream_attrs(
        self, key, ignore
    ) -> Generator[Tuple[str, np.ndarray], None, None]:
        if key in self.h5:
            for i in tqdmbar(self.h5[key].keys(), desc=f"Reading {key} attributes"):
                if i in [ignore]:
                    continue
                vals = self.h5[key][i][:]
                if vals.dtype.names is None:
                    yield i, vals
                else:
                    # Attribute is a structured array
                    for j in vals.dtype.names:
                        yield i + "_" + str(j), vals[j]

    def get_cell_attrs(self) -> Generator[Tuple[str, np.ndarray], None, None]:
        """Returns a Generator that yields the cells' attributes."""
        return self._stream_attrs(self.cellAttrsKey, [self.cellNamesKey])

    def feature_names(self) -> List[str]:
        """Returns a list of feature names."""
        if self.featureAttrsKey not in self.h5:
            pass
        elif self.featureNamesKey not in self.h5[self.featureAttrsKey]:
            logger.warning(
                f"Feature names key ({self.featureNamesKey}) is missing in attributes"
            )
        else:
            return self.h5[self.featureAttrsKey][self.featureNamesKey][:]
        return [f"feature_{x}" for x in range(self.nFeatures)]

    def feature_ids(self) -> List[str]:
        """Returns a list of feature IDs."""
        if self.featureAttrsKey not in self.h5:
            pass
        elif self.featureIdsKey is None:
            pass
        elif self.featureIdsKey not in self.h5[self.featureAttrsKey]:
            logger.warning(
                f"Feature names key ({self.featureIdsKey}) is missing in attributes"
            )
        else:
            return self.h5[self.featureAttrsKey][self.featureIdsKey][:]
        return [f"feature_{x}" for x in range(self.nFeatures)]

    def get_feature_attrs(self) -> Generator[Tuple[str, np.ndarray], None, None]:
        """Returns a Generator that yields the features' attributes."""
        return self._stream_attrs(
            self.featureAttrsKey, [self.featureIdsKey, self.featureNamesKey]
        )

    def consume(self, batch_size: int = 1000) -> Generator[np.ndarray, None, None]:
        """Returns a generator that yield chunks of data."""
        dset = self.h5[self.matrixKey]
        s = 0
        for e in range(batch_size, dset.shape[1] + batch_size, batch_size):
            if e > dset.shape[1]:
                e = dset.shape[1]
            yield coo_matrix(dset[:, s:e]).T.astype(self.matrixDtype)
            s = e


class CSVReader:
    """A class to read in data from a CSV file.

    Args:
        csv_fn: Path to the CSV file
        has_header: Does the CSV file has a header. (Default value: True)
        id_column: The column number which contains row name. Names are kept as they are written, also when they look
                   like numbers. If the header has no field for this column, as R's write.table leaves it out, its
                   number is 0. (Default value: None)
        rows_are_cells: If True then each row represents a cell and hence each column is a feature. If False then each
                        row is feature and each column in a cell
        sep: The column separator in the CSV file (Default value: ',')
        skip_rows: Number of rows to skip from the top of the file. (Default value: 0)
        skip_cols: Names of columns to skip. Must be provided as a list even if just one column.
                        (Default value: None)
        cell_data_cols: Names of columns to include in cell metadata rather than count matrix. Must be provided as a
                       list even if just one column. (Default value: None)
        batch_size: Number of lines to read at a time. Decrease this value if you have too many columns.
                    (Default value: 10,000)
        pandas_kwargs: A dictionary of keyword arguments to be passed to Pandas read_csv function.

    Attributes:
        nFeatures: Number of features in dataset.
        nCells: Number of cells in dataset.
    """

    def __init__(
        self,
        csv_fn: str,
        has_header: bool = True,
        id_column: Optional[int] = None,
        rows_are_cells: bool = True,
        sep: str = ",",
        skip_rows: int = 0,
        skip_cols: Optional[List[str]] = None,
        cell_data_cols: Optional[List[str]] = None,
        batch_size=10000,
        pandas_kwargs: Optional[dict] = None,
    ):
        self._fn = csv_fn
        if rows_are_cells is False:
            raise NotImplementedError(
                "Currently Scarf supports only those CSV files where cells are along the rows"
            )
        if pandas_kwargs is not None and not isinstance(pandas_kwargs, dict):
            raise TypeError(
                f"`pandas_kwargs` must be a dictionary, not {type(pandas_kwargs).__name__}"
            )
        if has_header is False:
            has_header = None
        else:
            has_header = 0
        self.pandas_kwargs = dict(pandas_kwargs or {})
        self.pandas_kwargs["sep"] = sep
        self.pandas_kwargs["header"] = has_header
        self.pandas_kwargs["skiprows"] = skip_rows
        self.pandas_kwargs["chunksize"] = batch_size
        self.pandas_kwargs["index_col"] = None
        self.idColumn = None if id_column is None else self._find_id_column(id_column)

        if skip_cols is None:
            self.skipCols = []
        else:
            self.skipCols = skip_cols
        if cell_data_cols is None:
            self.cellDataCols = []
        else:
            self.cellDataCols = cell_data_cols
        (
            self.nCells,
            self.cellIds,
            self.nFeatures,
            self.featureIds,
            self.countDtype,
            self.cellDataDtypes,
            self.notCounts,
        ) = self._consistency_check()

    def _find_id_column(self, id_column: int) -> str | int:
        """Returns the label of the column of cell names, and has pandas read it as it is written.

        A mark is put before each name while the file is read, so that pandas takes no name for a number or for a
        missing value.
        """

        def first_row() -> pd.DataFrame:
            kwargs = {**self.pandas_kwargs, "chunksize": None, "nrows": 1}
            return pd.read_csv(self._fn, **kwargs)

        first = first_row()
        if not isinstance(first.index, pd.RangeIndex):
            # The rows have more fields than the header, and pandas made an index of the first ones
            unnamed = [f"Unnamed: {n}" for n in range(first.index.nlevels)]
            self.pandas_kwargs["names"] = [*unnamed, *first.columns]
            first = first_row()
        if not 0 <= id_column < first.shape[1]:
            raise ValueError(
                f"`id_column` must be from 0 to {first.shape[1] - 1}, the columns of {self._fn}, not {id_column}"
            )
        label = first.columns[id_column]
        converters = self.pandas_kwargs.get("converters") or {}
        self.pandas_kwargs["converters"] = {**converters, label: "_".__add__}
        return label

    def _consistency_check(
        self,
    ) -> Tuple[
        int,
        Optional[np.ndarray],
        int,
        Optional[np.ndarray],
        np.dtype,
        dict[str, Optional[np.dtype]],
        list,
    ]:
        """Reads the file once, for the cell names and for types that fit the whole of each column.

        Returns:
            The number of cells, their names, the number of features and their names, the type of the counts, the type
            of each cell column, which is None for text, and the labels of the columns that hold no counts. Names are
            None when the file has none.
        """
        n_cells = 0
        cell_ids: List[str] = []
        columns: list = []
        not_counts: list = []
        not_numbers: set = set()
        count_dtypes: set = set()
        cell_dtypes: dict[str, set] = {}
        for df in tqdmbar(
            pd.read_csv(self._fn, **self.pandas_kwargs),
            desc="Performing CSV file consistency check",
        ):
            if df.shape[0] == 0:
                # pandas can end with an empty batch, which says nothing about types
                continue
            if n_cells == 0:
                columns = [x for x in df.columns if x != self.idColumn]
                if self.pandas_kwargs["header"] is not None:
                    missing = [x for x in self.cellDataCols if x not in columns]
                    if missing:
                        raise ValueError(
                            f"`cell_data_cols` names columns that {self._fn} does not have: {missing}"
                        )
                    cell_dtypes = {x: set() for x in self.cellDataCols}
                    not_counts = [
                        x for x in columns if x in self.skipCols or x in cell_dtypes
                    ]
                if self.idColumn is not None:
                    not_counts.append(self.idColumn)
            n_cells += df.shape[0]
            if self.idColumn is not None:
                cell_ids.extend(x[1:] for x in df[self.idColumn])
            for name, dtypes in cell_dtypes.items():
                dtypes.add(df[name].dtype)
            counts = df.drop(columns=not_counts).dtypes
            not_numbers.update(counts.index[counts == object])
            count_dtypes.update(counts)
        if not count_dtypes:
            raise ValueError(f"{self._fn} holds no counts")
        if not_numbers:
            names = [x for x in columns if x in not_numbers]
            raise ValueError(
                f"These columns of {self._fn} hold values that are not numbers: {names[:10]}. Give the column of "
                f"cell names as `id_column`, and name others in `cell_data_cols` or `skip_cols`."
            )
        feature_ids = [x for x in columns if x not in not_counts]
        return (
            n_cells,
            None if self.idColumn is None else np.array(cell_ids),
            len(feature_ids),
            None if self.pandas_kwargs["header"] is None else np.array(feature_ids),
            np.result_type(*count_dtypes),
            {x: self._common_dtype(dtypes) for x, dtypes in cell_dtypes.items()},
            not_counts,
        )

    @staticmethod
    def _common_dtype(dtypes: set) -> Optional[np.dtype]:
        """Returns the type of a column whose batches have `dtypes`, or None for text."""
        if all(x == bool for x in dtypes):
            return np.dtype(bool)
        if all(x.kind in "iuf" for x in dtypes):
            return np.result_type(*dtypes)
        return None

    def _n_features(self):
        return np.array([f"feature_{x}" for x in range(self.nFeatures)])

    def cell_ids(self) -> np.ndarray:
        """Returns a list of cell IDs."""
        if self.cellIds is None:
            return np.array([f"cell_{x}" for x in range(self.nCells)])
        else:
            return self.cellIds

    def feature_ids(self) -> np.ndarray:
        """Returns a list of feature IDs."""
        if self.featureIds is None:
            return np.array([f"feature_{x}" for x in range(self.nFeatures)])
        else:
            return self.featureIds

    def consume(
        self,
    ) -> Generator[Tuple[np.ndarray, dict[str, np.ndarray]], None, None]:
        """Returns a generator that yields, for each batch of cells, the counts and the values of each column of
        `cell_data_cols`. A missing value is 'nan' in a column of text."""
        kwargs = dict(self.pandas_kwargs)
        text = [x for x, dtype in self.cellDataDtypes.items() if dtype is None]
        if text:
            given = kwargs.get("dtype")
            # Without it, "001" would be 1 in a batch that holds no other text
            kwargs["dtype"] = {
                **(given if isinstance(given, dict) else {}),
                **dict.fromkeys(text, str),
            }
        for df in pd.read_csv(self._fn, **kwargs):
            cells = {
                x: df[x].to_numpy().astype(str if dtype is None else dtype)
                for x, dtype in self.cellDataDtypes.items()
            }
            yield df.drop(columns=self.notCounts).to_numpy(), cells
