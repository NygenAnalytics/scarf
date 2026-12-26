"""
- Classes:
    - Assay: A generic Assay class that contains methods to calculate feature level statistics.
    - RNAassay: This assay is designed for feature selection and normalization of scRNA-Seq data.
    - ATACassay: This assay is designed for ATAC-Seq data. It uses TF-IDF normalization and
                 performs feature selection by marking most prevalent peaks.
    - ADTassay: This assay is designed for ADT data (surface antibodies) obtained from CITE-Seq
                experiments. It performs CLR normalization of the data but does not have any
                method for feature selection.
"""

import copy
from typing import Generator, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import zarr
from dask.array.core import Array as daskArrayType
from dask.array.core import from_zarr
from dask.base import tokenize
from scipy.sparse import csr_matrix, vstack

from .metadata import MetaData
from .stored_results import digest, new_result, reopened, reusable_result
from .utils import (
    attrs_lock,
    controlled_compute,
    logger,
    member_name,
    set_attrs,
    show_dask_progress,
)

__all__ = ["Assay", "RNAassay", "ATACassay", "ADTassay"]

# Bytes of stored count values that one task reads in a pass that computes
# summary statistics. A task reads the stored column chunks of one row chunk
# that fit in this size with one read from zarr, which fetches the chunks
# together. Each value counts as at least four bytes: the pass works on 64-bit
# float copies of the values, so a store of 8-bit or 16-bit counts reads as
# many values per task as one of 32-bit counts. Each thread holds a few arrays
# of this many values, so memory grows with this size times the number of
# threads.
STATISTICS_BLOCK_BYTES = 16 * 1024 * 1024


def wide_column_blocks(
    n_cols: int,
    col_chunk: int,
    chunks_per_block: int,
    feat_idx: np.ndarray | None = None,
) -> tuple[int, ...]:
    """Groups the stored column chunks of a matrix into wider blocks.

    A block holds up to `chunks_per_block` neighboring stored chunks, so that
    one task reads them with one read from zarr.

    With `feat_idx`, the blocks suit a matrix that is reduced along its rows
    after these columns and then rows are selected, as `Assay.normed` selects
    them, and the reductions give the results of blocks of one stored chunk
    bit for bit. numpy adds the rows of such a block of two or more columns
    one after the other, and adds a block of a single column in pairs, which
    rounds float values differently. A stored chunk with exactly one selected
    column therefore stays a block of its own. A chunk without selected
    columns is kept apart from the chunks with them, so that it is not read.

    Args:
        n_cols: Number of columns of the matrix.
        col_chunk: Number of columns in a stored chunk.
        chunks_per_block: Largest number of stored chunks in a block.
        feat_idx: Indices of the columns that will be selected. By default,
            all columns.

    Returns: The number of columns of each block
    """
    n_chunks = -(-n_cols // col_chunk)
    if feat_idx is None:
        n_selected = np.full(n_chunks, 2)
    else:
        n_selected = np.bincount(np.asarray(feat_idx) // col_chunk, minlength=n_chunks)
    # 0: no selected column, 1: a single one, 2: two or more
    kind = np.minimum(n_selected, 2)
    blocks = []
    start = 0
    for chunk in range(1, n_chunks + 1):
        if (
            chunk == n_chunks
            or kind[chunk] != kind[start]
            or kind[chunk] == 1
            or chunk - start == chunks_per_block
        ):
            blocks.append(min(chunk * col_chunk, n_cols) - start * col_chunk)
            start = chunk
    return tuple(blocks)


def cells_per_feature(counts: daskArrayType) -> daskArrayType:
    """Counts, for each feature, the cells with a value above zero.

    The result equals `(counts > 0).sum(axis=0)`. That reduction adds up one
    block of features along all cells before it turns to the next block. In
    a pass that also computes statistics of cells, the partial results of
    every block for its cells would then stay in memory until the other
    blocks of the same cells are read, which is most of the pass. Here the
    counts of the blocks of one row chunk are joined before row chunks are
    added, so the pass can finish one row chunk after the other.

    Args:
        counts: A dask array of counts, with cells as rows

    Returns: A dask array with one value for each feature
    """
    detected = counts > 0
    dtype = detected.sum(axis=0).dtype
    per_block = detected.map_blocks(
        lambda block: block.sum(axis=0, keepdims=True, dtype=dtype),
        chunks=((1,) * detected.numblocks[0], detected.chunks[1]),
        dtype=dtype,
    )
    return per_block.rechunk({1: -1}).sum(axis=0)


def integer_counts_as_float64(counts: daskArrayType) -> daskArrayType:
    """Converts counts of an integer or boolean dtype to 64-bit floats.

    A store keeps the dtype of the counts it was imported from, and numpy
    computes in that dtype: 1000 times a 16-bit count wraps around above a
    count of 65, and the logarithm of an 8-bit count is a 16-bit float. Counts
    of a float dtype are returned as they are.

    Args:
        counts: A dask array with raw counts data

    Returns: A dask array of the counts
    """
    if counts.dtype.kind in "biu":
        return counts.astype(np.float64)
    return counts


def norm_dummy(_, counts: daskArrayType) -> daskArrayType:
    """A dummy normalizer. Doesn't perform any normalization. This is useful
    when the 'raw data' is already normalized.

    Args:
        _:
        counts: A dask array with 'raw' counts data

    Returns: Dask array
    """
    return counts


def norm_lib_size(assay, counts: daskArrayType) -> daskArrayType:
    """Performs library size normalization on the data. This is the default
    method for RNA assays.

    Args:
        assay: An instance of the assay object
        counts: A dask array with raw counts data

    Returns:  A dask array (delayed matrix) containing normalized data.
    """
    # Integer counts are multiplied in float64, where the product is exact.
    return assay.sf * integer_counts_as_float64(counts) / assay.scalar.reshape(-1, 1)


def norm_lib_size_log(assay, counts: daskArrayType) -> daskArrayType:
    """Performs library size normalization and then transforms the values into
    log scale.

    Args:
        assay: An instance of the assay object
        counts: A dask array with raw counts data

    Returns: A dask array (delayed matrix) containing normalized data.
    """
    return np.log1p(
        assay.sf * integer_counts_as_float64(counts) / assay.scalar.reshape(-1, 1)
    )


def norm_clr(_, counts: daskArrayType) -> daskArrayType:
    """Performs centered log-ratio normalization (ADT). This is the default
    method for ADT assays.

    Args:
        _:
        counts: A dask array with raw counts data

    Returns: A dask array (delayed matrix) containing normalized data.
    """
    counts = integer_counts_as_float64(counts)
    f = np.exp(np.log1p(counts).sum(axis=0) / len(counts))
    return np.log1p(counts / f)


def norm_tf_idf(assay, counts: daskArrayType) -> daskArrayType:
    """Performs TF-IDF normalization This is the default method for ATAC
    assays.

    Args:
        assay: An instance of the assay object
        counts: A dask array with raw counts data

    Returns: A dask array (delayed matrix) containing normalized data.
    """
    t_f = counts / assay.n_term_per_doc.reshape(-1, 1)
    # TODO: Split TF and IDF functionality to make it similar to norml_lib and zscaling
    idf = np.log2(1 + (assay.n_docs / (assay.n_docs_per_term + 1)))
    return t_f * idf


class Assay:
    """A generic Assay class that contains methods to calculate feature level
    statistics. It also provides a method for saving normalized subset of data
    for later KNN graph construction.

    Args:
        z (zarr.Group): Zarr hierarchy where raw data is located
        name (str): A label/name for assay.
        cell_data: Metadata class object for the cell attributes.
        nthreads: number for threads to use for dask parallel computations
        min_cells_per_feature:

    Attributes:
        name: A label for the assay instance
        z: Zarr group that contains the assay
        cells: A Metadata class object for cell attributes
        nthreads: number of threads to use for computations
        rawData: dask array containing the raw data
        feats: a MetaData class object for feature attributes
        attrs: Zarr attributes for the zarr group of the assay
        normMethod: normalization method to use.
        sf: scaling factor for doing library-size normalization
    """

    # True on an assay built by `_without_feature_props`
    _feature_props_deferred = False

    def __init__(
        self,
        z: zarr.Group,
        workspace: Union[str, None],
        name: str,  # FIXME change to assay_name
        cell_data: MetaData,
        nthreads: int,
        min_cells_per_feature: int = 10,
    ):
        self.name = name
        self.cells = cell_data
        self.nthreads = nthreads
        if workspace is None:
            self._counts: zarr.Array = z[f"{name}/counts"]  # type: ignore
            self.feats = MetaData(z[f"{name}/featureData"])  # type: ignore
            self.z: zarr.Group = z[self.name]  # type: ignore
        else:
            self._counts = z[f"matrices/{name}/counts"]  # type: ignore
            self.feats = MetaData(z[f"{workspace}/{name}/featureData"])  # type: ignore
            self.z = z[f"{workspace}/{name}"]
        self.rawData = from_zarr(self._counts, inline_array=True)
        # The statistics read the stored counts in wide blocks only while
        # `rawData` is this array; a caller may have replaced it.
        self._stored_raw_data = self.rawData
        # The root group, which the assay's own group is below.
        self.root = z
        self.attrs = self.z.attrs
        if "percentFeatures" not in self.attrs and not self.z.read_only:
            set_attrs(self.z, {"percentFeatures": {}})
        self.normMethod = norm_dummy
        self.sf = None
        self._min_cells_per_feature = min_cells_per_feature
        if not self._feature_props_deferred:
            self._ini_feature_props(min_cells_per_feature)

    @classmethod
    def _without_feature_props(cls, **kwargs):
        """Builds an assay that leaves nCells and dropOuts to its caller.

        A DataStore computes them in the same pass over the counts as the
        cell statistics, and saves them with `_save_feature_props`. The
        signature of `__init__` is public, so the choice is set on the
        instance before `__init__` runs.

        Args:
            **kwargs: The arguments of `__init__`.

        Returns: The assay
        """
        assay = cls.__new__(cls)
        assay._feature_props_deferred = True
        assay.__init__(**kwargs)
        return assay

    def _wide_raw_data(self, feat_idx: np.ndarray | None = None) -> daskArrayType:
        """Returns the raw counts in blocks that span several stored column chunks.

        `rawData` has one block for each stored chunk, which makes one task
        and one read from zarr per chunk. A block of this array spans the
        stored column chunks that fit in `STATISTICS_BLOCK_BYTES`, and zarr
        fetches them together in one read. The rows of a block are those of
        a stored chunk, as in `rawData`. The array is meant for passes that
        read the whole matrix: selecting a few columns from it reads every
        stored chunk of their blocks.

        These results equal those from `rawData` bit for bit:

        - values computed one by one, such as a comparison or a normalization,
        - sums of integer and boolean values along either axis,
        - reductions of float values along cells (axis 0), when `feat_idx`
          is given and the reduction follows the selection of these features
          and of cells that `normed` makes.

        A sum of float values along features (axis 1) depends on how the
        columns are grouped into blocks. Take it from
        `_in_stored_column_chunks` of this array.

        Args:
            feat_idx: Indices of the features that will be selected before a
                      reduction along cells. See `wide_column_blocks`.

        Returns: A dask array of the raw counts
        """
        if self.rawData is not getattr(self, "_stored_raw_data", None):
            # A replaced `rawData` is what the statistics have to read.
            return self.rawData
        row_chunk, col_chunk = self._counts.chunks
        value_bytes = max(self._counts.dtype.itemsize, 4)
        chunks_per_block = STATISTICS_BLOCK_BYTES // (
            row_chunk * col_chunk * value_bytes
        )
        if chunks_per_block < 2 or 0 in self._counts.shape:
            return self.rawData
        blocks = wide_column_blocks(
            self._counts.shape[1], col_chunk, chunks_per_block, feat_idx
        )
        return from_zarr(
            self._counts,
            chunks=(row_chunk, blocks),
            name=f"{self.rawData.name}-{tokenize(blocks)}",
            inline_array=True,
        )

    def _in_stored_column_chunks(self, wide: daskArrayType) -> daskArrayType:
        """Cuts the blocks of `_wide_raw_data` back into the stored column chunks.

        Sums of float values along features (axis 1) of the result equal
        those from `rawData` bit for bit, and the counts are still read in
        wide blocks. Integer and boolean sums do not depend on the blocks, so
        an array of such values is returned as it is.

        Args:
            wide: An array from `_wide_raw_data`

        Returns: A dask array of the raw counts
        """
        if wide is self.rawData or self._counts.dtype.kind in "biu":
            return wide
        return wide.rechunk(self.rawData.chunks)

    def normed(
        self,
        cell_idx: Optional[np.ndarray] = None,
        feat_idx: Optional[np.ndarray] = None,
        **kwargs,
    ) -> daskArrayType:
        """This function normalizes the raw and returns a delayed dask array of
        the normalized data.

        Args:
            cell_idx: Indices of cells to be included in the normalized matrix
                      (Default value: All those marked True in 'I' column of cell
                      attribute table)
            feat_idx: Indices of features to be included in the normalized matrix
                      (Default value: All those marked True in 'I' column of
                      feature attribute table)
            **kwargs:

        Returns: A dask array (delayed matrix) containing normalized data.
        """
        if cell_idx is None:
            cell_idx = self.cells.active_index("I")
        if feat_idx is None:
            feat_idx = self.feats.active_index("I")
        counts = self.rawData[:, feat_idx][cell_idx, :]
        return self.normMethod(self, counts)

    def to_raw_sparse(self, cell_key) -> csr_matrix:
        """

        Args:
            cell_key: A column from cell attribute table. This column must be a boolean
                      type. The data will be exported for only those that have a True value
                      in this column.

        Returns: A sparse matrix containing raw data.

        """
        from .utils import tqdmbar

        sm = None
        for i in tqdmbar(
            self.rawData[self.cells.active_index(cell_key), :].blocks,
            total=self.rawData.numblocks[0],
            desc=f"INFO: Converting raw data from {self.name} assay into CSR format",
        ):
            s = csr_matrix(controlled_compute(i, self.nthreads))
            if sm is None:
                sm = s
            else:
                sm = vstack([sm, s])
        return sm  # type: ignore

    def _ini_feature_props(self, min_cells: int) -> None:
        """

        Args:
            min_cells: Minimum number of cells per feature. Features below this
                       number are marked invalid.

        Returns:

        """
        if self._feature_props_pending():
            ncells = show_dask_progress(
                cells_per_feature(self._wide_raw_data()),
                f"({self.name}) Computing nCells and dropOuts",
                self.nthreads,
            )
            self._save_feature_props(ncells, min_cells)

    def _feature_props_pending(self) -> bool:
        """Returns True when nCells or dropOuts is missing from the feature table."""
        return not (
            "nCells" in self.feats.columns and "dropOuts" in self.feats.columns
        )

    def _save_feature_props(self, ncells: np.ndarray, min_cells: int) -> None:
        """Saves nCells and dropOuts and marks the features found in too few cells.

        Args:
            ncells: For each feature, the number of cells with a value above zero.
            min_cells: Minimum number of cells per feature. Features below this
                       number are marked invalid.

        Returns:

        """
        self.feats.insert("nCells", ncells, overwrite=True)
        self.feats.insert(
            "dropOuts",
            abs(self.cells.N - self.feats.fetch("nCells")),
            overwrite=True,
        )
        self.feats.update_key(ncells > min_cells, "I")

    def add_percent_feature(self, feat_pattern: str, name: str) -> None:
        """

        Args:
            feat_pattern: A regular expression pattern to identify the features of interest. The pattern is
                          matched from the start of each feature name and ignores case.
            name: This will be used as the name of column under which the percentages will
                  be saved

        Returns:

        """
        name = member_name(name, "name")
        feat_idx = self._percent_feature_index(feat_pattern, name)
        if feat_idx is None:
            return
        total = None
        if len(feat_idx) > 0:
            total = show_dask_progress(
                self.rawData[:, feat_idx].sum(axis=1),
                f"({self.name}) Computing {name}",
                self.nthreads,
            )
        self._save_percent_feature(feat_pattern, name, total)

    def _percent_feature_index(self, feat_pattern: str, name: str) -> list[int] | None:
        """Finds the features whose counts a percentage feature adds up.

        Args:
            feat_pattern: A regular expression pattern to identify the features of interest.
            name: Name of the column under which the percentages are saved

        Returns: The sorted indices of the features that match the pattern, which is an empty list when no
                 feature matches. None when the saved values of `name` come from the same pattern, so that
                 nothing is to be computed or saved.
        """
        if name in self.attrs["percentFeatures"]:
            if self.attrs["percentFeatures"][name] == feat_pattern:
                return None
            else:
                logger.info(f"Pattern for percentage feature {name} updated.")
        feat_idx = sorted(
            self.feats.get_index_by(self.feats.grep(feat_pattern), "names")
        )
        if len(feat_idx) == 0:
            logger.warning(
                f"No matches found for pattern {feat_pattern}."
                f" Will not add/update percentage feature"
            )
        return feat_idx

    def _save_percent_feature(
        self, feat_pattern: str, name: str, total: np.ndarray | None
    ) -> None:
        """Saves the pattern of a percentage feature and its values.

        The pattern is saved once the totals are computed. An interrupted
        computation therefore leaves no pattern behind without its values.

        Args:
            feat_pattern: The pattern that selected the features
            name: Name of the column under which the percentages are saved
            total: For each cell, the sum of the counts of the selected features. None when no feature matches
                   the pattern: the pattern is then saved without values.

        Returns:

        """
        with attrs_lock:
            patterns = {**self.attrs["percentFeatures"], name: feat_pattern}
            set_attrs(self.z, {"percentFeatures": patterns})
        if total is None:
            return
        if total.sum() == 0:
            logger.warning(
                f"Percentage feature {name} not added because not detected in any cell"
            )
            return None
        self.cells.insert(
            name,
            100 * total / self.cells.fetch_all(self.name + "_nCounts"),
            overwrite=True,
        )

    def _verify_keys(self, cell_key: str, feat_key: str) -> None:
        """Checks if provided key names are present in cells and feature
        attribute tables and that they are of boolean types.

        Args:
            cell_key: Name of the key (column) from cell attribute table
            feat_key: Name of the key (column) from feature attribute table

        Returns: None

        Note on type checking /GA:
        1. ds.cells.get_dtype(cell_key) == bool returns True because dtype('bool') (from numpy) is conceptually equivalent to Python's bool.
        2. isinstance(ds.cells.get_dtype(cell_key), bool) returns False because dtype('bool') is a numpy.dtype object, not the native Python bool type.
        3. Reason: dtype('bool') is a numpy object, and isinstance checks for the exact class, which is numpy.dtype, not bool.

        """
        if cell_key not in self.cells.columns or self.cells.get_dtype(cell_key) != bool:  # noqa: E721
            raise ValueError(
                f"ERROR: Either {cell_key} does not exist or is not bool type"
            )
        if feat_key not in self.feats.columns or self.feats.get_dtype(feat_key) != bool:  # noqa: E721
            raise ValueError(
                f"ERROR: Either {feat_key} does not exist or is not bool type"
            )

    def _get_cell_feat_idx(
        self, cell_key: str, feat_key: str
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Verifies the provided key by calling _verify_keys and fetches the
        indices of rows that have True value in respective column.

        Args:
            cell_key: Name of the key (column) from cell attribute table
            feat_key: Name of the key (column) from feature attribute table

        Returns: A tuple of two numpy arrays corresponding to cell and feature indices
                 respectively.
        """

        self._verify_keys(cell_key, feat_key)
        cell_idx = self.cells.active_index(cell_key)
        feat_idx = self.feats.active_index(feat_key)
        return cell_idx, feat_idx

    @staticmethod
    def _create_subset_hash(cell_idx: np.ndarray, feat_idx: np.ndarray) -> int:
        """Takes two index list and hashes them individually and then computes
        hash of the resulting tuple of two hashes. The objective of this
        function is to generate a unique state identifier for the cell and
        feature indices.

        Args:
            cell_idx: Cell row indices
            feat_idx: Feature row indices

        Returns: Returns the final hash
        """
        return hash(tuple([hash(tuple(cell_idx)), hash(tuple(feat_idx))]))

    @staticmethod
    def _aggregated_ordering_hashes(
        cell_idx: np.ndarray, feat_idx: np.ndarray, cell_ordering: np.ndarray
    ) -> list[int]:
        """Hashes of the cells, the features and the cell ordering that
        aggregated values were calculated from.

        Args:
            cell_idx: Cell row indices
            feat_idx: Feature row indices
            cell_ordering: Ordering value of each cell. NaN marks a cell without a value.

        Returns: A list of three hashes
        """
        unordered = pd.isna(cell_ordering)
        if unordered.any():
            # The hash of NaN differs from one object to the next, so the cells without a value are
            # hashed by their positions.
            ordering_hash = hash(
                (tuple(cell_ordering[~unordered]), tuple(np.flatnonzero(unordered)))
            )
        else:
            ordering_hash = hash(tuple(cell_ordering))
        return [hash(tuple(cell_idx)), hash(tuple(feat_idx)), ordering_hash]

    @staticmethod
    def _get_summary_stats_loc(cell_key: str) -> Tuple[str, str]:
        """A convenience method that returns the location of feature-wise
        summary statistics Currently summaries are stored under pattern:
        summary_stats_{cell_key}

        Args:
            cell_key: Name of the key (column) from cell attribute table

        Returns: A tuple of two strings. First is the text that will be prepended to column
                 names when summary statistics are loaded onto the feature attributes table. The
                 second is the location of the summary statistics group in the zarr hierarchy of
                 the assay.
        """
        return f"stats_{cell_key}", f"summary_stats_{cell_key}"

    def _validate_stats_loc(
        self,
        stats_loc: str,
        cell_idx: np.ndarray,
        feat_idx: np.ndarray,
        delete_on_fail: bool = True,
    ) -> bool:
        """Check whether the feature-wise summary statistics was previously
        calculated on the same set of features and cells as preset in the
        cell_idx and feat_idx parameters.

        Args:
            stats_loc: Location where the feature summary statistics are saved
            cell_idx: The indices of the cell attribute table
            feat_idx: The indices of the feature attribute table
            delete_on_fail: Whether to delete the summary statistics group if the validity check fails (Default: True).

        Returns: True is the validity test passes otherwise False
        """
        subset_hash = self._create_subset_hash(cell_idx, feat_idx)
        if stats_loc in self.z:
            attrs = self.z[stats_loc].attrs
            if "subset_hash" in attrs and attrs["subset_hash"] == subset_hash:
                return True
            else:
                # Reset stats loc
                if delete_on_fail:
                    del self.z[stats_loc]
                return False
        else:
            return False

    def _load_stats_loc(self, cell_key: str) -> str:
        """Loads the feature-wise summary statistics calculated on the cells
        that are True in the 'cell_key' column.

        Args:
            cell_key: Name of the key (column) from cell attribute table

        Returns: Location of the group group that contains feature-wise summary statistics
        """
        cell_idx, feat_idx = self._get_cell_feat_idx(cell_key, "I")
        identifier, stats_loc = self._get_summary_stats_loc(cell_key)
        if self._validate_stats_loc(stats_loc, cell_idx, feat_idx) is False:
            raise KeyError(
                f"Summary statistics have not been calculated for cell key: {cell_key}"
            )
        if identifier not in self.feats.locations:
            self.feats.mount_location(self.z[stats_loc], identifier)
        else:
            logger.debug(f"Location ({stats_loc}) already mounted")
        return identifier

    def save_normalized_data(
        self,
        cell_key: str,
        feat_key: str,
        batch_size: int,
        location: str,
        log_transform: bool,
        renormalize_subset: bool,
        update_keys: bool,
    ) -> daskArrayType:
        """Create a new zarr group and saves the normalized data in the group
        for the selected features only.

        Args:
            cell_key: Name of the key (column) from cell attribute table. The data will be saved
                      for only those cells that have a True value in this column.
            feat_key: Name of the key (column) from feature attribute table. The data will be saved
                      for only those features that have a True value in this column
            batch_size: Number of cells to store in a single chunk. Higher values lead to larger
                        memory consumption
            location: Zarr group wherein to save the normalized values
            log_transform: Whether to log transform the values. Is only used if the 'normed' method
                           takes this parameter, ex. RNAassay
            renormalize_subset: Only used if the 'normed' method takes this parameter. Please refer
                                to the documentation of the 'normed' method of the RNAassay for
                                further description of this parameter.
            update_keys: Whether to update the keys. If True then the 'latest_feat_key' and
                         'latest_feat_key' attributes of the assay will be updated. It can be useful
                         to set False in case where you only need to save the normalized data but
                         don't intend to use it directly. For example, when mapping onto a different
                         dataset and aligning features to that dataset.

        Returns: Dask array containing the normalized data
        """

        from .writers import dask_to_zarr

        # FIXME: Extensive documentation needed to justify the naming strategy of slots here
        # Because HVGs and other feature selections have cell key appended in their metadata
        if feat_key != "I":
            feat_key = cell_key + "__" + feat_key
        cell_idx, feat_idx = self._get_cell_feat_idx(cell_key, feat_key)
        subset_hash = self._create_subset_hash(cell_idx, feat_idx)
        subset_params = {
            "log_transform": log_transform,
            "renormalize_subset": renormalize_subset,
        }
        method = getattr(self.normMethod, "__qualname__", "<no name>")
        asked = {
            "n_cells": len(cell_idx),
            "cells": digest(cell_idx),
            "features": digest(feat_idx),
            "subset_hash": subset_hash,
            **subset_params,
            # A lambda or a partial has no name of its own. It is told by its
            # place in memory, so another session makes the data again.
            "normalization": repr(self.normMethod) if "<" in method else method,
            "size_factor": self.sf,
        }
        stored = reusable_result(reopened(self.z), location, asked)
        if stored is not None:
            logger.info(
                f"Using existing normalized data with cell key {cell_key} and feat key {feat_key}"
            )
            if "made_from" not in stored.attrs:
                # Scarf 0.36.0 and earlier did not tell the method and the size factor
                del asked["normalization"], asked["size_factor"]
                set_attrs(stored, {"made_from": asked})
        else:
            vals = self.normed(
                cell_idx,
                feat_idx,
                log_transform=log_transform,
                renormalize_subset=renormalize_subset,
            )
            with new_result(self.z, location, asked) as stored:
                dask_to_zarr(vals, stored, "data", batch_size, self.nthreads)
                # Scarf 0.36.0 needs both to open the data
                set_attrs(
                    stored, {"subset_hash": subset_hash, "subset_params": subset_params}
                )
        if update_keys:
            set_attrs(
                self.z,
                {
                    "latest_feat_key": (
                        feat_key.split("__", 1)[1] if feat_key != "I" else "I"
                    ),
                    "latest_cell_key": cell_key,
                },
            )
        return from_zarr(stored["data"], inline_array=True)

    def iter_normed_feature_wise(
        self,
        cell_key: Optional[str],
        feat_key: Optional[str],
        batch_size: int,
        msg: Optional[str],
        as_dataframe: bool = True,
        **norm_params,
    ) -> Generator[Union[pd.DataFrame, Tuple[np.ndarray, np.ndarray]], None, None]:
        """This generator iterates over all the features marked by `feat_key`
        in batches.

        Args:
            cell_key: Name of the key (column) from cell attribute table. The data will be fetched
                      for only those cells that have a True value in this column. If None then all the cells are used
            feat_key: Name of the key (column) from feature attribute table. The data will be fetched
                      for only those features that have a True value in this column. If None then all the features are
                      used
            batch_size: Number of genes to be loaded in the memory at a time.
            msg: Message to be displayed in the progress bar
            as_dataframe: If true (default) then the yielded matrices are pandas dataframe

        Returns:
        """
        from .utils import tqdmbar

        if cell_key is None:
            cell_idx = np.array(list(range(self.cells.N)))
        else:
            cell_idx = self.cells.active_index(cell_key)

        if feat_key is None:
            feat_idx = np.array(list(range(self.feats.N)))
        else:
            feat_idx = self.feats.active_index(feat_key)
        if msg is None:
            msg = ""

        data: daskArrayType = self.normed(
            cell_idx=cell_idx,
            feat_idx=feat_idx,
            **norm_params,
        )
        logger.debug("Will iterate over data of shape: ", data.shape)
        chunks = np.array_split(
            np.arange(0, data.shape[1]), max(1, int(data.shape[1] / batch_size))
        )
        for chunk in tqdmbar(chunks, desc=msg, total=len(chunks)):
            if as_dataframe:
                yield pd.DataFrame(
                    controlled_compute(data[:, chunk], self.nthreads),
                    columns=feat_idx[chunk],
                )
            else:
                yield (
                    controlled_compute(data[:, chunk], self.nthreads).T,
                    feat_idx[chunk],
                )

    def save_normed_for_query(
        self, feat_key: Optional[str], batch_size: int, overwrite: bool = True
    ) -> None:
        """This methods dumps normalized values for features (as marked by
        `feat_key`) onto disk  in the 'prenormed' slot under the assay's own
        slot.

        Args:
            feat_key: Name of the key (column) from feature attribute table. The data will be fetched
                      for only those features that have a True value in this column. If None then all the features are
                      used
            batch_size: Number of genes to be loaded in the memory at a time.
            overwrite: If True (default value), then will overwrite the existing 'prenormed' slot in the
                       assay hierarchy

        Returns:
            None
        """
        from joblib import Parallel, delayed

        from .writers import create_zarr_obj_array

        def write_wrapper(idx: int, v: np.ndarray) -> None:
            create_zarr_obj_array(g, str(idx), v, np.float64, True, False)
            return None

        if "prenormed" in self.z and overwrite is False:
            return None

        g = self.z.create_group("prenormed", overwrite=True)
        for mat, inds in self.iter_normed_feature_wise(
            None, feat_key, batch_size, "Saving features", False
        ):
            Parallel(n_jobs=self.nthreads)(
                delayed(write_wrapper)(inds[i], mat[i])
                for i in range(len(inds))  # type: ignore
            )

    def save_aggregated_ordering(
        self,
        cell_key: str,
        feat_key: str,
        ordering_key: str,
        min_exp: float = 1e-3,
        window_size: int = 200,
        chunk_size: int = 50,
        smoothen: bool = True,
        z_scale: bool = True,
        batch_size: int = 100,
        **norm_params,
    ):
        """

        Args:
            cell_key: Name of the key (column) from cell attribute table. The data will be fetched for only those cells.
            feat_key: Name of the key (column) from feature attribute table.
            ordering_key:
            min_exp:
            window_size:
            chunk_size:
            smoothen:
            z_scale:
            batch_size:
            **norm_params:

        Returns:

        """

        from .utils import rolling_window
        from .writers import create_zarr_dataset

        cell_ordering = self.cells.fetch(ordering_key, key=cell_key)
        cell_idx, feat_idx = self._get_cell_feat_idx(cell_key, feat_key)
        hashes = self._aggregated_ordering_hashes(cell_idx, feat_idx, cell_ordering)
        # A cell without an ordering value has no place along the ordering. Sorting would put it last.
        ordered = ~pd.isna(cell_ordering)
        n_unordered = int((~ordered).sum())
        if n_unordered == cell_ordering.shape[0]:
            raise ValueError(
                f"None of the {cell_ordering.shape[0]} cells of cell key '{cell_key}' has a value in "
                f"'{ordering_key}', so the cells cannot be ordered."
            )
        if n_unordered > 0:
            logger.warning(
                f"{n_unordered} of the {cell_ordering.shape[0]} cells of cell key '{cell_key}' have no value "
                f"(NaN) in '{ordering_key}'. These cells are left out of the aggregation."
            )
        n_ordered = cell_ordering.shape[0] - n_unordered
        ordered_cells = (
            f"{n_ordered} of the {cell_ordering.shape[0]} cells of cell key '{cell_key}' have a value in "
            f"'{ordering_key}'"
        )
        # The rolling mean gives the first `window_size` cells one value and the last
        # `window_size` cells another. Only cells between them get a window of their own.
        if smoothen and n_ordered < 2 * window_size:
            smaller_window = (
                f", or use a `window_size` of at most {n_ordered // 2}"
                if n_ordered >= 4
                else ""
            )
            raise ValueError(
                f"Smoothing with `window_size`={window_size} needs at least {2 * window_size} ordered cells, "
                f"but only {ordered_cells}. With fewer cells the smoothed values of a feature take at most two "
                f"levels, and the feature clusters made from them carry no information. Order more "
                f"cells{smaller_window}."
            )
        if n_ordered < chunk_size:
            raise ValueError(
                f"`chunk_size`={chunk_size} bins need at least {chunk_size} ordered cells, but only "
                f"{ordered_cells}. With fewer cells some bins are empty. Order more cells, or use a "
                f"`chunk_size` of at most {n_ordered}."
            )
        params = {
            "min_exp": min_exp,
            "window_size": window_size,
            "chunk_size": chunk_size,
            "smoothen": smoothen,
            "z_scale": z_scale,
            "norm_params": norm_params,
        }
        if not smoothen:
            # Scarf 0.36.0 and earlier stored these bins in the order of the store.
            # This entry, which their records lack, has them calculated again.
            params["cells_ordered"] = True
        location = f"aggregated_{cell_key}_{feat_key}_{ordering_key}"
        if (
            location in self.z
            and "hashes" in self.z[location].attrs
            and hashes == self.z[location].attrs["hashes"]
            and "params" in self.z[location].attrs
            and params == self.z[location].attrs["params"]
            # Scarf 0.36.0 and earlier also kept a result without any feature
            and (
                location + "/valid_features" not in self.z
                or self.z[location + "/valid_features"][:].any()
            )
        ):
            logger.info(f"Using existing aggregated data from {location}")
        else:
            if location in self.z:
                del self.z[location]

            # The actual size might be smaller due to dynamic filtering of features
            g = create_zarr_dataset(
                self.z,
                location + "/data",
                (batch_size,),
                "float64",
                (feat_idx.shape[0], chunk_size),
            )
            ordering_idx = np.argsort(cell_ordering)
            if n_unordered > 0:
                ordering_idx = ordering_idx[ordered[ordering_idx]]
            feat_idx = []
            valid_feats = []
            highest_mean = 0.0
            s = 0
            for df in self.iter_normed_feature_wise(
                cell_key,
                feat_key,
                batch_size,
                "Binning over cell-ordering",
                True,
                **norm_params,
            ):
                if n_unordered > 0:
                    df = df[ordered]
                means = df.mean()
                highest_mean = max(highest_mean, means.max())
                valid_feats.extend(list((means > min_exp).values))
                feat_idx.extend(list(df.columns))
                df = df.reindex(ordering_idx)
                if smoothen:
                    df = rolling_window(df.values, window_size)
                if z_scale:
                    df = (df - df.mean(axis=0)) / df.std(axis=0)
                df_mean = np.array(
                    [x.mean(axis=0) for x in np.array_split(df, chunk_size)]
                ).T
                g[s : s + df_mean.shape[0]] = df_mean
                s += df_mean.shape[0]
            if not any(valid_feats):
                del self.z[location]
                raise ValueError(
                    f"None of the {len(valid_feats)} features of '{feat_key}' has a mean normalized value above "
                    f"`min_exp`={min_exp}, so there is nothing to aggregate. The highest mean is "
                    f"{highest_mean:.2g}. Use a smaller `min_exp`."
                )

            g = create_zarr_dataset(
                self.z,
                location + "/feature_indices",
                (len(feat_idx),),
                "uint64",
                (len(feat_idx),),
            )
            g[:] = np.array(feat_idx).astype(int)

            g = create_zarr_dataset(
                self.z,
                location + "/valid_features",
                (len(feat_idx),),
                "bool",
                (len(feat_idx),),
            )
            g[:] = np.array(valid_feats).astype(int)

            set_attrs(self.z[location], {"hashes": hashes, "params": params})

        ret_val1 = from_zarr(self.z[location + "/data"], inline_array=True)
        ret_val2 = self.z[location + "/feature_indices"][:]

        if location + "/valid_features" in self.z:
            valid_feats = self.z[location + "/valid_features"][:]
            ret_val1 = ret_val1[valid_feats]
            ret_val2 = ret_val2[valid_feats]

        return ret_val1, ret_val2

    def score_features(
        self,
        feature_names: List[str],
        cell_key: str,
        ctrl_size: int,
        n_bins: int,
        rand_seed: int,
    ) -> np.ndarray:
        """Calculates the scores (mean values) of selection of features over a
        randomly sampled selected feature set in given cells (as marked by
        cell_key)

        Args:
            feature_names: Names (as in 'names' column of the feature attribute table) of features to
                           be used for scoring
            cell_key: Name of the key (column) from cell attribute table.
            ctrl_size: Number of reference features to be sampled from each bin.
            n_bins: Number of bins for sampling.
            rand_seed: The seed to use for the random number generation.

        Returns: Numpy array of the calculated scores
        """

        from .feat_utils import binned_sampling

        def _names_to_idx(i):
            return self.feats.get_index_by(i, "names", None)

        def _calc_mean(i):
            return (
                self.normed(cell_idx=cell_idx, feat_idx=np.array(sorted(i)))
                .mean(axis=1)
                .compute()
            )

        feature_idx = _names_to_idx(feature_names)
        if len(feature_idx) == 0:
            raise ValueError(
                f"ERROR: No feature ids found for any of the provided {len(feature_names)} features"
            )

        identifier = self._load_stats_loc(cell_key)
        obs_avg = pd.Series(self.feats.fetch_all(f"{identifier}_avg"))
        control_idx = binned_sampling(
            obs_avg, list(feature_idx), ctrl_size, n_bins, rand_seed
        )
        cell_idx, _ = self._get_cell_feat_idx(cell_key, "I")
        return _calc_mean(feature_idx) - _calc_mean(control_idx)

    def __repr__(self):
        f = self.feats.fetch_all("I")
        assay_name = str(self.__class__).split(".")[-1][:-2]
        return f"{assay_name} {self.name} with {f.sum()}({len(f)}) features"


class RNAassay(Assay):
    """This subclass of Assay is designed for feature selection and
    normalization of scRNA-Seq data.

    Args:
        z (zarr.Group): Zarr hierarchy where raw data is located
        name (str): A label/name for assay.
        cell_data: Metadata class object for the cell attributes.
        **kwargs: kwargs to be passed to the Assay class

    Attributes:
        normMethod: A pointer to the function to be used for normalization of the raw data
        sf: scaling factor for doing library-size normalization
        scalar: This is used to cache the library size of the cells.
                It is set to None until normed method is called.
    """

    def __init__(self, z: zarr.Group, name: str, cell_data: MetaData, **kwargs):
        super().__init__(z=z, name=name, cell_data=cell_data, **kwargs)
        self.normMethod = norm_lib_size
        if "size_factor" in self.attrs:
            self.sf = int(self.attrs["size_factor"])
        else:
            self.sf = 1000
            if not self.z.read_only:
                set_attrs(self.z, {"size_factor": self.sf})
        self.scalar = None

    def normed(
        self,
        cell_idx: Optional[np.ndarray] = None,
        feat_idx: Optional[np.ndarray] = None,
        renormalize_subset: bool = False,
        log_transform: bool = False,
        **kwargs,
    ) -> daskArrayType:
        """This function normalizes the raw and returns a delayed dask array of
        the normalized data. Unlike the `normed` method in the generic Assay
        class this method is optimized for scRNA-Seq data and takes additional
        parameters that will be used by `norm_lib_size` (default normalization
        method for this class).

        Args:
            cell_idx: Indices of cells to be included in the normalized matrix
                      (Default value: All those marked True in 'I' column of cell
                      attribute table)
            feat_idx: Indices of features to be included in the normalized matrix
                      (Default value: All those marked True in 'I' column of
                      feature attribute table)
            renormalize_subset: If True, then the data is normalized using only those features that are True in
                                `feat_key` column rather using total expression of all features in a cell
                                (Default value: False)
            log_transform: If True, then the normalized data is log-transformed (Default value: False).
            **kwargs: kwargs have no effect here.

        Returns:
            A dask array (delayed matrix) containing normalized data.
        """
        if cell_idx is None:
            cell_idx = self.cells.active_index("I")
        if feat_idx is None:
            feat_idx = self.feats.active_index("I")
        counts = self.rawData[:, feat_idx][cell_idx, :]
        if renormalize_subset:
            a = show_dask_progress(
                counts.sum(axis=1), "Normalizing with feature subset", self.nthreads
            )
            a[a == 0] = 1
            self.scalar = a
        else:
            self.scalar = self.cells.fetch_all(self.name + "_nCounts")[cell_idx]
        norm_method = norm_lib_size_log if log_transform else self.normMethod
        return norm_method(self, counts)

    def set_feature_stats(self, cell_key: str) -> None:
        """Calculates summary statistics for the features of the assay using
        only cells that are marked True by the 'cell_key' parameter.

        Args:
            cell_key: Name of the key (column) from cell attribute table.

        Returns: None
        """
        feat_key = "I"  # Here we choose to calculate stats for all the features
        cell_idx, feat_idx = self._get_cell_feat_idx(cell_key, feat_key)
        identifier, stats_loc = self._get_summary_stats_loc(cell_key)
        if self._validate_stats_loc(stats_loc, cell_idx, feat_idx) is True:
            logger.info(f"Using cached feature stats for cell_key {cell_key}")
            return None
        else:
            if identifier in self.feats.locations:
                del self.feats.locations[identifier]
        # The three statistics come from one normalized array and one compute
        # call, so the counts are read once. They are reductions along cells,
        # which blocks of several stored chunks give bit for bit.
        wide = copy.copy(self)
        wide.rawData = self._wide_raw_data(feat_idx)
        normed = wide.normed(cell_idx, feat_idx)
        self.scalar = wide.scalar
        n_cells, tot, sigmas = show_dask_progress(
            [(normed > 0).sum(axis=0), normed.sum(axis=0), normed.var(axis=0)],
            f"({self.name}) Computing nCells, normed_tot and sigmas",
            self.nthreads,
        )
        # idx = n_cells > min_cells
        # self.feats.update_key(idx, key=feat_key)
        # n_cells, tot, sigmas = n_cells[idx], tot[idx], sigmas[idx]

        self.z.create_group(stats_loc, overwrite=True)
        self.feats.mount_location(self.z[stats_loc], identifier)
        self.feats.insert(
            "normed_tot", tot.astype(float), overwrite=True, location=identifier
        )
        self.feats.insert(
            "avg",
            (tot / self.cells.N).astype(float),
            overwrite=True,
            location=identifier,
        )
        nz_mean = np.divide(
            tot, n_cells, out=np.zeros_like(tot).astype(float), where=n_cells != 0
        )
        self.feats.insert(
            "nz_mean",
            nz_mean.astype(float),
            overwrite=True,
            location=identifier,
        )
        self.feats.insert(
            "sigmas", sigmas.astype(float), overwrite=True, location=identifier
        )
        self.feats.insert(
            "normed_n", n_cells.astype(float), overwrite=True, location=identifier
        )
        set_attrs(
            self.z[stats_loc],
            {
                "subset_hash": self._create_subset_hash(
                    cell_idx, self.feats.active_index(feat_key)
                )
            },
        )
        self.feats.unmount_location(identifier)
        return None

    def set_summary_stats(
        self, cell_key: str = None, n_bins: int = 200, lowess_frac: float = 0.1
    ) -> Tuple[str, str]:
        """Calculates summary statistics for the features of the assay using only cells that are marked True by the 'cell_key' parameter.

        Args:
            cell_key: Name of the key (column) from cell attribute table.
            n_bins: Number of bins to divide the data into.
            lowess_frac: Between 0 and 1. The fraction of the data used when estimating the fit between mean and
                         variance. This is same as `frac` in statsmodels.nonparametric.smoothers_lowess.lowess

        Returns:
            A tuple of two strings.
            identifier: The text that will be prepended to column names when summary statistics are loaded onto the feature attributes table.
            c_var_col: The name of the column in the feature attribute table that contains the corrected variance values.
        """

        def col_renamer(x):
            return f"{identifier}_{x}"

        if cell_key is None:
            cell_key = "I"

        # check lowess_frac is between 0 and 1
        if not 0 <= lowess_frac <= 1:
            raise ValueError("lowess_frac must be between 0 and 1")

        self.set_feature_stats(cell_key)
        identifier = self._load_stats_loc(cell_key)
        c_var_col = f"c_var__{n_bins}__{lowess_frac}"
        if col_renamer(c_var_col) in self.feats.columns:
            logger.info("Using existing corrected dispersion values")
        else:
            slots = ["normed_tot", "avg", "nz_mean", "sigmas", "normed_n"]
            for i in slots:
                i = col_renamer(i)
                if i not in self.feats.columns:
                    raise KeyError(f"ERROR: {i} not found in feature metadata")
            c_var = self.feats.remove_trend(
                col_renamer("avg"), col_renamer("sigmas"), n_bins, lowess_frac
            )
            self.feats.insert(c_var_col, c_var, overwrite=True, location=identifier)

        return identifier, c_var_col

    # maybe we should return plot here? If one wants to modify it. /raz
    def mark_hvgs(
        self,
        cell_key: str,
        min_cells: int,
        top_n: int,
        min_var: float,
        max_var: float,
        min_mean: float,
        max_mean: float,
        n_bins: int,
        lowess_frac: float,
        blacklist: str,
        hvg_key_name: str,
        keep_bounds: bool,
        show_plot: bool,
        max_cells: int,
        **plot_kwargs,
    ) -> None:
        """Identifies highly variable genes in the dataset.

        The parameters govern the min/max variance (corrected) and mean expression threshold for calling genes highly
        variable. The variance is corrected by first dividing genes into bins based on their mean expression values.
        Genes with minimum variance is selected from each bin and a Lowess curve is fitted to
        the mean-variance trend of these genes. mark_hvgs will by default run on the default assay.
        See `utils.fit_lowess` for further details.

        *Modifies the feats table*: adds a column named `<cell_key>__hvgs` to the feature table,
        which contains a True value for genes marked HVGs. The prefix comes from the `cell_key` parameter,
        the naming rule in Scarf dictates that cells used to identify HVGs are prepended to the column name
        (with a double underscore delimiter).

        Args:
            cell_key: Specify which cells to use to identify the HVGs. (Default value 'I' use all non-filtered out
                      cells).
            min_cells: Minimum number of cells where a gene should have non-zero expression values for it to be
                       considered a candidate for HVG selection. Large values for this parameter might make it difficult
                       to identify rare populations of cells. Very small values might lead to higher signal to noise
                       ratio in the selected features.
            max_cells: Maximum number of cells where a gene should have non-zero expression values for it to be
                       considered a candidate for HVG selection. This can be useful to filter out genes that are
                       expressed in too many cells. Default value is infinity, meaning no upper limit.
            top_n: Number of top most variable genes to be set as HVGs. This value is ignored if a value is provided
                   for `min_var` parameter.
            min_var: Minimum variance threshold for HVG selection.
            max_var: Maximum variance threshold for HVG selection.
            min_mean: Minimum mean value of expression threshold for HVG selection.
            max_mean: Maximum mean value of expression threshold for HVG selection.
            n_bins: Number of bins into which the mean expression is binned.
            lowess_frac: Between 0 and 1. The fraction of the data used when estimating the fit between mean and
                         variance. This is same as `frac` in statsmodels.nonparametric.smoothers_lowess.lowess
            blacklist: A regular expression string pattern. Gene names matching to this pattern will be excluded from
                       the final highly variable genes list
            hvg_key_name: The label for highly variable genes. This label will be used to mark the HVGs in the
                          feature attribute table. The value for 'cell_key' parameter is prepended to this value.
            keep_bounds: If True, then the boundary values are retained and not filtered out.
            show_plot: If True, a plot is produced, that for each gene shows the corrected variance on the y-axis and
                       the non-zero mean (means from cells where the gene had a non-zero value) on the x-axis. The
                       genes are colored in two gradients which indicate the number of cells where the gene was
                       expressed. The colors are yellow to dark red for HVGs, and blue to green for non-HVGs.
            **plot_kwargs: Keyword arguments for matplotlib.pyplot.scatter function
        """

        def col_renamer(x):
            return f"{identifier}_{x}"

        logger.info("Calculating summary statistics")
        identifier, c_var_col = self.set_summary_stats(cell_key, n_bins, lowess_frac)
        logger.info("Calculating HVGs")

        if max_mean != np.inf:
            max_mean = 2**max_mean
        if max_var != np.inf:
            max_var = 2**max_var
        if min_mean != -np.inf:
            min_mean = 2**min_mean
        if min_var != -np.inf:
            min_var = 2**min_var

        if blacklist != "":
            bl = self.feats.index_to_bool(
                self.feats.get_index_by(self.feats.grep(blacklist), "names"),
                invert=True,
            )
        else:
            bl = np.ones(self.feats.N).astype(bool)
        if min_var == -np.inf:
            if top_n < 1:
                raise ValueError(
                    "ERROR: Please provide a value greater than 0 for `top_n` parameter"
                )
            idx = self.feats.multi_sift(
                [col_renamer("normed_n"), col_renamer("nz_mean")],
                [min_cells, min_mean],
                [max_cells, max_mean],
                keep_bounds=keep_bounds,
            )
            idx = idx & self.feats.fetch_all("I") & bl
            n_valid_feats = idx.sum()
            if top_n > n_valid_feats:
                logger.warning(
                    f"WARNING: Number of valid features are less then value "
                    f"of parameter `top_n`: {top_n}. Resetting `top_n` to {n_valid_feats}"
                )
                top_n = n_valid_feats - 1
            min_var = (
                pd.Series(self.feats.fetch_all(col_renamer(c_var_col)))[idx]
                .sort_values(ascending=False)
                .values[top_n]
            )  # type: ignore
        hvgs = self.feats.multi_sift(
            [col_renamer(x) for x in ["normed_n", "nz_mean", c_var_col]],
            [min_cells, min_mean, min_var],
            [max_cells, max_mean, max_var],
            keep_bounds=keep_bounds,
        )
        hvgs = hvgs & self.feats.fetch_all("I") & bl
        hvg_key_name = cell_key + "__" + hvg_key_name
        logger.info(f"{sum(hvgs)} genes marked as HVGs")
        self.feats.insert(hvg_key_name, hvgs, fill_value=False, overwrite=True)

        if show_plot:
            from .plots import plot_mean_var

            nzm, vf, nc = [
                self.feats.fetch(x)
                for x in [col_renamer("nz_mean"), col_renamer(c_var_col), "nCells"]
            ]
            plot_mean_var(nzm, vf, nc, self.feats.fetch(hvg_key_name), **plot_kwargs)

        return None


class ATACassay(Assay):
    """This subclass of Assay is designed for feature selection and
    normalization of scATAC-Seq data."""

    def __init__(self, z: zarr.Group, name: str, cell_data: MetaData, **kwargs):
        """This Assay subclass is designed for feature selection and
        normalization of scATAC-Seq data.

        Args:
            z (zarr.Group): Zarr hierarchy where raw data is located
            name (str): A label/name for assay.
            cell_data: Metadata class object for the cell attributes.
            **kwargs:

        Attributes:
            normMethod: Pointer to the function to be used for normalization of the raw data
            n_term_per_doc: Number of features per cell. Used for TF-IDF normalization
            n_docs: Number of cells. Used for TF-IDF normalization
            n_docs_per_term: Number of cells per feature. Used for TF-IDF normalization
        """
        super().__init__(z=z, name=name, cell_data=cell_data, **kwargs)
        self.normMethod = norm_tf_idf
        self.n_term_per_doc = None
        self.n_docs = None
        self.n_docs_per_term = None

    def normed(
        self,
        cell_idx: Optional[np.ndarray] = None,
        feat_idx: Optional[np.ndarray] = None,
        **kwargs,
    ) -> daskArrayType:
        """This function normalizes the raw and returns a delayed dask array of
        the normalized data. Unlike the `normed` method in the generic Assay
        class this method is optimized for scATAC-Seq data. This method uses
        the the normalization indicated by attribute self.normMethod which by
        default is set to `norm_tf_idf`. The TF-IDF normalization is performed
        using only the cells and features indicated by the 'cell_idx' and
        'feat_idx' parameters.

        Args:
            cell_idx: Indices of cells to be included in the normalized matrix
                      (Default value: All those marked True in 'I' column of cell
                      attribute table)
            feat_idx: Indices of features to be included in the normalized matrix
                      (Default value: All those marked True in 'I' column of
                      feature attribute table)
            **kwargs:

        Returns: A dask array (delayed matrix) containing normalized data.
        """
        if cell_idx is None:
            cell_idx = self.cells.active_index("I")
        if feat_idx is None:
            feat_idx = self.feats.active_index("I")
        counts: daskArrayType = self.rawData[:, feat_idx][cell_idx, :]
        self.n_term_per_doc = self.cells.fetch_all(self.name + "_nFeatures")[cell_idx]
        self.n_docs = len(cell_idx)
        self.n_docs_per_term = self.feats.fetch_all("nCells")[feat_idx]
        return self.normMethod(self, counts)

    def set_feature_stats(self, cell_key: str) -> None:
        """Calculates prevalence of each valid feature of the assay using only
        cells that are marked True by the 'cell_key' parameter. Prevalence of a
        feature is the sum of all its TF-IDF normalized values across cells.

        Args:
            cell_key: Name of the key (column) from cell attribute table.

        Returns: None
        """
        feat_key = "I"  # Here we choose to calculate stats for all the features
        cell_idx, feat_idx = self._get_cell_feat_idx(cell_key, feat_key)
        identifier, stats_loc = self._get_summary_stats_loc(cell_key)
        if self._validate_stats_loc(stats_loc, cell_idx, feat_idx) is True:
            logger.info(f"Using cached feature stats for cell_key {cell_key}")
            return None
        prevalence = show_dask_progress(
            self.normed(cell_idx, feat_idx).sum(axis=0),
            f"({self.name}) Calculating peak prevalence across cells",
            self.nthreads,
        )
        self.z.create_group(stats_loc, overwrite=True)
        self.feats.mount_location(self.z[stats_loc], identifier)
        self.feats.insert(
            "prevalence", prevalence.astype(float), overwrite=True, location=identifier
        )
        set_attrs(
            self.z[stats_loc],
            {"subset_hash": self._create_subset_hash(cell_idx, feat_idx)},
        )
        self.feats.unmount_location(identifier)
        return None

    def mark_prevalent_peaks(
        self, cell_key: str, top_n: int, prevalence_key_name: str
    ) -> None:
        """Marks `top_n` peaks with highest prevalence as prevalent peaks.

        Args:
           cell_key: Cells to use for selection of most prevalent peaks. The provided value for `cell_key` should be a
                     column in cell attributes table with boolean values.
           top_n: Number of top prevalent peaks to be selected. This value is ignored if a value is provided
                   for `min_var` parameter.
           prevalence_key_name: Base label for marking prevalent peaks in the features attributes column. The value for
                                'cell_key' parameter is prepended to this value.

        Returns: None
        """
        if top_n >= self.feats.N:
            raise ValueError(
                f"ERROR: n_top should be less than total number of features ({self.feats.N})]"
            )
        if isinstance(top_n, int) is False or top_n < 1:
            raise TypeError("ERROR: n_top must a positive integer value")
        self.set_feature_stats(cell_key)
        identifier = self._load_stats_loc(cell_key)
        idx = (
            pd.Series(self.feats.fetch_all(f"{identifier}_prevalence"))
            .sort_values(ascending=False)
            .index.values[:top_n]
        )
        prevalence_key_name = cell_key + "__" + prevalence_key_name
        self.feats.insert(
            prevalence_key_name,
            self.feats.index_to_bool(idx),
            fill_value=False,
            overwrite=True,
        )
        return None


class ADTassay(Assay):
    """This subclass of Assay is designed for normalization of ADT/HTO
    (feature-barcodes library) data from CITE-Seq experiments.

    Args:
        z (zarr.Group): Zarr hierarchy where raw data is located
        name (str): A label/name for assay.
        cell_data: Metadata class object for the cell attributes.
        **kwargs:

    Attributes:
        normMethod: Pointer to the function to be used for normalization of the raw data
    """

    def __init__(self, z: zarr.Group, name: str, cell_data: MetaData, **kwargs):
        """This subclass of Assay is designed for normalization of ADT/HTO
        (feature-barcodes library) data from CITE-Seq experiments."""
        super().__init__(z=z, name=name, cell_data=cell_data, **kwargs)
        self.normMethod = norm_clr

    def normed(
        self,
        cell_idx: Optional[np.ndarray] = None,
        feat_idx: Optional[np.ndarray] = None,
        **kwargs,
    ) -> daskArrayType:
        """This function normalizes the raw and returns a delayed dask array of
        the normalized data. This method uses the the normalization indicated
        by attribute self.normMethod which by default is set to `norm_clr`. The
        centered log-ratio normalization is performed using only the cells and
        features indicated by the 'cell_idx' and 'feat_idx' parameters.

        Args:
            cell_idx: Indices of cells to be included in the normalized matrix
                      (Default value: All those marked True in 'I' column of cell
                      attribute table)
            feat_idx: Indices of features to be included in the normalized matrix
                      (Default value: All those marked True in 'I' column of
                      feature attribute table)
            **kwargs:

        Returns: A dask array (delayed matrix) containing normalized data.
        """
        if cell_idx is None:
            cell_idx = self.cells.active_index("I")
        if feat_idx is None:
            feat_idx = self.feats.active_index("I")
        counts = self.rawData[:, feat_idx][cell_idx, :]
        return self.normMethod(self, counts)


# The types that `assay_types` of a DataStore and the store's attribute `assayTypes` name, and the class of each
ASSAY_TYPES: dict[str, type[Assay]] = {
    "RNA": RNAassay,
    "ATAC": ATACassay,
    "ADT": ADTassay,
    "HTO": ADTassay,
    "GeneActivity": RNAassay,
    "GeneScores": RNAassay,
    "URNA": RNAassay,
    "Assay": Assay,
}


def assay_type(assays: list, name: str) -> str | None:
    """Returns the type that a DataStore loads the assays as, for an assay that is written from their counts.

    An object that is no loaded assay, such as the zeros that `DatasetMerge` gives a dataset without the assay, has no
    type, and neither has a list of such objects only.

    Args:
        assays: The assays that the counts are taken from.
        name: The name of the written assay, for the error.

    Raises:
        ValueError: If the assays are of different types.
    """
    found = {
        next((x for x, kind in ASSAY_TYPES.items() if type(assay) is kind), None)
        for assay in assays
    }
    found.discard(None)
    if len(found) > 1:
        raise ValueError(
            f"The assays that {name} is merged from are loaded as {' and '.join(sorted(found))}. Open the datasets "
            f"with one type for them, such as `assay_types={{'{name}': '{min(found)}'}}`."
        )
    return found.pop() if found else None
