import os
import uuid
from collections.abc import Callable
from itertools import islice
from typing import Any, Iterable, List, Literal, Optional, Tuple, Union

import numpy as np
import pandas as pd
import zarr
from dask import array as daskarr

from ..assay import Assay, ATACassay, RNAassay
from ..feat_utils import hto_demux
from ..stored_results import (
    delete_result,
    digest,
    find_result,
    latest_result,
    made_from,
    new_result,
    reusable_result,
)
from ..utils import (
    ZARRLOC,
    column_name,
    controlled_compute,
    cytearc_output,
    group_members,
    integer_argument,
    logger,
    member_name,
    member_names,
    set_attrs,
    tqdmbar,
)
from ..writers import create_zarr_dataset, create_zarr_obj_array
from .mapping_datastore import MappingDatastore

__all__ = ["DataStore"]

# The scores that `add_gene_set_assay` holds in memory at a time, which take 4 bytes each
SCORES_PER_TABLE = 2**24


class DataStore(MappingDatastore):
    """This class extends MappingDatastore and consequently inherits methods of
    all the other DataStore classes.

    This class is the main user facing class as it provides most of the plotting functions.
    It also contains methods for cell filtering, feature selection, marker features identification,
    subsetting and aggregating cells. This class also contains methods that perform in-memory data exports.
    In other words, DataStore objects provide the primary interface to interact with the data.

    Args:
        zarr_loc: Path to Zarr file created using one of writer functions of Scarf.
        assay_types: A dictionary with keys as assay names present in the Zarr file and values as either one of:
                     'RNA', 'ADT', 'ATAC' or 'GeneActivity'. The Zarr file keeps them for the next time, unless
                     `zarr_mode` is 'r'.
        default_assay: Name of assay that should be considered as default. It is mandatory to provide this value
                       when DataStore loads a Zarr file for the first time. The Zarr file keeps it for the next time,
                       unless `zarr_mode` is 'r'.
        min_features_per_cell: Minimum number of non-zero features in a cell. If lower than this then the cell
                               will be filtered out. With `zarr_mode` 'r' the cells stay as the Zarr file has them.
        min_cells_per_feature: Minimum number of cells where a feature has a non-zero value. Genes with values
                               less than this will be filtered out.
        mito_pattern: Regex pattern to capture mitochondrial genes. The pattern is matched from the start of each
                      gene name and ignores case. With None (the default), the percentMito values and the pattern
                      saved in the Zarr file are kept, and a file without them uses '^MT-', which matches human
                      'MT-' and mouse 'mt-' genes. A pattern that differs from the saved one recomputes the
                      values, which needs `zarr_mode` 'r+'. An empty string skips the calculation.
        ribo_pattern: Regex pattern to capture ribosomal genes. It is handled like `mito_pattern` and saved as
                      percentRibo. A file without saved values uses 'RPS|RPL|MRPS|MRPL'.
        nthreads: Number of maximum threads to use in all multi-threaded functions
        zarr_mode: For read-write mode use 'r+' or for read-only use 'r'. Opening with 'r' never changes the Zarr
                   file. A file that Scarf has not opened before needs 'r+' once, to save the statistics of its cells
                   and features. (Default value: 'r+')
        workspace: Workspace for the data
        synchronizer: Must be None. Zarr 3 has no synchronizers, and every write that Scarf makes to a chunk
                      comes from one thread.
    """

    def __init__(
        self,
        zarr_loc: ZARRLOC,
        assay_types: Optional[dict] = None,
        default_assay: Optional[str] = None,
        min_features_per_cell: int = 10,
        min_cells_per_feature: int = 20,
        mito_pattern: Optional[str] = None,
        ribo_pattern: Optional[str] = None,
        nthreads: int = 2,
        zarr_mode: str = "r+",
        workspace: Union[str, None] = None,
        synchronizer=None,
    ):
        if zarr_mode not in ["r", "r+"]:
            raise ValueError(
                "ERROR: Zarr file can only be accessed using either 'r' or 'r+' mode"
            )
        super().__init__(
            zarr_loc=zarr_loc,
            assay_types=assay_types,
            default_assay=default_assay,
            min_features_per_cell=min_features_per_cell,
            min_cells_per_feature=min_cells_per_feature,
            mito_pattern=mito_pattern,
            ribo_pattern=ribo_pattern,
            nthreads=nthreads,
            zarr_mode=zarr_mode,
            workspace=workspace,
            synchronizer=synchronizer,
        )

    def get_assay(self, assay_name: str) -> Assay:
        """Returns the assay object for the given assay name.

        Args:
            assay_name: Name of the assay to be returned.

        Returns:
            Assay object
        """
        if assay_name not in self.assay_names:
            raise ValueError(f"ERROR: Assay {assay_name} not found in the Zarr file")
        else:
            return getattr(self, assay_name)

    def filter_cells(
        self,
        attrs: Iterable[str],
        lows: Iterable[int],
        highs: Iterable[int],
        reset_previous: bool = False,
        keep_bounds: bool = False,
    ) -> None:
        """Filter cells based on the cell metadata column values. Filtering
        triggers `update` method on  'I' column of cell metadata which uses
        'and' operation. This means that cells that are not within the
        filtering thresholds will have value set as False in 'I' column of cell
        metadata table. When performing filtering repeatedly, the cells that
        were previously filtered out remain filtered out and 'I' column is
        updated only for those cells that are filtered out due to the latest
        filtering attempt.

        Args:
            attrs: Names of columns to be used for filtering
            lows: Lower bounds of thresholds for filtering. Should be in same order as the names in `attrs` parameter
            highs: Upper bounds of thresholds for filtering. Should be in same order as the names in `attrs` parameter
            reset_previous: If True, then results of previous filtering will be undone completely.
                            (Default value: False)
            keep_bounds: If True, then the boundary values are retained and not filtered out (Default value: False)

        Returns:
        """
        new_bool = np.ones(self.cells.N).astype(bool)
        for i, j, k in zip(attrs, lows, highs):
            # Checking here to avoid hard error from metadata class
            if i not in self.cells.columns:
                logger.warning(
                    f"{i} not found in cell metadata. Will ignore {i} for filtering"
                )
                continue
            if j is None:
                j = -np.inf
            if k is None:
                k = np.inf
            x = self.cells.sift(i, j, k, keep_bounds=keep_bounds)
            logger.info(
                f"{len(x) - x.sum()} cells flagged for filtering out using attribute {i}"
            )
            new_bool = new_bool & x
        if reset_previous:
            self.cells.reset_key(key="I")
        self.cells.update_key(new_bool, key="I")

    def auto_filter_cells(
        self,
        attrs: Optional[Iterable[str]] = None,
        min_p: float = 0.01,
        max_p: float = 0.99,
        show_qc_plots: bool = True,
    ) -> None:
        """Automatically filter cells based on columns of the cell metadata
        table.

        This is a wrapper function for `filer_cells` and determines the threshold values to be used for each column.
        For each cell metadata column, the function models a normal distribution using the median value and standard
        deviation of the column and then determines the point estimates of values at `min_p` and `max_p`
        fraction of densities. A column that has the same value for all cells filters nothing.

        Args:
            attrs: Column names to be used for filtering.
            min_p: Fractional density point to be used for calculating lower bounds of threshold.
            max_p: Fractional density point to be used for calculating lower bounds of threshold.
            show_qc_plots: If True then violin plots with per cell distribution of features will be shown. This does
                       not have an effect if `auto_filter` is False.

        Returns:
            None
        """
        from scipy.stats import norm

        if attrs is None:
            attrs = []
            for i in ["nCounts", "nFeatures", "percentMito", "percentRibo"]:
                i = f"{self._defaultAssay}_{i}"
                if i in self.cells.columns:
                    attrs.append(i)

        attrs_used = []
        for i in attrs:
            if i not in self.cells.columns:
                logger.warning(
                    f"{i} not found in cell metadata. Will ignore {i} for filtering"
                )
                continue
            a = self.cells.fetch_all(i)
            if not a.max() > a.min():
                # The limits would be NaN, which leaves out all cells
                logger.warning(
                    f"{i} has the same value for all cells or holds NaN. Will ignore {i} for filtering"
                )
                continue
            dist = norm(np.median(a), np.std(a))
            self.filter_cells(
                attrs=[i], lows=[dist.ppf(min_p)], highs=[dist.ppf(max_p)]
            )
            attrs_used.append(i)

        if show_qc_plots:
            self.plot_cells_dists(
                cols=attrs_used, sup_title="Pre-filtering distribution"
            )
            self.plot_cells_dists(
                cols=attrs_used,
                cell_key="I",
                color="coral",
                sup_title="Post-filtering distribution",
            )

    def mark_hto_identities(
        self,
        from_assay: Optional[str] = None,
        cell_key: Optional[str] = None,
        label: str = "Hashtag_identity",
    ) -> None:
        if from_assay is None:
            from_assay = "HTO"
        from_assay, cell_key, _ = self._get_latest_keys(from_assay, cell_key, "I")
        assay = self._get_assay(from_assay)
        counts = controlled_compute(
            assay.rawData[self.cells.fetch_all(cell_key)], self.nthreads
        )
        hto_idents = hto_demux(
            pd.DataFrame(counts, columns=assay.feats.fetch_all("ids"))
        )
        self.cells.insert(
            column_name=label,
            values=np.array(hto_idents.values),
            overwrite=True,
            key=cell_key,
        )

    def mark_hvgs(
        self,
        from_assay: Optional[str] = None,
        cell_key: Optional[str] = None,
        min_cells: Optional[int] = None,
        top_n: int = 500,
        min_var: float = -np.inf,
        max_var: float = np.inf,
        min_mean: float = -np.inf,
        max_mean: float = np.inf,
        n_bins: int = 200,
        lowess_frac: float = 0.1,
        blacklist: str = "^MT-|^RPS|^RPL|^MRPS|^MRPL|^CCN|^HLA-|^H2-|^HIST",
        keep_bounds: bool = False,
        show_plot: bool = True,
        hvg_key_name: str = "hvgs",
        max_cells: int | None = np.inf,
        **plot_kwargs,
    ) -> None:
        """Identify and mark genes as highly variable genes (HVGs). This is a
        critical and required feature selection step and is only applicable to
        RNAassay type of assays.

        Args:
            from_assay: Assay to use for graph creation. If no value is provided then `defaultAssay` will be used
            cell_key: Cells to use for HVG selection. By default, all cells with True value in 'I' will be used.
                      The provided value for `cell_key` should be a column in cell metadata table with boolean values.
            min_cells: Minimum number of cells where a gene should have non-zero expression values for it to be
                       considered a candidate for HVG selection. Large values for this parameter might make it difficult
                       to identify rare populations of cells. Very small values might lead to a higher signal-to-noise
                       ratio in the selected features. By default, a value is set assuming smallest population has no
                       less than 1% of all cells. So for example, if you have 1000 cells (as per cell_key parameter)
                       then `min-cells` will be set to 10.
            max_cells: Maximum number of cells where a gene should have non-zero expression values for it to be
                       considered a candidate for HVG selection. This can be useful to filter out genes that are
                       expressed in too many cells. Default value is infinity, meaning no upper limit.
            top_n: Number of top most variable genes to be set as HVGs. This value is ignored if a value is provided
                   for `min_var` parameter. (Default: 500)
            min_var: Minimum variance threshold for HVG selection. (Default: -Infinity)
            max_var: Maximum variance threshold for HVG selection. (Default: Infinity)
            min_mean: Minimum mean value of expression threshold for HVG selection. (Default: -Infinity)
            max_mean: Maximum mean value of expression threshold for HVG selection. (Default: Infinity)
            n_bins: Number of bins into which the mean expression is binned. (Default: 200)
            lowess_frac: Between 0 and 1. The fraction of the data used when estimating the fit between mean and
                         variance. This is same as `frac` in statsmodels.nonparametric.smoothers_lowess.lowess
                         (Default: 0.1)
            blacklist: This is a regular expression (regex) string that can be used to exclude genes from being marked
                       as HVGs. The pattern is matched from the start of each gene name and ignores case.
                       By default, we exclude mitochondrial, ribosomal, some cell-cycle related, histone and
                       HLA genes. (Default: '^MT- | ^RPS | ^RPL | ^MRPS | ^MRPL | ^CCN | ^HLA- | ^H2- | ^HIST' )
            keep_bounds: If True, then the boundary values are retained and not filtered out (Default value: False)
            show_plot: If True then a diagnostic scatter plot is shown with HVGs highlighted. (Default: True)
            hvg_key_name: Base label for HVGs in the features metadata column. The value for
                          'cell_key' parameter is prepended to this value. (Default value: 'hvgs')
            plot_kwargs: These named parameters are passed to plotting.plot_mean_var

        Returns:
            None
        """

        if cell_key is None:
            cell_key = "I"
        assay = self._get_assay(from_assay)
        if type(assay) != RNAassay:  # noqa: E721
            raise TypeError(
                f"ERROR: This method of feature selection can only be applied to RNAassay type of assay. "
                f"The provided assay is {type(assay)} type"
            )
        if not self.cells.fetch_all(cell_key).any():
            raise ValueError(
                f"ERROR: No cells are selected, as `{cell_key}` is False for all cells"
            )
        if min_cells is None:
            min_cells = int(0.01 * self.cells.N)
            logger.info(
                f"Setting `min_cells` to {min_cells}. Only those genes that are present in atleast this number "
                f"of cells will be considered HVGs."
            )
        if max_cells is None:
            max_cells = np.inf
        assay.mark_hvgs(
            cell_key=cell_key,
            min_cells=min_cells,
            max_cells=max_cells,
            top_n=top_n,
            min_var=min_var,
            max_var=max_var,
            min_mean=min_mean,
            max_mean=max_mean,
            n_bins=n_bins,
            lowess_frac=lowess_frac,
            blacklist=blacklist,
            hvg_key_name=hvg_key_name,
            keep_bounds=keep_bounds,
            show_plot=show_plot,
            **plot_kwargs,
        )

    def mark_prevalent_peaks(
        self,
        from_assay: Optional[str] = None,
        cell_key: Optional[str] = None,
        top_n: int = 10000,
        prevalence_key_name: str = "prevalent_peaks",
    ) -> None:
        """Feature selection method for ATACassay type assays.

        This method first calculates prevalence of each peak by computing sum of TF-IDF normalized values for each peak
        and then marks `top_n` peaks with the highest prevalence as prevalent peaks.

        Args:
            from_assay: Assay to use for graph creation. If no value is provided then `defaultAssay` will be used
            cell_key: Cells to use for selection of most prevalent peaks. By default, all cells with True value in
                      'I' will be used. The provided value for `cell_key` should be a column in cell metadata table
                      with boolean values.
            top_n: Number of top prevalent peaks to be selected. This value is ignored if a value is provided
                   for `min_var` parameter. (Default: 500)
            prevalence_key_name: Base label for marking prevalent peaks in the features metadata column. The value for
                                'cell_key' parameter is prepended to this value. (Default value: 'prevalent_peaks')

        Returns:
            None
        """
        if cell_key is None:
            cell_key = "I"
        assay = self._get_assay(from_assay)
        if type(assay) != ATACassay:  # noqa: E721
            raise TypeError(
                f"ERROR: This method of feature selection can only be applied to ATACassay type of assay. "
                f"The provided assay is {type(assay)} type"
            )
        assay.mark_prevalent_peaks(cell_key, top_n, prevalence_key_name)

    def run_marker_search(
        self,
        from_assay: Optional[str] = None,
        group_key: Optional[str] = None,
        cell_key: Optional[str] = None,
        feat_key: Optional[str] = None,
        gene_batch_size: int = 50,
        use_prenormed: bool = False,
        prenormed_store: Optional[str] = None,
        n_threads: Optional[int] = None,
        skip_save: bool = False,
        **norm_params,
    ) -> Optional[dict]:
        """Identifies group specific features for a given assay.

        Please check out the ``find_markers_by_rank`` function for further details of how marker features for groups
        are identified. The results are saved into the Zarr hierarchy under `markers` group.

        Args:
            from_assay: Name of the assay to be used. If no value is provided then the default assay will be used.
            group_key: Required parameter. This has to be a column name from cell metadata table. This column dictates
                       how the cells will be grouped. Usually this would be a column denoting cell clusters.
            cell_key: To run the test on specific subset of cells, provide the name of a boolean column in
                        the cell metadata table. (Default value: 'I')
            feat_key:
            gene_batch_size: Number of genes to be loaded in memory at a time, for all cells of `cell_key`. An RNA
                             assay with its default normalization does not use this value: its counts are read one
                             stored column chunk at a time. (Default value: 50)
            use_prenormed: If True then prenormalized cache generated using Assay.save_normed_for_query is used.
                           This can speed up the results. (Default value: True)
            prenormed_store: If prenormalized values were computed in a custom manner then, the Zarr group's location
                             can be provided here. (Default value: None)
            n_threads: Number of threads that run the marker search of an RNA assay with its default normalization,
                       or the search with `use_prenormed`. (Default value: the number of threads of the DataStore)
            skip_save: If True then the results are not saved to the Zarr hierarchy.

        Returns:
            None
        """
        from ..markers import find_markers_by_rank

        if group_key is None:
            raise ValueError(
                "ERROR: Please provide a value for `group_key`. This should be the name of a column from "
                "cell metadata object that has information on how cells should be grouped."
            )
        if cell_key is None:
            cell_key = "I"
        if feat_key is None:
            feat_key = "I"
        if n_threads is None:
            n_threads = self.nthreads
        assay = self._get_assay(from_assay)

        if not skip_save:
            # The markers of a group are saved under its label
            labels = self.cells.fetch(group_key, key=cell_key)
            unnamed = [x for x in pd.unique(labels) if not str(x).strip("/\\")]
            if unnamed:
                n_unnamed = int(np.isin(labels, unnamed).sum())
                raise ValueError(
                    f"{n_unnamed} of the {len(labels)} cells of cell key '{cell_key}' have an empty label, or one "
                    f"of slashes only, in column '{group_key}'. Give these cells a label, or leave them out with "
                    f"another `cell_key`."
                )

        slot_name = f"{cell_key}__{group_key}"
        z = self.zw[assay.name]
        if "markers" not in z:
            z.create_group("markers")
        group = z["markers"].create_group(slot_name, overwrite=True)

        markers = find_markers_by_rank(
            assay=assay,
            group_key=group_key,
            cell_key=cell_key,
            feat_key=feat_key,
            batch_size=gene_batch_size,
            use_prenormed=use_prenormed,
            prenormed_store=prenormed_store,
            n_threads=n_threads,
            **norm_params,
        )

        if skip_save:
            return markers
        else:
            for i in markers:
                g = group.create_group(member_name(str(i), "group id"))
                vals = markers[i]
                if len(vals) != 0:
                    for j in vals.columns:
                        create_zarr_obj_array(g, j, vals[j].values, dtype=vals[j].dtype)
            return None

    def run_pseudotime_marker_search(
        self,
        from_assay: Optional[str] = None,
        cell_key: Optional[str] = None,
        feat_key: Optional[str] = None,
        pseudotime_key: Optional[str] = None,
        min_cells: int = 10,
        gene_batch_size: int = 50,
        **norm_params,
    ) -> None:
        """Identify genes that a correlated with a given pseudotime ordering of
        cells. The results are saved in feature attribute tables. For example,
        the r value can be found under, 'I__RNA_pseudotime__r' and the
        corresponding p values can be found under 'I__RNA_pseudotime__p' The
        values are saved with patten {cell_key}__{regressor_key}__r/p.

        Args:
            from_assay: Name of the assay to be used. If no value is provided then the default assay will be used.
            cell_key: To run the test on specific subset of cells, provide the name of a boolean column in
                        the cell metadata table. (Default value: 'I')
            feat_key: To test only a subset of features, provide the name of a boolean column in the feature
                      metadata table, such as 'I__hvgs'. The other features get NaN as r and p value.
                      (Default value: 'I')
            pseudotime_key: Required parameter. This has to be a column name from cell metadata table. This column
                            contains values for pseudotime ordering of the cells. Cells without a value (NaN)
                            are left out of the test.
            min_cells: Minimum number of cells where a gene should have non-zero value to be considered for test.
                       (Default: 10)
            gene_batch_size: Number of genes to be loaded in memory at a time. (Default value: 50).

        Returns: None
        """

        from ..markers import find_markers_by_regression

        if pseudotime_key is None:
            raise ValueError(
                "ERROR: Please provide a value for `pseudotime_key`. This should be the name of a column from "
                "cell metadata object where pseudotime values are stored. If you ran `run_pseudotime_scoring` then "
                "the values are stored under `RNA_pseudotime` by default."
            )
        if cell_key is None:
            cell_key = "I"
        if feat_key is None:
            feat_key = "I"
        assay = self._get_assay(from_assay)
        ptime = assay.cells.fetch(pseudotime_key, key=cell_key)
        markers = find_markers_by_regression(
            assay=assay,
            cell_key=cell_key,
            feat_key=feat_key,
            regressor=ptime,
            min_cells=min_cells,
            batch_size=gene_batch_size,
            **norm_params,
        )
        assay.feats.insert(
            f"{cell_key}__{pseudotime_key}__r",
            np.array(markers["r_value"].values),
            key=feat_key,
            overwrite=True,
        )
        assay.feats.insert(
            f"{cell_key}__{pseudotime_key}__p",
            np.array(markers["p_value"].values),
            key=feat_key,
            overwrite=True,
        )

    def run_pseudotime_aggregation(
        self,
        from_assay: Optional[str] = None,
        cell_key: Optional[str] = None,
        feat_key: Optional[str] = None,
        pseudotime_key: Optional[str] = None,
        cluster_label: Optional[str] = None,
        min_exp: float = 1e-3,
        window_size: int = 200,
        chunk_size: int = 50,
        smoothen: bool = True,
        z_scale: bool = True,
        n_neighbours: int = 11,
        n_clusters: int = 10,
        batch_size: int = 100,
        ann_params: Optional[dict] = None,
        nan_cluster_value: Union[int, str] = -1,
    ) -> None:
        """This method performs clustering of features based on pseudotime
        ordered cells. The values from the pseudotime ordered cells are
        smoothened, scaled and binned. The resulting binned matrix is used to
        perform a KNN-Paris clustering of the features. This function can be
        used an alternative to `run_marker_search` and
        `run_pseudotime_marker_search`

        Args:
            from_assay: Name of the assay to be used. If no value is provided then the default assay will be used.
            cell_key: To run the test on specific subset of cells, provide the name of a boolean column in
                      the cell metadata table. (Default value: The cell key that was used to generate the latest graph)
            feat_key: To use only a subset of features, provide the name of a boolean column in the feature
                      metadata/attribute table, such as 'I__hvgs'. (Default value: 'I')
            pseudotime_key: Required parameter. This has to be a column name from cell attribute table. This
                            column contains values for pseudotime ordering of the cells. Cells without a value
                            (NaN) are left out of the aggregation.
            cluster_label: Required parameter. Name of the column under which the feature cluster identity will be
                           saved in the feature attribute table.
            min_exp: Features whose mean normalized expression is not above this value are dropped and hence not
                     assigned a cluster identity. If no feature is above it, a ValueError names the highest mean.
                     (Default value: 0.001)
            window_size: The window for calculating rolling mean of feature values along pseudotime ordering. Larger
                         values will slow down processing but produce more smoothened. The choice of value here depends
                         on the number of cells in the analysis. Larger value will be useful to produce smooth profiles
                         when number of cells are large. At least twice this number of cells need a pseudotime
                         value, otherwise a ValueError is raised. (Default value: 200)
            chunk_size: Number of bins of cells to create. Larger values will increase memory consumption but will
                        provide improved resolution. At least this number of cells need a pseudotime value,
                        otherwise a ValueError is raised. (Default value: 50)
            smoothen: Whether to perform the rolling window averaging (Default value: True)
            z_scale: Whether to perform standard scaling of each feature. Turning this off may not be a good choice.
                     (Default value: True)
            n_neighbours: Number of neighbours to save in the KNN graph of features(Default value: 11)
            n_clusters: Number of feature clusters to create. (Default value: 10)
            batch_size: Number of features to load at a time when processing the data. Larger values will increase
                        memory consumption (Default value: 100)
            ann_params: The parameter to forward to HNSWlib index instantiation step. (Default value: {})
            nan_cluster_value: The value to use for features that are not assigned a cluster identity.
                               (Default value: -1)

        Returns: None
        """
        from ..markers import knn_clustering

        from_assay, cell_key, feat_key = self._get_latest_keys(
            from_assay, cell_key, "I" if feat_key is None else feat_key
        )
        assay = self._get_assay(from_assay)

        if pseudotime_key is None:
            raise ValueError(
                "ERROR: Please provide a value for `pseudotime_key` parameter. This is the column in "
                "the cell attribute table that contains the pseudotime values."
            )
        if cluster_label is None:
            raise ValueError(
                "ERROR: Please provide a value for cluster_label. "
                "It will be used to create new column in feature attribute table. The module identity "
                "of each feature will be saved under this column name. If this column already exists "
                "then it will be overwritten."
            )

        df, feat_ids = assay.save_aggregated_ordering(
            cell_key=cell_key,
            feat_key=feat_key,
            ordering_key=pseudotime_key,
            min_exp=min_exp,
            window_size=window_size,
            chunk_size=chunk_size,
            smoothen=smoothen,
            z_scale=z_scale,
            batch_size=batch_size,
        )
        if ann_params is None:
            ann_params = {}
        clusts = knn_clustering(
            d_array=df,
            n_neighbours=n_neighbours,
            n_clusters=n_clusters,
            n_threads=self.nthreads,
            ann_params=ann_params,
        )
        temp = np.ones(assay.feats.N) * -1
        temp[feat_ids] = clusts
        assay.feats.insert(
            cluster_label, temp.astype(int), fill_value=-1, overwrite=True
        )
        location = f"aggregated_{cell_key}_{feat_key}_{pseudotime_key}"
        # What the modules were made from, for `plot_pseudotime_heatmap`
        set_attrs(
            assay.feats._get_array(cluster_label),
            {"aggregation": self._aggregation_record(assay, location)},
        )
        return None

    @staticmethod
    def _aggregation_record(assay: Assay, location: str) -> dict:
        """Returns what the aggregated values at `location` were calculated from."""
        attrs = assay.z[location].attrs
        return {
            "location": location,
            "hashes": attrs["hashes"],
            "params": attrs.get("params"),
        }

    @staticmethod
    def _stored_markers(assay: Assay, cell_key: str, group_key: str) -> zarr.Group:
        """Returns the markers that `run_marker_search` stored for the groups of `group_key` among the cells of `cell_key`.

        Raises:
            KeyError: If there are none.
            ValueError: If Scarf 0.22 or earlier stored them. It kept only the names and scores of the markers.
        """
        try:
            markers = assay.z["markers"][f"{cell_key}__{group_key}"]  # type: ignore
        except KeyError:
            raise KeyError(
                "ERROR: Couldn't find the location of markers. Please make sure that you have already called "
                "`run_marker_search` method with same value of `cell_key` and `group_key`"
            )
        # The search leaves the group of a group without markers empty
        if any(len(x) and "feature_index" not in x for _, x in group_members(markers)):
            raise ValueError(
                f"The markers of `{group_key}` for `{cell_key}` were stored by Scarf 0.22 or earlier, which kept only "
                f"their names and scores. Run `run_marker_search` again."
            )
        return markers

    def get_markers(
        self,
        from_assay: Optional[str] = None,
        cell_key: Optional[str] = None,
        group_key: Optional[str] = None,
        group_id: Optional[Union[str, int]] = None,
        min_score: float = 0.25,
        min_frac_exp: float = 0.2,
    ) -> pd.DataFrame:
        """Returns a table of markers features obtained through
        `run_marker_search` for a given group.

        The table has one row for each marker. The column `feature_name` holds the name of the marker, and
        `feature_index` its position in the feature metadata table. The index of the table only counts the rows.

        Args:
            from_assay: Name of assay to be used. If no value is provided then the default assay will be used.
            cell_key: To run the test on specific subset of cells, provide the name of a boolean column in
                        the cell metadata table.
            group_key: Required parameter. This has to be a column name from cell metadata table.
                       Usually this would be a column denoting cell clusters. Please use the same value as used
                       when ran `run_marker_search`
            group_id: This is one of the value in `group_key` column of cell metadata.
                      Results are returned for this group
            min_score: This value dictates how specific the feature value has to be in a group before it is
                       considered a marker for that group. The value has to be greater than 0 but less than or equal to
                       1 (Default value: 0.25)
            min_frac_exp: Minimum fraction of cells in a group that must have a non-zero value for a gene to be
                          considered a marker for that group.

        Returns:
            Pandas dataframe
        """

        if cell_key is None:
            cell_key = "I"
        if group_key is None:
            raise ValueError(
                "ERROR: Please provide a value for group_key. "
                "This should be same as used for `run_marker_search`"
            )
        assay = self._get_assay(from_assay)
        g = self._stored_markers(assay, cell_key, group_key)
        out_cols = [
            "feature_index",
            "score",
            "mean",
            "mean_rest",
            "frac_exp",
            "frac_exp_rest",
            "fold_change",
            "p_value",
        ]
        gids = sorted(set(assay.cells.fetch(group_key, key=cell_key)))
        if group_id is not None:
            gids = [group_id]

        dfs = []
        for gid in gids:
            name = member_name(str(gid), "group id")
            if name in g:
                cols = [g[name][x][:] for x in out_cols]  # type: ignore
                df = pd.DataFrame(
                    cols,
                    index=out_cols,
                ).T
                df["group_id"] = gid
                df["feature_name"] = assay.feats.fetch_all("names")[
                    df.feature_index.astype("int")
                ]
            else:
                logger.debug(f"No markers found for {gid} returning empty dataframe")
                df = pd.DataFrame([[] for _ in out_cols], index=out_cols).T
                df["group_id"] = []
                df["feature_name"] = []
            df = df[["group_id", "feature_name"] + out_cols]
            dfs.append(df)
        dfs = pd.concat(dfs)
        return dfs[
            (dfs.score >= min_score) & (dfs.frac_exp >= min_frac_exp)
        ].reset_index(drop=True)

    def export_markers_to_csv(
        self,
        from_assay: Optional[str] = None,
        cell_key: Optional[str] = None,
        group_key: Optional[str] = None,
        csv_filename: Optional[str] = None,
        min_score: float = 0.25,
        min_frac_exp: float = 0.2,
    ) -> None:
        """Export markers of each cluster/group to a CSV file where each column
        contains the marker names sorted by score (descending order, highest
        first). This function does not export the scores of markers as they can
        be obtained using `get_markers` function.

        Args:
            from_assay: Name of assay to be used. If no value is provided then the default assay will be used.
            cell_key: To run the test on specific subset of cells, provide the name of a boolean column in
                        the cell metadata table. By default, the cell key of the latest graph of the assay is used.
            group_key: Required parameter. This has to be a column name from cell metadata table.
                       Usually this would be a column denoting cell clusters. Please use the same value as used
                       when ran `run_marker_search`
            csv_filename: Required parameter. Name, with path, of CSV file where the marker table is to be saved.
            min_score: This value dictates how specific the feature value has to be in a group before it is
                       considered a marker for that group. The value has to be greater than 0 but less than or equal to
                       1 (Default value: 0.25)
            min_frac_exp: Minimum fraction of cells in a group that must have a non-zero value for a gene to be
                          considered a marker for that group.

        Returns:
        """
        # Not testing the values of from_assay and cell_key because they will be tested in `get_markers`
        if group_key is None:
            raise ValueError(
                "ERROR: Please provide a value for group_key. "
                "This should be same as used for `run_marker_search`"
            )
        if csv_filename is None:
            raise ValueError(
                "ERROR: Please provide a value for parameter `csv_filename`"
            )
        from_assay, cell_key, _ = self._get_latest_keys(from_assay, cell_key, "I")
        clusters = self.cells.fetch(group_key, key=cell_key)
        markers_table = {}
        for group_id in sorted(set(clusters)):
            m = self.get_markers(
                from_assay=from_assay,
                cell_key=cell_key,
                group_key=group_key,
                group_id=group_id,
                min_score=min_score,
                min_frac_exp=min_frac_exp,
            )
            if len(m) > 0:
                markers_table[group_id] = m["feature_name"].reset_index(drop=True)
            else:
                markers_table[group_id] = pd.Series([])
        pd.DataFrame(markers_table).fillna("").to_csv(csv_filename, index=False)
        return None

    def run_cell_cycle_scoring(
        self,
        from_assay: Optional[str] = None,
        cell_key: Optional[str] = None,
        s_genes: Optional[List[str]] = None,
        g2m_genes: Optional[List[str]] = None,
        n_bins: int = 50,
        rand_seed: int = 4466,
        s_score_label: str = "S_score",
        g2m_score_label: str = "G2M_score",
        phase_label: str = "cell_cycle_phase",
    ) -> None:
        """Computes S and G2M phase scores by taking into account the average
        expression of S and G2M phase genes respectively. Following steps are
        taken for each phase:

        - Average expression of all the genes in across `cell_key` cells is calculated
        - The log average expression is divided in `n_bins` bins
        - A control set of genes is identified by sampling genes from same expression bins where phase's genes are present.
        - The average expression of phase genes (Ep) and control genes (Ec) is calculated per cell.
        - A phase score is calculated as: Ep-Ec Cell cycle phase is assigned to each cell based on following rule set:
        - G1 phase: S score < -1 > G2M sore
        - S phase: S score > G2M score
        - G2M phase: G2M score > S score

        Args:
            from_assay: Name of assay to be used. If no value is provided then the default assay will be used.
            cell_key: Cell key. Should be same as the one that was used in the desired graph. (Default value: 'I')
            s_genes: A list of S phase genes. If not provided then Scarf loads pre-saved genes accessible at
                     `scarf.bio_data.s_phase_genes`
            g2m_genes: A list of G2M phase genes. If not provided then Scarf loads pre-saved genes accessible at
                     `scarf.bio_data.g2m_phase_genes`
            n_bins: Number of bins into which average expression of genes is divided.
            rand_seed: A random values to set seed while sampling cells from a cluster randomly. (Default value: 4466)
            s_score_label: A base label for saving the S phase scores into a cell metadata column
                           (Default value: 'S_score')
            g2m_score_label: A base label for saving the G2M phase scores into a cell metadata column
                           (Default value: 'G2M_score')
            phase_label: A base label for saving the inferred cell cycle phase into a cell metadata column
                           (Default value: 'cell_cycle_phase')

        Returns: None
        """
        if from_assay is None:
            from_assay = self._defaultAssay
        assay = self._get_assay(from_assay)
        if cell_key is None:
            cell_key = "I"
        if s_genes is None:
            from ..bio_data import s_phase_genes

            s_genes = list(s_phase_genes)
        if g2m_genes is None:
            from ..bio_data import g2m_phase_genes

            g2m_genes = list(g2m_phase_genes)
        control_size = min(len(s_genes), len(g2m_genes))

        s_score = assay.score_features(
            s_genes, cell_key, control_size, n_bins, rand_seed
        )
        s_score_label = self._col_renamer(from_assay, cell_key, s_score_label)
        self.cells.insert(s_score_label, s_score, key=cell_key, overwrite=True)

        g2m_score = assay.score_features(
            g2m_genes, cell_key, control_size, n_bins, rand_seed
        )
        g2m_score_label = self._col_renamer(from_assay, cell_key, g2m_score_label)
        self.cells.insert(g2m_score_label, g2m_score, key=cell_key, overwrite=True)

        phase = pd.Series(
            ["S" for _ in range(self.cells.fetch(cell_key, key=cell_key).sum())]
        )
        phase[g2m_score > s_score] = "G2M"
        phase[(g2m_score < 0) & (s_score < 0)] = "G1"
        phase_label = self._col_renamer(from_assay, cell_key, phase_label)
        self.cells.insert(
            phase_label, np.array(phase.values), key=cell_key, overwrite=True
        )

    def run_regulon_inference(
        self,
        from_assay: str | None = None,
        cell_key: str | None = None,
        feat_key: str | None = None,
        tfs: list[str] | None = None,
        rankings: str | list[str] | None = None,
        motif_table: str | pd.DataFrame | None = None,
        n_fits: int = 6,
        cells_per_fit: int = 1000,
        random_seed: int = 4466,
        label: str = "regulons",
        nthreads: int | None = None,
    ) -> None:
        """Finds regulons, which are transcription factors with the genes that they are predicted to regulate.

        The method follows SCENIC (Aibar et al. 2017, Nature Methods). The following steps are taken:

        - For each gene, the factors whose raw counts help to predict its counts are found with GRNBoost2 (Moerman et
          al. 2019, Bioinformatics). This is done `n_fits` times, each time on other randomly drawn cells.
        - In each of these networks, the targets of a factor are kept that a motif of the factor supports: the motif
          is enriched near the targets, and they are among the genes that it ranks highest.
        - Targets that a factor has in at least half of the networks, and in two or more unless there is only one,
          form its regulon. One network changes a lot with the cells that it is fitted on, and the targets that recur
          change much less.

        The calculations are done by CyteArc. `get_regulons` returns the regulons, and `add_gene_set_assay` scores
        their activity in each cell.

        The networks are stored below the assay. A run with the same label, cells, genes, factors and seed uses them
        again, also when an earlier run was stopped, when `n_fits` is larger, or with other motif files.

        Args:
            from_assay: Name of assay to be used. If no value is provided then the default assay will be used.
            cell_key: Cells to draw from. By default, the cell key of the latest graph of the assay is used.
            feat_key: Genes to find factors for, such as 'hvgs'. By default, the features of the latest graph of the
                      assay are used. Factors do not need to be among them.
            tfs: Required parameter. A list of the names of transcription factors. Those that at least 1% of the cells
                 have a count of are used.
            rankings: Required parameter. Path of a file that ranks the genes by each motif, in the format of the
                      cisTarget databases, or a list of such paths. It must be of the same species. Only genes that
                      each file ranks can become targets.
            motif_table: Required parameter. Path of the cisTarget table that assigns the motifs to factors, of the
                         same version as the rankings. Only its direct annotations are used, in which the source of a
                         motif names the factor itself. The others name factors with a similar motif, or orthologous
                         factors of another species, and let more regulons pass by chance. To use them too, provide
                         the table that `read_motif_annotations(path)` of `cytearc.regulons` returns instead. A table
                         of `motif_annotations` works as well.
            n_fits: Number of networks to fit. With 1, the regulons are those of a single network. (Default value: 6)
            cells_per_fit: Number of cells that each network is fitted on. If there are fewer than twice as many, each
                           of several networks takes half of the cells, so that the networks differ. A single network
                           takes all cells if there are fewer than `cells_per_fit`. (Default value: 1000)
            random_seed: Seeds the networks and the cells that are drawn for them. (Default value: 4466)
            label: Name that the networks and the regulons are stored under. The regulons of an earlier run with the
                   same name are replaced. (Default value: 'regulons')
            nthreads: Number of threads to use. (Default value: the number of threads of the DataStore)

        Returns:

        Raises:
            TypeError: If `tfs` is not a list, or if the assay is not an RNA assay.
            ValueError: If `tfs`, `rankings` or `motif_table` is not provided, or if one of them names other genes
                        than the assay, as those of another species do. If `n_fits` or `nthreads` is not an integer
                        of at least 1, `cells_per_fit` not one of at least 2, or `random_seed` not one of at least 0.
                        If there are too few cells, or no genes to find factors for. If the motif files name
                        different motifs, or CyteArc cannot use them. If no regulon is found.
            RuntimeError: If another run with the same `label` started meanwhile.
        """
        from ..regulons import (
            fit_networks,
            genes_to_fit,
            read_motif_files,
            recurring_targets,
            supported_targets,
        )

        if tfs is None or rankings is None or motif_table is None:
            raise ValueError(
                "ERROR: Please provide values for parameters `tfs`, `rankings` and `motif_table`"
            )
        if not isinstance(tfs, list):
            raise TypeError(
                f"`tfs` must be a list of names, not a {type(tfs).__name__}"
            )
        n_fits = integer_argument(n_fits, "n_fits", 1)
        cells_per_fit = integer_argument(cells_per_fit, "cells_per_fit", 2)
        random_seed = integer_argument(random_seed, "random_seed", 0)
        label = column_name(label, "label")
        nthreads = integer_argument(
            self.nthreads if nthreads is None else nthreads, "nthreads", 1
        )
        from_assay, cell_key, feat_key = self._get_latest_keys(
            from_assay, cell_key, feat_key
        )
        assay = self._get_assay(from_assay)
        if not isinstance(assay, RNAassay):
            raise TypeError(
                f"Regulons are found from the counts of genes, and {assay.name} is not an RNA assay"
            )
        if feat_key != "I":
            feat_key = f"{cell_key}__{feat_key}"
        cell_idx, feat_idx = assay._get_cell_feat_idx(cell_key, feat_key)
        n_cells = min(
            cells_per_fit, len(cell_idx) // 2 if n_fits > 1 else len(cell_idx)
        )
        if n_cells < 2:
            raise ValueError(
                f"Cell key '{cell_key}' selects {len(cell_idx)} cells, which are too few to fit {n_fits} networks"
            )
        genes = genes_to_fit(assay, cell_key, feat_idx, tfs)
        databases, motif_table, ranked, files = read_motif_files(
            rankings, motif_table, genes
        )
        # Drawn from both numbers, so that runs with neighbouring seeds have no network in common
        seeds = [
            int(np.random.SeedSequence([random_seed, i]).generate_state(1)[0])
            for i in range(n_fits)
        ]
        cells = [
            np.random.default_rng(x).choice(cell_idx, n_cells, replace=False)
            for x in seeds
        ]

        stored = assay.z.require_group("regulons").require_group(label)
        # Dropped first, so that a run that stops leaves no regulons of a former one
        delete_result(stored, "targets")
        # An older run that still uses these networks stops when it finds the name of another run
        set_attrs(stored, {"run": uuid.uuid4().hex})
        fit_networks(assay, stored, genes, cells, seeds, nthreads)
        networks = [
            supported_targets(
                assay, stored[f"fit_{i}"], databases, motif_table, ranked, nthreads
            )
            for i in tqdmbar(range(n_fits), desc="Looking for motifs")
        ]
        targets = recurring_targets(networks)
        with new_result(stored, "targets", {"n_fits": n_fits, **files}) as result:
            for name, values in targets.items():
                create_zarr_obj_array(result, name, values.to_numpy(), values.dtype)
        logger.info(
            f"Found {targets['source'].nunique()} regulons with {len(targets)} targets in {n_fits} networks of "
            f"{n_cells} cells"
        )

    def get_regulons(
        self, from_assay: str | None = None, label: str = "regulons"
    ) -> pd.DataFrame:
        """Returns the regulons that `run_regulon_inference` found.

        The table has one row for each target of a regulon. The column `source` holds the name of the regulon, such as
        'PAX5(+)' for the genes that increase with the factor in column `TF`, and `target` holds the name of the gene.
        `weight` tells how much the factor helps to predict the gene, and `votes` how many networks have the target.
        The targets of a regulon are sorted by their weight. A factor can be a target of its own regulon. It has the
        weight 1 there, which is not a prediction.

        Args:
            from_assay: Name of assay to be used. If no value is provided then the default assay will be used.
            label: Name that the regulons were stored under. (Default value: 'regulons')

        Returns:
            Pandas dataframe

        Raises:
            KeyError: If no regulons are stored under `label`.
        """
        assay = self._get_assay(from_assay)
        networks: Any = assay.z.get(f"regulons/{label}")
        stored = find_result(networks, "targets")
        if stored is None:
            raise KeyError(
                f"ERROR: {assay.name} has no regulons '{label}'. Please make sure that `run_regulon_inference` has "
                f"finished with the same value of `label`"
            )
        columns = ("source", "TF", "target", "weight", "votes")
        return pd.DataFrame({x: stored[x][:] for x in columns})

    def add_receptors(
        self,
        paths: str | os.PathLike | list | None = None,
        barcode_prefix: str | list | None = None,
        barcode_suffix: str | list | None = None,
        barcode_pattern: str | list | None = None,
        productive_only: bool = True,
        overwrite: bool = False,
    ) -> None:
        """Adds the T and B cell receptor chains of the cells, from the contigs of V(D)J libraries.

        A V(D)J library, such as 10x Genomics Chromium Single Cell Immune Profiling, assembles the receptor transcripts
        of each cell into contigs, one for each chain. CyteArc reads Cell Ranger's contig annotations, such as
        `filtered_contig_annotations.csv`, and AIRR Rearrangement files with a `cell_id` field, such as Cell Ranger's
        `airr_rearrangement.tsv`. It joins each contig to the cell that its barcode names, and ranks the chains of
        each cell as scirpy does (Sturm et al. 2020, Bioinformatics). A contig counts as a chain when it is
        productive, unless `productive_only` is False, and has a locus and a junction. The first two chains of each
        arm fill the slots `VJ_1`, `VJ_2`, `VDJ_1` and `VDJ_2` of the cell: the VJ arm holds alpha, gamma, kappa and
        lambda chains, and the VDJ arm beta, delta and heavy chains.

        The cell metadata table gets the columns `receptor_type` ('TCR', 'BCR', 'ambiguous', 'multichain' or 'no IR'
        for a cell without a chain), `receptor_subtype`, such as 'TRA+TRB', and `chain_pairing`, such as
        'single pair' or 'orphan VDJ'. `get_receptors` returns the chains of each cell, and `run_clonotypes` groups
        the cells into clonotypes. `SubsetZarr` copies the receptors of the cells that it keeps.

        The ID of a cell is its barcode with `barcode_prefix` before it and `barcode_suffix` after it. `DatasetMerge`
        names the cells of each sample with the name of the sample and two underscores before the barcode, such as
        `sample1__AAACCTGAGCGATAGC-1`, so pass the files of each sample with its own prefix. Barcodes that name no
        cell are counted in a warning, with examples.

        Args:
            paths: Required parameter. Path of a contig file, plain or gzip-compressed, or a list of paths. Pass the
                   TCR and BCR files of a library together, so that a cell with both kinds of chain is found.
            barcode_prefix: Text before each barcode in the cell IDs, such as `sample1__`: one for all files, or one
                            for each file. (Default value: None)
            barcode_suffix: Text after each barcode in the cell IDs: one for all files, or one for each file.
                            (Default value: None)
            barcode_pattern: A regular expression whose group named `barcode` is the part of each barcode that names
                             the cell, such as r'^(?P<barcode>[ACGT]{16})' for cell IDs without Cell Ranger's '-1'.
                             One for all files, or one for each file. (Default value: None)
            productive_only: Whether only productive contigs count as chains. (Default value: True)
            overwrite: Whether receptors that the store holds, and the clonotypes made from them, are replaced. The
                       receptors of an import that stopped are replaced without it. (Default value: False)

        Returns:

        Raises:
            ValueError: If `paths` is not provided, if the store is open only for reading, or if it holds receptors,
                        or cell columns of their names, and `overwrite` is False. If the files hold no contig, if no
                        barcode of theirs names a cell, or if none of their contigs counts as a chain of a cell. If
                        CyteArc refuses the files, as when a file is neither format, lacks a needed column or repeats
                        a contig ID.
            FileNotFoundError: If a file does not exist.
            MemoryError: If CyteArc finds that reading the files would not fit its memory budget: 75% of the
                         machine's memory or of the container's limit, or the size that the environment variable
                         CYTEARC_MEM_BUDGET sets, such as '16G'.
        """
        from cytearc.readers import read_receptors

        from ..receptors import GROUP, LABELS, write_receptors

        if paths is None:
            raise ValueError("ERROR: Please provide a value for parameter `paths`")
        if self.zw.read_only:
            raise ValueError(
                "ERROR: The store is open only for reading. Open it with mode 'r+' to add receptors"
            )
        listed = [paths] if isinstance(paths, (str, os.PathLike)) else list(paths)
        # The receptors of an import that stopped are replaced without `overwrite`
        former: Any = self.zw.get(GROUP)
        finished = find_result(self.zw, GROUP)
        taken = [x for x in LABELS if x in self.cells.columns]
        if (finished is not None or taken) and not overwrite:
            held = (
                f"the receptors of {', '.join(finished.attrs.get('paths', []))}"
                if finished is not None
                else f"the cell columns {', '.join(taken)}"
            )
            raise ValueError(
                f"ERROR: The store holds {held}. Pass the TCR and BCR files of a library in one call, or set "
                f"`overwrite` to True to replace them"
            )
        ids = self.cells.fetch_all("ids")
        with cytearc_output():
            receptors = read_receptors(
                listed,
                ids,
                barcode_prefix=barcode_prefix,
                barcode_suffix=barcode_suffix,
                barcode_pattern=barcode_pattern,
                productive_only=productive_only,
            )
        counts = receptors.diagnostics
        if counts["fileBarcodes"] == 0:
            raise ValueError(
                "ERROR: The files hold no contig. Please pass the contig files of a V(D)J library, such as Cell "
                "Ranger's filtered_contig_annotations.csv"
            )
        if counts["unmatchedBarcodes"] == counts["fileBarcodes"]:
            examples = ", ".join(counts["unmatchedBarcodeExamples"][:2])
            raise ValueError(
                f"ERROR: No barcode of the files names a cell of the store. The files have barcodes such as "
                f"{examples}, and the store has cells such as {', '.join(ids[:2])}. Please pass the "
                f"`barcode_prefix`, `barcode_suffix` or `barcode_pattern` that makes the barcodes into cell IDs"
            )
        if counts["cellsWithChain"] == 0:
            raise ValueError(
                "ERROR: No contig of the files counts as a chain of a cell of the store. A contig counts as a chain "
                "when its locus is a T or B cell receptor locus, it has a junction amino-acid sequence, it is not "
                "flagged False in `is_cell` or `high_confidence`, and it is productive or `productive_only` is False"
            )
        # The store changes only once the files are read. Clonotypes of the former receptors are dropped first.
        for name in [
            *LABELS,
            *(former.attrs.get("clonotype_columns", []) if former is not None else []),
        ]:
            if name in self.cells.columns:
                self.cells.drop(name)
        write_receptors(
            self.zw,
            receptors.cells,
            {
                "files": receptors.sources,
                "productive_only": productive_only,
                "cells": digest(ids),
            },
            {
                "paths": [os.fspath(x) for x in listed],
                "diagnostics": receptors.diagnostics,
            },
        )
        for name in LABELS:
            self.cells.insert(
                name, receptors.cells[name].astype(str).to_numpy(), overwrite=True
            )
        types = receptors.cells["receptor_type"].value_counts()
        logger.info(
            f"Added the receptors of {len(ids) - types.get('no IR', 0)} of {len(ids)} cells: "
            + ", ".join(
                f"{n} {name}" for name, n in types.items() if n and name != "no IR"
            )
        )

    def run_clonotypes(
        self,
        cell_key: str = "I",
        within: str | list[str] | None = None,
        sequence: str = "nt",
        receptor_arms: str = "all",
        dual_ir: str = "any",
        same_v_gene: bool = False,
        same_j_gene: bool = False,
        metric: str = "identity",
        max_distance: int | None = None,
        label: str = "clonotype",
    ) -> None:
        """Groups the cells that share their receptor into clonotypes.

        The cells of a clone descend from one T or B cell and keep its receptor. CyteArc defines clonotypes as
        scirpy's `define_clonotypes` does (Sturm et al. 2020, Bioinformatics): two cells share a clonotype when the
        junctions of their chains are identical, under rules for which arms and chains must agree, and clonotypes are
        the connected groups that these links form. With a distance `metric`, chains link when their junctions differ
        by at most `max_distance`, and the groups are clonotype clusters, such as the B cells of one clone despite
        somatic mutations. Cells of different receptor types never share a clonotype, and neither do cells with
        different labels in the `within` columns, such as two donors with the same receptor.

        Clonotypes are numbered by size, so 'clonotype_1' is the largest. The cell metadata column `<label>` holds the
        clonotype of each cell, empty for a cell without one, and `<label>_size` the number of cells of its clonotype,
        NaN for a cell without one. Their names start with `<cell_key>_` when `cell_key` is not 'I'. Only the cells of
        `cell_key` get a clonotype, so define clonotypes after filtering cells. A new import of receptors drops these
        columns.

        Args:
            cell_key: The cells to group. (Default value: 'I')
            within: A cell metadata column, or a list of them, whose labels keep clonotypes apart, such as the sample
                    of each cell of a store that `DatasetMerge` made. (Default value: None)
            sequence: 'nt' to compare the nucleotides of the junctions, or 'aa' to compare their amino acids.
                      (Default value: 'nt')
            receptor_arms: The arms that must agree: 'all' (both arms when both cells have both, else the one arm
                           that each has), 'any' (one arm is enough), 'VJ' or 'VDJ'. (Default value: 'all')
            dual_ir: The chains of an arm that must agree: 'any' (one chain of each cell), 'all' (every chain, so both
                     cells need as many) or 'primary_only' (the first chains alone). (Default value: 'any')
            same_v_gene: Whether matched chains must share their V gene too. (Default value: False)
            same_j_gene: Whether matched chains must share their J gene too. (Default value: False)
            metric: 'identity', or a distance between junctions: 'hamming' (substitutions between junctions of one
                    length), 'normalized_hamming' (substitutions as a percentage of the length) or 'levenshtein'
                    (substitutions, insertions and deletions). (Default value: 'identity')
            max_distance: The largest distance of linked chains for a distance `metric`, such as 1 or 2 edits or 15
                          percent. (Default value: None)
            label: The name of the column of the clonotypes. It must not hold a slash. (Default value: 'clonotype')

        Returns:

        Raises:
            KeyError: If the store holds no receptors, or a `within` column does not exist.
            RuntimeError: If the import of the receptors stopped before it finished.
            ValueError: If the store is open only for reading, or the receptors were stored for other cells than it
                        holds now. If CyteArc refuses the settings, as a distance `metric` without `max_distance`, or
                        a `within` column without a label for a cell with a receptor.
            MemoryError: If CyteArc finds that the clonotype clusters would not fit in memory.
        """
        from cytearc.repertoire import compute_clonotypes

        from ..receptors import note_clonotype_columns, receptor_table, stored_receptors

        if self.zw.read_only:
            raise ValueError(
                "ERROR: The store is open only for reading. Open it with mode 'r+' to define clonotypes"
            )
        label = column_name(label, "label")
        ids = self.cells.fetch_all("ids")
        group = stored_receptors(self.zw, ids)
        table = receptor_table(group, self.cells.active_index(cell_key), ids)
        columns = [within] if isinstance(within, str) else list(within or [])
        labels = (
            pd.DataFrame(
                {x: self.cells.fetch(x, key=cell_key) for x in columns},
                index=table.index,
            )
            if columns
            else None
        )
        with cytearc_output():
            clonotypes = compute_clonotypes(
                table,
                within=labels,
                sequence=sequence,
                receptor_arms=receptor_arms,
                dual_ir=dual_ir,
                same_v_gene=same_v_gene,
                same_j_gene=same_j_gene,
                metric=metric,
                max_distance=max_distance,
            )
        name = label if cell_key == "I" else f"{cell_key}_{label}"
        names = [name, f"{name}_size"]
        # Dropped and recorded first, so that a run that stops leaves neither half of a former result nor a column
        # that a new import would not know to drop
        for column in names:
            if column in self.cells.columns:
                self.cells.drop(column)
        note_clonotype_columns(group, names)
        found = clonotypes.cells
        has = found["clonotype"].notna().to_numpy()
        values = np.where(has, found["clonotype"].astype(object).to_numpy(), "").astype(
            str
        )
        sizes = np.where(
            has, found["clone_size"].to_numpy(dtype=np.float64, na_value=np.nan), np.nan
        )
        self.cells.insert(names[0], values, key=cell_key, fill_value="", overwrite=True)
        self.cells.insert(names[1], sizes, key=cell_key, overwrite=True)
        n_clonotypes = len(np.unique(values[has]))
        logger.info(
            f"Defined {n_clonotypes} clonotypes of {int(has.sum())} of the {len(values)} cells of cell key "
            f"'{cell_key}'; the largest holds {int(np.nanmax(sizes, initial=0))} cells"
        )

    def get_receptors(self, cell_key: str = "I") -> pd.DataFrame:
        """Returns the T and B cell receptor chains of each cell, which `add_receptors` stored.

        The table has one row for each cell of `cell_key`, indexed by the cell IDs. Its columns are those of CyteArc's
        table of the cells: `receptor_type`, `receptor_subtype` and `chain_pairing`, the counts of chains and contigs
        of each cell, and the fields of each slot, such as `VDJ_1_junction_aa`. The slots `VJ_1` and `VJ_2` hold the
        first two chains of the VJ arm (TRA, TRG, IGK or IGL) and `VDJ_1` and `VDJ_2` those of the VDJ arm (TRB, TRD or
        IGH). Text is categorical, and text and counts are missing where a slot is empty. The table is the one that
        `read_receptors` of CyteArc reads from the files, and CyteArc's functions, such as `compute_gene_usage` of
        `cytearc.repertoire`, take it.

        Args:
            cell_key: The cells to return. (Default value: 'I')

        Returns:
            Pandas dataframe

        Raises:
            KeyError: If the store holds no receptors.
            RuntimeError: If an import stopped before it finished.
            ValueError: If the receptors were stored for other cells than the store holds now.
        """
        from ..receptors import receptor_table, stored_receptors

        ids = self.cells.fetch_all("ids")
        group = stored_receptors(self.zw, ids)
        return receptor_table(group, self.cells.active_index(cell_key), ids)

    def _drop_totals(self, assay_label: str) -> None:
        """Drops the cell columns that `_ini_cell_props` fills, so that it calculates them for a replaced assay."""
        for suffix in ("nCounts", "nFeatures", "percentMito", "percentRibo"):
            if f"{assay_label}_{suffix}" in self.cells.columns:
                self.cells.drop(f"{assay_label}_{suffix}")

    def _writable_assay_label(
        self,
        assay_label: Any,
        source: Assay,
        made_here: Callable[[Any], bool],
        kind: str,
    ) -> str:
        """Returns `assay_label` as the name of an assay that a method may write.

        An assay that the method made before, or that an interrupted run left unlisted, is replaced. A deletion that
        an interrupted run left unfinished is finished first.

        Args:
            assay_label: The name of the new assay.
            source: The assay that the new one is made from, which it must not replace.
            made_here: Tells from the group of an assay whether the method made it.
            kind: The kind of the new assay, for the error.

        Raises:
            ValueError: If the store is open only for reading, or `assay_label` names something else in it.
        """
        from ..writers import refuse_taken_name

        assay_label = column_name(assay_label, "assay_label")
        if self.zw.read_only:
            raise ValueError(
                "ERROR: The store is open only for reading. Open it with mode 'r+' to add an assay"
            )
        if assay_label in (self.zw.attrs.get("deleting") or []):
            # A run that replaced this assay was stopped while it deleted the former one
            delete_result(self.zw, assay_label)
        if assay_label in self.zw:
            former: Any = self.zw[assay_label]
            # `is_assay` is False when an interrupted run left it
            replaceable = former.attrs.get("is_assay") is False or made_here(former)
            if not replaceable or assay_label == source.name:
                raise ValueError(
                    f"ERROR: `{assay_label}` already exists, and the {kind} assay would replace it. "
                    f"Please choose another `assay_label`"
                )
        refuse_taken_name(self.z, assay_label, self.workspace)
        return assay_label

    def add_grouped_assay(
        self,
        from_assay: Optional[str] = None,
        group_key: Optional[str] = None,
        assay_label: Optional[str] = None,
        exclude_values: Optional[list] = None,
    ) -> None:
        """Add a new assay to the DataStore by grouping together multiple
        features and taking their means. This method requires that the features
        are already assigned a group/cluster identity. The new assay will have
        all the cells but only features that marked by 'feat_key' and contain a
        group identity not present in `exclude_values`.

        Args:
            from_assay: Name of assay to be used. If no value is provided then the default assay will be used.
            group_key: This is mandatory parameter. Name of the column in feature metadata table to be used for
                       grouping features.
            assay_label: This is mandatory parameter. A name for the new assay. An assay that this method added under
                         the same name is replaced.
            exclude_values: These groups/clusters will be ignored and not added to new assay. By default, it is set to
                            [-1], this means that all the features that have the group identity of -1 are not used.

        Returns: None
        """

        from ..writers import create_zarr_count_assay

        if assay_label is None:
            raise ValueError(
                "ERROR: Please provide a value for `assay_label`. "
                "It will be used to create a new assay"
            )
        if group_key is None:
            raise ValueError(
                "ERROR: Please provide a value for `group_key`. "
                "This should be name of the column in the feature attribute table that contains the group/cluster "
                "identity of each feature."
            )

        assay = self._get_assay(from_assay)
        # The ids of a grouped assay's features tell it from the others. They are read from the store, as another
        # DataStore object can have added it.
        assay_label = self._writable_assay_label(
            assay_label,
            assay,
            lambda x: bool(x.attrs.get("is_assay"))
            and all(str(i).startswith("group_") for i in x["featureData/ids"][:]),
            "grouped",
        )
        groups = assay.feats.fetch_all(group_key)
        if exclude_values is None:
            exclude_values = [-1]
        group_set = sorted(set(groups).difference(exclude_values))

        module_ids = [f"group_{x}" for x in group_set]
        # No method of this session may read an assay that is being replaced
        vars(self).pop(assay_label, None)
        self._drop_totals(assay_label)
        g = create_zarr_count_assay(
            z=self.z,
            assay_name=assay_label,
            workspace=self.workspace,
            chunk_size=assay.rawData.chunksize,  # type: ignore
            n_cells=assay.cells.N,
            feat_ids=module_ids,
            feat_names=module_ids,
            dtype="float",
            is_assay=False,
        )

        cell_idx = np.array(list(range(assay.cells.N)))
        for n, i in tqdmbar(
            enumerate(group_set), desc="Writing to Zarr", total=len(group_set)
        ):
            feat_idx = np.where(groups == i)[0]
            temp = np.zeros(assay.cells.N)
            temp[cell_idx] = (
                assay.normed(cell_idx=cell_idx, feat_idx=feat_idx)
                .mean(axis=1)
                .compute()
            )
            g[:, n] = temp
        set_attrs(self.zw[assay_label], {"is_assay": True})

        self._load_assays(min_cells=0, custom_assay_types={assay_label: "Assay"})
        self._ini_cell_props(min_features=0, mito_pattern="", ribo_pattern="")

    def add_melded_assay(
        self,
        from_assay: Optional[str] = None,
        external_bed_fn: Optional[str] = None,
        assay_label: Optional[str] = None,
        peaks_col: str = "ids",
        scalar_coeff: float = 1e5,
        renormalization: bool = True,
        assay_type: str = "Assay",
    ) -> None:
        """This method performs "assay melding" and can be only be used for
        assay's wherein features have genomic coordinates. In the process of
        melding the input genomic coordinates from `external_bed_fn` are
        intersected with the assay's features. Based on this intersection a
        mapping is created wherein each coordinate interval maps to one or more
        feature coordinates from the assay.

        This method has been designed for snATAC-Seq data and can be used to quantify accessibility of specific
        genomic loci such as gene bodies, promoters, enhancers, motifs, etc.

        Args:
            from_assay: Name of assay to be used. If no value is provided then the default assay will be used.
            external_bed_fn: This is mandatory parameter. This file should be a BED format file with at least five
                             columns containing: chromosome, start position, end position, feature id and feature name.
                             Coordinates should be in half open format. That means that actual end position is -1
            assay_label: This is mandatory parameter. A name for the new assay. An assay that this method added under
                         the same name is replaced, unless Scarf 0.36.0 or earlier made it.
            peaks_col: The column in feature metadata table that contains the genomic coordinate information of each
                       feature. The genomic coordinates are represented as strings in this format: chr:start-end
                       (Default value: 'ids')
            scalar_coeff: An arbitrary scalar multiplier. Only used when renormalization is True (Default value: 1e5)
            renormalization: Whether to rescale the sum of feature values for each cell to `scalar_coeff`
                         (Default value: True)
            assay_type: The new assay (melded assay) is saved as this type. This can be any type of Assay class from
                        `assay` module. Please provide string representation of class. By default, the assay is assigned
                        a generic class and has a dummy normalization function (Default value: 'Assay')

        Returns:
            None
        """

        from ..meld_assay import coordinate_melding

        if assay_label is None:
            raise ValueError(
                "ERROR: Please provide a value for `assay_label`. "
                "It will be used to create a new assay"
            )
        if external_bed_fn is None:
            raise ValueError(
                "ERROR: Please provide a value for `feature_bed_fn`. "
                "This should be a BED format file with atleast 5 columns."
            )

        assay = self._get_assay(from_assay)
        assay_label = self._writable_assay_label(
            assay_label, assay, lambda x: "melded_from" in x.attrs, "melded"
        )
        feature_bed = pd.read_csv(external_bed_fn, header=None, sep="\t").sort_values(
            by=[0, 1]  # type: ignore
        )

        peaks_coords = assay.feats.fetch_all(peaks_col)
        for n, i in enumerate(peaks_coords):
            error_msg = (
                f"ERROR: Coordinate format check failed for element: {i} (position {n}). The format should "
                f"be chr:start-end. Please note the colon and hyphen position"
            )
            if len(i.split(":")) != 2:
                raise ValueError(error_msg)
            if len(i.split(":")[1].split("-")) != 2:
                raise ValueError(error_msg)

        # No method of this session may read an assay that is being replaced
        vars(self).pop(assay_label, None)
        self._drop_totals(assay_label)
        coordinate_melding(
            assay,
            workspace=self.workspace,
            feature_bed=feature_bed,
            new_assay_name=assay_label,
            peaks_col=peaks_col,
            scalar_coeff=scalar_coeff,
            renormalization=renormalization,
        )

        self._load_assays(min_cells=10, custom_assay_types={assay_label: assay_type})
        self._ini_cell_props(min_features=0, mito_pattern=None, ribo_pattern=None)

    def add_gene_set_assay(
        self,
        from_assay: str | None = None,
        gene_sets: pd.DataFrame | None = None,
        assay_label: str | None = None,
        min_targets: int = 5,
        random_seed: int = 4466,
    ) -> None:
        """Add a new assay that holds the activity of gene sets, such as regulons, in each cell.

        The activity is an AUCell score (Aibar et al. 2017, Nature Methods). The valid genes of a cell are ranked by
        their raw counts, and the score tells how many genes of the set are among the first 5%, and how early they
        come. It is 0 if none of them is, and 1 if they come before all other genes. The calculation is done by
        `compute_aucell` of CyteArc.

        The new assay has all the cells and one feature for each gene set. Methods such as `run_marker_search`,
        `plot_layout` and `make_graph` use it when its name is given as `from_assay`. Its group `gene_sets` in the Zarr
        file keeps the gene sets and the settings that the scores were made with.

        Args:
            from_assay: Name of assay to be used. If no value is provided then the default assay will be used.
            gene_sets: Required parameter. A table with one row for each gene of each set, as `get_regulons` returns
                       it. The column `source` holds the name of the set and the column `target` the name of the gene.
                       A gene is found by its name, or by a name that differs only in upper and lower case if no valid
                       gene has its name. A gene whose name several valid genes have is left out.
            assay_label: Required parameter. A name for the new assay. An assay that this method added under the same
                         name is replaced.
            min_targets: Gene sets with fewer valid genes than this in the assay are left out. (Default value: 5)
            random_seed: Seeds the order in which genes with equal counts are ranked, which is the same in all cells.
                         (Default value: 4466)

        Returns:

        Raises:
            ValueError: If `gene_sets` or `assay_label` is not provided, or if `gene_sets` is not such a table, repeats
                        a gene within a set, or has no set with enough valid genes. If `assay_label` is the name of
                        something else in the Zarr file. If `min_targets` is not an integer of at least 1, or
                        `random_seed` not one of at least 0. If the Zarr file is open only for reading.
        """
        from cytearc.regulons import compute_aucell

        from ..regulons import examples
        from ..writers import create_zarr_count_assay

        columns = ["source", "target"]
        if not isinstance(gene_sets, pd.DataFrame) or set(columns) - set(gene_sets):
            raise ValueError(
                "ERROR: Please provide a table with the columns `source` and `target` for parameter `gene_sets`"
            )
        if assay_label is None:
            raise ValueError(
                "ERROR: Please provide a value for parameter `assay_label`"
            )
        # Checked here, so that the errors name these parameters rather than those of CyteArc
        min_targets = integer_argument(min_targets, "min_targets", 1)
        random_seed = integer_argument(random_seed, "random_seed", 0)
        assay = self._get_assay(from_assay)
        assay_label = self._writable_assay_label(
            assay_label, assay, lambda x: "gene_sets" in x, "gene set"
        )

        feat_idx = assay.feats.active_index("I")
        names = pd.Series(assay.feats.fetch_all("names")[feat_idx]).astype(str)
        gene_sets = gene_sets[columns]
        sources, targets = (gene_sets[x].astype(str).str.strip() for x in columns)
        # CyteArc finds a gene by its name, or in another case if no gene has it. A name that fits several is left out.
        n_matches = targets.map(names.value_counts()).fillna(
            targets.str.upper().map(names.str.upper().value_counts())
        )
        sizes = (n_matches == 1).groupby(sources).agg(["sum", "size"])
        scored = sizes[sizes["sum"] >= min_targets]
        if scored.empty:
            raise ValueError(
                f"ERROR: No gene set has {min_targets} valid genes in {assay.name}, the least that `min_targets` "
                f"allows. The sets have genes such as {examples(targets)}, and {assay.name} has {examples(names)}"
            )
        few = scored[2 * scored["sum"] < scored["size"]]
        if len(few):
            shown = [f"'{x}' ({n} of {size})" for x, n, size in few.itertuples()]
            logger.warning(
                f"{len(few)} of the {len(sizes)} gene sets have less than half of their genes in {assay.name}, such "
                f"as {', '.join(shown[:5])}"
            )

        n_up = max(2, int(np.ceil(0.05 * len(feat_idx))))
        n_cells, chunk_size = assay.cells.N, assay.rawData.chunksize
        blocks = (
            controlled_compute(
                assay.rawData[i : i + chunk_size[0], :][:, feat_idx], self.nthreads
            )
            for i in tqdmbar(range(0, n_cells, chunk_size[0]), desc="Scoring gene sets")
        )
        n_blocks = max(1, SCORES_PER_TABLE // (len(scored) * chunk_size[0]))
        for start in range(0, n_cells, n_blocks * chunk_size[0]):
            # CyteArc tells the same about the names of the genes for each table
            with cytearc_output(quiet=start > 0):
                scores = compute_aucell(
                    islice(blocks, n_blocks),
                    gene_names=names,
                    net=gene_sets,
                    tmin=min_targets,
                    n_up=n_up,
                    tie_seed=random_seed,
                    nthreads=self.nthreads,
                )
            if start == 0:
                if assay_label in self.zw:
                    # No method of this session may read an assay that is being replaced
                    vars(self).pop(assay_label, None)
                self._drop_totals(assay_label)
                stored = create_zarr_count_assay(
                    z=self.z,
                    assay_name=assay_label,
                    workspace=self.workspace,
                    chunk_size=chunk_size,  # type: ignore
                    n_cells=n_cells,
                    feat_ids=scores.columns,
                    feat_names=scores.columns,
                    dtype="float32",
                    is_assay=False,
                )
                record = self.zw.create_group(f"{assay_label}/gene_sets")
                for column in columns:
                    create_zarr_obj_array(record, column, gene_sets[column].to_numpy())
                set_attrs(
                    record,
                    {
                        "from_assay": assay.name,
                        "min_targets": min_targets,
                        "n_up": n_up,
                        "random_seed": random_seed,
                    },
                )
            stored[start : start + len(scores)] = scores.to_numpy()
            # Freed before the next table is calculated
            del scores
        set_attrs(self.zw[assay_label], {"is_assay": True})
        if len(scored) < len(sizes):
            logger.info(
                f"{len(sizes) - len(scored)} of the {len(sizes)} gene sets have fewer than {min_targets} valid genes "
                f"in {assay.name} and are left out"
            )

        self._load_assays(min_cells=0, custom_assay_types={assay_label: "Assay"})
        self._ini_cell_props(min_features=0, mito_pattern="", ribo_pattern="")

    def make_bulk(
        self,
        from_assay: Optional[str] = None,
        cell_key: str = "I",
        group_key: Optional[str] = None,
        secondary_group_key: Optional[str] = None,
        aggr_type: Literal["mean", "sum"] = "mean",
        return_fraction: bool = False,
        feature_label: Literal["index", "id", "name"] = "index",
        remove_empty_features: bool = True,
        pseudo_reps: int = 1,
        null_vals: Optional[list] = None,
        secondary_null_vals: Optional[list] = None,
        random_seed: int = 4466,
    ) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame]]:
        """Merge data from cells to create a bulk profile.

        Args:
            from_assay: Name of assay to be used. If no value is provided then the default assay will be used.
            cell_key: Name of the column in cell metadata table to be used for selecting cells.
            group_key: Name of the column in cell metadata table to be used for grouping cells.
            secondary_group_key: Name of the column in cell metadata table to be used for sub-grouping cells.
            aggr_type: Type of aggregation to be used. Can be either 'mean' or 'sum'. (Default value: 'mean')
            return_fraction: Return the fraction of cells expressing a gene in each group. (Default value: False)
            feature_label: The column in feature metadata table to use as row labels. (Default value: 'index')
            pseudo_reps: Within each group, cells will randomly be split into `pseudo_reps` partitions. Each partition
                         is considered a pseudo-replicate. (Default value: 3)
            remove_empty_features: Remove features that are not expressed in any cell. (Default value: True)
            null_vals: Values to be considered as missing values in the `group_key` column. These values will be skipped.
            secondary_null_vals: Values to be considered as missing values in the `secondary_group_key` column.
                                 These values will be skipped.
            random_seed: A random values to set seed while creating `pseudo_reps` partitions cells randomly.

        Returns:
            A pandas dataframe containing the bulk profile. If `return_fraction` is True, then a tuple of two dataframes
            is returned. The second dataframe contains the fraction of cells expressing each feature in each group.
        """

        def make_reps(v, n_reps: int, seed: int) -> List[np.ndarray]:
            v = list(v)
            random_state = np.random.RandomState(seed)
            shuffled_idx = random_state.choice(v, len(v), replace=False)
            rep_idx = np.array_split(shuffled_idx, n_reps)
            return [np.array(sorted(x)) for x in rep_idx]

        if pseudo_reps < 1:
            pseudo_reps = 1
        if null_vals is None:
            null_vals = []
        if secondary_null_vals is None:
            secondary_null_vals = []
        if group_key is None:
            raise ValueError("ERROR: Please provide a value for `group_key` parameter")
        else:
            groups = self.cells.fetch_all(group_key)
            groups_set = sorted(set(self.cells.fetch(group_key, key=cell_key)))
        if secondary_group_key is None:
            sec_groups = [None]
            sec_groups_set = [None]
        else:
            sec_groups = self.cells.fetch_all(secondary_group_key)
            sec_groups_set = sorted(
                set(self.cells.fetch(secondary_group_key, key=cell_key))
            )

        assay = self._get_assay(from_assay)

        vals = {}
        fracs = {}
        all_feat_idx = np.arange(assay.feats.N)
        for g in tqdmbar(groups_set):
            if g in null_vals:
                continue
            for sg in sec_groups_set:  # type: ignore
                if sg in secondary_null_vals:
                    continue
                if sg is None and len(sec_groups) == 1:
                    g_idx = np.where(groups == g)[0]
                else:
                    g_idx = np.where((groups == g) & (sec_groups == sg))[0]
                rep_indices = make_reps(g_idx, pseudo_reps, random_seed)
                for n, idx in enumerate(rep_indices):
                    if sg is None and len(sec_groups) == 1:
                        col_name = f"{g}"
                    else:
                        col_name = f"{g}_{sg}"
                    if pseudo_reps > 1:
                        col_name += f"_Rep{n + 1}"
                    if len(idx) == 0:
                        vals[col_name] = np.zeros(assay.feats.N)
                        continue
                    if aggr_type == "sum":
                        vals[col_name] = controlled_compute(
                            assay.rawData[idx].sum(axis=0), self.nthreads
                        )
                    elif aggr_type == "mean":
                        vals[col_name] = controlled_compute(
                            assay.normed(cell_idx=idx, feat_idx=all_feat_idx).mean(
                                axis=0
                            ),
                            self.nthreads,
                        )
                    else:
                        raise ValueError(
                            "ERROR: `aggr_type` can only be either 'sum' or 'mean'"
                        )
                    if return_fraction:
                        fracs[col_name] = (
                            (assay.rawData[idx] > 0).mean(axis=0).compute()
                        )

        vals = pd.DataFrame(vals).fillna(0)

        empty_idx = None
        if remove_empty_features:
            empty_idx = vals.sum(axis=1) != 0
            vals = vals.loc[empty_idx]

        if feature_label == "id":
            vals.set_index(
                pd.Series(assay.feats.fetch_all("ids")).reindex(vals.index).values,
                inplace=True,
                drop=True,
            )
        elif feature_label == "name":
            vals.set_index(
                pd.Series(assay.feats.fetch_all("names")).reindex(vals.index).values,
                inplace=True,
                drop=True,
            )

        if return_fraction:
            fracs = pd.DataFrame(fracs).fillna(0)
            if empty_idx is not None:
                fracs = fracs[empty_idx]
            fracs.set_index(vals.index, inplace=True, drop=True)
            return vals, fracs
        else:
            return vals

    def to_anndata(
        self,
        from_assay: Optional[str] = None,
        cell_key: Optional[str] = None,
        layers: Optional[dict] = None,
    ):
        """Writes an assay of the Zarr hierarchy to AnnData file format.

        Args:
            from_assay: Name of assay to be used. If no value is provided then the default assay will be used.
            cell_key: Name of column from cell metadata that has boolean values. This is used to subset cells
            layers: A mapping of layer names to assay names. Ex. {'spliced': 'RNA', 'unspliced': 'URNA'}. The raw data
                    from the assays will be stored as sparse arrays in the corresponding layer in anndata.

        Returns: anndata object
        """
        try:
            # noinspection PyPackageRequirements
            from anndata import AnnData  # type: ignore
        except ImportError:
            logger.error(
                "Package anndata is not installed because its an optional dependency. "
                "Install via `pip install anndata` or `conda install anndata -c conda-forge`"
            )
            return None

        if cell_key is None:
            cell_key = "I"
        assay = self._get_assay(from_assay)
        df = self.cells.to_pandas_dataframe(self.cells.columns, key=cell_key)
        obs = df.reset_index(drop=True).set_index("ids")
        df = assay.feats.to_pandas_dataframe(assay.feats.columns)
        var = df.rename(columns={"ids": "gene_ids"}).set_index("gene_ids")
        adata = AnnData(assay.to_raw_sparse(cell_key), obs=obs, var=var)
        if layers is not None:
            for layer, assay_name in layers.items():
                adata.layers[layer] = self._get_assay(assay_name).to_raw_sparse(
                    cell_key
                )
        return adata

    def show_zarr_tree(self, start: str = "/", depth: int = 2) -> None:
        """Prints the Zarr hierarchy of the DataStore.

        Groups and arrays are listed by name, each array with its shape and dtype.

        Args:
            start: Location in Zarr hierarchy to be used as the root for display
            depth: Depth of Zarr hierarchy to be displayed.

        Returns:
            None
        """
        lines = [start]

        def add(group: zarr.Group, indent: str, level: int) -> None:
            for name, node in group_members(group):
                if isinstance(node, zarr.Array):
                    lines.append(f"{indent}{name} {node.shape} {node.dtype}")
                else:
                    lines.append(f"{indent}{name}")
                    if level + 1 < depth:
                        add(node, indent + "  ", level + 1)

        if depth > 0:
            add(self.zw[start.strip("/")] if start.strip("/") else self.zw, "  ", 0)
        print("\n".join(lines))

    def calc_membership_strength(
        self, from_assay: str, cell_key: str, feat_key: str, clust_key: str
    ) -> None:
        loc = self._get_latest_graph_loc(
            from_assay=from_assay, cell_key=cell_key, feat_key=feat_key
        )
        n_cells, k = self._get_graph_ncells_k(graph_loc=loc)
        clusts = self.cells.fetch(clust_key, key=cell_key)
        v = pd.DataFrame(clusts[self.zw[loc]["edges"][:, 1].reshape(k, n_cells)])
        x = np.array([v[x].value_counts().index[0] for x in v])
        self.cells.insert(
            f"{from_assay}_{cell_key}_cluster_membership_strength",
            (np.array((v == x).sum().values) / k).round(3),
            key=cell_key,
            overwrite=True,
        )
        return None

    def smart_label(
        self,
        to_relabel: str,
        base_label: str,
        cell_key: str = "I",
        new_col_name: Optional[str] = None,
    ) -> Union[None, List[str]]:
        """A convenience function to relabel the values in a cell attribute
        column (A) based on the values in another cell attribute column (B).
        For each unique value in A, the most frequently occurring value in B is
        found. If two or more values in A have maximum overlap with the same
        value in B, then they all get the same label as B along with different
        suffixes like, 'a', 'b', etc. The suffixes are ordered based on where
        the largest fraction of the B label lies. If one label from A takes up
        multiple labels from B then all the labels from B are included, and they
        are delimited by hyphens.

        Args:
            to_relabel: Cell attributes column to relabel
            base_label: Cell attributes column to relabel
            cell_key: Cell key fetching column values
            new_col_name: Name of new column where relabeled values will be saved. If None then values
                          are returned and not saved in cell attributes table

        Returns: None or a list of relabelled values
        """
        df = pd.crosstab(
            self.cells.fetch(base_label, key=cell_key),
            self.cells.fetch(to_relabel, key=cell_key),
        )
        normed_frac = df.divide(df.sum(axis=1), axis="index")
        idxmax = df.idxmax()
        new_names = {}
        for i in sorted(idxmax.unique()):
            j = normed_frac[idxmax[idxmax == i].index].loc[i]
            j = j.sort_values(ascending=False).index
            for n, k in enumerate(j, start=1):
                a = chr(ord("@") + n)
                new_names[k] = f"{i}{a.lower()}"

        missing_vals = list(set(df.index).difference(idxmax.unique()))
        if len(missing_vals) > 0:
            miss_idxmax = df.loc[missing_vals].idxmax(axis=1).to_dict()
            for k, v in miss_idxmax.items():
                new_names[v] = f"{new_names[v][:-1]}-{k}{new_names[v][-1]}"

        ret_val = [new_names[x] for x in self.cells.fetch(to_relabel, key=cell_key)]
        if new_col_name is None:
            return ret_val
        else:
            self.cells.insert(new_col_name, ret_val, key=cell_key, overwrite=True)

    def plot_cells_dists(
        self,
        from_assay: Optional[str] = None,
        cols: Optional[List[str]] = None,
        cell_key: Optional[str] = None,
        group_key: Optional[str] = None,
        color: str = "steelblue",
        cmap: str = "tab20",
        fig_size: Optional[tuple] = None,
        label_size: float = 10.0,
        title_size: float = 10.0,
        sup_title: Optional[str] = None,
        sup_title_size: float = 12.0,
        scatter_size: float = 1.0,
        max_points: int = 10000,
        show_on_single_row: bool = True,
        show_fig: bool = True,
    ) -> None:
        """Makes violin plots of the distribution of values present in cell
        metadata. This method is designed to distribution of nCounts,
        nFeatures, percentMito and percentRibo cell attributes.

        Args:
            from_assay: Name of assay to be used. If no value is provided then the default assay will be used.
            cols: Column names from cell metadata table to be used for plotting. Be default, nCounts, nFeatures,
                  percentMito and percentRibo columns are chosen.
            cell_key: One of the columns from cell metadata table that indicates the cells to be used for plotting.
                      The values in the chosen column should be boolean (Default value: 'I')
            group_key: A column name from cell metadata table that indicates how cells should be grouped. This can be
                       any column that has either boolean or categorical values. By default, no grouping will be
                       performed (Default value: None)
            color: Face color of the violin plots. The value can be valid matplotlib named colour. This is used only
                   when there is a single group. (Default value: 'steelblue')
            cmap: A matplotlib colormap to be used to color different groups. (Default value: 'tab20')
            fig_size: A tuple of figure width and figure height (Default value:  Automatically determined by `plot_qc`)
            label_size: The font size of y-axis labels (Default value: 10.0)
            title_size: The font size of title. Median value is printed as title of each violin plot
                        (Default value: 10.0)
            sup_title: The title for complete figure panel (Default value: 12.0 )
            sup_title_size: The font size of title for complete figure panel (Default value: 12.0 )
            scatter_size: Size of each point in the violin plot (Default value: 1.0)
            max_points: Maximum number of points to display over violin plot. Random uniform sampling will be performed
                        to bring down the number of datapoints to this value. This does not affect the violin plot.
                        (Default value: 10000)
            show_on_single_row: Show all subplots in a single row. It might be useful to set this to False if you have
                                too many groups within each subplot (Default value: True)
            show_fig: Whether to render the figure and display it using plt.show() (Default value: True)

        Returns:
            None
        """

        from ..plots import plot_qc

        if from_assay is None:
            from_assay = self._defaultAssay
        if cell_key is None:
            # Show all cells
            pass

        if cols is not None:
            if type(cols) != list:  # noqa: E721
                raise ValueError("ERROR: 'cols' argument must be of type list")
            plot_cols = []
            for i in cols:
                if i in self.cells.columns:
                    if i not in plot_cols:
                        plot_cols.append(i)
                else:
                    logger.warning(f"{i} not found in cell metadata")
        else:
            cols = ["nCounts", "nFeatures", "percentMito", "percentRibo"]
            cols = [f"{from_assay}_{x}" for x in cols]
            plot_cols = [x for x in cols if x in self.cells.columns]

        debug_print_cols = "\n".join(plot_cols)
        logger.debug(
            f"(plot_cells_dists): Will plot following columns: {debug_print_cols}"
        )

        df = self.cells.to_pandas_dataframe(plot_cols)
        if group_key is not None:
            df["groups"] = self.cells.to_pandas_dataframe([group_key])
        else:
            df["groups"] = np.zeros(len(df))
        if cell_key is not None:
            idx = self.cells.active_index(cell_key)
            df = df.reindex(idx)

        plot_qc(
            df,
            color=color,
            cmap=cmap,
            fig_size=fig_size,
            label_size=label_size,
            title_size=title_size,
            sup_title=sup_title,
            sup_title_size=sup_title_size,
            scatter_size=scatter_size,
            max_points=max_points,
            show_on_single_row=show_on_single_row,
            show_fig=show_fig,
        )
        return None

    def plot_cells_composition(
        self,
        group_key: str | None = None,
        color_by: str | None = None,
        cell_key: str = "I",
        cmap: str | None = None,
        color_key: dict | None = None,
        width: float = 6,
        height: float = 4,
        label_size: float = 12,
        legend_size: float = 10,
        savename: str | None = None,
        save_dpi: int = 300,
        ax=None,
        show_fig: bool = True,
    ):
        """Shows how the cells of each group divide among the values of a cell metadata column, as stacked bars.

        Each bar is a group of `group_key`, such as a cluster, and its parts are the shares of its cells that have each
        value of `color_by`, such as a receptor type. The values have the colours that `plot_layout` gives them. A
        cell without a value, or with empty text, counts as 'NA'.

        Args:
            group_key: Required parameter. A column of the cell metadata table that groups the cells.
            color_by: Required parameter. A column of the cell metadata table whose values divide each group.
            cell_key: The cells to count. (Default value: 'I')
            cmap: A matplotlib colormap for the values. (Default value: the colours of `plot_layout`)
            color_key: The colour of each value, which overrides `cmap`.
            width: Figure width. (Default value: 6)
            height: Figure height. (Default value: 4)
            label_size: Font size of the axis labels. (Default value: 12)
            legend_size: Font size of the legend. (Default value: 10)
            savename: Path of a file that the figure is saved to. Its extension sets the format. (Default value: None)
            save_dpi: Resolution of the saved figure. (Default value: 300)
            ax: An existing Matplotlib Axes to draw on. (Default value: None)
            show_fig: Whether to show the figure. (Default value: True)

        Returns:
            The Axes, if `show_fig` is False.

        Raises:
            ValueError: If `group_key` or `color_by` is not provided.
        """
        from ..plots import plot_composition

        if group_key is None or color_by is None:
            raise ValueError(
                "ERROR: Please provide values for parameters `group_key` and `color_by`"
            )
        groups = pd.Series(self.cells.fetch(group_key, key=cell_key), name=group_key)
        values = pd.Series(self.cells.fetch(color_by, key=cell_key), name=color_by)
        return plot_composition(
            groups,
            values,
            cmap,
            color_key,
            width,
            height,
            label_size,
            legend_size,
            savename,
            save_dpi,
            ax,
            show_fig,
        )

    def plot_layout(
        self,
        from_assay: Optional[str] = None,
        cell_key: Optional[str] = None,
        layout_key: Optional[str] = None,
        color_by: Optional[str] = None,
        subselection_key: Optional[str] = None,
        size_vals: Union[np.ndarray, List[float], None] = None,
        clip_fraction: float = 0.01,
        width: float = 6,
        height: float = 6,
        default_color: str = "steelblue",
        cmap: Optional[str] = None,
        color_key: Optional[dict] = None,
        mask_values: Optional[list] = None,
        mask_name: str = "NA",
        mask_color: str = "k",
        point_size: float = 10,
        do_shading: bool = False,
        shade_npixels: int = 1000,
        shade_min_alpha: int = 10,
        spread_pixels: int = 1,
        spread_threshold: float = 0.2,
        ax_label_size: float = 12,
        frame_offset: float = 0.05,
        spine_width: float = 0.5,
        spine_color: str = "k",
        displayed_sides: tuple = ("bottom", "left"),
        legend_ondata: bool = True,
        legend_onside: bool = True,
        legend_size: float = 12,
        legends_per_col: int = 20,
        title: Union[str, List[str], None] = None,
        title_size: int = 12,
        hide_title: bool = False,
        cbar_shrink: float = 0.6,
        marker_scale: float = 70,
        lspacing: float = 0.1,
        cspacing: float = 1,
        shuffle_df: bool = False,
        sort_values: bool = False,
        savename: Optional[str] = None,
        save_dpi: int = 300,
        ax=None,
        force_ints_as_cats: bool = True,
        n_columns: int = 4,
        w_pad: float = 1,
        h_pad: float = 1,
        show_fig: bool = True,
        scatter_kwargs: Optional[dict] = None,
    ):
        """Create a scatter plot with a chosen layout. The method fetches the
        coordinates based from the cell metadata columns with `layout_key`
        prefix. DataShader library is used to draw fast rasterized image is
        `do_shading` is True. This can be useful when large number of cells are
        present to quickly render the plot and avoid over-plotting. The
        description of shading parameters has mostly been copied from the
        Datashader API that can be found here:
        https://holoviews.org/_modules/holoviews/operation/datashader.html.

        Args:
            from_assay: Name of assay to be used. If no value is provided then the default assay will be used.
            cell_key: One of the columns from cell metadata table that indicates the cells to be used.
                      The values in the chosen column should be boolean (Default value: 'I')
            layout_key: A prefix to cell metadata columns that contains the coordinates for the 2D layout of the cells.
                        For example, 'RNA_UMAP' or 'RNA_tSNE'. If a list of prefixes is provided a grid of plots will be
                        made.
            color_by: One (or a list) of the columns of the metadata table or a feature name (for example gene, GATA2).
                      If a list of names is provided a grid of plots will be made. Cells without a value (NaN) in a
                      continuous column are light grey, or left out with `do_shading`. (Default: None)
            subselection_key: A column from cell metadata table to be used to show only a sub-selection of cells. This
                              key can be used to hide certain cells from a 2D layout. (Default value: None)
            size_vals: An array of values to be used to set sizes of each cell's datapoint in the layout.
                       By default, all cells are of same size determined by `point_size` parameter.
                       Has no effect if `do_shading` is True (Default value: None)
            clip_fraction: Same as `clip_fraction` parameter of 'get_cell_vals' method. This value is multiplied by 100
                           and the percentiles are soft-clipped from either end. (Default value: 0)
            width: Figure width (Default value: 6)
            height: Figure height (Default value: 6)
            default_color: A default color for the cells. (Default value: steelblue)
            cmap: A matplotlib colourmap to be used to colour categorical or continuous values plotted on the cells.
                  (Default value: tab20 for categorical variables and the deep colormap of cmocean for continuous variables)
            color_key: A custom colour map for cells. These can be used for categorical variables only. The keys in this
                       dictionary should be the category label as present in the `color_by` column and values should be
                       valid matplotlib colour names or hex codes of colours. (Default value: None)
            mask_values: These can a subset of categorical variables that are present in `color_by` which you would like
                         to mask away. These values would be combined under a same label (`mask_name`) and will be given
                         same colour (`mask_color`)
            mask_name: Label to replace the masked value labels. (Default value : None)
            mask_color: Color to be used for masked values. This should be a valid matplotlib named colour or a hexcode
                        of a colour. (Default value: 'k')
            point_size: Size of each scatter point. This is overridden if `size_vals` is provided. Has no effect if
                        `do_shading` is True. (Default value: 10)
            do_shading: Sets shading mode on/off. If shading mode is off (default) then matplotlib's scatter function is
                        is used otherwise a rasterized image is generated using datashader library. Turn this on if you
                        have more than 100K cells to improve render time and also to avoid issues with over-plotting.
                        (Default value: False)
            shade_npixels: Number of pixels to rasterize (for both height and width). This controls the resolution of
                           the figure. Adjust this according to the size of the image you want to generate.
                           (Default value: 1000)
            shade_min_alpha: The minimum alpha value to use for non-empty pixels when doing color-mapping, in [0, 255].
                             Use a higher value to avoid under-saturation, i.e. poorly visible low-value datapoints, at
                             the expense of the overall dynamic range. (Default value: 10)
            spread_pixels: Maximum number of pixels to spread on all sides (Default value: 1)
            spread_threshold:  When spreading, determines how far to spread. Spreading starts at 1 pixel, and stops
                               when the fraction of adjacent non-empty pixels reaches this threshold. Higher values
                               give more spreading, up to the `spread_pixels` allowed. (Default value: 0.2)
            ax_label_size: Font size for the x and y-axis labels. (Default value: 12)
            frame_offset: Extend the x and y-axis limits by this fraction (Default value: 0.05)
            spine_width: Line width of the displayed spines (Default value: 0.5)
            spine_color: Colour of the displayed spines.  (Default value: 'k')
            displayed_sides: Determines which figure spines are chosen. The spines to be shown can be supplied as a
                             tuple. The options are: top, bottom, left and right. (Default value: ('bottom', 'left) )
            legend_ondata: Whether to show category labels on the data (scatter points). The position of the label is
                           the centroid of the corresponding values. Has no effect if `color_by` has continuous values.
                           (Default value: True)
            legend_onside: Whether to draw a legend table on the side of the figure. (Default value: True)
            legend_size: Font size of the legend text. (Default value: 12)
            legends_per_col: Number of legends to be used on each legend column. This value determines how many
                             legend columns will be drawn (Default value: 20)
            title: Title to be used for plot/plots. If more than one plot are being plotted then the value should be a
                   list of strings. By default, the titles are automatically inferred from color_by parameter
                   (Default value: None)
            title_size: Size of each axis/subplots title (Default value: 12)
            hide_title: If True, then the title of the sublots is not shown (Default value: False)
            cbar_shrink: Shrinking factor for the width of color bar (Default value: 0.6)
            marker_scale: The relative size of legend markers compared with the originally drawn ones.
                          (Default value: 70)
            lspacing: The vertical space between the legend entries. Measured in font-size units. (Default value: 0.1)
            cspacing: The spacing between columns. Measured in font-size units. (Default value: 1)
            savename: Path where the rendered figure is to be saved. The format of the saved image depends on the
                      the extension present in the parameter value. (Default value: None)
            save_dpi: DPI when saving figure (Default value: 300)
            shuffle_df: Shuffle the order of cells in the plot (Default value: False)
            sort_values: Sort the values before plotting. Setting True will cause the datapoints with
                         (cells) with larger values to be plotted over the ones with lower values.
                         (Default value: False)
            ax: An instance of Matplotlib's Axes object. This can be used to plot the figure into an already
                created axes. It is ignored if `do_shading` is set to True. (Default value: None)
            force_ints_as_cats: Force integer labels in `color_by` as categories. If False, then integer will be
                                treated as continuous variables otherwise as categories. This effects how colormaps
                                are chosen and how legends are rendered. Set this to False if you are large number of
                                unique integer entries (Default: True)
            n_columns: If plotting several plots in a grid this argument decides the layout by how many columns in the
                       grid. Defaults to 4 but if the total number of plots is less than 4 it will default to that
                       number.
            w_pad: When plotting in multiple plots in a grid this decides the width padding between the plots.
                   If None is provided the padding will be automatically added to avoid overlap.
                   Ignored if only plotting one scatterplot.
            h_pad: When plotting in multiple plots in a grid this decides the height padding between the plots.
                   If None is provided the padding will be automatically added to avoid overlap.
                   Ignored if only plotting one scatterplot.
            show_fig: Whether to render the figure and display it using plt.show() (Default value: True)
            scatter_kwargs: Keyword argument to be passed to matplotlib's scatter command

        Returns:
            None
        """

        # TODO: add support for providing a list of subselections, from_assay and cell_keys
        # TODO: add support for different kinds of point markers

        from ..plots import plot_scatter, shade_scatter

        if from_assay is None:
            from_assay = self._defaultAssay
        if cell_key is None:
            cell_key = "I"
        if layout_key is None:
            raise ValueError("Please provide a value for `layout_key` parameter.")
        if clip_fraction >= 0.5:
            raise ValueError(
                "ERROR: clip_fraction cannot be larger than or equal to 0.5"
            )
        if isinstance(layout_key, str):
            layout_key: List[str] = [layout_key]
        # If a list of layout keys and color_by (e.g. layout_key=['UMAP', 'tSNE'], color_by=['gene1', 'gene2'] the
        # grid layout will be: plot1: UMAP + gene1, plot2: UMAP + gene2, plot3: tSNE + gene1, plot4: tSNE + gene2
        dfs = []
        for lk in layout_key:
            x = self.cells.fetch(f"{lk}1", key=cell_key)
            y = self.cells.fetch(f"{lk}2", key=cell_key)
            if color_by is None:
                color_by = "vc"
            if isinstance(color_by, str):
                color_by: List[str] = [color_by]
            for c in color_by:
                if c == "vc":
                    v = np.ones(len(x)).astype(int)
                else:
                    v = self.get_cell_vals(
                        from_assay=from_assay,
                        cell_key=cell_key,
                        k=c,
                        clip_fraction=clip_fraction,
                    )
                df = pd.DataFrame({f"{lk} 1": x, f"{lk} 2": y, c: v})
                if size_vals is not None:
                    if len(size_vals) != len(x):
                        raise ValueError(
                            "ERROR: `size_vals` is not of same size as layout_key"
                        )
                    df["s"] = size_vals
                if subselection_key is not None:
                    idx = self.cells.fetch(subselection_key, cell_key)
                    if idx.dtype != bool:
                        logger.warning(
                            f"`subselection_key` {subselection_key} is not bool type. Will not sub-select"
                        )
                    else:
                        df = df[idx]
                if shuffle_df:
                    df = df.sample(frac=1)
                if sort_values:
                    df = df.sort_values(by=c, na_position="first")
                dfs.append(df)

        if n_columns > len(dfs):
            n_columns = len(dfs)

        if do_shading:
            return shade_scatter(
                dfs,
                ax,
                width,
                shade_npixels,
                spread_pixels,
                spread_threshold,
                shade_min_alpha,
                cmap,
                color_key,
                mask_values,
                mask_name,
                mask_color,
                ax_label_size,
                frame_offset,
                spine_width,
                spine_color,
                displayed_sides,
                legend_ondata,
                legend_onside,
                legend_size,
                legends_per_col,
                title,
                title_size,
                hide_title,
                cbar_shrink,
                marker_scale,
                lspacing,
                cspacing,
                savename,
                save_dpi,
                force_ints_as_cats,
                n_columns,
                w_pad,
                h_pad,
                show_fig,
            )
        else:
            return plot_scatter(
                dfs,
                ax,
                width,
                height,
                default_color,
                cmap,
                color_key,
                mask_values,
                mask_name,
                mask_color,
                point_size,
                ax_label_size,
                frame_offset,
                spine_width,
                spine_color,
                displayed_sides,
                legend_ondata,
                legend_onside,
                legend_size,
                legends_per_col,
                title,
                title_size,
                hide_title,
                cbar_shrink,
                marker_scale,
                lspacing,
                cspacing,
                savename,
                save_dpi,
                force_ints_as_cats,
                n_columns,
                w_pad,
                h_pad,
                show_fig,
                scatter_kwargs,
            )

    @staticmethod
    def _save_cluster_tree(subgraph, labels: np.ndarray, group: zarr.Group) -> None:
        """Stores a tree of clusters for later calls of `plot_cluster_tree`.

        Args:
            subgraph: The tree, as `CoalesceTree` returns it.
            labels: The labels of the clusters, sorted.
            group: The group to store the tree in.
        """
        from networkx import to_pandas_edgelist

        edge_list = to_pandas_edgelist(subgraph).values
        store = create_zarr_dataset(group, "edgelist", (100000,), "u8", edge_list.shape)
        store[:] = edge_list
        node_list = []
        partition_id_list = []
        for i in subgraph.nodes():
            d = subgraph.nodes[i]
            # The place of the label, as text would not give back its type
            p = (
                np.searchsorted(labels, d["partition_id"])
                if "partition_id" in d
                else -1
            )
            node_list.append((i, d["nleaves"]))
            partition_id_list.append(str(p))

        node_list = np.array(node_list)
        store = create_zarr_dataset(
            group,
            "nodelist",
            (100000,),
            node_list.dtype,
            node_list.shape,
        )
        store[:] = node_list

        store = create_zarr_dataset(
            group,
            "partition_id",
            (100000,),
            str,
            (len(partition_id_list),),
        )
        store[:] = partition_id_list

    def plot_cluster_tree(
        self,
        from_assay: Optional[str] = None,
        cell_key: Optional[str] = None,
        feat_key: Optional[str] = None,
        cluster_key: Optional[str] = None,
        fill_by_value: Optional[str] = None,
        force_ints_as_cats: bool = True,
        width: float = 1,
        lvr_factor: float = 0.5,
        vert_gap: float = 0.2,
        min_node_size: float = 10,
        node_size_multiplier: float = 1e4,
        node_power: float = 1.2,
        root_size: float = 100,
        non_leaf_size: float = 10,
        show_labels: bool = True,
        fontsize: float = 10,
        root_color: str = "#C0C0C0",
        non_leaf_color: str = "k",
        cmap="tab20",
        color_key: Optional[dict] = None,
        edgecolors: str = "k",
        edgewidth: float = 1,
        alpha: float = 0.7,
        figsize=(5, 5),
        ax=None,
        show_fig: bool = True,
        savename: Optional[str] = None,
        save_dpi: int = 300,
    ):
        """Plots a hierarchical layout of the clusters detected using
        `run_clustering` in a binary tree form. This helps evaluate the
        relationships between the clusters. This figure can complement
        embeddings likes tSNE where global distances are not preserved. The
        plot shows clusters as coloured nodes and the nodes are sized
        proportionally to the number of cells within the clusters. Root and
        branching nodes are shown to visually track the branching pattern of
        the tree. This figure is not scaled, i.e. the distances between the
        nodes are meaningless and only the branching pattern of the nodes must
        be evaluated.

        https://epidemicsonnetworks.readthedocs.io/en/latest/functions/EoN.hierarchy_pos.html

        Args:
            color_key: A custom colour map for cells. These can be used for categorical variables only. The keys in this
                       dictionary should be the category label as present in the `color_by` column and values should be
                       valid matplotlib colour names or hex codes of colours. (Default value: None)
            force_ints_as_cats: Force integer labels in `color_by` as categories. If False, then integer will be
                                treated as continuous variables otherwise as categories. This effects how colourmaps
                                are chosen and how legends are rendered. Set this to False if you are large number of
                                unique integer entries (Default: True)
            fill_by_value: ..
            from_assay: Name of assay to be used. If no value is provided then the default assay will be used.
            cell_key: One of the columns from cell metadata table that indicates the cells to be used.
                      Should be same as the one that was used in one of the `run_clustering` calls for the given assay.
                      The values in the chosen column should be boolean. By default, the cell key of the latest
                      graph of the assay is used.
            feat_key: Feature key. Should be same as the one that was used in `run_clustering` calls for the
                      given assay. By default, the latest used feature for the given assay will be used.
            cluster_key: Should be one of the columns from cell metadata table that contains the output of
                         `run_clustering` method. For example if chosen assay is `RNA` and default value for `label`
                         parameter was used in `run_clustering` then `cluster_key` can be 'RNA_cluster'
            width: Horizontal space allocated for the branches. Larger values may disrupt the hierarchical layout of
                   the cells (Default value: 1)
            lvr_factor: Leaf vs root factor. Controls the relative nodes horizontal spacing between as one moves up or
                        down the tree. Higher values will cause terminal nodes to be more spread out at cost of nodes
                        closer to the root and vice versa. (Default value: 0.5)
            vert_gap: Gap between levels of hierarchy (Default value: 0.2)
            min_node_size: Minimum size of a node (Default value: 10 )
            node_size_multiplier: Size of each leaf node is increased by this factor (Default value: 1e4)
            node_power: The number of cells within each cluster is raised to this value to scale up the node size.
                        (Default value: 1.2)
            root_size: Size of the root node (Default value: 100)
            non_leaf_size: Size of the nodes that represent branch points in the tree (Default value: 10)
            show_labels: Whether to show the cluster labels on the cluster nodes (Default value: True)
            fontsize: Font size of cluster labels. Only used when `do_label` is True (Default value: 10)
            root_color: Colour for root node. Acceptable values are  Matplotlib named colours or hexcodes for colours.
                        (Default value: '#C0C0C0')
            non_leaf_color: Colour for branch-point nodes. Acceptable values are  Matplotlib named colours or hexcodes
                            for colours. (Default value: 'k')
            cmap: A colormap to be used to colour cluster nodes. Should be one of Matplotlib colormaps.
                  (Default value: 'tab20')
            edgecolors: Edge colour of circles representing nodes in the hierarchical tree (Default value: 'k)
            edgewidth:  Line width of the edges circles representing nodes in the hierarchical tree  (Default value: 1)
            alpha: Alpha level (Opacity) of the displayed nodes in the figure. (Default value: 0.7)
            figsize: A tuple with describing figure width and height (Default value: (5, 5))
            ax: An instance of Matplotlib's Axes object. This can be used to plot the figure into an already
                created axes. (Default value: None)
            show_fig: If, False then axes object is returned rather than rendering the plot (Default value: True)
            savename: Path where the rendered figure is to be saved. The format of the saved image depends on
                      the extension present in the parameter value. (Default value: None)
            save_dpi: DPI when saving figure (Default value: 300)

        Returns:
            None
        """

        from networkx import DiGraph

        from ..dendrogram import CoalesceTree, make_digraph
        from ..plots import plot_cluster_hierarchy

        from_assay, cell_key, feat_key = self._get_latest_keys(
            from_assay, cell_key, feat_key
        )

        if cluster_key is None:
            raise ValueError(
                "ERROR: Please provide a value for `cluster_key` parameter"
            )
        clusts = self.cells.fetch(cluster_key, key=cell_key)
        graph_loc = self._get_latest_graph_loc(from_assay, cell_key, feat_key)
        graph = self.zw[graph_loc]
        stored = latest_result(graph, "dendrogram")
        if stored is None:
            raise KeyError(
                f"There is no finished dendrogram of {graph_loc}. Run `run_clustering` first"
            )
        dendrogram = stored[:]
        labels, label_of_cell = np.unique(clusts, return_inverse=True)
        tree_name = f"dendrogram_coalesced_{len(labels)}"
        # Another clustering can have as many clusters
        asked = {**made_from(stored), "clusters": digest(label_of_cell)}
        tree = reusable_result(graph, tree_name, asked)
        if tree is not None:
            subgraph = DiGraph()
            subgraph.add_edges_from(tree["edgelist"][:])
            for i, j in zip(
                tree["nodelist"][:],
                tree["partition_id"][:],
            ):
                node = int(i[0])
                subgraph.nodes[node]["nleaves"] = int(i[1])
                if j != "-1":
                    subgraph.nodes[node]["partition_id"] = labels[int(j)]
        else:
            subgraph = CoalesceTree(make_digraph(dendrogram), clusts)
            if not self.zw.read_only:
                with new_result(graph, tree_name, asked) as store:
                    self._save_cluster_tree(subgraph, labels, store)

        if fill_by_value is not None:
            color_values = self.get_cell_vals(
                from_assay=from_assay, cell_key=cell_key, k=fill_by_value
            )
        else:
            color_values = None
        plot_cluster_hierarchy(
            subgraph,
            clusts,
            color_values,
            force_ints_as_cats=force_ints_as_cats,
            width=width,
            lvr_factor=lvr_factor,
            vert_gap=vert_gap,
            min_node_size=min_node_size,
            node_size_multiplier=node_size_multiplier,
            node_power=node_power,
            root_size=root_size,
            non_leaf_size=non_leaf_size,
            show_labels=show_labels,
            fontsize=fontsize,
            root_color=root_color,
            non_leaf_color=non_leaf_color,
            cmap=cmap,
            color_key=color_key,
            edgecolors=edgecolors,
            edgewidth=edgewidth,
            alpha=alpha,
            figsize=figsize,
            ax=ax,
            show_fig=show_fig,
            savename=savename,
            save_dpi=save_dpi,
        )

    def plot_marker_heatmap(
        self,
        from_assay: Optional[str] = None,
        group_key: Optional[str] = None,
        cell_key: Optional[str] = None,
        topn: int = 5,
        log_transform: bool = True,
        vmin: float = -1,
        vmax: float = 2,
        savename: Optional[str] = None,
        save_dpi: int = 300,
        show_fig: bool = True,
        **heatmap_kwargs,
    ):
        """Displays a heatmap of top marker gene expression for the chosen
        groups (usually cell clusters).

        Z-scores are calculated for each marker gene before plotting them. The groups are subjected to hierarchical
        clustering to bring groups with similar expression pattern in proximity.

        Args:
            from_assay: Name of assay to be used. If no value is provided then the default assay will be used.
            group_key: Required parameter. This has to be a column name from cell metadata table. This column dictates
                       how the cells will be grouped. This value should be same as used for `run_marker_search`
            cell_key: One of the columns from cell metadata table that indicates the cells to be used.
                     Should be same as the one that was used in one of the `run_marker_search` calls for the given
                     assay. The values in the chosen column should be boolean (Default value: 'I')
            topn: Number of markers to be displayed for each group in `group_key` column. The markers are sorted based
                  on obtained scores by `run_marker_search`. (Default value: 5)
            log_transform: Whether to log-transform the values before displaying them in the heatmap.
                           (Default value: True)
            vmin: z-scores lower than this value are ceiled to this value. (Default value: -1)
            vmax: z-scores higher than this value are floored to this value. (Default value: 2)
            savename: Path where the rendered figure is to be saved. The format of the saved image depends on
                      the extension present in the parameter value. (Default value: None)
            save_dpi: DPI when saving figure. (Default value: 300)
            show_fig: Whether to render the figure and display it using plt.show() (Default value: True)
            **heatmap_kwargs: Keyword arguments to be forwarded to seaborn.clustermap.

        Returns:
            None
        """
        from ..plots import plot_heatmap

        assay = self._get_assay(from_assay)
        if group_key is None:
            raise ValueError("ERROR: Please provide a value for `group_key`")
        if cell_key is None:
            cell_key = "I"
        g = self._stored_markers(assay, cell_key, group_key)
        feat_idx = []
        for i in member_names(g):
            if "feature_index" in g[i]:
                feat_idx.extend(g[i]["feature_index"][:][:topn])
        if len(feat_idx) == 0:
            raise ValueError("ERROR: Marker list is empty for all the groups")
        feat_idx = np.array(sorted(set(feat_idx))).astype(int)
        cell_idx = np.array(assay.cells.active_index(cell_key))
        normed_data = assay.normed(
            cell_idx=cell_idx,
            feat_idx=feat_idx,
            log_transform=log_transform,
        )
        nc = normed_data.chunks[0]
        # FIXME: avoid conversion to dask dataframe here
        # Unfortunately doing this dask array in a loop is 10x slower
        normed_data = normed_data.to_dask_dataframe()
        groups = daskarr.from_array(
            assay.cells.fetch(group_key, cell_key), chunks=nc
        ).to_dask_dataframe()
        df = controlled_compute(normed_data.groupby(groups).mean(), self.nthreads)
        df = df.apply(lambda x: (x - x.mean()) / x.std(), axis=0)
        df.columns = assay.feats.fetch_all("names")[feat_idx]
        df = df.T
        # noinspection PyTypeChecker
        df[df < vmin] = vmin
        # noinspection PyTypeChecker
        df[df > vmax] = vmax
        plot_heatmap(
            df,
            savename=savename,
            save_dpi=save_dpi,
            show_fig=show_fig,
            **heatmap_kwargs,
        )

    def plot_pseudotime_heatmap(
        self,
        from_assay: Optional[str] = None,
        cell_key: Optional[str] = None,
        feat_key: Optional[str] = None,
        feature_cluster_key: Optional[str] = None,
        pseudotime_key: Optional[str] = None,
        show_features: Optional[list] = None,
        width: int = 5,
        height: int = 10,
        vmin: float = -2.0,
        vmax: float = 2.0,
        heatmap_cmap: Optional[str] = None,
        pseudotime_cmap: Optional[str] = None,
        clusterbar_cmap: Optional[str] = None,
        tick_fontsize: int = 10,
        axis_fontsize: int = 12,
        feature_label_fontsize: int = 12,
        savename: Optional[str] = None,
        save_dpi: int = 300,
        show_fig: bool = True,
    ) -> None:
        """Plot heatmap for the matrix calculated by running
        `run_pseudotime_aggregation`. The heatmap shows the cell bins ordered
        as per pseudotime values and features ordered by clusters. The clusters
        themselves are ordered in a fashion such that features that have mean
        maximum expression in early pseudotime appear first and the feature
        cluster that has mean maxima in the later pseudotime appears last.

        CAUTION: This make take a long time to render and consume large amount of memory if your data has too many
                 features or if you create too many bins for cell ordering.

        Args:
            from_assay: Name of assay to be used. If no value is provided then the default assay will be used.
            cell_key: One of the columns from cell attribute table that indicates the cells to be
                      used. The values in the chosen column should be boolean. This value should be same as used for
                      `run_pseudotime_aggregation`. (Default value: The cell key used for latest graph created)
            feat_key: One of the columns from feature attribute table that indicates the features to be
                      used. The values in the chosen column should be boolean. This value should be same as used for
                      `run_pseudotime_aggregation`. (Default value: 'I')
            feature_cluster_key: Required parameter. The name of column from feature attribute table that contains
                                 information about feature clusters.
            pseudotime_key: Required parameter. The name of the column from cell attribute table that contains the
                            pseudotime values. This should be same as the one used from the relevant run of
                            `run_pseudotime_aggregation`.
            show_features: A list of feature names to be highlighted/labelled on the heatmap.
            width: Width of the heatmap (Default value: 5)
            height: Height of the heatmap (Default value: 10)
            vmin: The minimum value to be displayed on the heatmap. The values lower than this will ceiled to this
                  value. (Default value: -2.0)
            vmax: The maximum value to be displayed on the heatmap. The values higher than this will floored to this
                  value. (Default value: 2.0)
            heatmap_cmap: Colormap for the heatmap (Default value: coolwarm)
            pseudotime_cmap: Colormap for the pseudotime bar. It should be some kind of continuous colormap.
                             (Default value: the deep colormap of cmocean)
            clusterbar_cmap: Colormap for the cluster bar showing the span of each feature cluster.
                             (Default value: tab20)
            tick_fontsize: Font size for cbar ticks (Default value: 10)
            axis_fontsize: Font size for labels along each axis(Default value: 12)
            feature_label_fontsize: Font size for feature labels on the heatmap (Default value: 12)
            savename: Path where the rendered figure is to be saved. The format of the saved image depends on
                      the extension present in the parameter value. (Default value: None)
            save_dpi: DPI when saving figure (Default value: 300)
            show_fig: If, False then axes object is returned rather than rendering the plot (Default value: True)

        Returns: None
        """

        from ..plots import plot_annotated_heatmap

        for name, value in (
            ("feature_cluster_key", feature_cluster_key),
            ("pseudotime_key", pseudotime_key),
        ):
            if value is None:
                raise ValueError(
                    f"ERROR: Please provide a value for parameter `{name}`"
                )
        # The defaults of `run_pseudotime_aggregation`
        from_assay, cell_key, feat_key = self._get_latest_keys(
            from_assay, cell_key, "I" if feat_key is None else feat_key
        )
        assay = self._get_assay(from_assay)

        cell_ordering = assay.cells.fetch(pseudotime_key, key=cell_key)
        # noinspection PyProtectedMember
        cell_idx, feat_idx = assay._get_cell_feat_idx(cell_key, feat_key)
        # noinspection PyProtectedMember
        hashes = assay._aggregated_ordering_hashes(cell_idx, feat_idx, cell_ordering)
        location = f"aggregated_{cell_key}_{feat_key}_{pseudotime_key}"
        if location not in assay.z:
            raise KeyError(
                f"ERROR: Could not find aggregated feature values at location '{location}' "
                f"Please make sure that you have run `run_pseudotime_aggregation` with the same values for "
                f"parameters: `cell_key`, `feat_key` and `pseudotime_key`"
            )
        else:
            if hashes != assay.z[location].attrs["hashes"]:
                raise ValueError(
                    "ERROR: The values under one or more of these columns: `cell_key`, `feat_key` or/and "
                    "`pseudotime_key have been updated after running `run_pseudotime_aggregation`"
                )

        # Columns that the aggregation did not write, and those of older releases, have no record
        record = assay.feats._get_array(feature_cluster_key).attrs.get("aggregation")
        if (
            record is not None
            and record["location"] == location
            and record != self._aggregation_record(assay, location)
        ):
            raise ValueError(
                f"ERROR: The modules in `{feature_cluster_key}` were made before these cells were "
                f"aggregated again. Run `run_pseudotime_aggregation` with "
                f"cluster_label='{feature_cluster_key}' again, or plot the modules made last."
            )

        da = daskarr.from_zarr(assay.z[location + "/data"], inline_array=True)
        feature_indices = assay.z[location + "/feature_indices"][:]
        da = da[: feature_indices.shape[0]]

        feature_clusters = assay.feats.fetch_all(feature_cluster_key)[feature_indices]
        feature_labels = assay.feats.fetch_all("names")[feature_indices]

        idx = np.argsort(feature_clusters)
        feature_clusters = feature_clusters[idx]
        feature_labels = feature_labels[idx]
        da = da.compute()[idx]

        ordering = assay.cells.fetch(pseudotime_key, key=cell_key)
        # The aggregated values leave out the cells without a pseudotime value, so the bar does too
        without_value = pd.isna(ordering)
        if without_value.any():
            logger.info(
                f"{int(without_value.sum())} of the {ordering.shape[0]} cells of cell key '{cell_key}' have no "
                f"value (NaN) in '{pseudotime_key}' and are not shown."
            )
            ordering = ordering[~without_value]

        plot_annotated_heatmap(
            df=da,
            xbar_values=ordering,
            ybar_values=feature_clusters,
            display_row_labels=show_features,
            row_labels=feature_labels,
            width=width,
            height=height,
            vmin=vmin,
            vmax=vmax,
            heatmap_cmap=heatmap_cmap,
            xbar_cmap=pseudotime_cmap,
            ybar_cmap=clusterbar_cmap,
            tick_fontsize=tick_fontsize,
            axis_fontsize=axis_fontsize,
            row_label_fontsize=feature_label_fontsize,
            savename=savename,
            save_dpi=save_dpi,
            show_fig=show_fig,
        )

    def metric_lisi(
        self,
        label_colnames: Iterable[str],
        use_latest_knn: bool = True,
        from_assay: Optional[str] = None,
        knn_loc: Optional[str] = None,
        save_result: bool = False,
        return_lisi: bool = True,
    ) -> Optional[List[Tuple[str, np.ndarray]]]:
        """Calculate Local Inverse Simpson Index (LISI) scores for cell populations.

        LISI measures how well mixed different cell populations are in the local neighborhood
        of each cell. Higher scores indicate better mixing of different populations. This
        needs the optional `harmonypy` package, which can be installed with:
        pip install scarf[harmony]

        Args:
            label_colnames: Column names from cell metadata containing population labels
            use_latest_knn: Whether to use the most recent KNN graph (default: True)
            from_assay: Name of assay to use if not using latest KNN
            knn_loc: Location of KNN graph if not using latest (default: None)
            save_result: Whether to save LISI scores to cell metadata (default: False)
            return_lisi: Whether to return LISI scores (default: True)

        Returns:
            A list with one tuple for each label column, holding the column name and a numpy array of the LISI scores for that label, if return_lisi is True. None if return_lisi is False.

        Raises:
            ValueError: If using custom KNN graph but required parameters are missing
            KeyError: If label columns not found in cell metadata

        Notes:
            LISI scores are computed for each label column separately.
            Scores near 1 indicate cells grouped with similar labels.
            Higher scores indicate more mixing between different labels.
        """

        if use_latest_knn and knn_loc is None:
            knn_loc = self._get_latest_knn_loc(from_assay)
            logger.info(f"Using the latest knn graph at location: {knn_loc}")

        else:
            if knn_loc is None:
                raise ValueError("Please provide values for the KNN graph location.")
            if knn_loc not in self.zw:
                raise ValueError(f"Could not find the knn graph at location: {knn_loc}")

            logger.info(f"Using the knn graph at location: {knn_loc}")

        # The graph holds the cells of the cell key that its location names
        cell_key = self._knn_loc_levels(knn_loc)[1].split("__", 2)[1]
        self._check_inputs_of_graph(self._results_at(knn_loc)[0], cell_key)
        knn = self.zw[knn_loc]

        distances = knn["distances"]
        indices = knn["indices"]

        try:
            metadata = self.cells.to_pandas_dataframe(
                columns=label_colnames + [cell_key]
            )
            metadata = metadata[metadata[cell_key]]
        except KeyError:
            raise KeyError(
                f"Could not find the column(s) {label_colnames} in the cell metadata table."
            )

        from ..metrics import compute_lisi

        lisi_scores = compute_lisi(distances, indices, metadata, label_colnames)
        # lisi_scores Shape -> (n_cells, n_labels)
        if save_result:
            for col, vals in zip(label_colnames, lisi_scores.T):
                col_name = f"lisi__{col}__{knn_loc.split('/')[-1]}"
                self.cells.insert(
                    column_name=col_name, values=vals, key=cell_key, overwrite=True
                )

        if return_lisi:
            return list(zip(label_colnames, lisi_scores.T))
        else:
            return None

    def metric_silhouette(
        self,
        use_latest_knn: bool = True,
        res_label: str = "leiden_cluster",
        from_assay: Optional[str] = None,
        knn_loc: Optional[str] = None,
    ) -> np.ndarray:
        """Calculate modified silhouette scores for evaluating cluster separation.

        The score of a cluster compares how far its cells are from each other with how
        far they are from the cells of the nearest other cluster, in the reduced
        dimensions that the KNN graph was made from.

        Args:
            use_latest_knn: Whether to use most recent KNN graph (default: True)
            res_label: Label of the clustering. The cluster labels are read from the cell
                metadata column `<assay>_<res_label>` (default: "leiden_cluster")
            from_assay: Name of the assay whose most recent KNN graph is used. It is ignored when
                `knn_loc` is given, because the location names the assay (default: None)
            knn_loc: Location of KNN graph if not using latest (default: None)

        Returns:
            numpy array of silhouette scores, one for each cluster in the sorted order of the
            cluster labels

        Raises:
            ValueError: If `knn_loc` is not the location of a KNN graph, or the cluster labels
                are missing or hold fewer than two clusters

        Notes:
            Scores range from -1 to 1:
            - Near 1: Cluster is well-separated from neighboring clusters
            - Near 0: Cluster overlaps with neighboring clusters
            - Near -1: Cluster may be incorrectly assigned

            Implementation uses sampling for efficiency with large datasets.
            NaN values indicate clusters that couldn't be scored due to size constraints.
        """

        if use_latest_knn and knn_loc is None:
            if from_assay is None:
                from_assay = self._defaultAssay
            knn_loc = self._get_latest_knn_loc(from_assay)
            logger.info(
                f"Using the latest knn graph at location: {knn_loc} for assay: {from_assay}"
            )

        else:
            if knn_loc is None:
                raise ValueError("Please provide values for the KNN graph location.")
            if knn_loc not in self.zw:
                raise ValueError(f"Could not find the knn graph at location: {knn_loc}")
            logger.info(f"Using the knn graph at location: {knn_loc}")

        from ..metrics import silhouette_scoring

        # The location of a KNN graph names every setting the graph was made with
        levels = self._knn_loc_levels(knn_loc)
        from_assay = levels[0]
        normed_loc = f"{from_assay}/{levels[1]}"
        cell_key = levels[1].split("__", 2)[1]
        self._check_inputs_of_graph(self._results_at(knn_loc)[0], cell_key)
        ann_obj = self._stored_ann_stream(knn_loc)

        hvg_data = self.z[normed_loc + "/data"]
        return silhouette_scoring(
            self, ann_obj, hvg_data, from_assay, res_label, cell_key
        )

    def metric_integration(
        self, batch_labels: List[str], metric: Literal["ari", "nmi"] = "ari"
    ) -> Optional[float]:
        """Calculate integration score between different batch labels.

        Measures how well aligned different batches are after integration by comparing
        their cluster assignments using standard clustering metrics.

        Args:
            batch_labels: List of column names containing batch labels to compare
            metric: Metric to use for comparison (default: "ari")
                - "ari": Adjusted Rand Index
                - "nmi": Normalized Mutual Information

        Returns:
            Integration score between 0 and 1, or None if metric is not recognized
            Higher scores indicate better alignment between batches

        Notes:
            ARI and NMI measure the agreement between different batch labelings:
            - Score near 1: Batches are well integrated
            - Score near 0: Batches show poor integration

            ARI is adjusted for chance and generally more stringent than NMI.
        """
        from ..metrics import integration_score

        batch_labels_vals = []
        for batch in batch_labels:
            vals = np.array(self.cells.fetch_all(batch))
            batch_labels_vals.append(vals)

        scores = integration_score(batch_labels_vals, metric)
        return scores
