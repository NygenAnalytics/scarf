from typing import Any, List, Union, Optional

import numpy as np
import zarr

from ..assay import RNAassay, ATACassay, ADTassay, Assay, cells_per_feature
from ..metadata import MetaData
from ..utils import (
    ZARRLOC,
    controlled_compute,
    group_members,
    load_zarr,
    logger,
    member_name,
    set_attrs,
    show_dask_progress,
)


def sanitize_hierarchy(
    z: zarr.Group, assay_name: str, workspace: Union[str, None]
) -> bool:
    """Test if an assay node in zarr object was created properly.

    Args:
        z: Zarr hierarchy object
        assay_name: String value with name of assay.

    Returns:
        True if assay_name is present in z and contains `counts` and `featureData` child nodes else raises error
    """
    if workspace is None:
        zw = z
    else:
        zw = z[workspace]
    if assay_name in zw:
        if "featureData" not in zw[assay_name]:
            raise KeyError(f"ERROR: 'featureData' not found in {assay_name}")
    else:
        raise KeyError(f"ERROR: {assay_name} not found in zarr file")
    if workspace is None:
        if "counts" not in z[assay_name]:
            raise KeyError(f"ERROR: 'counts' not found in {assay_name}")
    else:
        if "matrices" not in z:
            raise KeyError(f"ERROR: Workspace defined but no 'matrices' slot found")
        if assay_name not in z["matrices"]:
            raise KeyError(f"ERROR: {assay_name} not found in workspace matrices slot")
        if "counts" not in z["matrices"][assay_name]:
            raise KeyError(
                f"ERROR: 'counts' not found in {assay_name} in workspace matrices slot"
            )
    return True


class BaseDataStore:
    """This is the base datastore class that deals with loading of assays from
    Zarr files and generating basic cell statistics like nCounts and nFeatures.
    Superclass of the other DataStores.

    Args:
        zarr_loc: Path to Zarr file created using one of writer functions of Scarf
        assay_types: A dictionary with keys as assay names present in the Zarr file and values as either one of:
                     'RNA', 'ADT', 'ATAC' or 'GeneActivity'. The Zarr file keeps them for the next time, unless
                     `zarr_mode` is 'r'
        default_assay: Name of assay that should be considered as default. It is mandatory to provide this value
                       when DataStore loads a Zarr file for the first time. The Zarr file keeps it for the next time,
                       unless `zarr_mode` is 'r'
        min_features_per_cell: Minimum number of non-zero features in a cell. If lower than this then the cell
                               will be filtered out. With `zarr_mode` 'r' the cells stay as the Zarr file has them.
        min_cells_per_feature: Minimum number of cells where a feature has a non-zero value. Genes with values
                               less than this will be filtered out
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
        synchronizer: Must be None. Zarr 3 has no synchronizers, and every write that Scarf makes to a chunk
                      comes from one thread.

    Attributes:
        cells: MetaData object with cells and info about each cell (e. g. RNA_nCounts ids).
        nthreads: Number of threads to use for this datastore instance.
        z: The Zarr file (directory) used for this datastore instance.
    """

    def __init__(
        self,
        zarr_loc: ZARRLOC,
        assay_types: dict,
        default_assay: str,
        min_features_per_cell: int,
        min_cells_per_feature: int,
        mito_pattern: str,
        ribo_pattern: str,
        nthreads: int,
        zarr_mode: str,
        workspace: Union[str, None],
        synchronizer,
    ):
        self.z = load_zarr(zarr_loc=zarr_loc, mode=zarr_mode, synchronizer=synchronizer)
        if workspace is not None:
            workspace = member_name(workspace, "workspace")
        self.workspace = workspace
        self.nthreads = nthreads
        # The order is critical here:
        self.cells = self._load_cells()
        self._defaultAssay = self._load_default_assay(default_assay)
        self._load_assays(min_cells_per_feature, assay_types)
        # TODO: Reset all attrs, pca, dendrogram etc
        self._ini_cell_props(min_features_per_cell, mito_pattern, ribo_pattern)
        self._cachedMagicOperator = None
        self._cachedMagicOperatorLoc = None
        self._integratedGraphsLoc = "integratedGraphs"
        # TODO: Implement _caches to hold are cached data
        # TODO: Implement _defaults to hold default parameters for methods

    @property
    def zw(self) -> zarr.Group:
        if self.workspace is None:
            ret_val: zarr.Group = self.z
        else:
            ret_val: zarr.Group = self.z[self.workspace]  # type: ignore
        return ret_val

    def _load_cells(self) -> MetaData:
        """This convenience function loads cellData level from the Zarr
        hierarchy.

        Returns:
            Metadata object
        """
        try:
            cell_data: zarr.Group = self.zw["cellData"]  # type: ignore
        except KeyError as e:
            raise KeyError(
                f"cellData not found in zarr file at {self.zw.store_path}"
            ) from e
        return MetaData(cell_data)

    @property
    def assay_names(self) -> List[str]:
        """Load all assay names present in the Zarr file. Zarr writers create
        an 'is_assay' attribute in the assay level and this function looks for
        presence of those attributes to load assay names. The attribute is
        False while `add_gene_set_assay` writes the scores of an assay. An
        assay whose deletion was interrupted is left out too.

        Returns:
            Names of assays present in a Zarr file
        """
        assays = []
        deleting: Any = self.zw.attrs.get("deleting") or []
        for i, node in group_members(self.zw):
            if i in deleting or not isinstance(node, zarr.Group):
                continue
            if node.attrs.get("is_assay"):
                sanitize_hierarchy(self.z, i, self.workspace)
                assays.append(i)
        return assays

    def _load_default_assay(self, assay_name: Optional[str] = None) -> str:
        """This function sets a given assay name as defaultAssay attribute. If
        `assay_name` value is None then the top-level directory attributes in
        the Zarr file are looked up for presence of previously used default
        assay. A store that is open only for reading keeps the default assay it
        has, and `assay_name` is the default for this session.

        Args:
            assay_name: Name of the assay to be considered for setting as default.

        Returns:
            Name of the assay to be set as default assay
        """
        if assay_name is None:
            if "defaultAssay" in self.zw.attrs:
                assay_name = self.zw.attrs["defaultAssay"]
            else:
                if len(self.assay_names) == 1:
                    assay_name = self.assay_names[0]
                    if not self.zw.read_only:
                        set_attrs(self.zw, {"defaultAssay": assay_name})
                else:
                    raise ValueError(
                        "ERROR: You have more than one assay data. "
                        f"Choose one from: {' '.join(self.assay_names)}\n using 'default_assay' parameter. "
                        "Please note that names are case-sensitive."
                    )
        else:
            if assay_name in self.assay_names:
                if not self.zw.read_only:
                    if "defaultAssay" in self.zw.attrs:
                        if assay_name != self.zw.attrs["defaultAssay"]:
                            logger.info(
                                f"Default assay changed from {self.zw.attrs['defaultAssay']} to {assay_name}"
                            )
                    set_attrs(self.zw, {"defaultAssay": assay_name})
            else:
                raise ValueError(
                    f"ERROR: The provided default assay name: {assay_name} was not found. "
                    f"Please Choose one from: {' '.join(self.assay_names)}\n"
                    "Please note that the names are case-sensitive."
                )
        return assay_name

    def _load_assays(
        self, min_cells: int, custom_assay_types: Optional[dict] = None
    ) -> None:
        """This function loads all the assay names present in attribute
        `assayNames` as Assay objects. An attempt is made to automatically
        determine the most appropriate Assay class for each assay based on
        following mapping:

        literal_blocks::
            {'RNA': RNAassay, 'ATAC': ATACassay, 'ADT': ADTassay, 'GeneActivity': RNAassay, 'URNA': RNAassay}

        If an assay name does not match any of the keys above then it is assigned as generic assay class. This can be
        overridden using `predefined_assays` parameter

        Args:
            min_cells: Minimum number of cells that a feature in each assay must be present to not be discarded (i.e.
                       receive False value in `I` column)
            custom_assay_types: A mapping of assay names to Assay class type to associated with.

        Returns:
        """

        preset_assay_types = {
            "RNA": RNAassay,
            "ATAC": ATACassay,
            "ADT": ADTassay,
            "HTO": ADTassay,
            "GeneActivity": RNAassay,
            "GeneScores": RNAassay,
            "URNA": RNAassay,
            "Assay": Assay,
        }
        caution_statement = (
            "%s was set as a generic Assay with no normalization. If this is unintended "
            "then please make sure that you provide a correct assay type for this assay using "
            "'assay_types' parameter."
        )
        caution_statement = (
            caution_statement
            + "\nIf you have more than one assay in the dataset then you can set "
            "assay_types={'assay1': 'RNA', 'assay2': 'ADT'} "
            "Just replace with actual assay names instead of assay1 and assay2"
        )
        stored_types = self.zw.attrs.get("assayTypes")
        z_attrs = dict(stored_types or {})
        if custom_assay_types is None:
            custom_assay_types = {}
        for i in self.assay_names:
            if i not in custom_assay_types and isinstance(getattr(self, i, None), Assay):
                # Loaded before, with settings that the user may have changed since
                continue
            if i in custom_assay_types:
                if custom_assay_types[i] in preset_assay_types:
                    assay = preset_assay_types[custom_assay_types[i]]
                    assay_name = custom_assay_types[i]
                else:
                    logger.warning(
                        f"{custom_assay_types[i]} is not a recognized assay type. Has to be one of "
                        f"{', '.join(list(preset_assay_types.keys()))}\nPLease note that the names are"
                        f" case-sensitive."
                    )
                    logger.warning(caution_statement % i)
                    assay = Assay
                    assay_name = "Assay"
                if i in z_attrs and assay_name == z_attrs[i]:
                    pass
                else:
                    z_attrs[i] = assay_name
                    logger.debug(f"Setting assay {i} to assay type: {assay.__name__}")
            elif i in z_attrs:
                assay = preset_assay_types[z_attrs[i]]
            else:
                if i in preset_assay_types:
                    assay = preset_assay_types[i]
                    assay_name = i
                else:
                    logger.warning(caution_statement % i)
                    assay = Assay
                    assay_name = "Assay"
                if i in z_attrs and assay_name == z_attrs[i]:
                    pass
                else:
                    z_attrs[i] = assay_name
                    logger.debug(f"Setting assay {i} to assay type: {assay.__name__}")
            # nCells of each assay is left to `_ini_cell_props`, which computes
            # it in the same pass over the counts as the cell statistics.
            setattr(
                self,
                i,
                assay._without_feature_props(
                    z=self.z,
                    workspace=self.workspace,
                    name=i,
                    cell_data=self.cells,
                    # A gene set that is active in a few cells only is no rare feature
                    min_cells_per_feature=(
                        0 if f"{i}/gene_sets" in self.zw else min_cells
                    ),
                    nthreads=self.nthreads,
                ),
            )
        if stored_types != z_attrs and not self.zw.read_only:
            set_attrs(self.zw, {"assayTypes": z_attrs})
        return None

    def _get_assay(
        self,
        from_assay: Union[str, None],
    ) -> Union[Assay, RNAassay, ADTassay, ATACassay]:
        """This is a convenience function used internally to quickly obtain the
        assay object that is linked to an assay name.

        Args:
            from_assay: Name of the assay whose object is to be returned.

        Returns:
        """
        if from_assay is None or from_assay == "":
            from_assay = self._defaultAssay
        return self.__getattribute__(from_assay)

    def _get_latest_feat_key(self, from_assay: str) -> str:
        """Looks up the value in assay level attributes for key
        'latest_feat_key'.

        Args:
            from_assay: Assay whose latest feature is to be returned.

        Returns:
            Name of the latest feature that was used to run `save_normalized_data`
        """
        return self._get_latest_key(from_assay, "feat_key")

    def _get_latest_cell_key(self, from_assay: str) -> str:
        """Looks up the value in assay level attributes for key
        'latest_cell_key'.

        Args:
            from_assay: Assay whose latest feature is to be returned.

        Returns:
            Name of the latest feature that was used to run `save_normalized_data`
        """
        return self._get_latest_key(from_assay, "cell_key")

    def _get_latest_key(self, from_assay: str, name: str) -> str:
        attrs = self._get_assay(from_assay).attrs
        if f"latest_{name}" not in attrs:
            raise KeyError(
                f"`{name}` was not given, and assay '{from_assay}' has no graph to take it from. "
                f"Run `make_graph` first, or set `{name}`"
            )
        return attrs[f"latest_{name}"]

    def _ini_cell_props(
        self,
        min_features: int,
        mito_pattern: Optional[str],
        ribo_pattern: Optional[str],
    ) -> None:
        """This function is called on class initialization. For each assay, it
        calculates per-cell statistics i.e. nCounts, nFeatures, percentMito and
        percentRibo. These statistics are then populated into the cell metadata
        table. The statistics of an assay that are missing, and its nCells
        when `_load_assays` left it out, are computed with one call, so the
        counts of the assay are read once. A store that is open only for
        reading cannot take new statistics.

        Args:
            min_features: Minimum features that a cell must have non-zero value before being filtered out.
            mito_pattern: Regex pattern for identification of mitochondrial genes. None keeps the values saved
                          with an earlier pattern and uses '^MT-' when nothing is saved. An empty string skips
                          the calculation.
            ribo_pattern: Regex pattern for identification of ribosomal genes. None keeps the values saved with
                          an earlier pattern and uses 'RPS|RPL|MRPS|MRPL' when nothing is saved. An empty string
                          skips the calculation.

        Returns:

        Raises:
            ValueError: If a store that is open only for reading lacks nCells, nCounts or nFeatures, or the
                        percentages of a pattern that is given.
        """
        for from_assay in self.assay_names:
            assay = self._get_assay(from_assay)

            # The arrays to compute for this assay, by the name that the
            # progress bar shows
            lazy = {}
            n_cells_pending = assay._feature_props_pending()
            n_counts_pending = from_assay + "_nCounts" not in self.cells.columns
            n_feats_pending = from_assay + "_nFeatures" not in self.cells.columns
            if n_cells_pending or n_counts_pending or n_feats_pending:
                if self.zw.read_only:
                    missing = {
                        "nCells": n_cells_pending,
                        "nCounts": n_counts_pending,
                        "nFeatures": n_feats_pending,
                    }
                    raise ValueError(
                        f"The statistics {', '.join(k for k, v in missing.items() if v)} of {from_assay} are not "
                        f"stored yet. Open the store once with mode 'r+' to calculate them."
                    )
                # These statistics read the whole matrix, so the pass reads
                # several stored chunks per task. Sums of float counts along
                # features keep the stored chunks, which fixes their rounding.
                counts = assay._wide_raw_data()
                counts_for_cell_sums = assay._in_stored_column_chunks(counts)
                if n_cells_pending:
                    lazy["nCells"] = cells_per_feature(counts)
                if n_counts_pending:
                    lazy["nCounts"] = counts_for_cell_sums.sum(axis=1)
                if n_feats_pending:
                    lazy["nFeatures"] = (counts > 0).sum(axis=1)
            else:
                # Percentages alone read only the chunks of their features
                counts_for_cell_sums = assay.rawData

            # Pattern and feature indices of each percentage to compute or to
            # save without values
            percent_features = {}
            if type(assay) == RNAassay:
                for pattern, default_pattern, arg_name, suffix in (
                    (mito_pattern, "^MT-", "mito_pattern", "_percentMito"),
                    (ribo_pattern, "RPS|RPL|MRPS|MRPL", "ribo_pattern", "_percentRibo"),
                ):
                    if pattern == "":
                        continue
                    var_name = from_assay + suffix
                    saved_pattern = assay.attrs.get("percentFeatures", {}).get(var_name)
                    if pattern is None:
                        if saved_pattern is not None:
                            # The caller asked for no pattern, so the saved values stay
                            if saved_pattern != default_pattern:
                                logger.info(
                                    f"Keeping {var_name} as saved with pattern '{saved_pattern}'. "
                                    f"Pass `{arg_name}` to compute it with another pattern."
                                )
                            continue
                        if self.zw.read_only:
                            logger.info(
                                f"{var_name} is not stored and is left out, because the store is open only for reading."
                            )
                            continue
                        pattern = default_pattern
                    elif pattern != saved_pattern and self.zw.read_only:
                        raise ValueError(
                            f"{var_name} is not stored for `{arg_name}` '{pattern}'. Open the store once with mode "
                            f"'r+' to calculate it."
                        )
                    feat_idx = assay._percent_feature_index(pattern, var_name)
                    if feat_idx is not None:
                        percent_features[var_name] = pattern
                        if len(feat_idx) > 0:
                            lazy[var_name] = counts_for_cell_sums[:, feat_idx].sum(
                                axis=1
                            )

            computed = {}
            if len(lazy) > 0:
                computed = dict(
                    zip(
                        lazy,
                        show_dask_progress(
                            list(lazy.values()),
                            f"({from_assay}) Computing {', '.join(lazy)}",
                            self.nthreads,
                        ),
                    )
                )
            if "nCells" in computed:
                assay._save_feature_props(
                    computed["nCells"], assay._min_cells_per_feature
                )
            if "nCounts" in computed:
                n_c = computed["nCounts"]
                self.cells.insert(
                    from_assay + "_nCounts", n_c.astype(np.float64), overwrite=True
                )
                if type(assay) == RNAassay:
                    min_nc = min(n_c)
                    if min(n_c) < assay.sf:
                        logger.warning(
                            f"Minimum cell count ({min_nc}) is lower than "
                            f"size factor multiplier ({assay.sf})"
                        )
            if "nFeatures" in computed:
                self.cells.insert(
                    from_assay + "_nFeatures",
                    computed["nFeatures"].astype(np.float64),
                    overwrite=True,
                )
            for var_name, pattern in percent_features.items():
                assay._save_percent_feature(pattern, var_name, computed.get(var_name))

            # The scores of gene sets do not tell which cells are of low quality
            if from_assay == self._defaultAssay and "gene_sets" not in assay.z:
                v = self.cells.fetch(from_assay + "_nFeatures", key="I")
                if min_features > np.median(v):
                    logger.warning(
                        f"More than of half of the less have less than {min_features} features for assay: "
                        f"{from_assay}. Will not remove low quality cells automatically."
                    )
                else:
                    bv = self.cells.sift(
                        from_assay + "_nFeatures", min_features, np.inf
                    )
                    # Making sure that the write operation is only done if the filtering results have changed
                    cur_index = self.cells.fetch_all("I")
                    nbv = bv & cur_index
                    if all(nbv == cur_index) is False:
                        if self.zw.read_only:
                            logger.warning(
                                f"{(cur_index & ~bv).sum()} of the selected cells have at most {min_features} "
                                f"features of {from_assay}. They stay selected, because the store is open only "
                                f"for reading."
                            )
                        else:
                            self.cells.update_key(bv, key="I")

    @staticmethod
    def _col_renamer(from_assay: str, cell_key: str, suffix: str) -> str:
        """A convenience function for internal usage that creates naming rule
        for the metadata columns.

        Args:
            from_assay: Name of the assay.
            cell_key: Cell key to use.
            suffix: Base name for the column.

        Returns:
            column name updated as per the naming rule
        """
        if cell_key == "I":
            ret_val = "_".join(list(map(str, [from_assay, suffix])))
        else:
            ret_val = "_".join(list(map(str, [from_assay, cell_key, suffix])))
        return ret_val

    def set_default_assay(self, assay_name: str) -> None:
        """Override assigning of default assay. A store that is open only for reading keeps the default assay
        it has, and `assay_name` is the default for this session.

        Args:
            assay_name: Name of the assay that should be set as default.

        Returns:

        Raises:
            ValueError: if `assay_name` is not found in attribute `assayNames`
        """
        if assay_name not in self.assay_names:
            available = ", ".join(self.assay_names)
            raise ValueError(f"Assay '{assay_name}' not found. Available assays: {available}")
        self._defaultAssay = assay_name
        if not self.zw.read_only:
            set_attrs(self.zw, {"defaultAssay": assay_name})

    def get_cell_vals(
        self,
        from_assay: str,
        cell_key: str,
        k: str,
        clip_fraction: float = 0,
        use_precached: bool = True,
        cache_key: str = "prenormed",
    ) -> np.ndarray:
        """Fetches data from the Zarr file.

        This convenience function allows fetching values for cells from either cell metadata table or values of a
        given feature from normalized matrix.

        Args:
            from_assay: Name of assay to be used. If no value is provided then the default assay will be used.
            cell_key: One of the columns from cell metadata table that indicates the cells to be used. The values in
                      the chosen column should be boolean (Default value: 'I')
            k: A cell metadata column or name of a feature.
            clip_fraction: This value is multiplied by 100 and the percentiles are soft-clipped from either end.
                           (Default value: 0)
            use_precached: Whether to use pre-calculated values from 'prenormed' slot. Used only if 'prenormed' is
                           present (Default value: True)

        Returns:
            The requested values
        """
        cell_idx = self.cells.active_index(cell_key)
        if k not in self.cells.columns:
            assay = self._get_assay(from_assay)
            feat_idx = assay.feats.get_index_by([k], "names")
            if len(feat_idx) == 0:
                raise ValueError(f"ERROR: {k} not found in {from_assay} assay.")
            else:
                if len(feat_idx) > 1:
                    logger.warning(
                        f"Plotting mean of {len(feat_idx)} features because {k} is not unique."
                    )
            vals = None
            if use_precached and cache_key in assay.z:
                g = assay.z[cache_key]
                vals = np.zeros(assay.cells.N)
                n_feats = 0
                for i in feat_idx:
                    name = member_name(i, "feature index")
                    if name in g:
                        vals += g[name][:]
                        n_feats += 1
                if n_feats == 0:
                    logger.debug(f"Could not find prenormed values for feat: {k}")
                    vals = None
                elif n_feats > 1:
                    vals = vals / n_feats
                else:
                    pass
                if vals is not None:
                    vals = vals[cell_idx]
            if vals is None:
                vals = controlled_compute(
                    assay.normed(cell_idx, feat_idx).mean(axis=1), self.nthreads
                ).astype(np.float64)
        else:
            vals = self.cells.fetch(k, key=cell_key)
        if clip_fraction < 0 or clip_fraction > 1:
            raise ValueError(
                "ERROR: Value for `clip_fraction` parameter should be between 0 and 1"
            )
        if clip_fraction > 0:
            if vals.dtype in [np.float64, np.float32, np.uint64]:
                min_v = np.nanpercentile(vals, 100 * clip_fraction)
                max_v = np.nanpercentile(vals, 100 - 100 * clip_fraction)
                vals[vals < min_v] = min_v
                vals[vals > max_v] = max_v
        return vals

    def __repr__(self):
        def formatter(label, iter_vals):
            if label is None:
                line = ""
            else:
                line = f"\n{stabs}{label}:"
            line += (
                "\n"
                + dtabs
                + "".join(
                    [
                        f"'{x}', " if n % 5 != 0 else f"'{x}', \n{dtabs}"
                        for n, x in enumerate(iter_vals, start=1)
                    ]
                )
            )
            return line.rstrip("\n\t")[:-2]

        htabs = " " * 3
        stabs = htabs * 2
        dtabs = stabs * 2

        res = (
            f"DataStore has {self.cells.active_index('I').shape[0]} ({self.cells.N}) cells with"
            f" {len(self.assay_names)} assays: {' '.join(self.assay_names)}"
        )
        res = res + f"\n{htabs}Cell metadata:"
        res += formatter(None, self.cells.columns)
        for i in self.assay_names:
            assay = self._get_assay(i)
            res += (
                f"\n{htabs}{i} assay has {assay.feats.fetch_all('I').sum()} ({assay.feats.N}) "
                f"features and following metadata:"
            )
            res += formatter(None, assay.feats.columns)
            if "projections" in self.zw[i]:
                targets = []
                layouts = []
                for j, node in group_members(self.zw[i]["projections"]):
                    if isinstance(node, zarr.Group):
                        targets.append(j)
                    else:
                        layouts.append(j)
                if len(targets) > 0:
                    res += formatter("Projected samples", targets)
                if len(layouts) > 0:
                    res += formatter("Co-embeddings", layouts)
        return res
