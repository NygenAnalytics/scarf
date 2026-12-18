import os
from typing import Callable, List, Literal, Optional, Tuple, Union

import numpy as np
import pandas as pd
import zarr
from dask.array import from_zarr  # type: ignore
from scipy.sparse import coo_matrix, csr_matrix
from zarr.core.sync import sync

from ..assay import Assay
from ..utils import (
    clean_array,
    cytearc_output,
    logger,
    member_name,
    set_attrs,
    show_dask_progress,
)
from ..writers import create_zarr_dataset
from .base_datastore import BaseDataStore

# The `make_graph` settings that the stored result of each reduction method
# depends on, with their defaults. A PCA does not use `lsi_skip_first`, and an
# LSI does not scale features.
REDUCTION_PARAM_DEFAULTS: dict[str, dict[str, bool]] = {
    "pca": {"feat_scaling": True},
    "lsi": {"lsi_skip_first": True},
    "custom": {},
}


# The arrays of each result that is made from normalized data, by the start of its name
RESULT_ARRAYS = {
    "reduction__": ("reduction",),
    "kmeans__": ("cluster_centers", "cluster_labels"),
    "knn__": ("indices", "distances"),
    "graph__": ("edges", "weights"),
    "magic_": ("row", "col", "data"),
    "dendrogram_coalesced_": ("edgelist", "nodelist", "partition_id"),
}


class GraphDataStore(BaseDataStore):
    """This class extends BaseDataStore by providing methods required to
    generate a cell-cell neighbourhood graph.

    It also contains all the methods that use the KNN graphs as primary input like UMAP/tSNE embedding calculation,
    clustering, down-sampling etc.

    Attributes:
        cells: List of cell barcodes.
        nthreads: Number of threads to use for this datastore instance.
        z: The Zarr file (directory) used for this datastore instance.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def _ann_index_path(self, ann_loc: str) -> str | None:
        """Returns the path of the file that holds the ANN index of `ann_loc`.

        The file is kept below the directory of a local store, at `ann_loc`
        from the store's root. A store that is not a local directory has no
        such path, and None is returned.
        """
        root = getattr(self.zw.store, "root", None)
        return None if root is None else os.path.join(root, ann_loc, "ann_idx")

    def _new_result(self, loc: str) -> zarr.Group:
        """Creates the group of a result, replacing what is there, and returns it.

        `_finish_result` must be called when all of the result is stored.
        """
        self._delete_result(loc)
        return self.zw.create_group(
            loc, overwrite=True, attributes={"finished": False}
        )

    def _delete_result(self, loc: str) -> None:
        """Deletes the result at `loc`, if there is one, with all that is below it.

        The group above names it meanwhile, so that what an interrupted deletion leaves is not used.
        """
        if loc in self.zw or self._is_half_deleted(loc):
            above, name = loc.rsplit("/", 1)
            set_attrs(self.zw[above], {"deleting": name})
            # Its own metadata can be gone already, and then `del self.zw[loc]` raises
            sync((self.zw.store_path / loc).delete_dir())
            set_attrs(self.zw[above], {"deleting": None})

    def _is_half_deleted(self, loc: str) -> bool:
        above, name = loc.rsplit("/", 1)
        return above in self.zw and self.zw[above].attrs.get("deleting") == name

    def _finish_result(self, loc: str) -> None:
        set_attrs(self.zw[loc], {"finished": True})

    def _is_finished(self, loc: str) -> bool:
        """Returns whether the result at `loc` exists and was stored to its end.

        A run that is interrupted or killed leaves a result that looks like any other. Results say in their
        attributes whether they are finished. Those of Scarf 0.36.0 and earlier don't, and there every chunk of an
        array was stored, also one of zeros, so they are finished when no chunk is missing.
        """
        if loc not in self.zw or self._is_half_deleted(loc):
            return False
        result = self.zw[loc]
        above, name = loc.rsplit("/", 1)
        if name.startswith("normed__"):
            # `save_normalized_data` stores the hash last
            return result.attrs.get("subset_hash") is not None
        if "finished" in result.attrs:
            return bool(result.attrs["finished"])
        if isinstance(result, zarr.Array):
            arrays = [result]
        else:
            names: tuple[str, ...] = ()
            for start, stored in RESULT_ARRAYS.items():
                if name.startswith(start):
                    names = stored
            if above == self._integratedGraphsLoc:
                names = RESULT_ARRAYS["graph__"]
            elif name.startswith("reduction__") and name.split("__")[2] == "0":
                # No reduction was asked for, so there are no loadings
                names = ()
            if any(x not in result for x in names):
                return False
            arrays = [result[x] for x in names]
            if (
                name.startswith("graph__")
                and self.zw[above].attrs.get("latest_graph") != loc
                and not np.all(result["weights"][:])
            ):
                # The run stopped before its last steps: giving weights of zero
                # another value, and recording the graph as the latest
                return False
        return all(x.nchunks_initialized == x.nchunks for x in arrays)

    def _discard_unfinished(self, *locs: str) -> None:
        """Deletes each result that an interrupted run left, with all that is below it."""
        for loc in locs:
            if self._is_half_deleted(loc) or (
                loc in self.zw and not self._is_finished(loc)
            ):
                logger.warning(
                    f"{loc} was left unfinished by an interrupted run. It is made again."
                )
                self._delete_result(loc)

    def _harmonized_data(self, reduction_loc: str) -> zarr.Array:
        """Returns the values that Harmony corrected, which the graphs below `reduction_loc` were made from."""
        loc = f"{reduction_loc}/harmonizedData"
        if not self._is_finished(loc):
            raise ValueError(
                f"{loc} was left unfinished by an interrupted run. Run `make_graph` again."
            )
        return self.zw[loc]

    def _load_ann_index(
        self,
        ann_loc: str,
        ann_metric: str,
        dims: int,
        ann_index_fetcher: Optional[Callable] = None,
    ):
        """Returns the ANN index saved for `ann_loc`, or None with a warning when its file is not found."""
        if ann_index_fetcher is None:
            ann_index_fn = self._ann_index_path(ann_loc)
            if ann_index_fn is None:
                logger.warning(
                    f"No custom `ann_index_fetcher` provided and zarr path is not local"
                )
        else:
            # noinspection PyBroadException
            try:
                ann_index_fn = ann_index_fetcher(ann_loc)
            except:
                ann_index_fn = None
                logger.warning(f"Custom `ann_index_fetcher` failed")
        if ann_index_fn is None or os.path.exists(ann_index_fn) is False:
            logger.warning(f"Ann index file expected but could not be found")
            return None
        import hnswlib

        ann_idx = hnswlib.Index(space=ann_metric, dim=dims)
        try:
            ann_idx.load_index(ann_index_fn)
        except RuntimeError:
            logger.warning("The ANN index file was left unfinished and is not used")
            return None
        # TODO: check if ANN is index is trained with expected number of cells.
        logger.info(f"Using existing ANN index")
        return ann_idx

    def _stored_ann_stream(
        self,
        knn_loc: str,
        corrected: bool = True,
        ann_index_fetcher: Optional[Callable] = None,
    ):
        """Returns an `AnnStream` with the reduction and the ANN index of a KNN graph as they are stored, and stores nothing.

        Args:
            knn_loc: Location of the KNN graph.
            corrected: Whether the index holds the values that Harmony corrected, when the graph was made from them.
                       If False, an index of the uncorrected values is made in memory instead, for cells that Harmony
                       did not correct.
            ann_index_fetcher: Same as in `make_graph`.
        """
        from ..ann import AnnStream

        levels = self._knn_loc_levels(knn_loc)
        normed = self.zw["/".join(levels[:2])]
        reduction_loc, ann_loc = "/".join(levels[:3]), "/".join(levels[:4])
        reduction = self.zw[reduction_loc]
        method, dims = levels[2].split("__")[1:3]
        ann_metric, ann_efc, ann_ef, ann_m, rand_state = levels[3].split("__")[1:]
        data = from_zarr(normed["data"], inline_array=True)
        harmonized = bool(self.zw[ann_loc].attrs.get("isHarmonized"))
        ann_idx = None
        if corrected or not harmonized:
            ann_idx = self._load_ann_index(
                ann_loc,
                ann_metric,
                int(dims) if int(dims) > 0 else data.shape[1],
                ann_index_fetcher,
            )
        return AnnStream(
            data=data,
            k=int(levels[4].split("__")[1]),
            n_cluster=2,
            reduction_method=method,
            dims=int(dims),
            loadings=reduction["reduction"][:] if "reduction" in reduction else None,
            use_for_pca=np.ones(data.shape[0], dtype=bool),
            mu=normed["mu"][:] if method == "pca" else None,
            sigma=normed["sigma"][:] if method == "pca" else None,
            ann_metric=ann_metric,
            ann_efc=int(ann_efc),
            ann_ef=int(ann_ef),
            ann_m=int(ann_m),
            nthreads=self.nthreads,
            ann_parallel=False,
            rand_state=int(rand_state),
            do_kmeans_fit=False,
            disable_scaling=(
                self._stored_reduction_params(reduction_loc, method).get("feat_scaling")
                is False
            ),
            ann_idx=ann_idx,
            lsi_skip_first=False,
            lsi_params={},
            harmonize=harmonized and corrected,
            harmonized_data=(
                from_zarr(self._harmonized_data(reduction_loc), inline_array=True)
                if harmonized and corrected
                else None
            ),
        )

    @staticmethod
    def _choose_reduction_method(assay: Assay, reduction_method: str) -> str:
        """This is a convenience function to determine the linear dimension
        reduction method to be used for a given assay. It is uses a
        predetermined rule to make this determination.

        Args:
            assay: Assay object.
            reduction_method: Name of reduction method to use. It can be one from either: 'pca', 'lsi', 'auto'.

        Returns:
            The name of dimension reduction method to be used. Either 'pca' or 'lsi'

        Raises:
            ValueError: If `reduction_method` is not one of either 'pca', 'lsi', 'auto'
        """
        reduction_method = reduction_method.lower()
        if reduction_method not in ["pca", "lsi", "auto", "custom"]:
            raise ValueError(
                "ERROR: Please choose either 'pca' or 'lsi' as reduction method"
            )
        if reduction_method == "auto":
            assay_type = str(assay.__class__).split(".")[-1][:-2]
            if assay_type == "ATACassay":
                logger.debug("Using LSI for dimension reduction")
                reduction_method = "lsi"
            else:
                logger.debug("Using PCA for dimension reduction")
                reduction_method = "pca"
        return reduction_method

    def _stored_reduction_params(
        self, reduction_loc: str, reduction_method: str
    ) -> dict[str, bool] | None:
        """Returns the settings that the reduction stored at `reduction_loc` was fitted with.

        Returns None when no reduction is stored there. A reduction that Scarf 0.34.0 or an earlier release stored has no record of its settings, and is taken to be fitted with the defaults.
        """
        if reduction_loc not in self.zw:
            return None
        return self.zw[reduction_loc].attrs.get(
            "reduction_params", REDUCTION_PARAM_DEFAULTS[reduction_method]
        )

    def _set_graph_params(
        self,
        from_assay,
        cell_key,
        feat_key,
        log_transform=None,
        renormalize_subset=None,
        reduction_method="auto",
        dims=None,
        pca_cell_key=None,
        ann_metric=None,
        ann_efc=None,
        ann_ef=None,
        ann_m=None,
        rand_state=None,
        k=None,
        n_centroids=None,
        local_connectivity=None,
        bandwidth=None,
    ) -> tuple:
        """This function allows determination of values for the parameters of
        `make_graph` function. This function harbours the default values for
        each parameter.  If parameter value is None, then before choosing the
        default, it tries to use the values from the latest iteration of the step
        within the same hierarchy tree. Find details for parameters in the
        `make_graph` method.

        Args:
            from_assay: Same as from_assay in make_graph
            cell_key: Same as cell_key in make_graph
            feat_key: Same as feat_key in make_graph
            log_transform: Same as log_transform in make_graph
            renormalize_subset: Same as renormalize_subset in make_graph
            reduction_method: Same as reduction_method in make_graph
            dims: Same as dims in make_graph
            pca_cell_key: Same as pca_cell_key in make_graph
            ann_metric: Same as ann_metric in make_graph
            ann_efc: Same as ann_efc in make_graph
            ann_ef: Same as ann_ef in make_graph
            ann_m: Same as ann_m in make_graph
            rand_state: Same as rand_state in make_graph
            k: Same as k in make_graph
            n_centroids: Same as n_centroids in make_graph
            local_connectivity: Same as local_connectivity in make_graph
            bandwidth: Same as bandwidth in make_graph

        Returns:
            Finalized values for the all the optional parameters in the same order
        """

        def log_message(category, name, value, custom_msg=None):
            """Convenience function to log variable usage messages for
            make_graph.

            Args:
                category:
                name:
                value:
                custom_msg:

            Returns:
            """
            msg = f"No value provided for parameter `{name}`. "
            if category == "default":
                msg += f"Will use default value: {value}"
                logger.debug(msg)
            elif category == "cached":
                msg += f"Will use previously used value: {value}"
                logger.debug(msg)
            else:
                if custom_msg is None:
                    return False
                else:
                    logger.info(custom_msg)
            return True

        default_values = {
            "log_transform": True,
            "renormalize_subset": True,
            "dims": 11,
            "ann_metric": "l2",
            "rand_state": 4466,
            "k": 11,
            "n_centroids": 1000,
            "local_connectivity": 1.0,
            "bandwidth": 1.5,
        }

        normed_loc = f"{from_assay}/normed__{cell_key}__{feat_key}"
        if log_transform is None or renormalize_subset is None:
            if normed_loc in self.zw and "subset_params" in self.zw[normed_loc].attrs:
                # This works in coordination with save_normalized_data
                subset_params = self.zw[normed_loc].attrs["subset_params"]
                c_log_transform, c_renormalize_subset = (
                    subset_params["log_transform"],
                    subset_params["renormalize_subset"],
                )
            else:
                c_log_transform, c_renormalize_subset = None, None
            if log_transform is None:
                if c_log_transform is not None:
                    log_transform = bool(c_log_transform)
                    log_message("cached", "log_transform", log_transform)
                else:
                    log_transform = default_values["log_transform"]
                    log_message("default", "log_transform", log_transform)
            if renormalize_subset is None:
                if c_renormalize_subset is not None:
                    renormalize_subset = bool(c_renormalize_subset)
                    log_message("cached", "renormalize_subset", renormalize_subset)
                else:
                    renormalize_subset = default_values["renormalize_subset"]
                    log_message("default", "renormalize_subset", renormalize_subset)
        log_transform = bool(log_transform)
        renormalize_subset = bool(renormalize_subset)

        if dims is None or pca_cell_key is None:
            if (
                normed_loc in self.zw
                and "latest_reduction" in self.zw[normed_loc].attrs
            ):
                reduction_loc = self.zw[normed_loc].attrs["latest_reduction"]
                c_dims, c_pca_cell_key = reduction_loc.rsplit("__", 2)[1:]
            else:
                c_dims, c_pca_cell_key = None, None
            if dims is None:
                if c_dims is not None:
                    dims = int(c_dims)
                    log_message("cached", "dims", dims)
                else:
                    dims = default_values["dims"]
                    log_message("default", "dims", dims)
            if pca_cell_key is None:
                if c_pca_cell_key is not None:
                    pca_cell_key = c_pca_cell_key
                    log_message("cached", "pca_cell_key", pca_cell_key)
                else:
                    pca_cell_key = cell_key
                    log_message("default", "pca_cell_key", pca_cell_key)
            else:
                if pca_cell_key not in self.cells.columns:
                    raise ValueError(
                        f"ERROR: `pca_use_cell_key` {pca_cell_key} does not exist in cell metadata"
                    )
                if self.cells.get_dtype(pca_cell_key) != bool:
                    raise TypeError(
                        "ERROR: Type of `pca_use_cell_key` column in cell metadata should be `bool`"
                    )
        dims = int(dims)
        reduction_method = self._choose_reduction_method(
            self._get_assay(from_assay), reduction_method
        )
        reduction_loc = (
            f"{normed_loc}/reduction__{reduction_method}__{dims}__{pca_cell_key}"
        )

        if (
            ann_metric is None
            or ann_efc is None
            or ann_ef is None
            or ann_m is None
            or rand_state is None
        ):
            if (
                reduction_loc in self.zw
                and "latest_ann" in self.zw[reduction_loc].attrs
            ):
                ann_loc = self.zw[reduction_loc].attrs["latest_ann"]
                (
                    c_ann_metric,
                    c_ann_efc,
                    c_ann_ef,
                    c_ann_m,
                    c_rand_state,
                ) = ann_loc.rsplit("/", 1)[1].split("__")[1:]
            else:
                c_ann_metric, c_ann_efc, c_ann_ef, c_ann_m, c_rand_state = (
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            if ann_metric is None:
                if c_ann_metric is not None:
                    ann_metric = c_ann_metric
                    log_message("cached", "ann_metric", ann_metric)
                else:
                    ann_metric = default_values["ann_metric"]
                    log_message("default", "ann_metric", ann_metric)
            if ann_efc is None:
                if c_ann_efc is not None:
                    ann_efc = int(c_ann_efc)
                    log_message("cached", "ann_efc", ann_efc)
                else:
                    ann_efc = None  # Will be set after value for k is determined
                    log_message("default", "ann_efc", f"min(100, max(k * 3, 50))")
            if ann_ef is None:
                if c_ann_ef is not None:
                    ann_ef = int(c_ann_ef)
                    log_message("cached", "ann_ef", ann_ef)
                else:
                    ann_ef = None  # Will be set after value for k is determined
                    log_message("default", "ann_ef", f"min(100, max(k * 3, 50))")
            if ann_m is None:
                if c_ann_m is not None:
                    ann_m = int(c_ann_m)
                    log_message("cached", "ann_m", ann_m)
                else:
                    ann_m = min(max(48, int(dims * 1.5)), 64)
                    log_message("default", "ann_m", ann_m)
            if rand_state is None:
                if c_rand_state is not None:
                    rand_state = int(c_rand_state)
                    log_message("cached", "rand_state", rand_state)
                else:
                    rand_state = default_values["rand_state"]
                    log_message("default", "rand_state", rand_state)
        ann_metric = str(ann_metric)
        ann_m = int(ann_m)
        rand_state = int(rand_state)

        if k is None:
            if (
                reduction_loc in self.zw
                and "latest_ann" in self.zw[reduction_loc].attrs
            ):
                ann_loc = self.zw[reduction_loc].attrs["latest_ann"]
                knn_loc = self.zw[ann_loc].attrs["latest_knn"]
                k = int(knn_loc.rsplit("__", 1)[1])
                log_message("cached", "k", k)
            else:
                k = default_values["k"]
                log_message("default", "k", k)
        k = int(k)
        if ann_ef is None:
            ann_ef = min(100, max(k * 3, 50))
        ann_ef = int(ann_ef)
        if ann_efc is None:
            ann_efc = min(100, max(k * 3, 50))
        ann_efc = int(ann_efc)
        ann_loc = f"{reduction_loc}/ann__{ann_metric}__{ann_efc}__{ann_ef}__{ann_m}__{rand_state}"
        knn_loc = f"{ann_loc}/knn__{k}"

        if n_centroids is None:
            if (
                reduction_loc in self.zw
                and "latest_kmeans" in self.zw[reduction_loc].attrs
            ):
                kmeans_loc = self.zw[reduction_loc].attrs["latest_kmeans"]
                n_centroids = int(
                    kmeans_loc.split("/")[-1].split("__")[1]
                )  # depends on param_joiner
                log_message("default", "n_centroids", n_centroids)
            else:
                # n_centroids = min(data.shape[0]/10, max(500, data.shape[0]/100))
                n_centroids = default_values["n_centroids"]
                log_message("default", "n_centroids", n_centroids)
        n_centroids = int(n_centroids)

        if local_connectivity is None or bandwidth is None:
            if knn_loc in self.zw and "latest_graph" in self.zw[knn_loc].attrs:
                graph_loc = self.zw[knn_loc].attrs["latest_graph"]
                c_local_connectivity, c_bandwidth = map(
                    float, graph_loc.rsplit("/")[-1].split("__")[1:]
                )
            else:
                c_local_connectivity, c_bandwidth = None, None
            if local_connectivity is None:
                if c_local_connectivity is not None:
                    local_connectivity = c_local_connectivity
                    log_message("cached", "local_connectivity", local_connectivity)
                else:
                    local_connectivity = default_values["local_connectivity"]
                    log_message("default", "local_connectivity", local_connectivity)
            if bandwidth is None:
                if c_bandwidth is not None:
                    bandwidth = c_bandwidth
                    log_message("cached", "bandwidth", bandwidth)
                else:
                    bandwidth = default_values["bandwidth"]
                    log_message("default", "bandwidth", bandwidth)
        local_connectivity = float(local_connectivity)
        bandwidth = float(bandwidth)

        return (
            log_transform,
            renormalize_subset,
            reduction_method,
            dims,
            pca_cell_key,
            ann_metric,
            ann_efc,
            ann_ef,
            ann_m,
            rand_state,
            k,
            n_centroids,
            local_connectivity,
            bandwidth,
        )

    def _get_latest_keys(
        self,
        from_assay: Optional[str],
        cell_key: Optional[str],
        feat_key: Optional[str],
    ) -> Tuple[str, str, str]:
        if from_assay is None:
            from_assay = self._defaultAssay
        if cell_key is None:
            cell_key = self._get_latest_cell_key(from_assay)
            if cell_key != "I":
                logger.info(
                    f"Using cell key `{cell_key}` of the latest graph of {from_assay}. "
                    f"Set `cell_key` to use other cells."
                )
        if feat_key is None:
            feat_key = self._get_latest_feat_key(from_assay)
        return from_assay, cell_key, feat_key

    def _get_latest_graph_loc(
        self, from_assay: str, cell_key: str, feat_key: str
    ) -> str:
        """Convenience function to identify location of the latest graph in the
        Zarr hierarchy.

        Args:
            from_assay: Name of the assay.
            cell_key: Cell key used to create the graph.
            feat_key: Feature key used to create the graph.

        Returns:
            Path of graph in the Zarr hierarchy
        """
        normed_loc = f"{from_assay}/normed__{cell_key}__{feat_key}"
        try:
            reduction_loc = self.zw[normed_loc].attrs["latest_reduction"]
            ann_loc = self.zw[reduction_loc].attrs["latest_ann"]
            knn_loc = self.zw[ann_loc].attrs["latest_knn"]
            graph_loc = self.zw[knn_loc].attrs["latest_graph"]
        except KeyError as error:
            raise KeyError(
                f"There is no graph of assay '{from_assay}' for cell key '{cell_key}' and feature key "
                f"'{feat_key}'. Run `make_graph` first"
            ) from error
        self._check_cells_of_graph(graph_loc, cell_key)
        return graph_loc

    def _check_cells_of_graph(self, loc: str, cell_key: str) -> None:
        """Raises ValueError when a graph is unfinished, or was made from other cells than `cell_key` selects now.

        A graph that Scarf 0.36.0 or earlier made records its cells together with its features. When that record
        no longer fits and the number of cells does, either can have changed, and a warning says so.

        Args:
            loc: Location of a KNN graph, of a graph below it or of an integrated graph.
            cell_key: Cell key whose cells the graph is used for.
        """
        cell_idx = self.cells.active_index(cell_key)
        levels = loc.split("/")
        if levels[0] == self._integratedGraphsLoc:
            made_from, remake = self.zw[loc].attrs, "`integrate_assays`"
            results = [loc]
        else:
            made_from, remake = self.zw["/".join(levels[:2])].attrs, "`make_graph`"
            # From the normalized data down to the neighbours or the graph
            results = ["/".join(levels[:n]) for n in range(2, len(levels) + 1)]
        for result in results:
            if not self._is_finished(result):
                raise ValueError(
                    f"{result} was left unfinished by an interrupted run. Run {remake} again."
                )
        if levels[0] == self._integratedGraphsLoc:
            n_cells = made_from["n_cells"]
        else:
            n_cells = self.zw["/".join(levels[:5])]["indices"].shape[0]
        if n_cells != len(cell_idx):
            now = len(cell_idx)
        elif "cells_hash" in made_from and made_from["cells_hash"] != hash(
            tuple(cell_idx)
        ):
            now = "other cells"
        else:
            if "cells_hash" not in made_from and "subset_hash" in made_from:
                assay = self._get_assay(levels[0])
                feat_key = levels[1].removeprefix(f"normed__{cell_key}__")
                feat_key = feat_key if feat_key == "I" else f"{cell_key}__{feat_key}"
                if (
                    feat_key not in assay.feats.columns
                    or assay._create_subset_hash(
                        cell_idx, assay.feats.active_index(feat_key)
                    )
                    != made_from["subset_hash"]
                ):
                    logger.warning(
                        f"The cells of `{cell_key}` or the features of `{feat_key}` have changed since the graph "
                        f"was made. Run `make_graph` again if the cells have."
                    )
            return
        raise ValueError(
            f"The graph was made from {n_cells} cells, and `{cell_key}` now selects {now}. "
            f"Run {remake} again for these cells."
        )

    def _get_latest_knn_loc(self, from_assay: str = None) -> str:
        """Convenience function to identify location of the latest KNN graph in
        the Zarr hierarchy.

        Args:
            from_assay: Name of the assay.

        Returns:
            Path of KNN graph in the Zarr hierarchy
        """
        if from_assay is None:
            logger.info("Using default assay for KNN graph.")
            from_assay = self._load_default_assay()

        if from_assay not in self.assay_names:
            raise ValueError(f"ERROR: Assay {from_assay} does not exist")

        graph_loc = self._get_latest_graph_loc(
            from_assay,
            self._get_latest_cell_key(from_assay),
            self._get_latest_feat_key(from_assay),
        )
        return graph_loc.rsplit("/", 1)[0]

    @staticmethod
    def _knn_loc_levels(knn_loc: str) -> List[str]:
        """Splits the location of a KNN graph into its five levels: the assay,
        the normalized data, the reduction, the ANN index and the KNN graph.

        Args:
            knn_loc: Location of a KNN graph in the Zarr hierarchy.

        Returns:
            The names of the five levels

        Raises:
            ValueError: If `knn_loc` is not the location of a KNN graph
        """
        levels = knn_loc.split("/")
        if len(levels) != 5 or [x.split("__")[0] for x in levels[1:]] != [
            "normed",
            "reduction",
            "ann",
            "knn",
        ]:
            raise ValueError(
                f"`knn_loc` is not the location of a KNN graph: {knn_loc}. A KNN graph is stored at "
                "<assay>/normed__<cell key>__<feature key>/reduction__<method>__<dims>__<cell key>/"
                "ann__<metric>__<efc>__<ef>__<m>__<random state>/knn__<k>"
            )
        return levels

    def _get_ini_embed(
        self, from_assay: str, cell_key: str, feat_key: str, n_comps: int
    ) -> np.ndarray:
        """Runs PCA on kmeans cluster centers and ascribes the PC values to
        individual cells based on their cluster labels. This is used in
        `run_umap` and `run_tsne` for initial embedding of cells. Uses
        `rescale_array` to reduce the magnitude of extreme values.

        Args:
            from_assay: Name fo the assay for which Kmeans was fit.
            cell_key: Cell key used.
            feat_key: Feature key used.
            n_comps: Number of PC components to use

        Returns:
            Matrix with n_comps dimensions representing initial embedding of cells.
        """
        from sklearn.decomposition import PCA

        from ..utils import rescale_array

        normed_loc = f"{from_assay}/normed__{cell_key}__{feat_key}"
        reduction_loc = self.zw[normed_loc].attrs["latest_reduction"]
        kmeans_loc = self.zw[reduction_loc].attrs["latest_kmeans"]
        if not self._is_finished(kmeans_loc):
            raise ValueError(
                f"{kmeans_loc} was left unfinished by an interrupted run. Run `make_graph` again."
            )
        pc = PCA(n_components=n_comps).fit_transform(
            self.zw[kmeans_loc]["cluster_centers"][:]
        )
        for i in range(n_comps):
            pc[:, i] = rescale_array(pc[:, i])
        clusters = self.zw[kmeans_loc]["cluster_labels"][:].astype(np.uint32)
        return np.array([pc[x] for x in clusters]).astype(np.float32, order="C")

    def _get_graph_ncells_k(self, graph_loc: str) -> Tuple[int, int]:
        """

        Args:
            graph_loc:

        Returns:

        """
        if graph_loc.startswith(self._integratedGraphsLoc):
            attrs = self.zw[graph_loc].attrs
            return attrs["n_cells"], attrs["n_neighbors"]
        knn_loc = self.zw[graph_loc.rsplit("/", 1)[0]]
        return knn_loc["indices"].shape

    def _store_to_sparse(
        self, graph_loc: str, sparse_format: str = "csr", use_k: Optional[int] = None
    ) -> tuple:
        """

        Args:
            graph_loc:
            sparse_format:
            use_k:

        Returns:

        """
        logger.debug(f"Loading graph from location: {graph_loc}")
        store = self.zw[graph_loc]
        n_cells, k = self._get_graph_ncells_k(graph_loc)
        # TODO: can we have a progress bar for graph loading. Append to coo matrix?
        if use_k is None:
            use_k = k
        if use_k > k:
            use_k = k
        if use_k < 1:
            use_k = 1
        if use_k != k:
            indexer = np.tile([True] * use_k + [False] * (k - use_k), n_cells)
        else:
            indexer = None
        w, e = store["weights"][:], store["edges"][:]
        if indexer is not None:
            w, e = w[indexer], e[indexer]
        if sparse_format == "csr":
            return n_cells, csr_matrix(
                (w, (e[:, 0], e[:, 1])), shape=(n_cells, n_cells)
            )
        else:
            return n_cells, coo_matrix(
                (w, (e[:, 0], e[:, 1])), shape=(n_cells, n_cells)
            )

    def make_graph(
        self,
        from_assay: Optional[str] = None,
        cell_key: Optional[str] = None,
        feat_key: Optional[str] = None,
        pca_cell_key: Optional[str] = None,
        reduction_method: str = "auto",
        dims: Optional[int] = None,
        k: Optional[int] = None,
        ann_metric: Optional[str] = None,
        ann_efc: Optional[int] = None,
        ann_ef: Optional[int] = None,
        ann_m: Optional[int] = None,
        ann_parallel: bool = False,
        rand_state: Optional[int] = None,
        n_centroids: Optional[int] = None,
        batch_size: Optional[int] = None,
        log_transform: Optional[bool] = None,
        renormalize_subset: Optional[bool] = None,
        local_connectivity: Optional[float] = None,
        bandwidth: Optional[float] = None,
        update_keys: bool = True,
        return_ann_object: bool = False,
        custom_loadings: Optional[np.ndarray] = None,
        feat_scaling: bool | None = None,
        lsi_skip_first: bool | None = None,
        harmonize: bool = False,
        batch_columns: Optional[List[str]] = None,
        show_elbow_plot: bool = False,
        ann_index_fetcher: Optional[Callable] = None,
        ann_index_saver: Optional[Callable] = None,
    ):
        """Creates a cell neighbourhood graph. Performs following steps in the
        process:

        - Normalizes the data calling the `save_normalized_data` for the assay
        - instantiates ANNStream class which perform dimension reduction, feature scaling (optional) and fits ANN index
        - queries ANN index for nearest neighbours and saves the distances and indices of the neighbours
        - recalculates the distances to bound them into 0 and 1 (check out knn_utils module for details)
        - saves the indices and distances in sparse graph friendly form
        - fits a MiniBatch kmeans on the data

        The data for all the steps is saved in the Zarr in the following hierarchy which is organized based on data
        dependency. Parameter values for each step are incorporated into group names in the hierarchy::

            RNA
            ├── normed__I__hvgs
            │   ├── data (7648, 2000) float64                 # Normalized data
            │   ├── mu (2000,) float64                    # Means of normalized feature values
            │   ├── sigma (2000,) float64                 # Std dev. of normalized feature values
            │   └── reduction__pca__31__I                     # Dimension reduction group
            │       ├── reduction (2000, 31) float64          # PCA loadings matrix
            │       ├── ann__l2__63__63__48__4466             # ANN group named with ANN parameters
            │       │   └── knn__21                           # KNN group with value of k in name
            │       │       ├── distances (7648, 21) float64  # Raw distance matrix for k neighbours
            │       │       ├── indices (7648, 21) uint64     # Indices for k neighbours
            │       │       └── graph__1.0__1.5               # sparse graph with continuous form distance values
            │       │           ├── edges (160608, 2) uint64
            │       │           └── weights (160608,) float64
            │       └── kmeans__100__4466                     # Kmeans groups
            │           ├── cluster_centers (100, 31) float64 # Centroid matrix
            │           └── cluster_labels (7648,) float64    # Cluster labels for cells
            ...

        The most recent child of each hierarchy node is noted for quick retrieval and in cases where multiple child
        nodes exist. Parameters starting with `ann` are forwarded to HNSWlib. More details about these parameters can
        be found here: https://github.com/nmslib/hnswlib/blob/master/ALGO_PARAMS.md

        Args:
            from_assay: Assay to use for graph creation. If no value is provided then `defaultAssay` will be used
            cell_key: Cells to use for graph creation. By default all cells with True value in 'I' will be used.
                      The provided value for `cell_key` should be a column in cell metadata table with boolean values.
            feat_key: Features to use for graph creation. It is a required parameter. We have chosen not to set this
                      to 'I' by default because this might lead to usage of too many features and may lead to poor
                      results. The value for `feat_key` should be a column in feature metadata from the `from_assay`
                      assay and should be boolean type.
            pca_cell_key: Name of a column from cell metadata table. This column should be boolean type. If no value is
                          provided then the value is set to same as `cell_key` which means all the cells in the
                          normalized data will be used for fitting the pca. This parameter, hence, basically provides a
                          mechanism to subset the normalized data only for PCA fitting step. This parameter can be
                          useful, for example, the data has cells from multiple replicates which wont merge together, in
                          which case the `pca_cell_key` can be used to fit PCA on cells from only one of the replicate.
            reduction_method: Method to use for linear dimension reduction. Could be either 'pca', 'lsi' or 'auto'. In
                              case of 'auto' `_choose_reduction_method` will be used to determine the best reduction
                              type for the assay.
            dims: Number of top reduced dimensions to use (Default value: 11)
            k: Number of nearest neighbours to query for each cell (Default value: 11)
            ann_metric: Refer to HNSWlib link above (Default value: 'l2')
            ann_efc: Refer to HNSWlib link above (Default value: min(100, max(k * 3, 50)))
            ann_ef: Refer to HNSWlib link above (Default value: min(100, max(k * 3, 50)))
            ann_m: Refer to HNSWlib link above (Default value: min(max(48, int(dims * 1.5)), 64) )
            ann_parallel: If True, then ANN graph is created in parallel mode using DataStore.nthreads number of
                          threads. Results obtained in parallel mode will not be reproducible. (Default: False)
            rand_state: Random seed number (Default value: 4466)
            n_centroids: Number of centroids for Kmeans clustering. As a general indication, have a value of 1+ for
                         every 100 cells. Small (<2000 cells) and very small (<500 cells) use a ballpark number for max
                         expected number of clusters (Default value: 500). The results of kmeans clustering are only
                         used to provide initial embedding for UMAP and tSNE. (Default value: 500)
            batch_size: Number of cells in a batch. This number is guided by number of features being used and the
                        amount of available free memory. Though the full data is already divided into chunks, however,
                        if only a fraction of features is being used in the normalized dataset, then the chunk size
                        can be increased to speed up the computation (i.e. PCA fitting and ANN index building).
                        (Default value: 1000)
            log_transform: If True, then the normalized data is log-transformed (only affects RNAassay type assays).
                           (Default value: True)
            renormalize_subset: If True, then the data is normalized using only those features that are True in
                                `feat_key` column rather using total expression of all features in a cell (only affects
                                RNAassay type assays). (Default value: True)
            local_connectivity: This parameter is forwarded to `smooth_knn_dist` function from UMAP package. Higher
                                value will push distribution of edge weights towards terminal values (binary like).
                                Lower values will accumulate edge weights around the mean produced by `bandwidth`
                                parameter. (Default value: 1.0)
            bandwidth: This parameter is forwarded to `smooth_knn_dist` function from UMAP package. Higher value will
                       push the mean of distribution of graph edge weights towards right.  (Default value: 1.5). Read
                       more about `smooth_knn_dist` function here:
                       https://umap-learn.readthedocs.io/en/latest/api.html#umap.umap_.smooth_knn_dist
            update_keys: If True (default) then `latest_feat_key` zarr attribute of the assay will be updated.
                         Choose False if you are experimenting with a `feat_key` do not want to override existing
                         `latest_feat_key` and by extension `latest_graph`.
            return_ann_object: If True then returns the ANNStream object. This allows one to directly interact with the
                               PCA transformer and HNSWlib index. Check out ANNStream documentation to know more.
                               (Default: False)
            custom_loadings: Custom loadings/transformer for linear dimension reduction. If provided, should have a form
                             (d x p) where d is same the number of active features in feat_key and p is the number of
                             reduced dimensions. `dims` parameter is ignored when this is provided.
                             (Default value: None)
            feat_scaling: If True then the feature will be z-scaled otherwise not. It is highly recommended
                          that this is kept as True unless you know what you are doing. A stored PCA that was fitted
                          with the other value is replaced, together with the graphs made from it.
                          (Default value: the value the stored PCA was fitted with, or True when none is stored)
            lsi_skip_first: Whether to remove the first LSI dimension when using ATAC-Seq data. A stored LSI that was
                            fitted with the other value is replaced, together with the graphs made from it.
                            (Default value: the value the stored LSI was fitted with, or True when none is stored)
            harmonize: Run Harmony to perform batch integration. This needs the optional `harmonypy` package,
                       which can be installed with: pip install scarf[harmony]
            batch_columns: Columns in cell metadata table to use for batch integration
            show_elbow_plot: If True, then an elbow plot is shown when PCA is fitted to the data. Not shown when using
                            existing PCA loadings or custom loadings. (Default value: False)
            ann_index_fetcher:
            ann_index_saver:

        Returns:
            Either None or `AnnStream` object
        """
        from ..ann import AnnStream

        if from_assay is None:
            from_assay = self._defaultAssay
        assay = self._get_assay(from_assay)
        if batch_size is None:
            batch_size = assay.rawData.chunksize[0]
        if cell_key is None:
            cell_key = "I"
        if feat_key is None:
            bool_cols = [
                x.split("__", 1)
                for x in assay.feats.columns
                if assay.feats.get_dtype(x) == bool and x != "I"
            ]
            bool_cols = [f"{x[1]}({x[0]})" for x in bool_cols]
            bool_cols = " ".join(map(str, bool_cols))
            raise ValueError(
                "ERROR: You have to choose which features that should be used for graph construction. "
                "Ideally you should have performed a feature selection step before making this graph. "
                "Feature selection step adds a column to your feature table. \n"
                "You have following boolean columns in the feature "
                f"metadata of assay {from_assay} which you can choose from: {bool_cols}\n The values in "
                f"brackets indicate the cell_key for which the feat_key is available. Choosing 'I' "
                f"as `feat_key` means that you will use all the genes for graph creation."
            )
        if custom_loadings is not None:
            reduction_method = "custom"
            dims = custom_loadings.shape[1]
            logger.info(
                f"`dims` parameter and its default value ignored as using custom loadings "
                f"with {dims} dims"
            )

        (
            log_transform,
            renormalize_subset,
            reduction_method,
            dims,
            pca_cell_key,
            ann_metric,
            ann_efc,
            ann_ef,
            ann_m,
            rand_state,
            k,
            n_centroids,
            local_connectivity,
            bandwidth,
        ) = self._set_graph_params(
            from_assay,
            cell_key,
            feat_key,
            log_transform,
            renormalize_subset,
            reduction_method,
            dims,
            pca_cell_key,
            ann_metric,
            ann_efc,
            ann_ef,
            ann_m,
            rand_state,
            k,
            n_centroids,
            local_connectivity,
            bandwidth,
        )
        batches = None
        if harmonize:
            if batch_columns is None:
                raise ValueError(f"Harmonization requested but no batches provided")
            else:
                if isinstance(batch_columns, list) is False:
                    raise ValueError(
                        f"batches must be a list of columns in cell metadata that represent batches"
                    )
                batches = pd.DataFrame(
                    {
                        x: self.cells.fetch(x, key=cell_key).astype(object)
                        for x in batch_columns
                    }
                )

        normed_loc = f"{from_assay}/normed__{cell_key}__{feat_key}"
        reduction_loc = (
            f"{normed_loc}/reduction__{reduction_method}__{dims}__{pca_cell_key}"
        )
        ann_loc = f"{reduction_loc}/ann__{ann_metric}__{ann_efc}__{ann_ef}__{ann_m}__{rand_state}"
        knn_loc = f"{ann_loc}/knn__{k}"
        kmeans_loc = f"{reduction_loc}/kmeans__{n_centroids}__{rand_state}"
        graph_loc = f"{knn_loc}/graph__{local_connectivity}__{bandwidth}"

        data = assay.save_normalized_data(
            cell_key,
            feat_key,
            batch_size,
            normed_loc.split("/")[-1],
            log_transform,
            renormalize_subset,
            update_keys,
        )
        if custom_loadings is not None and data.shape[1] != custom_loadings.shape[0]:
            raise ValueError(
                f"Provided custom loadings has {custom_loadings.shape[0]} features while the data "
                f"has {data.shape[1]} features."
            )
        self._discard_unfinished(
            f"{normed_loc}/mu",
            f"{normed_loc}/sigma",
            reduction_loc,
            ann_loc,
            kmeans_loc,
            knn_loc,
            graph_loc,
        )
        loadings = None
        fit_kmeans = True
        mu, sigma = np.ndarray([]), np.ndarray([])
        use_for_pca = self.cells.fetch(pca_cell_key, key=cell_key)
        harmonized_data = None

        if reduction_method in ["pca", "manual"]:
            if "mu" in self.zw[normed_loc]:
                mu = self.zw[normed_loc]["mu"][:]
            else:
                mu = clean_array(
                    show_dask_progress(
                        data.mean(axis=0),
                        "Calculating mean of norm. data",
                        self.nthreads,
                    )
                )
                g = create_zarr_dataset(
                    self.zw[normed_loc], "mu", (100000,), "f8", mu.shape
                )
                g[:] = mu
                self._finish_result(f"{normed_loc}/mu")
            if "sigma" in self.zw[normed_loc]:
                sigma = self.zw[normed_loc]["sigma"][:]
            else:
                sigma = clean_array(
                    show_dask_progress(
                        data.std(axis=0),
                        "Calculating std. dev. of norm. data",
                        self.nthreads,
                    ),
                    1,
                )
                g = create_zarr_dataset(
                    self.zw[normed_loc], "sigma", (100000,), "f8", sigma.shape
                )
                g[:] = sigma
                self._finish_result(f"{normed_loc}/sigma")
        stored_params = self._stored_reduction_params(reduction_loc, reduction_method)
        requested_params = {
            "feat_scaling": feat_scaling,
            "lsi_skip_first": lsi_skip_first,
        }
        reduction_params = {}
        for name, default in REDUCTION_PARAM_DEFAULTS[reduction_method].items():
            if requested_params[name] is not None:
                reduction_params[name] = bool(requested_params[name])
            elif stored_params is not None:
                reduction_params[name] = stored_params[name]
            else:
                reduction_params[name] = default
        if stored_params is not None and stored_params != reduction_params:
            logger.info(
                f"The stored {reduction_method} reduction was fitted with {stored_params}. "
                f"Replacing it and the graphs made from it with a fit that uses {reduction_params}."
            )
            self._delete_result(reduction_loc)
        if reduction_loc in self.zw:
            if "reduction" in self.zw[reduction_loc]:
                loadings = self.zw[reduction_loc]["reduction"][:]
                if data.shape[1] != loadings.shape[0]:
                    logger.warning(
                        "Consistency breached in loading pre-cached loadings. Will perform fresh reduction."
                    )
                    loadings = None
                    self._delete_result(reduction_loc)
            if harmonize and self._is_finished(f"{reduction_loc}/harmonizedData"):
                if "batches" in self.zw[reduction_loc]["harmonizedData"].attrs:
                    if (
                        self.zw[reduction_loc]["harmonizedData"].attrs["batches"]
                        == batch_columns
                    ):
                        harmonized_data = from_zarr(
                            self.zw[reduction_loc]["harmonizedData"], inline_array=True
                        )

        if custom_loadings is None:
            if loadings is not None:
                logger.info(
                    f"Using existing loadings for {reduction_method} with {dims} dims"
                )
        else:
            if loadings is not None and np.array_equal(loadings, custom_loadings):
                logger.info("Custom loadings same as used before. Loading from cache")
            else:
                loadings = custom_loadings
                logger.info(
                    f"Using custom loadings with {dims} dims. Will overwrite any "
                    f"previously used custom loadings"
                )
                self._delete_result(reduction_loc)
        if harmonized_data is not None:
            # Moved this statement here to print after the status of dim loadings
            logger.info(f"Using existing harmonized data with {dims} dims")
        elif harmonize:
            from ..harmony import import_harmonypy

            # Without harmonypy, fail now rather than after transforming the data
            import_harmonypy()

        ann_idx = None
        if ann_loc in self.zw:
            reset_ann = False
            if "isHarmonized" in self.zw[ann_loc].attrs:
                if self.zw[ann_loc].attrs["isHarmonized"]:
                    if harmonize is False:
                        reset_ann = True
                    if harmonized_data is None:
                        reset_ann = True
                else:
                    if harmonize:
                        reset_ann = True
            else:
                # Mostly for backward compatibility. An interrupted run of an older release
                # can also have left an index of harmonized data without saying so.
                if harmonize or "harmonizedData" in self.zw[reduction_loc]:
                    reset_ann = True

            if reset_ann:
                self._delete_result(ann_loc)
            else:
                ann_idx = self._load_ann_index(
                    ann_loc,
                    ann_metric,
                    dims if dims > 0 else data.shape[1],
                    ann_index_fetcher,
                )

        if kmeans_loc in self.zw:
            fit_kmeans = False
            logger.info(f"using existing kmeans cluster centers")
        disable_scaling = reduction_params.get("feat_scaling") is False

        # TODO: expose the LSI solver settings (`lsi_params`)
        ann_obj = AnnStream(
            data=data,
            k=k,
            n_cluster=n_centroids,
            reduction_method=reduction_method,
            dims=dims,
            loadings=loadings,
            use_for_pca=use_for_pca,
            mu=mu,
            sigma=sigma,
            ann_metric=ann_metric,
            ann_efc=ann_efc,
            ann_ef=ann_ef,
            ann_m=ann_m,
            nthreads=self.nthreads,
            ann_parallel=ann_parallel,
            rand_state=rand_state,
            do_kmeans_fit=fit_kmeans,
            disable_scaling=disable_scaling,
            ann_idx=ann_idx,
            lsi_skip_first=reduction_params.get("lsi_skip_first", False),
            lsi_params={},
            harmonize=harmonize,
            harmonized_data=harmonized_data,
            batches=batches,
        )

        if reduction_loc not in self.zw:
            logger.debug(f"Saving loadings to {reduction_loc}")
            self._new_result(reduction_loc)
            set_attrs(self.zw[reduction_loc], {"reduction_params": reduction_params})
            if ann_obj.loadings is not None:
                # can be None when no dimred is performed
                g = create_zarr_dataset(
                    self.zw[reduction_loc],
                    "reduction",
                    data.chunksize,
                    "f8",
                    ann_obj.loadings.shape,
                )
                g[:, :] = ann_obj.loadings
            self._finish_result(reduction_loc)
        if harmonize and harmonized_data is None and ann_obj.harmonizedData is not None:
            self._delete_result(f"{reduction_loc}/harmonizedData")
            g = create_zarr_dataset(
                self.zw[reduction_loc],
                "harmonizedData",
                data.chunksize,
                "f8",
                ann_obj.harmonizedData.shape,
            )
            g[:] = ann_obj.harmonizedData
            set_attrs(g, {"batches": batch_columns, "finished": True})
        if ann_loc not in self.zw:
            logger.debug(f"Saving ANN index to {ann_loc}")
            self.zw.create_group(
                ann_loc, overwrite=True, attributes={"isHarmonized": harmonize}
            )
        if ann_idx is None:
            if ann_index_saver is None:
                ann_index_fn = self._ann_index_path(ann_loc)
                if ann_index_fn is not None:
                    ann_obj.annIdx.save_index(ann_index_fn)
                else:
                    logger.warning(
                        "No custom `ann_index_saver` provided and local path is unknown"
                    )
            if ann_index_saver is not None:
                try:
                    ann_index_saver(ann_obj.annIdx, ann_loc)
                except:
                    logger.warning("Custom `ann_index_saver` failed")

        if fit_kmeans:
            logger.debug(f"Saving kmeans clusters to {kmeans_loc}")
            self._new_result(kmeans_loc)
            g = create_zarr_dataset(
                self.zw[kmeans_loc],
                "cluster_centers",
                (1000, 1000),
                "f8",
                ann_obj.kmeans.cluster_centers_.shape,
            )
            g[:, :] = ann_obj.kmeans.cluster_centers_
            g = create_zarr_dataset(
                self.zw[kmeans_loc],
                "cluster_labels",
                (100000,),
                "f8",
                ann_obj.clusterLabels.shape,
            )
            g[:] = ann_obj.clusterLabels
            self._finish_result(kmeans_loc)
        if knn_loc in self.zw and graph_loc in self.zw:
            logger.info(f"KNN graph already exists will not recompute.")
        else:
            from ..knn_utils import self_query_knn, smoothen_dists

            recall = None
            if knn_loc not in self.zw:
                recall = self_query_knn(
                    ann_obj=ann_obj,
                    store=self._new_result(knn_loc),
                    chunk_size=batch_size,
                    nthreads=self.nthreads,
                )
                self._finish_result(knn_loc)
                recall = "%.2f" % recall

            smoothen_dists(
                self._new_result(graph_loc),
                self.zw[knn_loc]["indices"],
                self.zw[knn_loc]["distances"],
                local_connectivity,
                bandwidth,
                batch_size,
            )
            self._finish_result(graph_loc)
            if recall is not None:
                logger.info(f"ANN recall: {recall}%")

        # From the graph upwards, so that each record leads to a whole graph when it is written
        set_attrs(self.zw[knn_loc], {"latest_graph": graph_loc})
        set_attrs(self.zw[ann_loc], {"isHarmonized": harmonize, "latest_knn": knn_loc})
        set_attrs(
            self.zw[reduction_loc], {"latest_ann": ann_loc, "latest_kmeans": kmeans_loc}
        )
        set_attrs(self.zw[normed_loc], {"latest_reduction": reduction_loc})
        if return_ann_object:
            return ann_obj
        if show_elbow_plot:
            from ..plots import plot_elbow

            try:
                var_exp = 100 * ann_obj._pca.explained_variance_ratio_
            except AttributeError:
                logger.warning("PCA was not fitted so not showing an Elbow plot")
            else:
                plot_elbow(var_exp)
        return None

    def load_graph(
        self,
        from_assay: Optional[str] = None,
        cell_key: Optional[str] = None,
        feat_key: Optional[str] = None,
        symmetric: Optional[bool] = None,
        upper_only: Optional[bool] = None,
        use_k: Optional[int] = None,
        graph_loc: Optional[str] = None,
    ) -> csr_matrix:
        """Load the cell neighbourhood as a scipy sparse matrix.

        Args:
            from_assay: Name of the assay. If None then the default assay is used.
            cell_key: Cell key used to create the graph. If None then the latest cell key used for creating a
                      KNN graph is used.
            feat_key: Feature key used to create the graph. If None then the latest feature key used for creating a
                      KNN graph is used.
            symmetric: If True, makes the graph symmetric by adding it to its transpose.
            upper_only: If True, then only the values from upper triangular of the matrix are returned. This is only
                       used when symmetric is True.
            use_k: Number of top k-nearest neighbours to keep in the graph. This value must be greater than 0 and less
                   the parameter k used. By default, all neighbours are used. (Default value: None)
            graph_loc: Zarr hierarchy where the graph is stored. If no value is provided then graph location is
                       obtained from `_get_latest_graph_loc` method.

        Returns:
            A scipy sparse matrix representing cell neighbourhood graph.
        """

        def symmetrize(g):
            t = g + g.T
            t = t - g.multiply(g.T)
            return t

        from scipy.sparse import triu

        from_assay, cell_key, feat_key = self._get_latest_keys(
            from_assay, cell_key, feat_key
        )

        if graph_loc is None:
            graph_loc = self._get_latest_graph_loc(from_assay, cell_key, feat_key)
        elif graph_loc in self.zw:
            self._check_cells_of_graph(graph_loc, cell_key)
        if graph_loc not in self.zw:
            raise ValueError(
                f"{graph_loc} not found in zarr location. "
                f"Run `make_graph` for assay {from_assay}"
            )
        n_cells, graph = self._store_to_sparse(graph_loc, "csr", use_k)
        if symmetric is True:
            graph = symmetrize(graph)
            if upper_only is True:
                graph = triu(graph)
        return graph
        # idx = None
        # if min_edge_weight > 0:
        #     idx = graph.data > min_edge_weight
        # # Following if-else block is for purpose for improving performance when no filtering is performed.
        # if idx is None:
        #     return graph
        # elif idx.sum() == graph.data.shape[0]:
        #     return graph
        # else:
        #     graph = graph.tocoo()
        #     return csr_matrix((graph.data[idx], (graph.row[idx], graph.col[idx])), shape=(n_cells, n_cells))

    def run_tsne(
        self,
        from_assay: str = None,
        cell_key: str = None,
        feat_key: str = None,
        symmetric_graph: bool = False,
        graph_upper_only: bool = False,
        ini_embed: np.ndarray = None,
        tsne_dims: int = 2,
        lambda_scale: float = 1.0,
        max_iter: int = 500,
        early_iter: int = 200,
        alpha: int = 10,
        box_h: float = 0.7,
        label: str = "tSNE",
        verbose: bool = True,
    ) -> None:
        """Runs SG-t-SNE-Π, an implementation of tSNE that lays out a graph
        directly, on the graph that `make_graph` created. The coordinates are
        saved in the cell metadata table. To get a better understanding of how
        the parameters affect the embedding, check this out:
        http://t-sne-pi.cs.duke.edu/

        This needs the optional `sgtsnepi` package, which can be installed with:
        pip install scarf[tsne]. `sgtsnepi` runs on one thread.

        Args:
            from_assay: Name of assay to be used. If no value is provided then the default assay will be used.
            cell_key: Cell key. Should be same as the one that was used in the desired graph. By default, the cell
                      key of the latest graph of the assay is used.
            feat_key:  Feature key. Should be same as the one that was used in the desired graph. By default, the latest
                       used feature for the given assay will be used.
            symmetric_graph: This parameter is forwarded to `load_graph` and is same as there. (Default value: False)
            graph_upper_only: This parameter is forwarded to `load_graph` and is same as there. (Default value: False)
            ini_embed: Initial embedding coordinates for the cells in cell_key, with one row per cell and one column
                       per tSNE dimension. If no value is provided then the initial embedding is obtained using
                       `_get_ini_embed`.
            tsne_dims: Number of tSNE dimensions to compute (Default value: 2)
            lambda_scale: λ rescaling parameter (Default value: 1.0)
            max_iter: Maximum number of iterations (Default value: 500)
            early_iter: Number of early exaggeration iterations (Default value: 200)
            alpha: Early exaggeration multiplier (Default value: 10)
            box_h: Grid side length (accuracy control). Lower values might drastically slow down
                   the algorithm (Default value: 0.7)
            label: base label for tSNE dimensions in the cell metadata column (Default value: 'tSNE')
            verbose: If True (default) then `sgtsnepi` writes its log to the standard output. If False, the log is
                     discarded.

        Returns:
        """
        from ..tsne import require_sgtsnepi, run_sgtsne, sgtsne_settings

        # A missing package or a wrong setting stops the run before the graph is loaded.
        require_sgtsnepi()
        settings = sgtsne_settings(
            tsne_dims=tsne_dims,
            lambda_scale=lambda_scale,
            max_iter=max_iter,
            early_iter=early_iter,
            alpha=alpha,
            box_h=box_h,
        )
        from_assay, cell_key, feat_key = self._get_latest_keys(
            from_assay, cell_key, feat_key
        )
        graph = self.load_graph(
            from_assay=from_assay,
            cell_key=cell_key,
            feat_key=feat_key,
            symmetric=symmetric_graph,
            upper_only=graph_upper_only,
        )
        if ini_embed is None:
            ini_embed = self._get_ini_embed(from_assay, cell_key, feat_key, tsne_dims)
        emb = run_sgtsne(graph, ini_embed, settings, verbose=verbose)
        for i in range(tsne_dims):
            self.cells.insert(
                self._col_renamer(from_assay, cell_key, f"{label}{i + 1}"),
                emb[:, i],
                key=cell_key,
                overwrite=True,
            )

    def run_umap(
        self,
        from_assay: Optional[str] = None,
        cell_key: Optional[str] = None,
        feat_key: Optional[str] = None,
        symmetric_graph: Optional[bool] = False,
        graph_upper_only: Optional[bool] = False,
        ini_embed: Optional[np.ndarray] = None,
        umap_dims: int = 2,
        spread: float = 2.0,
        min_dist: float = 1,
        n_epochs: int = 300,
        repulsion_strength: float = 1.0,
        initial_alpha: float = 1.0,
        negative_sample_rate: float = 5,
        use_density_map: bool = False,
        dens_lambda: float = 2.0,
        dens_frac: float = 0.3,
        dens_var_shift: float = 0.1,
        random_seed: int = 4444,
        label: str = "UMAP",
        integrated_graph: Optional[str] = None,
        parallel: bool = False,
        nthreads: Optional[int] = None,
    ) -> None:
        """Runs UMAP algorithm using the precomputed cell-neighbourhood graph.
        The calculated UMAP coordinates are saved in the cell metadata table.

        Args:
            from_assay: Name of assay to be used. If no value is provided then the default assay will be used.
            cell_key: Cell key. Should be same as the one that was used in the desired graph. By default, the cell
                      key of the latest graph of the assay is used.
            feat_key: Feature key. Should be same as the one that was used in the desired graph. By default, the latest
                      used feature for the given assay will be used.
            symmetric_graph: This parameter is forwarded to `load_graph` and is same as there. (Default value: False)
            graph_upper_only: This parameter is forwarded to `load_graph` and is same as there. (Default value: False)
            ini_embed: Initial embedding coordinates for the cells in cell_key. Should have the same number of columns
                       as umap_dims. If not value is provided then the initial embedding is obtained using
                       `get_ini_embed`.
            umap_dims: Number of dimensions of UMAP embedding (Default value: 2)
            spread: Same as spread in UMAP package.  The effective scale of embedded points. In combination with
                    ``min_dist`` this determines how clustered/clumped the embedded points are.
            min_dist: Same as min_dist in UMAP package. The effective minimum distance between embedded points.
                      Smaller values will result in a more clustered/clumped embedding where nearby points on the
                      manifold are drawn closer together, while larger values will result on a more even dispersal of
                      points. The value should be set relative to the ``spread`` value, which determines the scale at
                      which embedded points will be spread out. (Default value: 1)
            n_epochs: Same as n_epochs in UMAP package. The number of epochs to be used in optimizing the
                      low dimensional embedding. Larger values may result in more accurate embeddings.
                      (Default value: 300)
            repulsion_strength: Same as repulsion_strength in UMAP package. Weighting applied to negative samples in
                                low dimensional embedding optimization. Values higher than one will result in greater
                                weight being given to negative samples. (Default value: 1.0)
            initial_alpha: Same as learning_rate in UMAP package. The initial learning rate for the embedding
                           optimization. (Default value: 1.0)
            negative_sample_rate: Same as negative_sample_rate in UMAP package. The number of negative samples to
                                  select per positive sample in the optimization process. Increasing this value will
                                  result in greater repulsive force being applied, greater optimization cost, but
                                  slightly more accuracy. (Default value: 5)
            use_density_map:
            dens_lambda:
            dens_frac:
            dens_var_shift:
            random_seed: (Default value: 4444)
            label: base label for UMAP dimensions in the cell metadata column (Default value: 'UMAP')
            integrated_graph:
            parallel: Whether to run UMAP in parallel mode. Setting value to True will use `nthreads` threads.
                      The results are not reproducible in parallel mode. (Default value: False)
            nthreads: If parallel=True then this number of threads will be used to run UMAP. By default, the `nthreads`
                      attribute of the class is used. (Default value: None)

        Returns:
        """
        from ..umap import fit_transform
        from ..utils import get_log_level

        from_assay, cell_key, feat_key = self._get_latest_keys(
            from_assay, cell_key, feat_key
        )
        graph_loc = None
        if integrated_graph is not None:
            graph_loc = f"{self._integratedGraphsLoc}/{integrated_graph}"
            if graph_loc not in self.zw:
                raise KeyError(
                    f"ERROR: An integrated graph with label: {integrated_graph} does not exist"
                )
        graph = self.load_graph(
            from_assay=from_assay,
            cell_key=cell_key,
            feat_key=feat_key,
            symmetric=symmetric_graph,
            upper_only=graph_upper_only,
            graph_loc=graph_loc,
        )

        if ini_embed is None:
            ini_embed = self._get_ini_embed(from_assay, cell_key, feat_key, umap_dims)
        if nthreads is None:
            nthreads = self.nthreads
        verbose = False
        if get_log_level() <= 20:
            verbose = True

        if use_density_map:
            if integrated_graph is not None:
                logger.warning(
                    "DensMap is not available for integrated graphs. Will run without UMAP without DensMap"
                )
            graph_loc = self._get_latest_graph_loc(from_assay, cell_key, feat_key)
            knn_loc = graph_loc.rsplit("/", 1)[0]
            logger.trace(f"Loading KNN dists and indices from {knn_loc}")
            dists = self.zw[knn_loc]["distances"][:]
            indices = self.zw[knn_loc]["indices"][:]
            dmat = csr_matrix(
                (
                    dists.flatten(),
                    (
                        np.repeat(range(indices.shape[0]), indices.shape[1]),
                        indices.flatten(),
                    ),
                ),
                shape=(indices.shape[0], indices.shape[0]),
            )
            # dmat = dmat.maximum(dmat.transpose()).todok()
            logger.trace(f"Created sparse KNN dists and indices")
            densmap_kwds = {
                "lambda": dens_lambda,
                "frac": dens_frac,
                "var_shift": dens_var_shift,
                "n_neighbors": dists.shape[1],
                "knn_dists": dmat,
            }
        else:
            densmap_kwds = {}

        t, a, b = fit_transform(
            graph=graph.tocoo(),
            ini_embed=ini_embed,
            spread=spread,
            min_dist=min_dist,
            n_epochs=n_epochs,
            random_seed=random_seed,
            repulsion_strength=repulsion_strength,
            initial_alpha=initial_alpha,
            negative_sample_rate=negative_sample_rate,
            densmap_kwds=densmap_kwds,
            parallel=parallel,
            nthreads=nthreads,
            verbose=verbose,
        )

        if integrated_graph is not None:
            from_assay = integrated_graph
        for i in range(umap_dims):
            self.cells.insert(
                self._col_renamer(from_assay, cell_key, f"{label}{i + 1}"),
                t[:, i],
                key=cell_key,
                overwrite=True,
            )
        return None

    def run_leiden_clustering(
        self,
        from_assay: Optional[str] = None,
        cell_key: Optional[str] = None,
        feat_key: Optional[str] = None,
        resolution: float = 1.0,
        integrated_graph: Optional[str] = None,
        symmetric_graph: bool = False,
        graph_upper_only: bool = False,
        label: str = "leiden_cluster",
        random_seed: int = 4444,
    ) -> None:
        """Executes Leiden graph clustering algorithm on the cell-neighbourhood
        graph and saves cluster identities in the cell metadata column. This
        needs the optional `leidenalg` package, which can be installed with:
        pip install scarf[leiden]

        The edge weights of the graph are used: cells joined by heavier edges
        are more likely to share a cluster.

        Args:
            from_assay: Name of assay to be used. If no value is provided then the default assay will be used.
            cell_key: Cell key. Should be same as the one that was used in the desired graph. By default, the cell
                      key of the latest graph of the assay is used.
            feat_key:  Feature key. Should be same as the one that was used in the desired graph. By default, the latest
                       used feature for the given assay will be used.
            resolution: Resolution parameter for `RBConfigurationVertexPartition` configuration
            integrated_graph:
            symmetric_graph: This parameter is forwarded to `load_graph` and is same as there. (Default value: False)
            graph_upper_only: This parameter is forwarded to `load_graph` and is same as there. (Default value: False)
            label: base label for cluster identity in the cell metadata column (Default value: 'leiden_cluster')
            random_seed: (Default value: 4444)

        Returns:
        """
        try:
            # noinspection PyPackageRequirements
            import leidenalg
        except ImportError:
            raise ImportError(
                "ERROR: 'leidenalg' package is not installed. Scarf does not install it by default "
                "because it is licensed under the GPL-3.0-or-later. Install it with: "
                "pip install scarf[leiden]. Also, consider running Paris instead of Leiden "
                "clustering using `run_clustering` method"
            )
        # noinspection PyPackageRequirements
        import igraph  # python-igraph

        from_assay, cell_key, feat_key = self._get_latest_keys(
            from_assay, cell_key, feat_key
        )
        graph_loc = None
        if integrated_graph is not None:
            graph_loc = f"{self._integratedGraphsLoc}/{integrated_graph}"
            if graph_loc not in self.zw:
                raise KeyError(
                    f"ERROR: An integrated graph with label: {integrated_graph} does not exist"
                )
        graph = self.load_graph(
            from_assay=from_assay,
            cell_key=cell_key,
            feat_key=feat_key,
            symmetric=symmetric_graph,
            upper_only=graph_upper_only,
            graph_loc=graph_loc,
        )
        # A COO copy gives the edges and their weights in the same order for
        # every sparse format that `load_graph` returns.
        edges = graph.tocoo(copy=True)
        edges.eliminate_zeros()
        g = igraph.Graph()
        g.add_vertices(graph.shape[0])
        g.add_edges(list(zip(edges.row, edges.col)))
        g.es["weight"] = edges.data
        part = leidenalg.find_partition(
            g,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=resolution,
            seed=random_seed,
        )

        if integrated_graph is not None:
            from_assay = integrated_graph
        self.cells.insert(
            self._col_renamer(from_assay, cell_key, label),
            np.array(part.membership) + 1,
            fill_value=-1,
            key=cell_key,
            overwrite=True,
        )
        return None

    def run_clustering(
        self,
        from_assay: Optional[str] = None,
        cell_key: Optional[str] = None,
        feat_key: Optional[str] = None,
        n_clusters: Optional[int] = None,
        integrated_graph: Optional[str] = None,
        symmetric_graph: bool = False,
        graph_upper_only: bool = False,
        balanced_cut: bool = False,
        max_size: Optional[int] = None,
        min_size: Optional[int] = None,
        max_distance_fc: float = 2,
        force_recalc: bool = False,
        label: str = "cluster",
    ) -> None:
        """Executes Paris clustering algorithm
        (https://arxiv.org/pdf/1806.01664.pdf) on the cell-neighbourhood graph.
        The algorithm captures the multiscale structure of the graph in to an
        ordinary dendrogram structure. The distances in the dendrogram are
        based on probability of sampling node (aka cell) pairs. These methods
        create this dendrogram if it doesn't already exist for the graph and
        induces either a straight cut or balanced cut to obtain clusters of
        cells.

        Args:
            from_assay: Name of assay to be used. If no value is provided then the default assay will be used.
            cell_key: Cell key. Should be same as the one that was used in the desired graph. By default, the cell
                      key of the latest graph of the assay is used.
            feat_key:  Feature key. Should be same as the one that was used in the desired graph. By default, the latest
                       used feature for the given assay will be used.
            n_clusters: Number of desired clusters (required if balanced_cut is False)
            integrated_graph:
            symmetric_graph: This parameter is forwarded to `load_graph` and is same as there. (Default value: True)
            graph_upper_only: This parameter is forwarded to `load_graph` and is same as there. (Default value: True)
            balanced_cut: If True, then uses the balanced cut algorithm as implemented in ``BalancedCut`` to obtain
                          clusters (Default value: False)
            max_size: Same as `max_size` in ``BalancedCut``. The limit for a maximum number of cells in a cluster.
                      This parameter value is required if `balanced_cut` is True.
            min_size: Same as `min_size` in ``BalancedCut``. The limit for a minimum number of cells in a cluster.
                      This parameter value is required if `balanced_cut` is True.
            max_distance_fc:  Same as `max_distance_fc` in ``BalancedCut``. The threshold of ratio of distance between
                              two clusters beyond which they will not be merged. (Default value: 2)
            force_recalc: Forces recalculation of dendrogram even if one already exists for the graph
            label: Base label for cluster identity in the cell metadata column (Default value: 'cluster')

        Returns:
            None
        """
        import sknetwork as skn

        if balanced_cut is False:
            if n_clusters is None:
                raise ValueError(
                    "ERROR: Please provide a value for n_clusters parameter. We are working on making "
                    "this parameter free"
                )
        else:
            if n_clusters is not None:
                logger.info(
                    "Using balanced cut method for cutting dendrogram. `n_clusters` will be ignored."
                )
            if max_size is None or min_size is None:
                raise ValueError(
                    "ERROR: Please provide value for max_size and min_size"
                )

        from_assay, cell_key, feat_key = self._get_latest_keys(
            from_assay, cell_key, feat_key
        )

        graph_loc = self._get_latest_graph_loc(from_assay, cell_key, feat_key)
        if integrated_graph is not None:
            graph_loc = f"{self._integratedGraphsLoc}/{integrated_graph}"
            if graph_loc not in self.zw:
                raise KeyError(
                    f"ERROR: An integrated graph with label: {integrated_graph} does not exist"
                )
            self._check_cells_of_graph(graph_loc, cell_key)

        dendrogram_loc = f"{graph_loc}/dendrogram"
        # tuple are changed to list when saved as zarr attrs
        if self._is_finished(dendrogram_loc) and force_recalc is False:
            dendrogram = self.zw[dendrogram_loc][:]
            logger.info("Using existing dendrogram")
        else:
            paris = skn.hierarchy.Paris(reorder=False)
            graph = self.load_graph(
                from_assay=from_assay,
                cell_key=cell_key,
                feat_key=feat_key,
                symmetric=symmetric_graph,
                upper_only=graph_upper_only,
                graph_loc=graph_loc,
            )
            dendrogram = paris.fit_transform(graph)
            dendrogram[dendrogram == np.inf] = 0
            self._delete_result(dendrogram_loc)
            g = create_zarr_dataset(
                self.zw[graph_loc],
                dendrogram_loc.rsplit("/", 1)[1],
                (5000,),
                "f8",
                (graph.shape[0] - 1, 4),
            )
            g[:] = dendrogram
            self._finish_result(dendrogram_loc)
        set_attrs(self.zw[graph_loc], {"latest_dendrogram": dendrogram_loc})

        if balanced_cut:
            from ..dendrogram import BalancedCut

            labels = BalancedCut(
                dendrogram, max_size, min_size, max_distance_fc
            ).get_clusters()
            logger.info(f"{len(set(labels))} clusters found")
        else:
            labels = skn.hierarchy.cut_straight(dendrogram, n_clusters=n_clusters) + 1

        if integrated_graph is not None:
            from_assay = integrated_graph
        self.cells.insert(
            self._col_renamer(from_assay, cell_key, label),
            labels,
            fill_value=-1,
            key=cell_key,
            overwrite=True,
        )

    def run_topacedo_sampler(
        self,
        from_assay: Optional[str] = None,
        cell_key: Optional[str] = None,
        feat_key: Optional[str] = None,
        cluster_key: Optional[str] = None,
        use_k: Optional[int] = None,
        density_depth: int = 2,
        density_bandwidth: float = 5.0,
        max_sampling_rate: float = 0.05,
        min_sampling_rate: float = 0.01,
        min_cells_per_group: int = 3,
        snn_bandwidth: float = 5.0,
        seed_reward: float = 3.0,
        non_seed_reward: float = 0,
        edge_cost_multiplier: float = 1.0,
        edge_cost_bandwidth: float = 10.0,
        save_sampling_key: str = "sketched",
        save_density_key: str = "cell_density",
        save_mean_snn_key: str = "snn_value",
        save_seeds_key: str = "sketch_seeds",
        rand_state: int = 4466,
        return_edges: bool = False,
    ) -> Union[None, List]:
        """Perform sub-sampling (aka sketching) of cells using TopACeDo
        algorithm. Sub-sampling required that cells are partitioned in cluster
        already. Since, sub-sampling is dependent on cluster information,
        having, large number of homogeneous and even sized cluster improves
        sub-sampling results.

        Args:
            from_assay: Name of assay to be used. If no value is provided then the default assay will be used.
            cell_key: Cell key. Should be same as the one that was used in the desired graph. By default, the cell
                      key of the latest graph of the assay is used.
            feat_key: Feature key. Should be same as the one that was used in the desired graph. By default, the latest
                       used feature for the given assay will be used.
            cluster_key: Name of the column in cell metadata table where cluster information is stored.
            use_k: Number of top k-nearest neighbours to retain in the graph over which downsampling is performed.
                   BY default all neighbours are used. (Default value: None)
            density_depth: Same as 'search_depth' parameter in `calc_neighbourhood_density`. (Default value: 2)
            density_bandwidth: This value is used to scale the penalty affected by neighbourhood density. Higher values
                               will lead to a larger penalty. (Default value: 5.0)
            max_sampling_rate: Maximum fraction of cells to sample from each group. The effective sampling rate is lower
                               than this value depending on the neighbourhood degree and SNN density of cells.
                               Should be greater than 0 and less than 1. (Default value: 0.05)
            min_sampling_rate: Minimum sampling rate. Effective sampling rate is not allowed to be lower than this
                               value. Should be greater than 0 and less than 1. (Default value: 0.01)
            min_cells_per_group: Minimum number of cells to sample from each group. (Default value: 3)
            snn_bandwidth: Bandwidth for the shared nearest neighbour award. Clusters with higher mean SNN values get
                           lower sampling penalty. This value, is raised to mean SNN value of the cluster to obtain
                           sampling reward of the cluster. (Default value: 5.0)
            seed_reward: Reward/prize value for seed nodes. (Default value: 3.0)
            non_seed_reward: Reward/prize for non-seed nodes. (Default value: 0)
            edge_cost_multiplier: This value is multiplier to each edge's cost. Higher values will make graph traversal
                                  costly and might lead to removal of poorly connected nodes (Default value: 1.0)
            edge_cost_bandwidth: This value is raised to edge cost to get an adjusted edge cost (Default value: 10.0)
            save_sampling_key: base label for marking the cells that were sampled into a cell metadata column
                               (Default value: 'sketched')
            save_density_key: base label for saving the cell neighbourhood densities into a cell metadata column
                              (Default value: 'cell_density')
            save_mean_snn_key: base label for saving the SNN value for each cell (identified by topacedo sampler) into
                               a cell metadata column (Default value: 'snn_value')
            save_seeds_key: base label for saving the seed cells (identified by topacedo sampler) into a cell
                            metadata column (Default value: 'sketch_seeds')
            rand_state: A random values to set seed while sampling cells from a cluster randomly. (Default value: 4466)
            return_edges: If True, then steiner nodes and edges are returned. (Default value: False)

        Returns:
        """

        try:
            from topacedo import TopacedoSampler
        except ImportError as error:
            raise ImportError(
                "run_topacedo_sampler needs the topacedo package, which could not "
                "be imported. Install it with: pip install topacedo"
            ) from error
        _require_working_pcst_fast()

        from_assay, cell_key, feat_key = self._get_latest_keys(
            from_assay, cell_key, feat_key
        )
        if cluster_key is None:
            raise ValueError("ERROR: Please provide a value for cluster key")
        clusters = pd.Series(self.cells.fetch(cluster_key, key=cell_key))
        graph = self.load_graph(
            from_assay=from_assay,
            cell_key=cell_key,
            feat_key=feat_key,
            symmetric=False,
            upper_only=False,
            use_k=use_k,
        )
        graph_loc = self._get_latest_graph_loc(from_assay, cell_key, feat_key)
        if self._is_finished(f"{graph_loc}/dendrogram"):
            dendrogram = self.zw[f"{graph_loc}/dendrogram"][:]
        else:
            raise KeyError(
                "ERROR: Couldn't find the dendrogram for clustering. Please note that "
                "TopACeDo requires a dendrogram from Paris clustering."
            )

        if len(clusters) != graph.shape[0]:
            raise ValueError(
                f"ERROR: cluster information exists for {len(clusters)} cells while graph has "
                f"{graph.shape[0]} cells."
            )
        sampler = TopacedoSampler(
            graph,
            clusters.values,
            dendrogram,
            density_depth,
            density_bandwidth,
            max_sampling_rate,
            min_sampling_rate,
            min_cells_per_group,
            snn_bandwidth,
            seed_reward,
            non_seed_reward,
            edge_cost_multiplier,
            edge_cost_bandwidth,
            rand_state,
        )
        nodes, edges = sampler.run()
        a = np.zeros(self.cells.fetch_all(cell_key).sum()).astype(bool)
        a[nodes] = True
        key = self._col_renamer(from_assay, cell_key, save_sampling_key)
        self.cells.insert(key, a, fill_value=False, key=cell_key, overwrite=True)
        logger.debug(f"Sketched cells saved under column '{key}'")

        key = self._col_renamer(from_assay, cell_key, save_density_key)
        self.cells.insert(key, sampler.densities, key=cell_key, overwrite=True)
        logger.debug(f"Cell neighbourhood densities saved under column: '{key}'")

        key = self._col_renamer(from_assay, cell_key, save_mean_snn_key)
        self.cells.insert(key, sampler.meanSnn, key=cell_key, overwrite=True)
        logger.debug(f"Mean SNN values saved under column: '{key}'")

        a = np.zeros(self.cells.fetch_all(cell_key).sum()).astype(bool)
        a[sampler.seeds] = True
        key = self._col_renamer(from_assay, cell_key, save_seeds_key)
        self.cells.insert(key, a, fill_value=False, key=cell_key, overwrite=True)
        logger.debug(f"Seed cells saved under column: '{key}'")

        if return_edges:
            return edges

    def get_imputed(
        self,
        from_assay: Optional[str] = None,
        cell_key: Optional[str] = None,
        feature_name: Optional[str] = None,
        feat_key: Optional[str] = None,
        t: int = 2,
        cache_operator: bool = True,
    ) -> np.ndarray:
        """

        Args:
            from_assay: Name of assay to be used. If no value is provided then the default assay will be used.
            cell_key: Cell key. Should be same as the one that was used in the desired graph. By default, the cell
                      key of the latest graph of the assay is used.
            feature_name: Name of the feature to be imputed
            feat_key: Feature key. Should be same as the one that was used in the desired graph. By default, the latest
                       used feature for the given assay will be used.
            t: Same as the t parameter in MAGIC. Higher values lead to larger diffusion of values. Too large values
               can slow down the algorithm and cause over-smoothening. (Default value: 2)
            cache_operator: Whether to keep the diffusion operator in memory after the method returns. Can be useful
                            to set to True if many features are to imputed in a batch but can lead to increased memory
                            usage. (Default value: True)

        Returns:
            An array of imputed values for the given feature

        """

        def calc_diff_operator(g: csr_matrix, to_power: int) -> coo_matrix:
            d = np.ravel(g.sum(axis=1))
            d[d != 0] = 1 / d[d != 0]
            n = g.shape[0]
            d = csr_matrix((d, (range(n), range(n))), shape=[n, n])
            return d.dot(g).__pow__(to_power).tocoo()

        from_assay, cell_key, feat_key = self._get_latest_keys(
            from_assay, cell_key, feat_key
        )
        if feature_name is None:
            raise ValueError(
                "ERROR: Please provide name for the feature to be imputed. It can, for example, "
                "be a gene name."
            )
        data = self.get_cell_vals(
            from_assay=from_assay, cell_key=cell_key, k=feature_name
        )

        graph_loc = self._get_latest_graph_loc(from_assay, cell_key, feat_key)
        magic_loc = f"{graph_loc}/magic_{t}"
        if self._is_finished(magic_loc):
            logger.info("Using existing MAGIC diffusion operator")
            if self._cachedMagicOperatorLoc == magic_loc:
                diff_op = self._cachedMagicOperator
            else:
                n_cells, _ = self._get_graph_ncells_k(graph_loc)
                store = self.zw[magic_loc]
                diff_op = coo_matrix(
                    (store["data"][:], (store["row"][:], store["col"][:])),
                    shape=(n_cells, n_cells),
                )
                if cache_operator:
                    self._cachedMagicOperator = diff_op
                    self._cachedMagicOperatorLoc = magic_loc
                else:
                    self._cachedMagicOperator = None
                    self._cachedMagicOperatorLoc = None
        else:
            graph = self.load_graph(
                from_assay=from_assay,
                cell_key=cell_key,
                feat_key=feat_key,
                symmetric=True,
                upper_only=False,
            )
            diff_op = calc_diff_operator(graph, t)
            shape = diff_op.data.shape
            store = self._new_result(magic_loc)
            for i, j in zip(["row", "col", "data"], ["uint32", "uint32", "float32"]):
                zg = create_zarr_dataset(store, i, (1000000,), j, shape)
                zg[:] = diff_op.__getattribute__(i)
            self._finish_result(magic_loc)
            set_attrs(self.zw[graph_loc], {"latest_magic": magic_loc})
            if cache_operator:
                self._cachedMagicOperator = diff_op
                self._cachedMagicOperatorLoc = magic_loc
            else:
                self._cachedMagicOperator = None
                self._cachedMagicOperatorLoc = None
        return diff_op.dot(data)

    def run_pseudotime_scoring(
        self,
        from_assay: Optional[str] = None,
        cell_key: Optional[str] = None,
        subset_cell_key: Optional[str] = None,
        feat_key: Optional[str] = None,
        n_singular_vals: int | None = None,
        source_sink_key: Optional[str] = None,
        sources: Optional[List] = None,
        sinks: Optional[List] = None,
        ss_vec: Optional[np.ndarray] = None,
        min_max_norm_ptime: bool = True,
        random_seed: int | None = None,
        label: str = "pseudotime",
        method: Literal["untruncated", "truncated"] = "untruncated",
    ) -> None:
        """
        Calculate differentiation potential of cells with the population balance analysis (PBA) approach published
        in Weinreb et al. 2018, PNAS. The potential is the Moore-Penrose pseudoinverse of the random walk normalized
        Laplacian matrix of the reference graph, L_rw = I-A/D, applied to a vector that marks source and sink cells.
        Pseudotime rises from the sources to the sinks. The calculation is done by `compute_pseudotime` of CyteArc.

        `method` sets how much of the pseudoinverse is used. The default, 'untruncated', solves for the potential
        over all the singular values of the Laplacian. 'truncated' uses only the smallest ones, as many as
        `n_singular_vals` asks for. It is slower on large graphs, and gives the scores of Scarf 0.36.0 and earlier.

        Pseudotime is defined within one connected component of the graph. When the selected cells form several
        components, only the largest one is scored and a warning reports the sizes. With equal sizes, the
        component that holds the lowest cell index is scored. The other selected cells get NaN, like the cells
        outside the selection, and the source and sink labels are balanced over the scored cells only. To score
        another component, mark its cells in a cell metadata column and provide that column as `subset_cell_key`.

        The scores are saved in the cell metadata column `<assay>_<label>`, or `<assay>_<cell key>_<label>` when
        the scored cells have a cell key other than 'I'. The number of scored cells is the number of values in
        that column that are not NaN. `run_pseudotime_aggregation` needs at least twice its `window_size` of them.

        Args:
            from_assay: Name of assay to be used. If no value is provided then the default assay will be used.
            cell_key: Cell key. Should be same as the one that was used in the desired graph. By default, the cell
                      key of the latest graph of the assay is used.
            subset_cell_key: Cell key for the subset of cells for which pseudotime scoring is to be performed.
            feat_key: Feature key. Should be same as the one that was used in the desired graph. By default, the latest
                        used feature for the given assay will be used.
            n_singular_vals: Number of the smallest singular values to use, at least 2. Setting it needs
                             method='truncated', which uses 30 if no value is provided. One of the values is always
                             zero and is left out. The number is reduced, with a warning, when fewer cells are scored
                             than it needs.
            source_sink_key: Name of a column from cell attributes table that shall be used for fetching source and
                             sink groups. Usually this will a column containing cell cluster/group identities.
            sources: A list of group/clusters ids from `source_sink_key` column to be treated as sources. Sources are
                     usually progenitor/precursor or other actively dividing cell states.
            sinks: A list of group/clusters ids from `source_sink_key` column to be treated as sinks. Sinks are usually
                   more differentiated (or terminally differentiated) cell states.
            ss_vec: A vector that contains source sink values for each selected cell. If not provided then, this vector
                    is internally computed using the `sources` and `sinks` parameter, and these are not used if it is
                    provided. This vector should add up to 0 and should have negative values for source cells and
                    positive values for sink cells. If it does not add up to 0 over the scored cells alone, they are
                    scored with a warning.
            min_max_norm_ptime: Whether to perform min-max normalization on the final pseudotime values so that values
                                are in 0 to 1 range. (Default: True)
            random_seed: A random seed for the decomposition. Setting it needs method='truncated', which uses 4444
                         if no value is provided.
            label: label: Base label for pseudotime in the cell metadata column (Default value: 'pseudotime')
            method: Either 'untruncated' or 'truncated'. (Default value: 'untruncated')

        Returns:

        Raises:
            ValueError: If no source, sink or `ss_vec` is provided, or if sources or sinks are provided without
                        `source_sink_key`. If a label is both a source and a sink, or if no scored cell has it. If
                        all scored cells are sources or sinks, in unequal numbers. If `ss_vec` does not add up to 0,
                        or has the same value for all scored cells. If the graph was made from other cells than
                        `cell_key` selects now. If the graph has negative weights, connects
                        fewer than 4 of the selected cells, or joins parts of them only by links too weak for an
                        accurate solution. If `n_singular_vals` is less than 2. If `n_singular_vals` or `random_seed`
                        is provided without method='truncated'.

        """

        from cytearc.trajectory import compute_pseudotime

        if source_sink_key is None:
            if sources is not None or sinks is not None:
                raise ValueError(
                    "`sources` and `sinks` are values of the `source_sink_key` column. Provide `source_sink_key` "
                    "with them."
                )
            if ss_vec is None:
                raise ValueError(
                    "Pseudotime scoring needs source or sink cells. Provide `source_sink_key` with `sources`, "
                    "`sinks` or both, or provide a custom vector `ss_vec`."
                )
        elif ss_vec is not None:
            logger.warning(
                "Sources/sinks from `source_sink_key` will not be used because custom vector `ss_vec` is "
                "provided"
            )
            source_sink_key = sources = sinks = None

        from_assay, cell_key, feat_key = self._get_latest_keys(
            from_assay, cell_key, feat_key
        )
        if subset_cell_key is None:
            subset_cell_key = cell_key
            cell_idx = self.cells.fetch(subset_cell_key, key=cell_key)
        else:
            cell_idx = self.cells.fetch(subset_cell_key, key=cell_key)
            if cell_idx.sum() != self.cells.fetch_all(subset_cell_key).sum():
                raise ValueError("subset_cell_key is not a complete subset of cell_key")

        graph = self.load_graph(
            from_assay=from_assay,
            cell_key=cell_key,
            feat_key=feat_key,
            symmetric=True,
            upper_only=False,
        )
        if cell_idx.shape[0] != cell_idx.sum():
            graph = graph[cell_idx][:, cell_idx]

        with cytearc_output():
            ptime = compute_pseudotime(
                graph,
                method=method,
                n_singular_vals=n_singular_vals,
                source_sink=(
                    None
                    if source_sink_key is None
                    else self.cells.fetch(source_sink_key, key=subset_cell_key)
                ),
                sources=sources,
                sinks=sinks,
                ss_vec=ss_vec,
                min_max_norm_ptime=min_max_norm_ptime,
                random_seed=random_seed,
            )
        self.cells.insert(
            self._col_renamer(from_assay, subset_cell_key, label),
            ptime,
            key=subset_cell_key,
            overwrite=True,
        )
        return None

    def integrate_assays(
        self,
        assays: List[str],
        label: str,
        method: str = "snn",
        chunk_size: int = 10000,
    ) -> None:
        """Merges KNN graphs of two or more assays from within the same
        DataStore. The input KNN graphs should have been constructed on the
        same set of cells and should each have been constructed with equal
        number of neighbours (parameter: k) The merged KNN graph has the same
        size and shape as the input graphs.

        Args:
            assays: Name of the input assays. The latest constructed graph from each assay is used.
            label: Label for integrated graph
            method: Choose a method for modality integration. Available options: 'snn': Shared nearest neighbour
                    approach and 'wnn': Weighted nearest neighbor approach based on Hao et. alm Cell 2022.
            chunk_size: number of cells to be loaded at a time while reading and writing the graph

        Returns: None
        """
        from ..knn_utils import merge_graphs, wnn_integration

        label = member_name(label, "label")

        def load_pca_knn(assay_name):
            g = self.load_graph(
                from_assay=assay_name,
                cell_key=None,
                feat_key=None,
                symmetric=False,
                upper_only=False,
            ).tocsr()
            levels = self._knn_loc_levels(self._get_latest_knn_loc(assay_name))
            reduction = self.zw["/".join(levels[:3])]
            if self.zw["/".join(levels[:4])].attrs.get("isHarmonized"):
                # The values that the neighbours in the graph were found with
                return g, self._harmonized_data("/".join(levels[:3]))[:]
            data = from_zarr(self.zw["/".join(levels[:2])]["data"], inline_array=True)
            if "reduction" not in reduction:
                logger.warning(
                    f"No dimension reduction was user for {assay_name} data. "
                    f"Memory consumption will be high."
                )
                return g, data.compute()
            return g, data.dot(reduction["reduction"][:]).compute()

        if method == "snn":
            merged_graph = []
            for assay in assays:
                if assay not in self.assay_names:
                    raise ValueError(f"ERROR: Assay {assay} was not found.")
                merged_graph.append(
                    self.load_graph(
                        from_assay=assay,
                        cell_key=None,
                        feat_key=None,
                        symmetric=False,
                        upper_only=False,
                    ).tocsr()
                )
            merged_graph = merge_graphs(merged_graph)
        elif method == "wnn":
            if len(assays) != 2:
                raise ValueError(
                    "WNN integration in Scarf can currently be performed using only two assays"
                )
            g1, ld1 = load_pca_knn(assays[0])
            g2, ld2 = load_pca_knn(assays[1])
            merged_graph = wnn_integration(
                assays[0], g1, ld1, assays[1], g2, ld2, self.nthreads
            )
        else:
            raise ValueError(
                f"Method {method} not supported, choose one of these: 'snn', 'wnn'"
            )

        cells_hashes = {
            hash(tuple(self.cells.active_index(self._get_latest_cell_key(x))))
            for x in assays
        }
        if len(cells_hashes) > 1:
            raise ValueError(
                "ERROR: The latest graphs of the assays were made from different cells. Run `make_graph` "
                "for each assay with cell keys that select the same cells"
            )

        n_cells = merged_graph.shape[0]
        n_neighbors = int(merged_graph.size / n_cells)

        ig_loc = self._integratedGraphsLoc
        if ig_loc not in self.zw:
            self.zw.create_group(ig_loc)
        store = self._new_result(f"{ig_loc}/{label}")
        set_attrs(
            store,
            {
                "n_cells": n_cells,
                "n_neighbors": n_neighbors,
                "cells_hash": cells_hashes.pop(),
            },
        )

        zge = create_zarr_dataset(
            store,
            f"edges",
            (chunk_size,),
            (np.uint32, np.uint32),
            (n_cells * n_neighbors, 2),
        )
        zgw = create_zarr_dataset(
            store, f"weights", (chunk_size,), np.float64, (n_cells * n_neighbors)
        )

        zge[:, 0] = merged_graph.row
        zge[:, 1] = merged_graph.col
        zgw[:] = merged_graph.data
        self._finish_result(f"{ig_loc}/{label}")


def _require_working_pcst_fast() -> None:
    """Raises RuntimeError when the installed pcst-fast gives a wrong answer.

    TopACeDo selects cells with pcst-fast. The wheels of pcst-fast 1.0.10 were
    compiled against NumPy 1. Under NumPy 2 they return arrays of zeros and
    raise nothing, so the sampler would keep a single cell. A pcst-fast that is
    compiled from source against the installed NumPy is correct. The check
    solves a path of four nodes whose answer is known: the two nodes with a
    prize and the node between them.
    """
    import pcst_fast

    edges = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int64)
    prizes = np.array([10.0, 0.0, 10.0, 0.0])
    costs = np.ones(3)
    nodes, kept_edges = pcst_fast.pcst_fast(edges, prizes, costs, -1, 1, "strong", 0)
    if sorted(nodes.tolist()) != [0, 1, 2] or sorted(kept_edges.tolist()) != [0, 1]:
        raise RuntimeError(
            "The installed pcst-fast, which TopACeDo uses to select cells, returns "
            f"wrong results with NumPy {np.__version__}: its prebuilt wheels were "
            "compiled against NumPy 1. Reinstall it from source with: "
            "pip install --force-reinstall --no-deps --no-binary pcst-fast pcst-fast"
        )
