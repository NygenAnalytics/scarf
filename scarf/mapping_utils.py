"""Utility functions for the mapping."""

from typing import Tuple

import numpy as np
import pandas as pd
import zarr
from dask.array import from_zarr

from .assay import Assay
from .stored_results import find_result, made_from
from .utils import controlled_compute, logger, tqdmbar

__all__ = ["align_features"]


def _order_features(
    s_assay,
    t_assay,
    s_feat_ids: np.ndarray,
    filter_null: bool,
    exclude_missing: bool,
    nthreads: int,
    target_cell_key: str = "I",
) -> Tuple[np.ndarray, np.ndarray]:
    s_ids = pd.Series(s_assay.feats.fetch_all("ids"))
    t_ids = pd.Series(t_assay.feats.fetch_all("ids"))
    t_idx = t_ids.isin(s_feat_ids)
    if t_idx.sum() == 0:
        raise ValueError(
            "ERROR: None of the features from reference were found in the target data"
        )
    if filter_null:
        if exclude_missing is False:
            logger.warning(
                "`filter_null` has not effect because `exclude_missing` is False"
            )
        else:
            t_idx[t_idx] = (
                controlled_compute(
                    t_assay.rawData[:, list(t_idx[t_idx].index)][
                        t_assay.cells.active_index(target_cell_key), :
                    ].sum(axis=0),
                    nthreads,
                )
                != 0
            )
    t_idx = t_idx[t_idx].index
    if exclude_missing:
        s_idx = s_ids.isin(t_ids.values[t_idx])
    else:
        s_idx = s_ids.isin(s_feat_ids)
    s_idx = s_idx[s_idx].index
    t_idx_map = {v: k for k, v in t_ids.to_dict().items()}
    t_re_idx = np.array(
        [t_idx_map[x] if x in t_idx_map else -1 for x in s_ids.values[s_idx]]
    )
    if len(s_idx) != len(t_re_idx):
        raise AssertionError(
            "ERROR: Feature ordering failed. Please report this issue. "
            f"This is an unexpected scenario. Source has {len(s_idx)} features while target has "
            f"{len(t_re_idx)} features"
        )
    return s_idx.values, t_re_idx


def _reference_means(normed: zarr.Group, nthreads: int) -> np.ndarray:
    """Returns the mean of each feature in the normalized data of the reference cells.

    `make_graph` stores it beside the data for a PCA, whose projection centres the target cells with it.
    """
    stored = find_result(normed, "mu")
    if stored is not None:
        return stored[:]
    return controlled_compute(from_zarr(normed["data"]).mean(axis=0), nthreads)


def align_features(
    source_assay: Assay,
    target_assay: Assay,
    source_cell_key: str,
    source_feat_key: str,
    target_feat_key: str,
    target_cell_key: str,
    filter_null: bool,
    exclude_missing: bool,
    nthreads: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Writes the normalized values of the target cells in the order of the features of the reference.

    A feature that the target lacks takes, in every target cell, its mean among the reference cells: the value that
    an average reference cell has.

    Returns:
        The index of each written feature in the reference, and whether the target lacks it.
    """
    from .writers import create_zarr_dataset

    source_feat_ids = source_assay.feats.fetch(
        "ids", key=source_cell_key + "__" + source_feat_key
    )
    s_idx, t_idx = _order_features(
        source_assay,
        target_assay,
        source_feat_ids,
        filter_null,
        exclude_missing,
        nthreads,
        target_cell_key,
    )
    lacking = t_idx == -1
    normed = source_assay.z[f"normed__{source_cell_key}__{source_feat_key}"]
    filled = np.zeros(0)
    if lacking.any():
        logger.info(
            f"The target lacks {lacking.sum()} of the {len(t_idx)} features. Each takes its mean among the "
            "reference cells."
        )
        filled = _reference_means(normed, nthreads)[lacking]
    known = made_from(normed)
    norm_params = {x: known[x] for x in ("log_transform", "renormalize_subset")}
    sorted_t_idx = np.array(sorted(t_idx[~lacking]))

    normed_data = target_assay.normed(
        target_assay.cells.active_index(target_cell_key), sorted_t_idx, **norm_params
    )
    loc = f"{target_assay.z.path}/normed__{target_cell_key}__{target_feat_key}/data"

    og = create_zarr_dataset(
        target_assay.root, loc, (1000,), "float64", (normed_data.shape[0], len(t_idx))
    )
    pos_start, pos_end = 0, 0
    unsorter_idx = np.argsort(np.argsort(t_idx[~lacking]))
    for i in tqdmbar(
        normed_data.blocks,
        total=normed_data.numblocks[0],
        desc=f"({target_assay.name}) Writing aligned data to {loc.split('/')[1]}",
    ):
        pos_end += i.shape[0]
        a = np.empty((i.shape[0], len(t_idx)))
        a[:, lacking] = filled
        a[:, ~lacking] = controlled_compute(i, nthreads)[:, unsorter_idx]
        og[pos_start:pos_end, :] = a
        pos_start = pos_end
    return s_idx, lacking
