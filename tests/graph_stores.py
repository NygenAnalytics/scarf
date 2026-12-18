"""Stores whose graph is given edge by edge, for tests of what is calculated from a graph."""

import numpy as np
from scipy.sparse import csr_matrix

import scarf
from scarf.stored_results import digest, new_result
from scarf.utils import set_attrs


def store_with_graph(path, n_cells, edges, weights=None, counts=None):
    """Opens a new store of `n_cells` cells in which `load_graph` returns the given graph.

    Each edge is listed once. Scarf makes the graph symmetric when it loads it.
    """
    if counts is None:
        counts = np.random.default_rng(0).integers(1, 5, size=(n_cells, 4))
    if weights is None:
        weights = np.ones(len(edges))
    scarf.SparseToZarr(
        csr_matrix(counts.astype(np.uint32)),
        str(path),
        cell_ids=[f"cell{i}" for i in range(n_cells)],
        feature_ids=[f"gene{i}" for i in range(counts.shape[1])],
        assay_name="RNA",
    ).dump()
    ds = scarf.DataStore(
        str(path),
        default_assay="RNA",
        min_features_per_cell=0,
        min_cells_per_feature=0,
        nthreads=1,
    )
    # The results that `make_graph` stores, each below the one it is made from
    made_from = {
        "n_cells": n_cells,
        "cells": digest(np.arange(n_cells)),
        "features": digest(np.arange(counts.shape[1])),
    }
    names = {
        "reduction": "reduction__pca__2__I",
        "ann": "ann__l2__50__50__48__1",
        "knn": "knn__1",
        "graph": "graph__1.0__1.5",
    }
    group, name = ds.zw["RNA"], "normed__I__I"
    for kind, below in names.items():
        with new_result(group, name, made_from) as result:
            set_attrs(result, {f"latest_{kind}": f"{result.path}/{below}"})
        group, name = result, below
    group.create_array("indices", data=np.zeros((n_cells, 1), dtype=np.uint64))
    with new_result(group, name, made_from) as graph:
        graph.create_array("edges", data=np.asarray(edges, dtype=np.uint64))
        graph.create_array("weights", data=np.asarray(weights, dtype=np.float64))
    set_attrs(ds.RNA.z, {"latest_cell_key": "I", "latest_feat_key": "I"})
    return ds
