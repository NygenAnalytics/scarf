"""A second graph on an ATAC store, built from the LSI loadings the first one stored.

`make_graph` stores the loadings of a reduction and reuses them when the same
reduction is asked for again, for example with another `k`. Releases up to
0.33.0 dropped the first column of the stored loadings again, although the fit
had already dropped the component that tracks sequencing depth. The cells were
then projected on one dimension fewer than the stored index holds, and the
second graph joined cells that are not neighbours.
"""

import tarfile
from pathlib import Path

import numpy as np
import pytest

import scarf

ATAC_STORE = (
    Path(__file__).resolve().parents[1]
    / "scarf"
    / "tests"
    / "datasets"
    / "500_pbmc_atac.zarr.tar.gz"
)
DIMS = 11


@pytest.fixture
def atac_store(tmp_path):
    """Returns a function that opens a fresh copy of the ATAC test store."""

    def _open(name):
        path = tmp_path / name
        with tarfile.open(ATAC_STORE, "r:gz") as archive:
            archive.extractall(path, filter="data")
        store = scarf.DataStore(str(path), nthreads=1)
        store.mark_prevalent_peaks(top_n=5000)
        return store

    return _open


def neighbours(store, k):
    store.make_graph(feat_key="prevalent_peaks", k=k, dims=DIMS, n_centroids=10)
    graph_loc = store._get_latest_graph_loc("ATAC", "I", "prevalent_peaks")
    return store.zw[graph_loc.rsplit("/", 1)[0]]["indices"][:]


def shared_fraction(first, second):
    return np.mean(
        [len(np.intersect1d(a, b)) / len(a) for a, b in zip(first, second)]
    )


def test_second_graph_from_stored_loadings_matches_a_first_graph(atac_store):
    expected = neighbours(atac_store("fresh.zarr"), k=15)

    reused = atac_store("reused.zarr")
    neighbours(reused, k=11)
    actual = neighbours(reused, k=15)

    assert actual.shape == expected.shape
    # Both stores fit the same loadings from the same seed, so the graphs agree
    # up to the approximation of the index. The earlier code shared under 10%.
    assert shared_fraction(actual, expected) > 0.99


def test_stored_loadings_keep_every_component(atac_store):
    store = atac_store("store.zarr")
    neighbours(store, k=11)
    graph_loc = store._get_latest_graph_loc("ATAC", "I", "prevalent_peaks")
    reduction_loc = graph_loc.rsplit("/", 3)[0]
    stored = store.zw[reduction_loc]["reduction"][:]
    assert stored.shape == (5000, DIMS)

    neighbours(store, k=15)

    np.testing.assert_array_equal(store.zw[reduction_loc]["reduction"][:], stored)
