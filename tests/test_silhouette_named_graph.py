"""Silhouette scores of a KNN graph that `DataStore.metric_silhouette` is given by its location.

The scores of a graph depend on its reduction and on the cells that the scoring samples. With the same random state, a graph named by `knn_loc` gets the scores it got when it was the latest graph of its assay.
"""

import numpy as np
import pytest

N_CELLS = 300
N_FEATURES = 240
N_GROUPS = 4
GROUPS = np.arange(N_CELLS) % N_GROUPS
FEATURE_IDS = [f"feature{i}" for i in range(N_FEATURES)]


def counts(seed):
    """Counts of four groups of cells, each with its own quarter of the features raised."""
    rng = np.random.default_rng(seed)
    rate = np.repeat(rng.uniform(0.5, 20, N_FEATURES)[None, :], N_CELLS, axis=0)
    per_group = N_FEATURES // N_GROUPS
    for group in range(N_GROUPS):
        markers = np.arange(group * per_group, (group + 1) * per_group)
        rate[np.ix_(GROUPS == group, markers)] *= 3
    return rng.poisson(rate).astype(np.uint32)


@pytest.fixture
def store(write_store, load_datastore):
    """A store of an RNA and an ADT assay, with a graph of RNA and clusters for each assay."""
    path = write_store(
        "clustered.zarr",
        [f"cell{i}" for i in range(N_CELLS)],
        {
            "RNA": (counts(0), FEATURE_IDS, FEATURE_IDS),
            "ADT": (counts(1), FEATURE_IDS, FEATURE_IDS),
        },
        chunk_size=(100, 60),
    )
    ds = load_datastore(path, default_assay="RNA")
    ds.RNA.feats.insert("I__graph_features", np.ones(N_FEATURES, dtype=bool))
    ds.make_graph(feat_key="graph_features", k=11, dims=5, n_centroids=10)
    ds.cells.insert("RNA_leiden_cluster", GROUPS + 1)
    # The clusters of ADT put other cells together than the clusters of RNA
    ds.cells.insert("ADT_leiden_cluster", np.arange(N_CELLS) // (N_CELLS // 2) + 1)
    return ds


def silhouette(ds, **settings):
    # The scoring samples the cells of a cluster with NumPy's global random state
    np.random.seed(0)
    return ds.metric_silhouette(**settings)


@pytest.mark.parametrize("settings", [{"use_latest_knn": False}, {}])
def test_named_graph_gets_the_scores_it_had_as_the_latest_graph(store, settings):
    first_loc = store._get_latest_knn_loc("RNA")
    first_scores = silhouette(store)

    alternate = np.zeros(N_FEATURES, dtype=bool)
    alternate[::2] = True
    store.RNA.feats.insert("I__alternate_features", alternate)
    store.make_graph(feat_key="alternate_features", k=9, dims=3, n_centroids=10)
    assert store._get_latest_knn_loc("RNA") != first_loc
    # The scores tell the two graphs apart
    assert not np.allclose(silhouette(store), first_scores, atol=1e-3)

    scores = silhouette(store, knn_loc=first_loc, **settings)

    assert scores.shape == (N_GROUPS,)
    np.testing.assert_allclose(scores, first_scores)


def test_assay_of_a_named_graph_is_read_from_its_location(store):
    knn_loc = store._get_latest_knn_loc("RNA")
    assert knn_loc.startswith("RNA/")
    rna_scores = silhouette(store)

    # The clusters of RNA are scored, although the call names another assay
    scores = silhouette(store, use_latest_knn=False, knn_loc=knn_loc, from_assay="ADT")

    np.testing.assert_allclose(scores, rna_scores)
