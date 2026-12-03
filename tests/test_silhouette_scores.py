"""Silhouette scores of `DataStore.metric_silhouette`, checked against the exact silhouette.

The store holds two groups of cells that are far from every other group, two groups that are close to each other, and one group whose cells are split at random between two cluster labels. The exact silhouette of each cluster is computed with scikit-learn in the reduced dimensions of the graph, which the tests derive from the stored loadings. Scarf scores two samples of 11 cells of each cluster, so the tests compare its mean score over ten random states with the exact one, within a tolerance.
"""

import numpy as np
import pytest
from sklearn.metrics import silhouette_samples

N_FEATURES = 240
GROUP_SIZE = 60
# The group of each cell. Groups 2 and 3 are close, and group 4 is split between the labels 5 and 6.
GROUPS = np.repeat(
    np.arange(5), [GROUP_SIZE, GROUP_SIZE, GROUP_SIZE, GROUP_SIZE, 2 * GROUP_SIZE]
)
N_CELLS = len(GROUPS)
LABELS = GROUPS + 1
LABELS[GROUPS == 4] = np.random.default_rng(7).permutation(
    np.repeat([5, 6], GROUP_SIZE)
)
SEPARATED, CLOSE, SPLIT = [0, 1], [2, 3], [4, 5]
FEATURE_IDS = [f"feature{i}" for i in range(N_FEATURES)]

N_RANDOM_STATES = 10
# The mean score over ten random states is within 0.06 of the exact silhouette on these counts
TOLERANCE = 0.1


def counts(seed):
    """Counts in which each group has a block of 48 features raised. Groups 2 and 3 raise the same block, and group 3 raises four more features."""
    rng = np.random.default_rng(seed)
    rate = np.repeat(rng.uniform(0.5, 20, N_FEATURES)[None, :], N_CELLS, axis=0)
    blocks = np.arange(N_FEATURES).reshape(5, -1)
    for group in (0, 1, 4):
        rate[np.ix_(GROUPS == group, blocks[group])] *= 3
    rate[np.ix_(np.isin(GROUPS, [2, 3]), blocks[2])] *= 3
    rate[np.ix_(GROUPS == 3, blocks[3][:4])] *= 2
    return rng.poisson(rate).astype(np.uint32)


@pytest.fixture
def store(write_store, load_datastore):
    """A store of an RNA and an ADT assay with the cluster labels of each, and a graph of every RNA feature."""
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
    ds.cells.insert("RNA_leiden_cluster", LABELS)
    ds.cells.insert("ADT_leiden_cluster", LABELS)
    ds.RNA.feats.insert("I__graph_features", np.ones(N_FEATURES, dtype=bool))
    ds.make_graph(feat_key="graph_features", k=11, dims=5, n_centroids=10)
    return ds


def silhouette(ds, **settings):
    """The mean score of each cluster over ten random states."""
    scores = []
    for seed in range(N_RANDOM_STATES):
        # The scoring samples the cells of a cluster with NumPy's global random state
        np.random.seed(seed)
        scores.append(ds.metric_silhouette(**settings))
    return np.mean(scores, axis=0)


def exact_silhouette(ds, knn_loc, labels):
    """The mean silhouette of the cells of each cluster, in the reduced dimensions of the graph."""
    reduction_loc = knn_loc.rsplit("/", 2)[0]
    normed = ds.zw[reduction_loc.rsplit("/", 1)[0]]
    reduced = (normed["data"][:] - normed["mu"][:]) / normed["sigma"][:]
    # A graph made with `dims=0` has no loadings and uses the scaled values as they are
    if "reduction" in ds.zw[reduction_loc]:
        reduced = reduced @ ds.zw[reduction_loc]["reduction"][:]
    cell_scores = silhouette_samples(reduced, labels)
    return np.array([cell_scores[labels == x].mean() for x in np.unique(labels)])


def test_scores_follow_the_exact_silhouette(store):
    expected = exact_silhouette(store, store._get_latest_knn_loc("RNA"), LABELS)
    # The three kinds of cluster are far apart in the exact silhouette
    assert expected[SEPARATED].min() > 0.7
    assert 0.2 < expected[CLOSE].min() and expected[CLOSE].max() < 0.6
    assert np.abs(expected[SPLIT]).max() < 0.1

    scores = silhouette(store)

    np.testing.assert_allclose(scores, expected, atol=TOLERANCE)


def test_graph_of_another_assay_is_scored(store):
    store.ADT.feats.insert("I__graph_features", np.ones(N_FEATURES, dtype=bool))
    store.make_graph(
        from_assay="ADT", feat_key="graph_features", k=11, dims=5, n_centroids=10
    )
    knn_loc = store._get_latest_knn_loc("ADT")
    expected = exact_silhouette(store, knn_loc, LABELS)

    np.testing.assert_allclose(
        silhouette(store, from_assay="ADT"), expected, atol=TOLERANCE
    )
    np.testing.assert_allclose(
        silhouette(store, use_latest_knn=False, knn_loc=knn_loc),
        expected,
        atol=TOLERANCE,
    )


def test_graph_made_without_a_reduction_is_scored(store):
    store.make_graph(from_assay="ADT", feat_key="I", k=11, dims=0, n_centroids=10)
    knn_loc = store._get_latest_knn_loc("ADT")
    assert "reduction__pca__0__I" in knn_loc
    expected = exact_silhouette(store, knn_loc, LABELS)

    np.testing.assert_allclose(
        silhouette(store, from_assay="ADT"), expected, atol=TOLERANCE
    )


def test_graph_of_a_subset_of_cells_is_scored(store):
    kept = np.arange(N_CELLS) % 5 != 0
    store.cells.insert("kept", kept)
    store.RNA.feats.insert("kept__graph_features", np.ones(N_FEATURES, dtype=bool))
    store.make_graph(
        cell_key="kept", feat_key="graph_features", k=11, dims=5, n_centroids=10
    )
    knn_loc = store._get_latest_knn_loc("RNA")
    assert "normed__kept__graph_features" in knn_loc

    scores = silhouette(store)

    np.testing.assert_allclose(
        scores, exact_silhouette(store, knn_loc, LABELS[kept]), atol=TOLERANCE
    )


def test_scoring_a_named_graph_keeps_the_latest_graph(store):
    first_loc = store._get_latest_knn_loc("RNA")
    store.make_graph(feat_key="graph_features", k=9, dims=5, n_centroids=10)
    latest_loc = store._get_latest_knn_loc("RNA")
    assert latest_loc != first_loc and latest_loc.endswith("knn__9")

    scores = silhouette(store, use_latest_knn=False, knn_loc=first_loc)

    assert np.isfinite(scores).all()
    assert store._get_latest_knn_loc("RNA") == latest_loc
    assert store._get_latest_graph_loc("RNA", "I", "graph_features").startswith(
        latest_loc
    )


def test_cluster_too_small_to_sample_does_not_change_the_other_scores(store):
    labels = LABELS.copy()
    # Three cells of the first group become a cluster of their own
    labels[np.where(LABELS == 1)[0][:3]] = 7
    store.cells.insert("RNA_leiden_cluster", labels, overwrite=True)
    expected = exact_silhouette(store, store._get_latest_knn_loc("RNA"), labels)

    scores = silhouette(store)

    assert scores.shape == (7,)
    assert np.isnan(scores[6])
    # The clusters of two or more times 11 cells are sampled in full
    np.testing.assert_allclose(scores[1:6], expected[1:6], atol=TOLERANCE)
    assert scores[0] > 0.5


def test_cluster_labels_can_be_any_values(store):
    scores = silhouette(store)

    store.cells.insert("RNA_leiden_cluster", LABELS * 10, overwrite=True)
    np.testing.assert_allclose(silhouette(store), scores)
    names = np.array([f"cluster {x}" for x in LABELS])
    store.cells.insert("RNA_leiden_cluster", names, overwrite=True)
    np.testing.assert_allclose(silhouette(store), scores)


def test_missing_cluster_labels_raise(store):
    with pytest.raises(ValueError, match="no column 'RNA_other_clusters'"):
        store.metric_silhouette(res_label="other_clusters")


def test_single_cluster_raises(store):
    store.cells.insert(
        "RNA_leiden_cluster", np.ones(N_CELLS, dtype=int), overwrite=True
    )
    with pytest.raises(ValueError, match="At least two are needed"):
        store.metric_silhouette()


def test_location_that_is_not_a_knn_graph_raises(store):
    reduction_loc = store._get_latest_knn_loc("RNA").rsplit("/", 2)[0]
    with pytest.raises(ValueError, match="not the location of a KNN graph"):
        store.metric_silhouette(use_latest_knn=False, knn_loc=reduction_loc)
