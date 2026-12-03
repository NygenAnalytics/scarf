"""LISI scores of `DataStore.metric_lisi` for a graph given by its location, and for a graph of another assay and cell key.

The cells form four groups. In a graph made from the features that mark the groups, the neighbours of a cell are cells of its own group, so the LISI of the group label is 1 for each cell. In a graph made from features that do not differ between the groups, the neighbours come from every group and the LISI is well above 1.
"""

import importlib.util

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("harmonypy") is None,
    reason="harmonypy is not installed; the harmony extra installs it (uv sync --extra harmony)",
)

N_CELLS = 300
N_GROUPS = 4
GROUPS = np.arange(N_CELLS) % N_GROUPS
# 240 features mark the groups, and 60 have the same rate in every cell
MARKS_A_GROUP = np.arange(300) < 240
FEATURE_IDS = [f"feature{i}" for i in range(len(MARKS_A_GROUP))]
SAVED_COLUMN = "lisi__group__knn__11"


def counts(seed):
    """Counts in which each group has its own quarter of the marker features raised."""
    rng = np.random.default_rng(seed)
    rate = np.repeat(rng.uniform(0.5, 20, len(FEATURE_IDS))[None, :], N_CELLS, axis=0)
    markers = np.flatnonzero(MARKS_A_GROUP).reshape(N_GROUPS, -1)
    for group in range(N_GROUPS):
        rate[np.ix_(GROUPS == group, markers[group])] *= 3
    return rng.poisson(rate).astype(np.uint32)


@pytest.fixture
def store(write_store, load_datastore):
    """A store of an RNA and an ADT assay with the group of each cell, and an RNA graph of the marker features."""
    path = write_store(
        "groups.zarr",
        [f"cell{i}" for i in range(N_CELLS)],
        {
            "RNA": (counts(0), FEATURE_IDS, FEATURE_IDS),
            "ADT": (counts(1), FEATURE_IDS, FEATURE_IDS),
        },
        chunk_size=(100, 60),
    )
    ds = load_datastore(path, default_assay="RNA")
    ds.cells.insert("group", GROUPS)
    ds.RNA.feats.insert("I__markers", MARKS_A_GROUP)
    ds.make_graph(feat_key="markers", k=11, dims=5, n_centroids=10)
    return ds


@pytest.fixture
def kept(store):
    """The cells of the cell key `kept`, which an ADT graph of the marker features is made from."""
    cells = np.arange(N_CELLS) % 5 != 0
    store.cells.insert("kept", cells)
    store.ADT.feats.insert("kept__markers", MARKS_A_GROUP)
    store.make_graph(
        from_assay="ADT",
        cell_key="kept",
        feat_key="markers",
        k=11,
        dims=5,
        n_centroids=10,
    )
    return cells


def group_lisi(ds, **settings):
    ((label, scores),) = ds.metric_lisi(["group"], **settings)
    assert label == "group"
    return scores


def test_named_graph_is_scored_while_another_graph_is_the_latest(store):
    marker_loc = store._get_latest_knn_loc("RNA")
    np.testing.assert_allclose(group_lisi(store), 1, atol=1e-6)

    store.RNA.feats.insert("I__same_in_every_group", ~MARKS_A_GROUP)
    store.make_graph(feat_key="same_in_every_group", k=11, dims=5, n_centroids=10)
    assert store._get_latest_knn_loc("RNA") != marker_loc
    # In the latest graph the neighbours of a cell come from every group
    assert group_lisi(store).mean() > 2

    scores = group_lisi(store, use_latest_knn=False, knn_loc=marker_loc)

    assert scores.shape == (N_CELLS,)
    np.testing.assert_allclose(scores, 1, atol=1e-6)


def test_graph_of_another_assay_and_cell_key_is_scored(store, kept):
    knn_loc = store._get_latest_knn_loc("ADT")
    assert knn_loc.startswith("ADT/normed__kept__markers/")

    for settings in (
        {"from_assay": "ADT"},
        {"use_latest_knn": False, "knn_loc": knn_loc},
    ):
        scores = group_lisi(store, **settings)
        # One score for each cell of the graph. Labels of other cells would mix the groups.
        assert scores.shape == (kept.sum(),)
        np.testing.assert_allclose(scores, 1, atol=1e-6)


def test_saved_scores_belong_to_the_cells_of_the_graph(store, kept):
    result = store.metric_lisi(
        ["group"], from_assay="ADT", save_result=True, return_lisi=False
    )

    assert result is None
    saved = store.cells.fetch_all(SAVED_COLUMN)
    np.testing.assert_allclose(saved[kept], 1, atol=1e-6)
    assert np.isnan(saved[~kept]).all()


def test_location_that_is_not_a_knn_graph_raises(store):
    reduction_loc = store._get_latest_knn_loc("RNA").rsplit("/", 2)[0]
    with pytest.raises(ValueError, match="not the location of a KNN graph"):
        store.metric_lisi(["group"], use_latest_knn=False, knn_loc=reduction_loc)
