"""Mapping a target that lacks some features of the reference graph.

`DataStore.run_mapping(exclude_missing=True)` maps on the features that the reference graph and the target share. When the target lacks features of the graph, the reference gets a graph of the common features under the feature key `<feat_key>_common_<target_name>`. The target cells here are the reference cells, so a correct mapping finds each cell's own reference cell first.
"""

import numpy as np
import pytest

N_CELLS = 300
N_FEATURES = 240
N_GROUPS = 4
FEATURE_IDS = np.array([f"feature{i}" for i in range(N_FEATURES)])

# The reference graph is made from 180 of the reference's features
GRAPH_FEATURES = np.sort(
    np.random.default_rng(1).choice(N_FEATURES, 180, replace=False)
)
# The features of each target, in the order the target stores them
EVERY_FEATURE = np.random.default_rng(2).permutation(N_FEATURES)
REDUCED_FEATURES = EVERY_FEATURE[:200]
COMMON_FEATURES = np.intersect1d(GRAPH_FEATURES, REDUCED_FEATURES)

COMMON_KEY = "I__graph_features_common_target"


def counts():
    """Counts of four groups of cells that differ in depth, so that no two cells are alike."""
    rng = np.random.default_rng(0)
    groups = np.arange(N_CELLS) % N_GROUPS
    rate = np.repeat(rng.uniform(0.5, 20, N_FEATURES)[None, :], N_CELLS, axis=0)
    per_group = N_FEATURES // N_GROUPS
    for group in range(N_GROUPS):
        markers = np.arange(group * per_group, (group + 1) * per_group)
        rate[np.ix_(groups == group, markers)] *= 1.5
    depth = rng.uniform(0.2, 5, N_CELLS)[:, None]
    return rng.poisson(rate * depth).astype(np.uint32)


@pytest.fixture
def new_store(write_store, load_datastore):
    """Returns a function that writes the given features of the counts as a store and opens it."""

    def _new(name, features):
        ids = FEATURE_IDS[features]
        path = write_store(
            name,
            [f"cell{i}" for i in range(N_CELLS)],
            {"RNA": (counts()[:, features], ids, ids)},
            chunk_size=(100, 60),
        )
        return load_datastore(path)

    return _new


@pytest.fixture
def reference(new_store):
    """A store of every feature, with a graph made from `GRAPH_FEATURES`."""
    store = new_store("reference.zarr", np.arange(N_FEATURES))
    store.RNA.feats.insert(
        "I__graph_features", np.isin(np.arange(N_FEATURES), GRAPH_FEATURES)
    )
    store.make_graph(feat_key="graph_features", k=11, dims=5, n_centroids=10)
    return store


def nearest_reference_cells(reference, target, **mapping_settings):
    """Maps the target cells and returns the nearest reference cell of each one."""
    reference.run_mapping(
        target_assay=target.RNA,
        target_name="target",
        target_feat_key="reference_features",
        save_k=3,
        **mapping_settings,
    )
    return reference.RNA.z["projections"]["target"]["indices"][:, 0]


def test_target_lacking_features_is_mapped_on_the_common_features(reference, new_store):
    assert 100 < len(COMMON_FEATURES) < len(GRAPH_FEATURES)
    target = new_store("target.zarr", REDUCED_FEATURES)

    nearest = nearest_reference_cells(reference, target, exclude_missing=True)

    common = reference.RNA.feats.fetch_all(COMMON_KEY)
    np.testing.assert_array_equal(np.where(common)[0], COMMON_FEATURES)
    assert np.mean(nearest == np.arange(N_CELLS)) > 0.99
    # The graph that the reference was given stays the one that later steps use
    assert reference.zw["RNA"].attrs["latest_feat_key"] == "graph_features"


def graph_settings(store, feat_key):
    """The settings of the latest graph of a feature key, as its location and its attributes name them."""
    graph_loc = store._get_latest_graph_loc("RNA", "I", feat_key)
    normed, reduction, ann, knn, graph = graph_loc.split("/")[1:]
    reduction_group = store.zw[f"RNA/{normed}/{reduction}"]
    return {
        "reduction": reduction,
        "ann": ann,
        "knn": knn,
        "graph": graph,
        "kmeans": sorted(x for x in reduction_group.group_keys() if "kmeans" in x),
        "reduction_params": dict(reduction_group.attrs["reduction_params"]),
        "subset_params": dict(store.zw[f"RNA/{normed}"].attrs["subset_params"]),
    }


def test_common_features_graph_is_made_with_the_settings_of_the_reference_graph(
    new_store,
):
    reference = new_store("reference.zarr", np.arange(N_FEATURES))
    reference.RNA.feats.insert(
        "I__graph_features", np.isin(np.arange(N_FEATURES), GRAPH_FEATURES)
    )
    # Each setting differs from the value make_graph takes for a new feature key
    reference.make_graph(
        feat_key="graph_features",
        k=9,
        dims=7,
        n_centroids=10,
        ann_efc=70,
        ann_ef=60,
        rand_state=11,
        local_connectivity=2.0,
        bandwidth=2.5,
        log_transform=False,
        feat_scaling=False,
    )
    expected = {
        "reduction": "reduction__pca__7__I",
        "ann": "ann__l2__70__60__48__11",
        "knn": "knn__9",
        "graph": "graph__2.0__2.5",
        "kmeans": ["kmeans__10__11"],
        "reduction_params": {"feat_scaling": False},
        "subset_params": {"log_transform": False, "renormalize_subset": True},
    }
    assert graph_settings(reference, "graph_features") == expected
    target = new_store("target.zarr", REDUCED_FEATURES)

    nearest = nearest_reference_cells(reference, target, exclude_missing=True)

    assert graph_settings(reference, "graph_features_common_target") == expected
    # The target is normalized the way the reference graph was, so each cell
    # finds its own reference cell
    assert np.mean(nearest == np.arange(N_CELLS)) > 0.99


@pytest.mark.parametrize(
    "target_features, exclude_missing",
    [(EVERY_FEATURE, True), (EVERY_FEATURE, False), (REDUCED_FEATURES, False)],
    ids=["every feature, excluding", "every feature", "lacking features"],
)
def test_mapping_on_every_graph_feature_uses_the_graph_of_the_reference(
    reference, new_store, target_features, exclude_missing
):
    target = new_store("target.zarr", target_features)

    nearest = nearest_reference_cells(
        reference, target, exclude_missing=exclude_missing
    )

    assert COMMON_KEY not in reference.RNA.feats.columns
    assert nearest.shape == (N_CELLS,)
    if len(target_features) == N_FEATURES:
        assert np.mean(nearest == np.arange(N_CELLS)) > 0.99
