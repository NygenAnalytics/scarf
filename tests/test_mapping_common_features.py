"""Mapping a target that lacks some features of the reference graph.

`DataStore.run_mapping(exclude_missing=True)` maps on the features that the reference graph and the target share. When the target lacks features of the graph, the reference gets a graph of the common features under the feature key `<feat_key>_common_<target_name>`. With `exclude_missing=False`, the default, a feature that the target lacks takes its mean among the reference cells in every target cell. The target cells here are the reference cells, so a correct mapping finds each cell's own reference cell first.
"""

import numpy as np
import pytest

N_CELLS = 300
N_FEATURES = 240
N_GROUPS = 4
FEATURE_IDS = np.array([f"feature{i}" for i in range(N_FEATURES)])
PEAK_IDS = np.array([f"chr1:{i * 1000}-{i * 1000 + 500}" for i in range(N_FEATURES)])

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


def atac_counts():
    """Sparse counts of the same groups of cells, each with peaks of its own."""
    rng = np.random.default_rng(3)
    groups = np.arange(N_CELLS) % N_GROUPS
    rate = np.repeat(rng.uniform(0.05, 0.6, N_FEATURES)[None, :], N_CELLS, axis=0)
    per_group = N_FEATURES // N_GROUPS
    for group in range(N_GROUPS):
        peaks = np.arange(group * per_group, (group + 1) * per_group)
        rate[np.ix_(groups == group, peaks)] *= 4
    depth = rng.uniform(0.5, 2, N_CELLS)[:, None]
    return rng.poisson(rate * depth).astype(np.uint32)


@pytest.fixture
def new_store(write_store, load_datastore):
    """Returns a function that writes the given features of the counts as a store and opens it."""

    def _new(name, features, assay="RNA"):
        ids, values = (
            (FEATURE_IDS, counts()) if assay == "RNA" else (PEAK_IDS, atac_counts())
        )
        path = write_store(
            name,
            [f"cell{i}" for i in range(N_CELLS)],
            {assay: (values[:, features], ids[features], ids[features])},
            chunk_size=(100, 60),
        )
        return load_datastore(path)

    return _new


def reference_store(new_store, assay):
    """A store of every feature, with a graph made from `GRAPH_FEATURES`: a PCA for RNA, and an LSI for ATAC."""
    store = new_store("reference.zarr", np.arange(N_FEATURES), assay)
    store.get_assay(assay).feats.insert(
        "I__graph_features", np.isin(np.arange(N_FEATURES), GRAPH_FEATURES)
    )
    store.make_graph(
        from_assay=assay, feat_key="graph_features", k=11, dims=5, n_centroids=10
    )
    return store


@pytest.fixture
def reference(new_store):
    return reference_store(new_store, "RNA")


def nearest_reference_cells(reference, target, assay="RNA", **mapping_settings):
    """Maps the target cells and returns the nearest reference cell of each one."""
    reference.run_mapping(
        target_assay=target.get_assay(assay),
        target_name="target",
        target_feat_key="reference_features",
        from_assay=assay,
        save_k=3,
        **mapping_settings,
    )
    return reference.zw[assay]["projections"]["target"]["indices"][:, 0]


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


def lacking_and_values(reference, target, assay):
    """Returns which graph features the target lacks, the values that the mapping wrote for the target cells, and
    the normalized values of the reference cells, all in the order of the graph's features.
    """
    graph_ids = reference.get_assay(assay).feats.fetch("ids", key="I__graph_features")
    lacking = ~np.isin(graph_ids, target.get_assay(assay).feats.fetch_all("ids"))
    written = target.get_assay(assay).z["normed__I__reference_features/data"][:]
    return lacking, written, reference.zw[assay]["normed__I__graph_features/data"][:]


@pytest.mark.parametrize("assay", ["RNA", "ATAC"])
def test_a_feature_that_the_target_lacks_takes_the_mean_of_the_reference_cells(
    new_store, assay
):
    reference = reference_store(new_store, assay)
    target = new_store("target.zarr", REDUCED_FEATURES, assay)

    nearest_reference_cells(reference, target, assay)

    lacking, written, reference_values = lacking_and_values(reference, target, assay)
    assert 20 < lacking.sum() < 40
    np.testing.assert_allclose(
        written[:, lacking],
        np.broadcast_to(
            reference_values.mean(axis=0)[lacking], written[:, lacking].shape
        ),
        rtol=1e-12,
    )
    # The other features hold the target's own values, found by their ids
    stored = target.get_assay(assay)
    graph_ids = reference.get_assay(assay).feats.fetch("ids", key="I__graph_features")
    positions = np.flatnonzero(np.isin(stored.feats.fetch_all("ids"), graph_ids))
    norm = dict(reference.zw[assay]["normed__I__graph_features"].attrs["subset_params"])
    own = stored.normed(stored.cells.active_index("I"), positions, **norm).compute()
    column = {x: n for n, x in enumerate(stored.feats.fetch_all("ids")[positions])}
    for j in np.flatnonzero(~lacking):
        np.testing.assert_array_equal(written[:, j], own[:, column[graph_ids[j]]])


SETTINGS = {
    "default": {},
    "unscaled target": {"feat_scaling": False},
    "target's mean and sd": {"ref_mu": False, "ref_sigma": False},
    "unscaled, target's mean": {"feat_scaling": False, "ref_mu": False},
}


@pytest.mark.parametrize(
    "assay, setting",
    [("RNA", x) for x in SETTINGS] + [("ATAC", "default")],
)
def test_the_projection_leaves_a_feature_that_the_target_lacks_as_an_average_reference_cell_has_it(
    new_store, assay, setting
):
    """The coordinates of the cells are computed here from the stored values, with each lacking feature at its
    reference mean before any scaling: when the target cells are scaled or centred with the reference's mean, or
    centred with their own, the feature then adds nothing."""
    reference = reference_store(new_store, assay)
    target = new_store("target.zarr", REDUCED_FEATURES, assay)

    nearest = nearest_reference_cells(reference, target, assay, **SETTINGS[setting])

    lacking, written, reference_values = lacking_and_values(reference, target, assay)
    graph = reference._get_latest_graph_loc(assay, "I", "graph_features").split("/")
    loadings = reference.zw["/".join(graph[:3])]["reduction"][:]
    mean, sd = reference_values.mean(axis=0), reference_values.std(axis=0)
    target_values = np.where(lacking, mean, written)
    if assay == "ATAC":
        reference_cells, target_cells = (
            reference_values @ loadings,
            target_values @ loadings,
        )
    else:
        reference_cells = ((reference_values - mean) / sd) @ loadings
        own_mean, own_sd = target_values.mean(axis=0), target_values.std(axis=0)
        # A lacking feature has the same value in all target cells, and so no deviation
        own_sd[lacking] = 1
        settings = SETTINGS[setting]
        centre = own_mean if settings.get("ref_mu") is False else mean
        scale = own_sd if settings.get("ref_sigma") is False else sd
        if settings.get("feat_scaling") is False:
            centre = own_mean if settings.get("ref_mu") is False else 0
            scale = 1
        target_cells = ((target_values - centre) / scale) @ loadings
    projected = reference.zw[assay]["projections"]["target"]
    indices, distances = projected["indices"][:], projected["distances"][:]
    by_hand = ((target_cells[:, None, :] - reference_cells[indices]) ** 2).sum(axis=2)
    np.testing.assert_allclose(
        distances, by_hand, rtol=1e-4, atol=1e-6 * np.median(by_hand)
    )
    # The index found the nearest reference cells
    every = ((target_cells[:, None, :] - reference_cells[None, :, :]) ** 2).sum(axis=2)
    assert np.mean(nearest == every.argmin(axis=1)) > 0.99
    if setting == "default":
        groups = np.arange(N_CELLS) % N_GROUPS
        assert np.mean(groups[nearest] == groups) > 0.95
