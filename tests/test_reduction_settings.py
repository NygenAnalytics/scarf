"""The settings of a stored reduction, which `make_graph` records and checks.

`make_graph` stores the loadings of a reduction, and the index and the graphs made from it, under a name that holds the method, the number of dimensions and the cell key. A later call with the same three reuses what is stored. Releases up to 0.34.0 also reused it when the call changed `lsi_skip_first` or `feat_scaling`, and returned the graph of the earlier call.
"""

from typing import NamedTuple

import numpy as np
import pytest

N_CELLS = 300
N_FEATURES = 240
N_GROUPS = 4
DIMS = 5
FEATURE_IDS = [f"feature{i}" for i in range(N_FEATURES)]

# For each reduction method: the assay it is used for, the setting its loadings
# depend on, and a setting that only the other method uses
METHODS = {
    "lsi": ("ATAC", "lsi_skip_first", "feat_scaling"),
    "pca": ("RNA", "feat_scaling", "lsi_skip_first"),
}


class Reduction(NamedTuple):
    loc: str
    loadings: np.ndarray
    neighbours: np.ndarray


def counts():
    """Counts of four groups of cells. Cells differ in depth and features in abundance, so both settings change the neighbours."""
    rng = np.random.default_rng(0)
    groups = np.arange(N_CELLS) % N_GROUPS
    rate = np.repeat(rng.uniform(0.5, 20, N_FEATURES)[None, :], N_CELLS, axis=0)
    per_group = N_FEATURES // N_GROUPS
    for group in range(N_GROUPS):
        markers = np.arange(group * per_group, (group + 1) * per_group)
        rate[np.ix_(groups == group, markers)] *= 1.5
    depth = rng.uniform(0.2, 5, N_CELLS)[:, None]
    return rng.poisson(rate * depth).astype(np.uint32)


@pytest.fixture(params=list(METHODS))
def method(request):
    return request.param


@pytest.fixture
def new_store(write_store, load_datastore):
    """Returns a function that writes the counts as the assay of a method and opens the store."""

    def _new(name, method):
        assay = METHODS[method][0]
        path = write_store(
            name,
            [f"cell{i}" for i in range(N_CELLS)],
            {assay: (counts(), FEATURE_IDS, FEATURE_IDS)},
            chunk_size=(100, 60),
        )
        return load_datastore(path)

    return _new


def fit(store, method, k=11, **settings):
    """Makes a graph from every feature and returns the reduction it used."""
    assay = METHODS[method][0]
    store.make_graph(feat_key="I", k=k, dims=DIMS, n_centroids=10, **settings)
    graph_loc = store._get_latest_graph_loc(assay, "I", "I")
    loc = graph_loc.rsplit("/", 3)[0]
    assert loc.endswith(f"reduction__{method}__{DIMS}__I")
    return Reduction(
        loc,
        store.zw[loc]["reduction"][:],
        store.zw[graph_loc.rsplit("/", 1)[0]]["indices"][:],
    )


def shared_fraction(first, second):
    return np.mean([len(np.intersect1d(a, b)) / len(a) for a, b in zip(first, second)])


def mark(store, loc):
    """Marks the stored reduction. A reduction that is replaced loses the mark."""
    store.zw[loc].attrs["marked"] = True


def is_marked(store, loc):
    return "marked" in store.zw[loc].attrs


def test_changed_setting_replaces_the_stored_reduction(method, new_store):
    setting = METHODS[method][1]
    expected = fit(new_store("fresh.zarr", method), method, **{setting: False})

    store = new_store("changed.zarr", method)
    first = fit(store, method, **{setting: True})
    actual = fit(store, method, **{setting: False})

    # The graph of the first call is a wrong answer to the second one
    assert shared_fraction(first.neighbours, expected.neighbours) < 0.9
    np.testing.assert_allclose(actual.loadings, expected.loadings)
    assert shared_fraction(actual.neighbours, expected.neighbours) > 0.99
    assert store.zw[actual.loc].attrs["reduction_params"] == {setting: False}


def test_call_without_the_setting_uses_the_stored_one(method, new_store):
    setting = METHODS[method][1]
    expected = fit(new_store("fresh.zarr", method), method, k=15, **{setting: False})

    store = new_store("reused.zarr", method)
    first = fit(store, method, k=11, **{setting: False})
    mark(store, first.loc)
    actual = fit(store, method, k=15)

    assert is_marked(store, actual.loc)
    np.testing.assert_array_equal(actual.loadings, first.loadings)
    # The cells are projected the way the stored index was built
    assert shared_fraction(actual.neighbours, expected.neighbours) > 0.99
    assert store.zw[actual.loc].attrs["reduction_params"] == {setting: False}


def test_reduction_without_a_record_counts_as_fitted_with_the_defaults(
    method, new_store
):
    setting = METHODS[method][1]
    store = new_store("unrecorded.zarr", method)
    first = fit(store, method)
    # Scarf 0.34.0 and earlier releases stored a reduction without the record
    del store.zw[first.loc].attrs["reduction_params"]
    mark(store, first.loc)

    fit(store, method, k=13)
    assert is_marked(store, first.loc)
    fit(store, method, k=15, **{setting: True})
    assert is_marked(store, first.loc)
    assert "reduction_params" not in store.zw[first.loc].attrs

    replaced = fit(store, method, **{setting: False})
    assert not is_marked(store, replaced.loc)
    assert store.zw[replaced.loc].attrs["reduction_params"] == {setting: False}
    assert not np.allclose(replaced.loadings, first.loadings)


def test_setting_of_the_other_method_keeps_the_stored_reduction(method, new_store):
    _, setting, other_setting = METHODS[method]
    store = new_store("other.zarr", method)
    first = fit(store, method)
    mark(store, first.loc)

    actual = fit(store, method, k=15, **{other_setting: False})

    assert is_marked(store, actual.loc)
    np.testing.assert_array_equal(actual.loadings, first.loadings)
    assert store.zw[actual.loc].attrs["reduction_params"] == {setting: True}


def map_onto_own_graph(store, **mapping_settings):
    """Maps the cells of a store onto its own graph and returns the nearest reference cell of each one."""
    store.run_mapping(
        target_assay=store.RNA,
        target_name="selfmap",
        target_feat_key="every_feature_self",
        save_k=3,
        **mapping_settings,
    )
    return store.RNA.z["projections"]["selfmap"]["indices"][:, 0]


@pytest.mark.parametrize(
    "graph_settings, mapping_settings",
    [
        # The target cells are scaled the way the reference cells were
        ({"feat_scaling": False}, {}),
        ({"feat_scaling": True}, {}),
        # CORAL scales the target cells itself, and needs the graph made with scaling
        ({"feat_scaling": True}, {"run_coral": True}),
    ],
)
def test_mapping_keeps_the_stored_reduction(
    new_store, graph_settings, mapping_settings
):
    store = new_store("mapped.zarr", "pca")
    store.RNA.feats.insert("I__every_feature", np.ones(N_FEATURES, dtype=bool))
    store.make_graph(
        feat_key="every_feature", k=11, dims=DIMS, n_centroids=10, **graph_settings
    )
    graph_loc = store._get_latest_graph_loc("RNA", "I", "every_feature")
    reduction_loc = graph_loc.rsplit("/", 3)[0]
    mark(store, reduction_loc)

    nearest = map_onto_own_graph(store, **mapping_settings)

    assert is_marked(store, reduction_loc)
    assert store.zw[reduction_loc].attrs["reduction_params"] == graph_settings
    # A cell that is projected the way the index was built finds itself first
    assert np.mean(nearest == np.arange(N_CELLS)) > 0.99
