"""Stored graphs and mappings after something that they were made from has changed under the same name.

A result must equal that of a new store in which nothing was stored before.
"""

import shutil

import numpy as np
import pytest
import zarr

import scarf
from scarf import ann
from scarf.utils import load_zarr, logger
from scarf.writers import create_cell_data, create_zarr_count_assay

N_CELLS = 120
N_GENES = 24
GROUP = np.arange(N_CELLS) % 4
SETTINGS = dict(feat_key="few", k=6, dims=4, n_centroids=5)
HARMONY = dict(harmonize=True, batch_columns=["batch"])
LOADINGS = [
    np.linalg.qr(np.random.default_rng(seed).random((16, 4)))[0] for seed in (1, 2)
]


def open_store(path, **kwargs):
    return scarf.DataStore(
        path, nthreads=1, min_features_per_cell=0, min_cells_per_feature=0, **kwargs
    )


@pytest.fixture(scope="module")
def made_once(tmp_path_factory):
    path = tmp_path_factory.mktemp("inputs") / "s.zarr"
    rng = np.random.default_rng(0)
    rate = rng.uniform(1, 12, (4, N_GENES))[GROUP]
    batch = np.array(["b1", "b2"])[(np.arange(N_CELLS) // 4) % 2]
    rate[batch == "b2", :5] *= 4
    counts = rng.poisson(rate * rng.uniform(0.5, 3, (N_CELLS, 1))).astype(np.uint32)
    root = load_zarr(path, "w")
    ids = np.array([f"c{i}" for i in range(N_CELLS)])
    create_cell_data(root, None, ids, ids)
    genes = [f"g{i}" for i in range(N_GENES)]
    create_zarr_count_assay(root, "RNA", None, (40, 10), N_CELLS, genes, genes)[:] = (
        counts + 1
    )
    ds = open_store(path, default_assay="RNA")
    ds.cells.insert("batch", batch)
    ds.cells.insert(
        "sample", np.array(["s1", "s2", "s3"])[(np.arange(N_CELLS) // 3) % 3]
    )
    ds.cells.insert("fit", np.arange(N_CELLS) % 4 == 0)
    ds.cells.insert("group", GROUP)
    ds.RNA.feats.insert("I__few", np.arange(N_GENES) < 16)
    return path


@pytest.fixture
def new_store(made_once, tmp_path):
    """Returns a function that opens another copy of the store."""
    n = 0

    def _new():
        nonlocal n
        n += 1
        return open_store(shutil.copytree(made_once, tmp_path / f"{n}.zarr"))

    return _new


def forget_records(ds):
    """Leaves what Scarf 0.36.0 stored."""
    for _, node in zarr.open_group(ds.z.store.root).members(max_depth=None):
        attrs = dict(node.attrs)
        if attrs.pop("made_from", None) is not None:
            attrs.pop("run")
            if node.basename == "harmonizedData":
                attrs["batches"] = HARMONY["batch_columns"]
            node.attrs.put(attrs)
    return open_store(ds.z.store.root)


def graph(ds):
    return ds.load_graph().toarray()


def set_size_factor(ds):
    ds.RNA.sf = 50


def set_method(ds):
    ds.RNA.normMethod = scarf.assay.norm_clr


CHANGES = {
    "batch labels": (
        lambda ds: ds.cells.insert(
            "batch", ds.cells.fetch_all("sample"), overwrite=True
        ),
        HARMONY,
    ),
    "cells of the PCA": (
        lambda ds: ds.cells.insert("fit", np.arange(N_CELLS) % 4 == 1, overwrite=True),
        dict(pca_cell_key="fit"),
    ),
    "features": (
        lambda ds: ds.RNA.feats.insert(
            "I__few", np.arange(N_GENES) >= 8, overwrite=True
        ),
        {},
    ),
    "cells": (
        lambda ds: ds.cells.update_key(np.arange(N_CELLS) % 5 > 0, "I"),
        {},
    ),
    "size factor": (set_size_factor, dict(log_transform=True)),
    "normalization": (set_method, dict(log_transform=False)),
}


@pytest.mark.parametrize("change", CHANGES)
def test_a_graph_is_made_again_when_its_input_changed(new_store, change):
    changed, settings = CHANGES[change]
    if "harmonize" in settings:
        pytest.importorskip("harmonypy")
    ds, alone = new_store(), new_store()
    ds.make_graph(**SETTINGS, **settings)
    before = graph(ds)

    for store in (ds, alone):
        changed(store)
        store.make_graph(**SETTINGS, **settings)

    np.testing.assert_allclose(graph(ds), graph(alone))
    assert before.shape != graph(ds).shape or not np.allclose(before, graph(ds))
    start = [x._get_ini_embed("RNA", "I", "few", 2) for x in (ds, alone)]
    np.testing.assert_allclose(start[0], start[1])


@pytest.mark.parametrize("older", [False, True])
@pytest.mark.parametrize("change", CHANGES)
def test_a_graph_is_used_again_when_nothing_changed(new_store, change, older):
    _, settings = CHANGES[change]
    if "harmonize" in settings:
        pytest.importorskip("harmonypy")
    ds = new_store()
    ds.make_graph(**SETTINGS, **settings)
    if older:
        ds = forget_records(ds)
    root = ds.z.store.root
    chunks = {p: p.stat().st_mtime_ns for p in root.rglob("normed__*/**/[0-9]*")}

    ds.make_graph(**SETTINGS, **settings)

    assert len(chunks) > 15
    again = {p: p.stat().st_mtime_ns for p in root.rglob("normed__*/**/[0-9]*")}
    assert again == chunks


def test_settings_that_an_older_release_did_not_tell_are_accepted(new_store):
    ds = new_store()
    ds.make_graph(**SETTINGS)
    before = graph(ds)
    ds = forget_records(ds)

    ds.RNA.sf = 50
    ds.make_graph(**SETTINGS)

    np.testing.assert_array_equal(graph(ds), before)


def test_harmony_for_other_batches_does_not_use_an_index_of_the_former(new_store):
    pytest.importorskip("harmonypy")
    other = dict(harmonize=True, batch_columns=["sample"])
    ds, alone = new_store(), new_store()
    ds.make_graph(**SETTINGS, **HARMONY, ann_m=48)
    ds.make_graph(**SETTINGS, **other, ann_m=32)

    for store in (ds, alone):
        store.make_graph(**SETTINGS, **other, ann_m=48)

    np.testing.assert_allclose(graph(ds), graph(alone))


def test_kmeans_does_not_depend_on_harmony(new_store):
    pytest.importorskip("harmonypy")
    ds, alone = new_store(), new_store()
    ds.make_graph(**SETTINGS)
    loc = "RNA/normed__I__few/reduction__pca__4__I/kmeans__5__4466"
    run = ds.z[loc].attrs["run"]

    for store in (ds, alone):
        store.make_graph(**SETTINGS, **HARMONY)

    assert ds.z[loc].attrs["run"] == run
    start = [x._get_ini_embed("RNA", "I", "few", 2) for x in (ds, alone)]
    np.testing.assert_allclose(start[0], start[1])


@pytest.mark.parametrize("settings", [{}, HARMONY], ids=["", "harmony"])
def test_other_custom_loadings_replace_the_former(new_store, settings):
    if settings:
        pytest.importorskip("harmonypy")
    ds, alone = new_store(), new_store()
    kwargs = {k: v for k, v in SETTINGS.items() if k != "dims"} | settings
    ds.make_graph(custom_loadings=LOADINGS[0], **kwargs)

    for store in (ds, alone):
        store.make_graph(custom_loadings=LOADINGS[1], **kwargs)

    np.testing.assert_allclose(graph(ds), graph(alone))
    distances = ds.z[ds._get_latest_knn_loc("RNA")]["distances"][:]
    assert distances.max() > 0.1


def test_a_dendrogram_is_made_for_the_flags_that_are_given(new_store):
    ds, alone = new_store(), new_store()
    for store in (ds, alone):
        store.make_graph(**SETTINGS)
    ds.run_clustering(n_clusters=4)

    for store in (ds, alone):
        store.run_clustering(n_clusters=4, symmetric_graph=True, graph_upper_only=True)

    loc = f"{ds._get_latest_graph_loc('RNA', 'I', 'few')}/dendrogram"
    np.testing.assert_allclose(ds.z[loc][:], alone.z[loc][:])
    found = [x.cells.fetch("RNA_cluster").tolist() for x in (ds, alone)]
    assert found[0] == found[1]


def test_an_imputation_kept_in_memory_is_not_that_of_a_replaced_graph(new_store):
    ds, alone = new_store(), new_store()
    ds.make_graph(**SETTINGS)
    ds.get_imputed(feature_name="g3", cache_operator=True)
    # Another session replaces the graph, and stores its operator there
    other = open_store(ds.z.store.root)
    for store in (other, alone):
        CHANGES["features"][0](store)
        store.make_graph(**SETTINGS)
        expected = store.get_imputed(feature_name="g3")

    np.testing.assert_allclose(ds.get_imputed(feature_name="g3"), expected)


# Mappings


def mapped(ds, target=None, **kwargs):
    target = ds if target is None else target
    ds.run_mapping(
        target_assay=target.RNA,
        target_name="t",
        target_feat_key="aligned",
        batch_size=50,
        **kwargs,
    )
    return ds.z["RNA/projections/t/indices"][:]


@pytest.mark.parametrize("older", [False, True])
def test_mapping_needs_the_features_of_the_graph(new_store, older):
    ds = new_store()
    ds.make_graph(**SETTINGS)
    assert np.mean(mapped(ds)[:, 0] == np.arange(N_CELLS)) > 0.99
    if older:
        ds = forget_records(ds)
    CHANGES["features"][0](ds)

    what = "cells of `I` or the features" if older else "other features than `I__few`"
    with pytest.raises(ValueError, match=f"{what}.*Run `make_graph` again"):
        mapped(ds)
    # The graph itself can still be used, as its cells are the same
    assert graph(ds).shape == (N_CELLS, N_CELLS)

    ds.make_graph(**SETTINGS)
    assert np.mean(mapped(ds)[:, 0] == np.arange(N_CELLS)) > 0.99


READERS = {
    "get_mapping_score": lambda ds: next(ds.get_mapping_score(target_name="t")),
    "get_target_classes": lambda ds: ds.get_target_classes(
        target_name="t", reference_class_group="group"
    ),
    "run_unified_umap": lambda ds: ds.run_unified_umap(target_names=["t"], n_epochs=10),
}


@pytest.mark.parametrize("reader", READERS)
@pytest.mark.parametrize("older", [False, True])
def test_a_stopped_mapping_is_not_used(new_store, monkeypatch, reader, older):
    ds = new_store()
    ds.make_graph(**SETTINGS)
    mapped(ds)
    READERS[reader](ds)

    def stopped(*_, **__):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(ann.AnnStream, "transform_ann", stopped)
        with pytest.raises(KeyboardInterrupt):
            mapped(ds)
    if older:
        node = ds.z["RNA/projections/t"]
        node.attrs.put({})

    with pytest.raises(KeyError, match="no finished mapping of t.*`run_mapping`"):
        READERS[reader](open_store(ds.z.store.root))

    mapped(ds)
    READERS[reader](ds)


@pytest.mark.parametrize("reader", READERS)
def test_a_mapping_onto_other_cells_is_not_used(new_store, reader):
    ds, target = new_store(), new_store()
    ds.make_graph(**SETTINGS)
    mapped(ds, target)

    keep = np.ones(N_CELLS, dtype=bool)
    keep[:3] = False
    ds.cells.update_key(keep, "I")
    ds.make_graph(**SETTINGS)

    with pytest.raises(ValueError, match="onto other cells than `I` selects now"):
        READERS[reader](ds)

    mapped(ds, target)
    READERS[reader](ds)


# Two runs at once


def test_a_run_that_is_overtaken_fails_and_the_other_graph_is_right(
    new_store, monkeypatch
):
    ds, alone = new_store(), new_store()
    other = open_store(ds.z.store.root)
    alone.make_graph(**SETTINGS | {"k": 5})
    show, seen = scarf.datastore.graph_datastore.show_dask_progress, []

    def overtaken(arr, msg=None, nthreads=1):
        if not seen:
            # The first run has its normalized data, which another one replaces
            # before the first calculates the mean of each feature from them.
            seen.append(msg)
            node = ds.z["RNA/normed__I__few"]
            node.attrs.put({k: v for k, v in node.attrs.items() if k != "made_from"})
            other.make_graph(**SETTINGS | {"k": 5})
        return show(arr, msg, nthreads)

    monkeypatch.setattr(
        scarf.datastore.graph_datastore, "show_dask_progress", overtaken
    )
    with pytest.raises(RuntimeError, match="Another run replaced"):
        ds.make_graph(**SETTINGS)

    assert seen == ["Calculating mean of norm. data"]
    np.testing.assert_allclose(graph(open_store(ds.z.store.root)), graph(alone))


# Finding the latest graph


@pytest.mark.parametrize(
    "again", [{}, HARMONY, dict(k=9), dict(feat_scaling=False)], ids=str
)
def test_make_graph_runs_after_one_that_stopped_in_harmony(
    new_store, monkeypatch, again
):
    harmonypy = pytest.importorskip("harmonypy")
    ds, alone = new_store(), new_store()
    ds.make_graph(**SETTINGS)

    def stopped(*_, **__):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(harmonypy, "run_harmony", stopped)
        with pytest.raises(KeyboardInterrupt):
            ds.make_graph(feat_key="few", **HARMONY)
    ds = open_store(ds.z.store.root)

    # The graph of before can still be used
    assert graph(ds).shape == (N_CELLS, N_CELLS)
    ds.make_graph(feat_key="few", **again)
    alone.make_graph(**SETTINGS | again)
    # The settings that are not named are those of the graph of before
    np.testing.assert_allclose(graph(ds), graph(alone))


def test_a_graph_is_loaded_by_its_location_whatever_the_latest_cells_are(new_store):
    ds = new_store()
    ds.make_graph(**SETTINGS)
    location, expected = ds._get_latest_graph_loc("RNA", "I", "few"), graph(ds)
    ds.RNA.feats.insert("fit__few", ds.RNA.feats.fetch_all("I__few"))
    ds.make_graph(cell_key="fit", **SETTINGS | {"k": 4})

    np.testing.assert_array_equal(ds.load_graph(graph_loc=location).toarray(), expected)

    with pytest.raises(
        ValueError, match="made from 120 cells, and `fit` now selects 30"
    ):
        ds.load_graph(graph_loc=location, cell_key="fit")
    with pytest.raises(ValueError, match="does not exist or was left unfinished"):
        ds.load_graph(graph_loc=f"{location}0")


def test_the_levels_of_the_latest_graph_are_opened_once(new_store, monkeypatch):
    ds = new_store()
    ds.make_graph(**SETTINGS)
    opened, getitem = [], zarr.Group.__getitem__

    def counted(self, name):
        opened.append(name)
        return getitem(self, name)

    monkeypatch.setattr(zarr.Group, "__getitem__", counted)
    location = ds._get_latest_graph_loc("RNA", "I", "few")

    levels = [x for x in opened if x in location.split("/")]
    assert levels == location.split("/")
