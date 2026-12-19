"""Graphs whose cell key has come to select other cells since they were made."""

import shutil

import numpy as np
import pytest
import zarr

import scarf
from scarf.utils import load_zarr
from scarf.writers import create_cell_data, create_zarr_count_assay


N_CELLS = 60
GENES = [f"g{i}" for i in range(10)]
CHOSEN = np.arange(N_CELLS) % 2 == 0


@pytest.fixture(scope="module")
def made_once(tmp_path_factory):
    """A store with a graph of each assay, and of both, made from every second cell."""
    path = tmp_path_factory.mktemp("graphs") / "s.zarr"
    counts = np.random.default_rng(0).poisson(4.0, (N_CELLS, 10)).astype(np.uint32) + 1
    root = load_zarr(path, "w")
    ids = np.array([f"c{i}" for i in range(N_CELLS)])
    create_cell_data(root, None, ids, ids)
    for assay, n_genes in (("RNA", 10), ("ADT", 6)):
        genes = GENES[:n_genes]
        stored = create_zarr_count_assay(
            root, assay, None, (20, 5), N_CELLS, genes, genes
        )
        stored[:] = counts[:, :n_genes]
    ds = open_store(path, default_assay="RNA", assay_types={"ADT": "ADT"})
    ds.cells.insert("chosen", CHOSEN)
    ds.RNA.feats.insert("chosen__few", np.arange(10) < 8)
    ds.cells.insert("cluster", np.arange(N_CELLS) % 3)
    make_graphs(ds)
    ds.integrate_assays(["RNA", "ADT"], label="both")
    ds.run_clustering(n_clusters=3)
    ds.run_clustering(n_clusters=3, integrated_graph="both")
    return path


def open_store(path, **kwargs):
    return scarf.DataStore(
        path, nthreads=1, min_features_per_cell=0, min_cells_per_feature=0, **kwargs
    )


def make_graphs(ds):
    for assay, feat_key in (("ADT", "I"), ("RNA", "few")):
        ds.make_graph(
            from_assay=assay,
            cell_key="chosen",
            feat_key=feat_key,
            k=4,
            dims=3,
            n_centroids=4,
        )


@pytest.fixture
def path(made_once, tmp_path):
    return shutil.copytree(made_once, tmp_path / "s.zarr")


@pytest.fixture
def ds(path):
    return open_store(path)


USES = {
    "load_graph": lambda ds: ds.load_graph(),
    "run_umap": lambda ds: ds.run_umap(n_epochs=10),
    "run_umap of both assays": lambda ds: ds.run_umap(
        n_epochs=10, integrated_graph="both"
    ),
    "run_clustering": lambda ds: ds.run_clustering(n_clusters=2),
    "run_clustering of both assays": lambda ds: ds.run_clustering(
        n_clusters=2, integrated_graph="both"
    ),
    "get_imputed": lambda ds: ds.get_imputed(feature_name="g1"),
    "integrate_assays": lambda ds: ds.integrate_assays(["RNA", "ADT"], label="again"),
    "metric_silhouette": lambda ds: ds.metric_silhouette(res_label="chosen_cluster"),
    "run_pseudotime_scoring": lambda ds: ds.run_pseudotime_scoring(
        source_sink_key="cluster", sources=[0], sinks=[1]
    ),
}


@pytest.mark.parametrize("use", USES)
@pytest.mark.parametrize(
    ("cells", "now"),
    [(~CHOSEN, "other cells"), (np.arange(N_CELLS) % 3 == 0, "20")],
    ids=["as many", "fewer"],
)
def test_a_graph_of_other_cells_is_not_used(ds, use, cells, now):
    USES[use](ds)
    ds.cells.insert("chosen", cells, overwrite=True)

    with pytest.raises(
        ValueError,
        match=f"made from 30 cells, and `chosen` now selects {now}. Run `.*` again",
    ):
        USES[use](ds)

    # The cells of the graph again
    ds.cells.insert("chosen", CHOSEN, overwrite=True)
    USES[use](ds)


def test_an_integrated_graph_is_checked_by_itself(ds):
    ds.cells.insert("chosen", ~CHOSEN, overwrite=True)
    make_graphs(ds)
    ds.run_clustering(n_clusters=2)

    for use in ("run_umap of both assays", "run_clustering of both assays"):
        with pytest.raises(ValueError, match="Run `integrate_assays` again"):
            USES[use](ds)


def test_assays_with_graphs_of_different_cells_are_not_integrated(ds):
    ds.cells.insert("rest", ~CHOSEN)
    ds.make_graph(
        from_assay="ADT", cell_key="rest", feat_key="I", k=4, dims=3, n_centroids=4
    )

    with pytest.raises(ValueError, match="were made from different cells"):
        ds.integrate_assays(["RNA", "ADT"], label="both")
    assert "edges" in ds.z["integratedGraphs/both"]


@pytest.fixture
def older(ds, path):
    """The same store as Scarf 0.36.0 left it, without the record of the cells alone."""
    root = zarr.open_group(str(path), mode="r+")
    for group in ("RNA/normed__chosen__few", "integratedGraphs/both"):
        attrs = dict(root[group].attrs)
        del attrs["made_from"], attrs["run"]
        root[group].attrs.put(attrs)
    return ds


def test_a_graph_of_an_older_release_is_used(older, scarf_warnings):
    for use in ("load_graph", "run_clustering of both assays"):
        USES[use](older)
    assert scarf_warnings == []

    older.cells.insert("chosen", np.arange(N_CELLS) % 3 == 0, overwrite=True)
    for use in ("load_graph", "run_umap of both assays"):
        with pytest.raises(ValueError, match="made from 30 cells"):
            USES[use](older)


@pytest.mark.parametrize("change", ["cells", "features", "no features"])
def test_a_change_that_an_older_graph_cannot_tell_gives_a_warning(
    older, scarf_warnings, change
):
    if change == "cells":
        older.cells.insert("chosen", ~CHOSEN, overwrite=True)
    elif change == "features":
        older.RNA.feats.insert("chosen__few", np.arange(10) > 1, overwrite=True)
    else:
        older.RNA.feats.drop("chosen__few")

    older.load_graph()

    assert len(scarf_warnings) == 1
    assert "have changed since the graph was made" in scarf_warnings[0]


def test_making_the_graph_again_records_the_cells_of_an_older_one(older, path):
    older.make_graph(cell_key="chosen", feat_key="few", k=4, dims=3, n_centroids=4)

    older.cells.insert("chosen", ~CHOSEN, overwrite=True)
    with pytest.raises(ValueError, match="now selects other cells"):
        older.load_graph()


def test_other_features_under_the_same_key_leave_the_graph_in_use(ds, scarf_warnings):
    before = ds.load_graph().toarray()

    ds.RNA.feats.insert("chosen__few", np.arange(10) > 1, overwrite=True)

    np.testing.assert_array_equal(ds.load_graph().toarray(), before)
    assert scarf_warnings == []


def test_a_label_that_ends_in_a_slash_names_the_same_graph(ds):
    before = ds.load_graph(graph_loc="integratedGraphs/both").toarray()

    for _ in range(2):
        ds.integrate_assays(["RNA", "ADT"], label="both/")
        after = ds.load_graph(graph_loc="integratedGraphs/both").toarray()
        np.testing.assert_array_equal(after, before)
        ds.run_clustering(n_clusters=2, integrated_graph="both/")
        ds.run_umap(n_epochs=10, integrated_graph="both/")
    made = {"both_chosen_cluster", "both_chosen_UMAP1", "both_chosen_UMAP2"}
    assert made <= set(ds.cells.columns)
