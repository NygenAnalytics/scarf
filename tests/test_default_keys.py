"""The cell and feature keys that methods take when none is given."""

import numpy as np
import pytest

from scarf.utils import logger

N_CELLS = 60
GENES = [f"g{i}" for i in range(10)]


@pytest.fixture
def ds(write_store, load_datastore):
    """RNA without a graph of all cells, but with one of 40 cells, and ADT without any graph."""
    counts = np.random.default_rng(0).poisson(4.0, (N_CELLS, 10)).astype(np.uint32) + 1
    path = write_store(
        "s.zarr",
        [f"c{i}" for i in range(N_CELLS)],
        {"RNA": (counts, GENES, GENES), "ADT": (counts[:, :6], GENES[:6], GENES[:6])},
    )
    ds = load_datastore(path, default_assay="RNA", assay_types={"ADT": "ADT"})
    ds.cells.insert("part", np.arange(N_CELLS) < 40)
    ds.cells.insert("group", np.arange(N_CELLS) % 3)
    ds.RNA.feats.insert("part__few", np.arange(10) < 8)
    ds.make_graph(cell_key="part", feat_key="few", k=4, dims=3, n_centroids=4)
    return ds


@pytest.fixture
def infos():
    messages = []
    sink = logger.add(lambda m: messages.append(m.record["message"]), level="INFO")
    yield messages
    logger.remove(sink)


def test_the_cells_of_the_latest_graph_are_used_and_named(ds, infos):
    ds.run_clustering(n_clusters=2)

    assert "RNA_part_cluster" in ds.cells.columns
    named = [x for x in infos if x.startswith("Using cell key `part`")]
    assert len(named) == 1 and "latest graph of RNA" in named[0]


def test_no_message_when_the_key_is_given_or_is_the_usual_one(ds, infos):
    ds.run_clustering(n_clusters=2, cell_key="part")
    ds.RNA.feats.insert("I__few", np.arange(10) < 8)
    ds.make_graph(feat_key="few", k=4, dims=3, n_centroids=4)
    ds.run_clustering(n_clusters=2)

    assert "RNA_cluster" in ds.cells.columns
    assert not [x for x in infos if "Using cell key" in x]


NEED_A_GRAPH = {
    "run_umap": {},
    "run_clustering": dict(n_clusters=2),
    "get_imputed": dict(feature_name="g1"),
    "run_pseudotime_scoring": dict(source_sink_key="group", sources=[0], sinks=[1]),
    "plot_cluster_tree": dict(cluster_key="group"),
}


@pytest.mark.parametrize("method", NEED_A_GRAPH)
def test_keys_without_a_graph_are_named(ds, method):
    with pytest.raises(
        KeyError,
        match="no finished graph of assay 'RNA' for cell key 'I' and feature key 'few'.*`make_graph`",
    ):
        getattr(ds, method)(cell_key="I", **NEED_A_GRAPH[method])


@pytest.mark.parametrize("method", NEED_A_GRAPH)
def test_an_assay_without_a_graph_is_named(ds, method):
    for key, given in (("cell_key", {}), ("feat_key", {"cell_key": "I"})):
        with pytest.raises(
            KeyError, match=f"`{key}` was not given, and assay 'ADT' has no graph"
        ):
            getattr(ds, method)(from_assay="ADT", **given, **NEED_A_GRAPH[method])


def test_metrics_of_an_assay_without_a_graph_name_it(ds):
    with pytest.raises(KeyError, match="assay 'ADT' has no graph"):
        ds.metric_silhouette(res_label="group", from_assay="ADT")


def test_markers_of_given_cells_are_exported_without_a_graph(ds, tmp_path):
    ds.run_marker_search(from_assay="ADT", group_key="group", cell_key="I")

    ds.export_markers_to_csv(
        from_assay="ADT",
        group_key="group",
        cell_key="I",
        csv_filename=tmp_path / "m.csv",
    )

    assert (tmp_path / "m.csv").read_text().startswith("0,1,2\n")
