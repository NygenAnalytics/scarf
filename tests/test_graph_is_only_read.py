"""Methods that need the reduction or the index of a graph, and must leave the graph as it is."""

import shutil
from pathlib import Path

import numpy as np
import pytest

import scarf
from scarf.utils import load_zarr, member_names
from scarf.writers import create_cell_data, create_zarr_count_assay

N_CELLS = 120
N_GENES = 30
BATCH = np.array(["b1", "b2"])[np.arange(N_CELLS) % 2]

GRAPHS = {
    "pca": {},
    "lsi": dict(reduction_method="lsi"),
    "unscaled pca": dict(feat_scaling=False),
    "no reduction": dict(dims=0),
    "custom": dict(
        custom_loadings=np.linalg.qr(np.random.default_rng(3).random((N_GENES, 4)))[0]
    ),
    "harmony": dict(harmonize=True, batch_columns=["batch"]),
}


def open_store(path, **kwargs):
    return scarf.DataStore(
        path, nthreads=1, min_features_per_cell=0, min_cells_per_feature=0, **kwargs
    )


@pytest.fixture(scope="module")
def made_once(tmp_path_factory):
    """Returns a function that gives a store with a graph of RNA made with some settings, and one of ADT."""
    made = {}

    def _made(graph):
        if graph in made:
            return made[graph]
        if graph == "harmony":
            pytest.importorskip("harmonypy")
        path = tmp_path_factory.mktemp("graph") / "s.zarr"
        rng = np.random.default_rng(0)
        depth = rng.uniform(0.5, 3, N_CELLS)[:, None]
        rate = rng.uniform(1, 12, (4, N_GENES))[np.arange(N_CELLS) % 4]
        # One batch has more of some genes, which Harmony corrects for
        rate[BATCH == "b2", :6] *= 4
        counts = rng.poisson(rate * depth).astype(np.uint32) + 1
        root = load_zarr(path, "w")
        ids = np.array([f"c{i}" for i in range(N_CELLS)])
        create_cell_data(root, None, ids, ids)
        for assay, n_genes in (("RNA", N_GENES), ("ADT", 8)):
            genes = [f"g{i}" for i in range(n_genes)]
            create_zarr_count_assay(root, assay, None, (40, 20), N_CELLS, genes, genes)[
                :
            ] = counts[:, :n_genes]
        ds = open_store(path, default_assay="RNA", assay_types={"ADT": "ADT"})
        ds.cells.insert("batch", BATCH)
        ds.RNA.feats.insert("I__all", np.ones(N_GENES, dtype=bool))
        settings = dict(k=6, n_centroids=5)
        ds.make_graph(from_assay="ADT", feat_key="I", dims=3, **settings)
        ds.make_graph(feat_key="all", **({"dims": 4} | settings | GRAPHS[graph]))
        ds.run_clustering(n_clusters=4)
        made[graph] = path
        return path

    return _made


def graph_files(path):
    """Every file of the graphs, and the attributes that lead to them."""
    folders = [Path(path, "RNA/normed__I__all"), Path(path, "ADT/normed__I__I")]
    files = {p: p.read_bytes() for f in folders for p in f.rglob("*") if p.is_file()}
    for assay in ("RNA", "ADT"):
        files[assay] = Path(path, assay, ".zattrs").read_bytes()
    return files


def map_onto_itself(ds, **kwargs):
    ds.run_mapping(
        target_assay=ds.RNA,
        target_name="self",
        target_feat_key="target",
        save_k=3,
        **kwargs,
    )
    return ds.RNA.z["projections/self/indices"][:]


USES = {
    "integrate_assays": lambda ds: ds.integrate_assays(
        ["RNA", "ADT"], "both", method="wnn"
    ),
    "run_mapping": map_onto_itself,
    "metric_silhouette": lambda ds: ds.metric_silhouette(res_label="cluster"),
}


@pytest.mark.parametrize("use", USES)
@pytest.mark.parametrize("graph", GRAPHS)
@pytest.mark.parametrize("index", ["saved", "lost"])
def test_the_graph_stays_as_it_was(made_once, tmp_path, graph, use, index):
    path = shutil.copytree(made_once(graph), tmp_path / "s.zarr")
    if index == "lost":
        (index_file,) = path.glob("RNA/normed__I__all/*/ann__*/ann_idx")
        index_file.rename(tmp_path / "ann_idx")
    ds = open_store(path)
    before, weights = graph_files(path), ds.load_graph().toarray()

    USES[use](ds)

    assert graph_files(path) == before
    np.testing.assert_array_equal(ds.load_graph().toarray(), weights)


@pytest.mark.parametrize("graph", GRAPHS)
def test_mapped_cells_find_themselves(made_once, tmp_path, graph):
    ds = open_store(shutil.copytree(made_once(graph), tmp_path / "s.zarr"))

    nearest = map_onto_itself(ds)[:, 0]

    # The target cells are the cells of the graph, uncorrected also where
    # Harmony corrected those of the graph.
    assert np.mean(nearest == np.arange(N_CELLS)) > 0.99


@pytest.mark.parametrize("graph", ["pca", "lsi", "no reduction", "harmony"])
def test_integration_reduces_cells_as_the_graph_did(
    made_once, tmp_path, monkeypatch, graph
):
    from scarf import knn_utils

    ds = open_store(shutil.copytree(made_once(graph), tmp_path / "s.zarr"))
    given = {}
    integrate = knn_utils.wnn_integration

    def recorded(name1, g1, ld1, name2, g2, ld2, n_threads):
        given.update({name1: ld1, name2: ld2})
        return integrate(name1, g1, ld1, name2, g2, ld2, n_threads)

    monkeypatch.setattr(knn_utils, "wnn_integration", recorded)
    ds.integrate_assays(["RNA", "ADT"], "both", method="wnn")

    normed = ds.z["RNA/normed__I__all"]
    reduction = ds.z[normed.attrs["latest_reduction"]]
    if graph == "harmony":
        expected = reduction["harmonizedData"][:]
        uncorrected = normed["data"][:] @ reduction["reduction"][:]
        assert np.abs(expected - uncorrected).max() > 0.1
    elif graph == "no reduction":
        expected = normed["data"][:]
    else:
        expected = normed["data"][:] @ reduction["reduction"][:]
    np.testing.assert_allclose(given["RNA"], expected)
    assert member_names(ds.z["integratedGraphs"]) == ["both"]


def test_mapping_on_common_features_keeps_the_reduction_of_the_graph(
    made_once, tmp_path
):
    ds = open_store(shutil.copytree(made_once("lsi"), tmp_path / "s.zarr"))
    target = open_store(shutil.copytree(made_once("pca"), tmp_path / "target.zarr"))
    # The target has no counts of five features of the graph.
    counts = target.RNA._counts[:]
    counts[:, :5] = 0
    target.RNA._counts[:] = counts
    before = graph_files(tmp_path / "s.zarr")

    ds.run_mapping(
        target_assay=target.RNA,
        target_name="t",
        target_feat_key="reference",
        exclude_missing=True,
        filter_null=True,
    )

    assert graph_files(tmp_path / "s.zarr") == before
    common = ds.z["RNA/normed__I__all_common_t"]
    assert common["data"].shape == (N_CELLS, N_GENES - 5)
    assert "/reduction__lsi__4__I" in common.attrs["latest_reduction"]


def test_mapping_without_a_graph_says_what_to_do(made_once, tmp_path):
    ds = open_store(shutil.copytree(made_once("pca"), tmp_path / "s.zarr"))
    ds.RNA.feats.insert("I__few", np.arange(N_GENES) < 10)

    with pytest.raises(
        KeyError, match="no finished graph of assay 'RNA'.*'few'. Run `make_graph`"
    ):
        map_onto_itself(ds, feat_key="few")

    assert "normed__I__few" not in member_names(ds.RNA.z)
