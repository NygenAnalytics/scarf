"""Runs of make_graph that stop at any point, and what later calls make of their remains.

A killed process leaves the store as it was after one of its writes or deletions. `Stops` copies the store after each of them, so one run gives every state that a kill can leave.
"""

import shutil
from pathlib import Path

import numpy as np
import pytest
import zarr

import scarf
from scarf.utils import _LocalFolder, load_zarr, member_names
from scarf.writers import create_cell_data, create_zarr_count_assay

N_CELLS = 80
GENES = [f"g{i}" for i in range(8)]
SETTINGS = dict(feat_key="few", k=4, dims=3, n_centroids=4, batch_size=40)
FEW = np.arange(8) < 6
OTHERS = np.arange(8) > 1
NORMED = "RNA/normed__I__few"


def open_store(path):
    return scarf.DataStore(
        path,
        nthreads=1,
        default_assay="RNA",
        min_features_per_cell=0,
        min_cells_per_feature=0,
    )


@pytest.fixture
def path(tmp_path):
    """A store of 80 cells, whose arrays of a graph have two chunks or more."""
    path = tmp_path / "s.zarr"
    root = load_zarr(path, "w")
    ids = np.array([f"c{i}" for i in range(N_CELLS)])
    create_cell_data(root, None, ids, ids)
    counts = np.random.default_rng(0).poisson(4.0, (N_CELLS, 8)).astype(np.uint32) + 1
    stored = create_zarr_count_assay(root, "RNA", None, (40, 8), N_CELLS, GENES, GENES)
    stored[:] = counts
    ds = open_store(path)
    ds.RNA.feats.insert("I__few", FEW)
    ds.cells.insert("batch", np.array(["x", "y"])[np.arange(N_CELLS) % 2])
    ds.cells.insert("sample", np.array(["p", "q"])[np.arange(N_CELLS) // 40])
    return path


class Stops:
    """Copies of a store after each write and deletion of a run."""

    def __init__(self, path, folder, monkeypatch, attributes_first=True):
        self.path, self.folder, self.copies = path, folder, []
        stops, write = self, _LocalFolder.set

        async def set(store, key, value, *args):
            await write(store, key, value, *args)
            stops.copy()

        async def delete_dir(store, prefix):
            files = [x for x in (store.root / prefix).rglob("*") if x.is_file()]
            files.sort(key=lambda x: (x.name == ".zattrs") != attributes_first)
            for file in files:
                file.unlink()
                stops.copy()
            shutil.rmtree(store.root / prefix, ignore_errors=True)

        monkeypatch.setattr(_LocalFolder, "set", set)
        monkeypatch.setattr(_LocalFolder, "delete_dir", delete_dir)
        self.undo = monkeypatch.undo

    def copy(self):
        copy = self.folder / f"stop{len(self.copies)}.zarr"
        # Zarr writes a file under another name first
        unwritten = shutil.ignore_patterns("*.partial")
        self.copies.append(shutil.copytree(self.path, copy, ignore=unwritten))

    def __enter__(self):
        return self.copies

    def __exit__(self, *_):
        self.undo()


def results(path):
    """Every array of the graphs, the records that lead to them, and the size of the index."""
    import hnswlib

    found = results_without_index(path)
    for file in Path(path, NORMED).rglob("ann_idx"):
        index = hnswlib.Index(space="l2", dim=3)
        index.load_index(str(file))
        found[file.parent.name] = index.get_current_count()
    return found


def results_without_index(path):
    root = zarr.open_group(str(path), mode="r")[NORMED]
    found = {}
    for name, node in root.members(max_depth=None):
        if isinstance(node, zarr.Array):
            found[name] = node[:]
        assert "made_from" in node.attrs or "run" not in node.attrs
        assert not node.attrs.get("deleting")
        # Each run has another name
        found.update(
            {
                (name, k): v
                for k, v in node.attrs.items()
                if k not in ("run", "deleting")
            }
        )
    found["latest"] = root.attrs["latest_reduction"]
    return found


def assert_same(found, expected):
    assert found.keys() == expected.keys()
    for name, value in expected.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_allclose(found[name], value, err_msg=name)
        else:
            assert found[name] == value, name


def graph_or_refusal(path):
    """The graph that a method would use, or None when it is refused with what to do."""
    try:
        return open_store(path).load_graph(feat_key="few", cell_key="I").toarray()
    except (KeyError, ValueError) as error:
        assert "Run `make_graph`" in str(error)
        return None


def without_records(path):
    """Takes away what Scarf 0.36.0 did not store."""
    for node in [x for _, x in zarr.open_group(str(path)).members(max_depth=None)]:
        attrs = dict(node.attrs)
        for name in attrs.keys() & {"run", "made_from"}:
            del attrs[name]
            node.attrs.put(attrs)


@pytest.mark.parametrize("release", ["this", "0.36.0"])
def test_a_stopped_run_is_completed_by_the_next(
    path, tmp_path, monkeypatch, scarf_warnings, release
):
    with Stops(path, tmp_path, monkeypatch) as copies:
        open_store(path).make_graph(**SETTINGS)
    expected, graph = results(path), graph_or_refusal(path)
    assert graph is not None and len(copies) > 50

    for copy in copies[:-10:5] + copies[-10:]:
        if release == "0.36.0":
            without_records(copy)
        used = graph_or_refusal(copy)
        if used is not None:
            np.testing.assert_array_equal(used, graph)
        open_store(copy).make_graph(**SETTINGS)
        found = results(copy)
        if release == "0.36.0":
            # What was whole is used as it is, and tells less of what it was made from
            for name in [x for x in expected if x[-1] == "made_from"]:
                record = found.get(name, {})
                assert record.items() <= expected[name].items()
                found[name] = expected[name]
        assert_same(found, expected)
    assert any("left unfinished by an interrupted run" in x for x in scarf_warnings)


@pytest.mark.parametrize("attributes_first", [True, False])
@pytest.mark.parametrize("change", ["features", "scaling", "batches"])
def test_a_graph_whose_replacement_was_stopped_is_not_used_by_halves(
    path, tmp_path, monkeypatch, change, attributes_first
):
    first, second = dict(SETTINGS), dict(SETTINGS)
    if change == "scaling":
        first["feat_scaling"], second["feat_scaling"] = True, False
    if change == "batches":
        pytest.importorskip("harmonypy")
        first.update(harmonize=True, batch_columns=["batch"])
        second.update(harmonize=True, batch_columns=["sample"])
    features = (FEW, OTHERS if change == "features" else FEW)

    def make(path, settings, features):
        ds = open_store(path)
        ds.RNA.feats.insert("I__few", features, overwrite=True)
        ds.make_graph(**settings)

    make(path, first, features[0])
    before = results(path)
    with Stops(path, tmp_path, monkeypatch, attributes_first) as copies:
        make(path, second, features[1])
    after = results(path)

    # Most are states between the deletions of two files
    for copy in copies[::10]:
        again = shutil.copytree(copy, f"{copy}.again")
        make(copy, second, features[1])
        assert_same(results(copy), after)
        make(again, first, features[0])
        assert_same(results(again), before)


GRAPH = (
    f"{NORMED}/reduction__pca__3__I/ann__l2__50__50__48__4466/knn__4/graph__1.0__1.5"
)


def halve(path, loc, release):
    """Makes a result look as a run leaves it that stops while the result is written."""
    folder = Path(path, loc)
    chunks = [x for x in folder.rglob("*") if x.name[0].isdigit()]
    max(chunks, key=lambda x: x.name).unlink()
    if release == "0.36.0":
        without_records(path)
    else:
        node = zarr.open_group(str(path))[loc]
        node.attrs.put({k: v for k, v in node.attrs.items() if k != "made_from"})


@pytest.fixture
def ds(path):
    ds = open_store(path)
    ds.make_graph(**SETTINGS)
    ds.run_clustering(n_clusters=3)
    ds.get_imputed(feature_name="g1")
    return ds


@pytest.mark.parametrize("release", ["this", "0.36.0"])
def test_halves_of_what_is_made_from_a_graph_are_made_again(ds, path, release):
    clusters, imputed = ds.cells.fetch("RNA_cluster"), ds.get_imputed(feature_name="g1")
    (magic,) = [x for x in member_names(ds.z[GRAPH]) if x.startswith("magic_")]
    expected = ds.z[f"{GRAPH}/dendrogram"][:]
    halve(path, f"{GRAPH}/dendrogram", release)
    halve(path, f"{GRAPH}/{magic}", release)
    ds = open_store(path)

    with pytest.raises(KeyError, match="Couldn't find the dendrogram"):
        ds.run_topacedo_sampler(cluster_key="RNA_cluster")
    ds.run_clustering(n_clusters=3)

    np.testing.assert_array_equal(ds.z[f"{GRAPH}/dendrogram"][:], expected)
    np.testing.assert_array_equal(ds.cells.fetch("RNA_cluster"), clusters)
    np.testing.assert_allclose(ds.get_imputed(feature_name="g1"), imputed)


@pytest.mark.parametrize("release", ["this", "0.36.0"])
def test_half_of_a_kmeans_result_is_refused_and_made_again(ds, path, release):
    start = ds._get_ini_embed("RNA", "I", "few", 2)
    halve(path, f"{NORMED}/reduction__pca__3__I/kmeans__4__4466", release)
    ds = open_store(path)

    with pytest.raises(ValueError, match="k-means.*unfinished.*Run `make_graph` again"):
        ds._get_ini_embed("RNA", "I", "few", 2)

    ds.make_graph(**SETTINGS)
    np.testing.assert_allclose(ds._get_ini_embed("RNA", "I", "few", 2), start)


@pytest.mark.parametrize("release", ["this", "0.36.0"])
def test_half_of_an_integrated_graph_is_refused(ds, path, release):
    ds.integrate_assays(["RNA", "RNA"], label="both")
    expected = ds.load_graph(graph_loc="integratedGraphs/both").toarray()
    halve(path, "integratedGraphs/both", release)
    ds = open_store(path)

    with pytest.raises(ValueError, match="unfinished.*Run `integrate_assays` again"):
        ds.run_clustering(n_clusters=2, integrated_graph="both")

    ds.integrate_assays(["RNA", "RNA"], label="both")
    again = ds.load_graph(graph_loc="integratedGraphs/both").toarray()
    np.testing.assert_array_equal(again, expected)


def test_an_index_file_that_was_cut_is_fitted_again(ds, path, scarf_warnings):
    (file,) = path.rglob("ann_idx")
    whole = file.read_bytes()
    file.write_bytes(whole[: len(whole) // 2])
    before = results_without_index(path)

    ds.make_graph(**SETTINGS)

    assert "The ANN index file was left unfinished and is not used" in scarf_warnings
    assert results(path).keys() > before.keys()
    assert_same(results_without_index(path), before)


def test_whole_results_of_an_older_release_are_used_again(ds, path, scarf_warnings):
    without_records(path)
    written = {x: x.stat().st_mtime_ns for x in Path(path, NORMED).rglob("[0-9]*")}

    ds = open_store(path)
    ds.make_graph(**SETTINGS)
    ds.run_clustering(n_clusters=3)
    ds.get_imputed(feature_name="g1")

    again = {x: x.stat().st_mtime_ns for x in Path(path, NORMED).rglob("[0-9]*")}
    assert len(written) > 15 and again == written
    assert scarf_warnings == []
