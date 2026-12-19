"""t-SNE of the cell graph through the optional `sgtsnepi` package.

The tests lay out a store of 20 well separated groups of 12 cells with
`DataStore.run_tsne` and `DataStore.run_unified_tsne`. Nearly all of the 10
graph neighbours of a cell are cells of its own group, so a correct layout
puts each cell among its graph neighbours, and a layout whose rows are out of
order does not.
"""

import ctypes
import importlib.util
import os
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

import scarf
from scarf.tsne import run_sgtsne, sgtsne_settings

N_GROUPS = 20
GROUP_SIZE = 12
MARKERS_PER_GROUP = 8
N_CELLS = N_GROUPS * GROUP_SIZE
N_GENES = N_GROUPS * MARKERS_PER_GROUP
K = 10

# The group of each cell. Cells of a group are scattered over the cell order.
GROUPS = np.random.default_rng(0).permutation(
    np.repeat(np.arange(N_GROUPS), GROUP_SIZE)
)

# The share of a cell's K graph neighbours that K cells drawn at random hold
CHANCE_OVERLAP = K / (N_CELLS - 1)

needs_sgtsnepi = pytest.mark.skipif(
    importlib.util.find_spec("sgtsnepi") is None,
    reason="sgtsnepi is not installed; the tsne extra installs it (uv sync --extra tsne)",
)

VALID_SETTINGS = {
    "tsne_dims": 2,
    "lambda_scale": 1.0,
    "max_iter": 500,
    "early_iter": 200,
    "alpha": 10,
    "box_h": 0.7,
}


@pytest.fixture(scope="module")
def store_with_graph(tmp_path_factory):
    """Path of a store whose cell graph is made. Tests work on copies of it."""
    rng = np.random.default_rng(1)
    rate = np.full((N_CELLS, N_GENES), 0.5)
    for group in range(N_GROUPS):
        markers = np.arange(group * MARKERS_PER_GROUP, (group + 1) * MARKERS_PER_GROUP)
        rate[np.ix_(GROUPS == group, markers)] = 30
    path = tmp_path_factory.mktemp("tsne") / "groups.zarr"
    scarf.SparseToZarr(
        csr_matrix(rng.poisson(rate).astype(np.uint32)),
        str(path),
        cell_ids=[f"cell{i}" for i in range(N_CELLS)],
        feature_ids=[f"gene{i}" for i in range(N_GENES)],
        assay_name="RNA",
    ).dump()
    ds = scarf.DataStore(
        str(path), nthreads=1, min_features_per_cell=0, min_cells_per_feature=0
    )
    ds.mark_hvgs(top_n=N_GENES // 2, min_cells=1, show_plot=False)
    ds.make_graph(feat_key="hvgs", k=K, dims=N_GROUPS, n_centroids=40)
    return path


@pytest.fixture
def store(store_with_graph, tmp_path, load_datastore):
    """A store of this test's own, with the cell graph made."""
    path = tmp_path / "groups.zarr"
    shutil.copytree(store_with_graph, path)
    return load_datastore(path)


@pytest.fixture
def mapped_store(store):
    """The store with its own cells mapped onto its graph as the target `selfmap`."""
    store.run_mapping(
        target_assay=store.RNA,
        target_name="selfmap",
        target_feat_key="hvgs_self",
        save_k=3,
    )
    return store


def stored_layout(ds, prefix, n_dims=2, cell_key=None):
    """The coordinates in the cell metadata columns `<prefix>1`, `<prefix>2`, ..."""
    columns = [f"{prefix}{i + 1}" for i in range(n_dims)]
    if cell_key is None:
        return np.column_stack([ds.cells.fetch_all(column) for column in columns])
    return np.column_stack([ds.cells.fetch(column, key=cell_key) for column in columns])


def neighbour_overlap(layout, graph, k=K):
    """For each cell, the share of its graph neighbours among its `k` nearest cells in the layout."""
    graph = graph.tocsr()
    distances = np.linalg.norm(layout[:, None, :] - layout[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    nearest = np.argsort(distances, axis=1)[:, :k]
    return np.array(
        [
            np.isin(
                nearest[i], graph.indices[graph.indptr[i] : graph.indptr[i + 1]]
            ).mean()
            for i in range(graph.shape[0])
        ]
    )


def starting_layout():
    """Each group at its own place on a circle, far from the other groups."""
    angles = 2 * np.pi * GROUPS / N_GROUPS
    centres = 50 * np.column_stack([np.cos(angles), np.sin(angles)])
    return centres + np.random.default_rng(2).normal(size=(N_CELLS, 2))


def sgtsnepi_log(text):
    """The numbers that sgtsnepi reports in its log, by the label before each."""
    reported = {}
    for line in text.splitlines():
        label, separator, value = line.rpartition(": ")
        if separator:
            try:
                reported[label.strip()] = float(value)
            except ValueError:
                continue
    return reported


def stream_identities():
    """The files that file descriptors 1 and 2 point to."""
    return [(os.fstat(fd).st_dev, os.fstat(fd).st_ino) for fd in (1, 2)]


def install_backend(monkeypatch, backend):
    """Makes `backend` the `sgtsnepi` function that Scarf imports."""
    monkeypatch.setitem(sys.modules, "sgtsnepi", SimpleNamespace(sgtsnepi=backend))


@needs_sgtsnepi
def test_run_tsne_stores_one_finite_pair_per_cell(store):
    columns_before = set(store.cells.columns)

    assert store.run_tsne(verbose=False) is None

    assert set(store.cells.columns) - columns_before == {"RNA_tSNE1", "RNA_tSNE2"}
    layout = stored_layout(store, "RNA_tSNE")
    assert layout.shape == (N_CELLS, 2)
    assert layout.dtype == np.float64
    assert np.isfinite(layout).all()
    # Both axes spread the cells
    assert (layout.std(axis=0) > 0).all()


@needs_sgtsnepi
def test_run_tsne_keeps_graph_neighbours_close(store):
    store.run_tsne(verbose=False)

    layout = stored_layout(store, "RNA_tSNE")
    graph = store.load_graph()
    overlap = neighbour_overlap(layout, graph)
    shuffled_rows = np.random.default_rng(3).permutation(N_CELLS)
    shuffled_overlap = neighbour_overlap(layout[shuffled_rows], graph)
    assert overlap.mean() > 0.7
    assert overlap.mean() > 10 * CHANCE_OVERLAP
    assert (overlap >= 0.5).mean() > 0.95
    assert shuffled_overlap.mean() < 2 * CHANCE_OVERLAP
    # The cells nearest to a cell belong to its group
    distances = np.linalg.norm(layout[:, None, :] - layout[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    assert (GROUPS[distances.argmin(axis=1)] == GROUPS).mean() > 0.95


@needs_sgtsnepi
def test_run_tsne_in_three_dimensions_under_a_custom_label(store):
    columns_before = set(store.cells.columns)

    store.run_tsne(tsne_dims=3, label="layout3d", verbose=False)

    assert set(store.cells.columns) - columns_before == {
        "RNA_layout3d1",
        "RNA_layout3d2",
        "RNA_layout3d3",
    }
    layout = stored_layout(store, "RNA_layout3d", n_dims=3)
    assert np.isfinite(layout).all()
    # Every axis spreads the cells
    assert (layout.std(axis=0) > 0).all()
    assert neighbour_overlap(layout, store.load_graph()).mean() > 0.7


@needs_sgtsnepi
def test_run_tsne_on_a_cell_key_fills_only_the_cells_of_the_key(store):
    in_key = np.arange(N_CELLS) % 2 == 0
    store.cells.insert("half", in_key)
    store.mark_hvgs(cell_key="half", top_n=N_GENES // 2, min_cells=1, show_plot=False)
    store.make_graph(
        cell_key="half", feat_key="hvgs", k=5, dims=N_GROUPS, n_centroids=20
    )

    store.run_tsne(cell_key="half", verbose=False)

    in_table = stored_layout(store, "RNA_half_tSNE")
    assert np.isfinite(in_table[in_key]).all()
    assert np.isnan(in_table[~in_key]).all()
    layout = stored_layout(store, "RNA_half_tSNE", cell_key="half")
    assert layout.shape == (in_key.sum(), 2)
    # A cell lies among the cells of its own group, which shows that the rows
    # went to the cells they were computed for.
    distances = np.linalg.norm(layout[:, None, :] - layout[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    groups = GROUPS[in_key]
    assert (groups[distances.argmin(axis=1)] == groups).mean() > 0.9
    overlap = neighbour_overlap(layout, store.load_graph(cell_key="half"), k=5)
    assert overlap.mean() > 10 * 5 / (in_key.sum() - 1)


@needs_sgtsnepi
def test_run_tsne_lays_out_the_graph_that_its_graph_arguments_select(store):
    store.run_tsne(verbose=False)
    store.run_tsne(symmetric_graph=True, label="symmetric", verbose=False)
    store.run_tsne(
        symmetric_graph=True, graph_upper_only=True, label="upper", verbose=False
    )

    # Each choice gives other edge weights, and with them another layout. The
    # same graph gives the same layout, as the next test shows.
    directed = stored_layout(store, "RNA_tSNE")
    symmetric = stored_layout(store, "RNA_symmetric")
    upper = stored_layout(store, "RNA_upper")
    assert not np.allclose(directed, symmetric)
    assert not np.allclose(symmetric, upper)
    assert not np.allclose(directed, upper)
    graph = store.load_graph()
    for layout in (symmetric, upper):
        assert neighbour_overlap(layout, graph).mean() > 0.7


@needs_sgtsnepi
def test_run_tsne_starts_from_the_kmeans_layout_by_default(store):
    store.run_tsne(verbose=False)
    store.run_tsne(
        ini_embed=store._get_ini_embed("RNA", "I", "hvgs", 2),
        label="explicit_start",
        verbose=False,
    )

    np.testing.assert_array_equal(
        stored_layout(store, "RNA_tSNE"), stored_layout(store, "RNA_explicit_start")
    )


@needs_sgtsnepi
def test_run_tsne_starts_from_the_given_ini_embed(store):
    start = starting_layout()

    # One iteration moves the cells only a little
    store.run_tsne(
        ini_embed=start, max_iter=1, early_iter=0, label="one_step", verbose=False
    )

    layout = stored_layout(store, "RNA_one_step")
    assert not np.array_equal(layout, start)
    assert np.corrcoef(layout[:, 0], start[:, 0])[0, 1] > 0.95
    assert np.corrcoef(layout[:, 1], start[:, 1])[0, 1] > 0.95
    assert abs(np.corrcoef(layout[:, 0], start[:, 1])[0, 1]) < 0.3
    assert neighbour_overlap(layout, store.load_graph()).mean() > 0.7


@needs_sgtsnepi
def test_ini_embed_rows_belong_to_the_cells_in_their_order(store):
    start = starting_layout()
    shuffled_rows = np.random.default_rng(4).permutation(N_CELLS)

    store.run_tsne(
        ini_embed=start[shuffled_rows],
        max_iter=1,
        early_iter=0,
        label="shuffled_start",
        verbose=False,
    )

    # After one iteration the cells are still where the shuffled rows put
    # them, away from their graph neighbours.
    layout = stored_layout(store, "RNA_shuffled_start")
    assert neighbour_overlap(layout, store.load_graph()).mean() < 3 * CHANCE_OVERLAP


@needs_sgtsnepi
@pytest.mark.parametrize(
    "shape",
    [(N_CELLS, 3), (N_CELLS, 1), (N_CELLS - 1, 2), (2, N_CELLS), (N_CELLS * 2,)],
    ids=["extra_column", "one_column", "missing_cell", "transposed", "flat"],
)
def test_ini_embed_of_the_wrong_shape_is_refused(store, shape):
    columns_before = list(store.cells.columns)
    ini_embed = np.random.default_rng(5).normal(size=shape)

    with pytest.raises(ValueError) as error:
        store.run_tsne(ini_embed=ini_embed, verbose=False)

    assert "ini_embed must have one row per cell" in str(error.value)
    assert f"shape {(N_CELLS, 2)}" in str(error.value)
    assert f"got shape {shape}" in str(error.value)
    assert list(store.cells.columns) == columns_before


@needs_sgtsnepi
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_ini_embed_with_a_value_that_is_not_finite_is_refused(store, value):
    columns_before = list(store.cells.columns)
    ini_embed = starting_layout()
    ini_embed[17, 1] = value

    with pytest.raises(ValueError, match="ini_embed must hold only finite numbers"):
        store.run_tsne(ini_embed=ini_embed, verbose=False)

    assert list(store.cells.columns) == columns_before


@pytest.mark.parametrize(
    "name, value, expected",
    [
        ("tsne_dims", 0, "an integer of at least 1"),
        ("tsne_dims", 2.0, "an integer of at least 1"),
        ("max_iter", 0, "an integer of at least 1"),
        ("max_iter", -5, "an integer of at least 1"),
        ("max_iter", 10.5, "an integer of at least 1"),
        ("max_iter", True, "an integer of at least 1"),
        ("max_iter", "500", "an integer of at least 1"),
        ("early_iter", -1, "an integer of at least 0"),
        ("early_iter", None, "an integer of at least 0"),
        ("alpha", 0, "an integer of at least 1"),
        ("alpha", 4.5, "an integer of at least 1"),
        ("lambda_scale", 0, "a positive number"),
        ("lambda_scale", -1.0, "a positive number"),
        ("lambda_scale", True, "a positive number"),
        ("box_h", 0.0, "a positive number"),
        ("box_h", float("nan"), "a positive number"),
        ("box_h", float("inf"), "a positive number"),
        ("box_h", "0.7", "a positive number"),
    ],
)
def test_setting_outside_its_range_is_refused(name, value, expected):
    with pytest.raises(ValueError) as error:
        sgtsne_settings(**{**VALID_SETTINGS, name: value})

    assert str(error.value) == f"{name} must be {expected}, got {value!r}"


@needs_sgtsnepi
@pytest.mark.parametrize(
    "setting", [{"max_iter": 0}, {"tsne_dims": 0}, {"box_h": -0.7}], ids=str
)
def test_run_tsne_checks_its_settings_before_it_loads_the_graph(
    store, monkeypatch, setting
):
    columns_before = list(store.cells.columns)
    monkeypatch.setattr(store, "load_graph", None)

    with pytest.raises(ValueError, match=f"{next(iter(setting))} must be"):
        store.run_tsne(verbose=False, **setting)

    assert list(store.cells.columns) == columns_before


@needs_sgtsnepi
def test_sgtsnepi_receives_the_settings_of_run_tsne(store, capfd):
    store.run_tsne(
        tsne_dims=3,
        lambda_scale=2.5,
        max_iter=np.int64(37),
        early_iter=0,
        alpha=7,
        box_h=1,
        verbose=True,
    )

    # sgtsnepi reports the settings it works with
    reported = sgtsnepi_log(capfd.readouterr().out)
    assert reported["Number of vertices"] == N_CELLS
    assert reported["Embedding dimensions"] == 3
    assert reported["Rescaling parameter λ"] == 2.5
    assert reported["Maximum iterations"] == 37
    assert reported["Early exag. iterations"] == 0
    assert reported["Early exag. multiplier α"] == 7
    assert reported["Box side length h"] == 1


@needs_sgtsnepi
def test_quiet_run_discards_the_log_and_restores_the_output_streams(store, capfd):
    streams_before = stream_identities()

    store.run_tsne(max_iter=37, verbose=False)

    captured = capfd.readouterr()
    assert "Maximum iterations" not in captured.out + captured.err
    assert stream_identities() == streams_before
    print("python text after the run")
    os.write(1, b"native text after the run\n")
    os.write(2, b"native error after the run\n")
    captured = capfd.readouterr()
    assert "python text after the run" in captured.out
    assert "native text after the run" in captured.out
    assert "native error after the run" in captured.err
    assert np.isfinite(stored_layout(store, "RNA_tSNE")).all()


@pytest.mark.skipif(sys.platform == "win32", reason="sgtsnepi does not support Windows")
def test_quiet_run_restores_the_output_streams_when_the_backend_fails(
    monkeypatch, capfd
):
    c_library = ctypes.CDLL(None)

    def failing_backend(graph, **kwargs):
        os.write(1, b"line that the backend wrote to descriptor 1\n")
        os.write(2, b"line that the backend wrote to descriptor 2\n")
        print("line that the backend printed")
        # Without a line end, C keeps the text in its buffer
        c_library.printf(b"text that the backend left in the C buffer")
        raise OverflowError("backend failed")

    install_backend(monkeypatch, failing_backend)
    streams_before = stream_identities()
    c_library.printf(b"text in the C buffer before the run")

    with pytest.raises(OverflowError, match="backend failed"):
        run_sgtsne(
            csr_matrix(np.ones((3, 3))),
            np.zeros((3, 2)),
            sgtsne_settings(**VALID_SETTINGS),
            verbose=False,
        )

    assert stream_identities() == streams_before
    print("text after the failure")
    c_library.fflush(None)
    captured = capfd.readouterr()
    assert "the backend" not in captured.out + captured.err
    assert "text in the C buffer before the run" in captured.out
    assert "text after the failure" in captured.out


@pytest.mark.parametrize(
    "returned_shape",
    [(N_CELLS, 2), (2, N_CELLS - 1), (2 * N_CELLS,)],
    ids=["one_row_per_cell", "missing_cell", "flat"],
)
def test_layout_of_the_wrong_shape_from_sgtsnepi_is_not_stored(
    store, monkeypatch, returned_shape
):
    install_backend(monkeypatch, lambda graph, **kwargs: np.zeros(returned_shape))
    columns_before = list(store.cells.columns)

    with pytest.raises(RuntimeError) as error:
        store.run_tsne()

    assert f"sgtsnepi returned an array of shape {returned_shape}" in str(error.value)
    assert f"expects {(2, N_CELLS)}" in str(error.value)
    assert list(store.cells.columns) == columns_before


@needs_sgtsnepi
def test_layout_that_is_not_finite_is_refused():
    # A weight that is not a number makes sgtsnepi return no usable coordinates
    rng = np.random.default_rng(6)
    weights = rng.random((30, 30)) * (rng.random((30, 30)) < 0.3)
    np.fill_diagonal(weights, 0)
    weights[np.nonzero(weights)[0][0], np.nonzero(weights)[1][0]] = np.nan
    settings = sgtsne_settings(**{**VALID_SETTINGS, "max_iter": 20, "early_iter": 5})

    with pytest.raises(RuntimeError, match="coordinates that are not finite"):
        run_sgtsne(
            csr_matrix(weights), rng.normal(size=(30, 2)), settings, verbose=False
        )


def test_run_tsne_without_sgtsnepi_names_the_tsne_extra(store, monkeypatch):
    monkeypatch.setitem(sys.modules, "sgtsnepi", None)
    # The error comes before any work on the graph
    monkeypatch.setattr(store, "load_graph", None)
    columns_before = list(store.cells.columns)

    with pytest.raises(ImportError) as error:
        store.run_tsne()

    assert "'sgtsnepi' package" in str(error.value)
    assert "pip install scarf[tsne]" in str(error.value)
    assert list(store.cells.columns) == columns_before


def test_run_unified_tsne_without_sgtsnepi_names_the_tsne_extra(
    mapped_store, monkeypatch
):
    monkeypatch.setitem(sys.modules, "sgtsnepi", None)
    monkeypatch.setattr(mapped_store, "load_unified_graph", None)
    columns_before = list(mapped_store.cells.columns)

    with pytest.raises(ImportError) as error:
        mapped_store.run_unified_tsne(target_names=["selfmap"])

    assert "'sgtsnepi' package" in str(error.value)
    assert "pip install scarf[tsne]" in str(error.value)
    assert list(mapped_store.cells.columns) == columns_before
    assert "unified_tSNE" not in mapped_store.z["RNA"]["projections"]


@needs_sgtsnepi
def test_run_unified_tsne_stores_reference_and_target_cells(mapped_store):
    columns_before = set(mapped_store.cells.columns)

    assert (
        mapped_store.run_unified_tsne(target_names=["selfmap"], verbose=False) is None
    )

    assert set(mapped_store.cells.columns) - columns_before == {
        "RNA_unified_tSNE1",
        "RNA_unified_tSNE2",
    }
    stored = mapped_store.z["RNA"]["projections"]["unified_tSNE"]
    assert stored.shape == (2 * N_CELLS, 2)
    assert stored.attrs["n_cells"] == [N_CELLS, N_CELLS]
    assert stored.attrs["target_names"] == ["selfmap"]
    layout = stored[:]
    assert np.isfinite(layout).all()
    reference, target = layout[:N_CELLS], layout[N_CELLS:]
    np.testing.assert_array_equal(
        reference, stored_layout(mapped_store, "RNA_unified_tSNE")
    )
    # Each target cell is a copy of a reference cell, and lies among the
    # reference cells of that cell's group. One group in 20 would do by chance.
    distances = np.linalg.norm(target[:, None, :] - reference[None, :, :], axis=2)
    assert (GROUPS[distances.argmin(axis=1)] == GROUPS).mean() > 0.7


@needs_sgtsnepi
def test_run_unified_tsne_checks_its_settings_before_it_loads_the_graph(
    mapped_store, monkeypatch
):
    monkeypatch.setattr(mapped_store, "load_unified_graph", None)

    with pytest.raises(ValueError, match="early_iter must be an integer of at least 0"):
        mapped_store.run_unified_tsne(target_names=["selfmap"], early_iter=-1)

    assert "unified_tSNE" not in mapped_store.z["RNA"]["projections"]
