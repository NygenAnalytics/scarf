"""Pseudotime scoring when the graph does not connect all the selected cells.

Each test writes a small graph into a new store and scores it with
`DataStore.run_pseudotime_scoring`. Expected scores are derived by hand for
rings of cells, and come from a dense decomposition of the graph Laplacian
for other graphs. The last tests cover what `run_pseudotime_marker_search`,
`run_pseudotime_aggregation` and `plot_pseudotime_heatmap` do with selected
cells that have no pseudotime.
"""

import re
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse.linalg
from scipy.sparse import csr_matrix
from scipy.stats import pearsonr

import scarf
from scarf.utils import logger

GRAPH_LABEL = "handmade"

# Scores that Scarf 0.32.5 gives for the graph and the inputs of `connected_store`
CONNECTED_REFERENCE = (
    Path(__file__).parent / "data" / "pseudotime_connected_selection.csv"
)


def path_edges(cells):
    """Edges that join each cell to the next one."""
    return [(int(a), int(b)) for a, b in pairwise(cells)]


def ring_edges(cells):
    return path_edges(cells) + [(int(cells[-1]), int(cells[0]))]


def store_with_graph(path, n_cells, edges, weights=None, counts=None):
    """Opens a new store of `n_cells` cells in which `load_graph` returns the given graph.

    Each edge is listed once. Scarf makes the graph symmetric when it loads it.
    """
    if counts is None:
        counts = np.random.default_rng(0).integers(1, 5, size=(n_cells, 4))
    if weights is None:
        weights = np.ones(len(edges))
    scarf.SparseToZarr(
        csr_matrix(counts.astype(np.uint32)),
        str(path),
        cell_ids=[f"cell{i}" for i in range(n_cells)],
        feature_ids=[f"gene{i}" for i in range(counts.shape[1])],
        assay_name="RNA",
    ).dump()
    ds = scarf.DataStore(
        str(path),
        default_assay="RNA",
        min_features_per_cell=0,
        min_cells_per_feature=0,
        nthreads=1,
    )
    # The layout that `integrate_assays` writes and `load_graph` reads
    group = ds.zw.create_group(f"integratedGraphs/{GRAPH_LABEL}")
    group.attrs["n_cells"] = n_cells
    group.attrs["n_neighbors"] = 1
    group.create_dataset("edges", data=np.asarray(edges, dtype=np.uint64))
    group.create_dataset("weights", data=np.asarray(weights, dtype=np.float64))
    # The attributes that lead from cell key I and feature key I to their latest graph
    normed = "RNA/normed__I__I"
    ds.zw.create_group(normed).attrs["latest_reduction"] = f"{normed}/reduction"
    ds.zw.create_group(f"{normed}/reduction").attrs["latest_ann"] = f"{normed}/ann"
    ds.zw.create_group(f"{normed}/ann").attrs["latest_knn"] = f"{normed}/knn"
    ds.zw.create_group(f"{normed}/knn").attrs["latest_graph"] = (
        f"integratedGraphs/{GRAPH_LABEL}"
    )
    return ds


def score(ds, **kwargs):
    """Scores pseudotime and returns the stored column, one value per cell of the store."""
    ds.run_pseudotime_scoring(from_assay="RNA", cell_key="I", feat_key="I", **kwargs)
    name = ["RNA", kwargs.get("label", "pseudotime")]
    if "subset_cell_key" in kwargs:
        name.insert(1, kwargs["subset_cell_key"])
    return ds.cells.fetch_all("_".join(name))


@contextmanager
def logged(level="WARNING"):
    """Collects the messages that Scarf logs at `level` or above."""
    messages = []
    sink = logger.add(messages.append, level=level, format="{message}")
    try:
        yield messages
    finally:
        logger.remove(sink)


def adjacency(n_cells, edges, weights=None):
    matrix = np.zeros((n_cells, n_cells))
    if weights is None:
        weights = np.ones(len(edges))
    for (a, b), weight in zip(edges, weights):
        matrix[a, b] = matrix[b, a] = weight
    return matrix


def dense_potential(graph, source_sink, n_singular_vals):
    """Unscaled pseudotime of connected cells, from a dense decomposition.

    The method documents the calculation: the pseudo-inverse of the Laplacian
    I - A/D applied to the source and sink vector. Here the pseudo-inverse is
    built from the `n_singular_vals` smallest singular values without the
    zero one.
    """
    n_cells = graph.shape[0]
    laplacian = np.eye(n_cells) - graph / graph.sum(axis=1, keepdims=True)
    u, s, vt = np.linalg.svd(laplacian)
    # Singular values come largest first, and the last one is zero
    kept = slice(n_cells - n_singular_vals, n_cells - 1)
    return vt[kept].T @ (
        (u[:, kept].T @ np.asarray(source_sink, dtype=float)) / s[kept]
    )


def scaled(potential):
    return (potential - potential.min()) / (potential.max() - potential.min())


def opposite_pairs_vector(n_cells, ring):
    """Two neighbouring source cells and, across the ring, two neighbouring sink cells."""
    half = len(ring) // 2
    vector = np.zeros(n_cells)
    vector[ring[[0, 1]]] = -1
    vector[ring[[half, half + 1]]] = 1
    return vector


def opposite_pairs_pseudotime(size):
    """Pseudotime around a ring of an even number of cells for `opposite_pairs_vector`.

    The Laplacian equation asks each cell without a source or sink value to
    sit halfway between its two neighbours, so pseudotime rises in equal
    steps along both arcs from the source pair to the sink pair.

    `n_singular_vals = size - 1` gives these scores exactly. It leaves out
    the largest singular value only, which belongs to the vector that
    alternates in sign from cell to cell, and each pair cancels along it.
    """
    half = size // 2
    position = np.arange(size)
    ptime = np.where(
        position <= half, (position - 1) / (half - 1), (size - position) / (half - 1)
    )
    ptime[0] = 0
    return ptime


def random_connected_graph(cells, seed):
    """A path through `cells` in random order plus random extra edges, with weights from 0.1 to 1."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(cells)
    edges = {tuple(sorted(edge)) for edge in path_edges(order)}
    while len(edges) < 3 * len(cells):
        a, b = rng.choice(cells, size=2, replace=False)
        edges.add((int(min(a, b)), int(max(a, b))))
    edges = sorted(edges)
    return edges, rng.uniform(0.1, 1.0, size=len(edges)), order


# A store of 21 cells: cells 0 and 20 have no edge, cells 1 to 7 form a ring,
# and cells 8 to 19 form the largest component.
N_ISLAND_CELLS = 21
SMALL_RING = np.arange(1, 8)
LARGE = np.arange(8, 20)
OUTSIDE_LARGE = np.setdiff1d(np.arange(N_ISLAND_CELLS), LARGE)


def island_store(tmp_path, large_edges=ring_edges):
    """The 21 cells with the largest component as a ring or, with `path_edges`, as a path."""
    return store_with_graph(
        tmp_path / "islands.zarr",
        N_ISLAND_CELLS,
        ring_edges(SMALL_RING) + large_edges(LARGE),
    )


def assert_only_the_large_component_is_scored(ptime, expected):
    assert np.isnan(ptime[OUTSIDE_LARGE]).all()
    np.testing.assert_allclose(ptime[LARGE], expected, rtol=0, atol=1e-9)


def test_two_rings_score_the_larger_ring_only(tmp_path):
    # The layout that gave pseudotime near 1e14 in Scarf 0.32.5
    small, large = np.arange(12), np.arange(12, 42)
    ds = store_with_graph(
        tmp_path / "rings.zarr", 42, ring_edges(small) + ring_edges(large)
    )
    vector = opposite_pairs_vector(42, large)

    with logged() as messages:
        ptime = score(ds, ss_vec=vector, n_singular_vals=6)

    assert np.isnan(ptime[small]).all()
    assert np.isfinite(ptime[large]).all()
    assert ptime[large].min() == 0
    assert ptime[large].max() == 1
    warning = " ".join(messages)
    assert "42 selected cells form 2 connected components" in warning
    assert "sizes: 30, 12." in warning
    assert "other 12 selected cells get no pseudotime" in warning

    # The same scores as the larger ring in a store of its own
    alone = store_with_graph(tmp_path / "ring.zarr", 30, ring_edges(np.arange(30)))
    np.testing.assert_allclose(
        ptime[large], score(alone, ss_vec=vector[large], n_singular_vals=6), rtol=1e-9
    )

    full = score(ds, ss_vec=vector, n_singular_vals=29, label="full")
    assert np.isnan(full[small]).all()
    np.testing.assert_allclose(
        full[large], opposite_pairs_pseudotime(30), rtol=0, atol=1e-9
    )


def test_small_components_and_single_cells_get_no_pseudotime(tmp_path):
    ds = island_store(tmp_path)

    with logged() as messages:
        ptime = score(ds, ss_vec=opposite_pairs_vector(N_ISLAND_CELLS, LARGE))

    assert_only_the_large_component_is_scored(ptime, opposite_pairs_pseudotime(12))
    warnings = " ".join(messages)
    assert "21 selected cells form 4 connected components" in warnings
    assert "sizes: 12, 7, 1 (2 times)." in warnings
    assert "other 9 selected cells get no pseudotime" in warnings
    # The default of 30 singular values does not fit 12 cells
    assert "Reducing `n_singular_vals` from 30 to 11" in warnings


def test_many_small_components_beside_a_large_one(tmp_path):
    rng = np.random.default_rng(5)
    cells = rng.permutation(70)
    large = np.sort(cells[:40])
    edges, weights, _ = random_connected_graph(large, seed=11)
    n_large_edges = len(edges)
    # Six pairs, two triangles and twelve single cells
    for pair in cells[40:52].reshape(6, 2):
        edges += path_edges(pair)
    for triangle in cells[52:58].reshape(2, 3):
        edges += ring_edges(triangle)
    weights = np.r_[weights, np.full(len(edges) - n_large_edges, 0.5)]
    ds = store_with_graph(tmp_path / "many.zarr", 70, edges, weights)
    vector = np.zeros(70)
    vector[large[:4]] = -1
    vector[large[-6:]] = 1
    vector[large[4:-6]] = -2 / 30
    # Values outside the large component that cancel each other
    vector[cells[40]], vector[cells[41]] = 3, -3

    with logged() as messages:
        ptime = score(ds, ss_vec=vector, n_singular_vals=10)

    scored = np.zeros(70, dtype=bool)
    scored[large] = True
    assert np.isnan(ptime[~scored]).all()
    graph = adjacency(70, edges, weights)[np.ix_(large, large)]
    np.testing.assert_allclose(
        ptime[large],
        scaled(dense_potential(graph, vector[large], 10)),
        rtol=0,
        atol=1e-8,
    )
    warning = " ".join(messages)
    assert "70 selected cells form 21 connected components" in warning
    assert "sizes: 40, 3 (2 times), 2 (6 times), 1 (12 times)." in warning
    assert "other 30 selected cells get no pseudotime" in warning
    assert "not to zero" not in warning

    # The same scores as a selection of the large component alone
    ds.cells.insert("large_component", scored, overwrite=True)
    alone = score(
        ds,
        ss_vec=vector[large],
        n_singular_vals=10,
        subset_cell_key="large_component",
    )
    np.testing.assert_allclose(ptime[large], alone[large], rtol=1e-9)


def test_warning_lists_the_ten_largest_component_sizes(tmp_path):
    # Rings of 4, 6, 8 and so on up to 26 cells, the smallest first
    sizes = np.arange(4, 27, 2)
    starts = np.r_[0, np.cumsum(sizes)]
    edges = []
    for start, size in zip(starts, sizes):
        edges += ring_edges(np.arange(start, start + size))
    n_cells = int(sizes.sum())
    ds = store_with_graph(tmp_path / "rings.zarr", n_cells, edges)
    largest = np.arange(n_cells - 26, n_cells)

    with logged() as messages:
        ptime = score(
            ds, ss_vec=opposite_pairs_vector(n_cells, largest), n_singular_vals=25
        )

    assert np.isnan(ptime[: n_cells - 26]).all()
    np.testing.assert_allclose(
        ptime[largest], opposite_pairs_pseudotime(26), rtol=0, atol=1e-9
    )
    warning = " ".join(messages)
    assert "180 selected cells form 12 connected components" in warning
    assert "sizes: 26, 24, 22, 20, 18, 16, 14, 12, 10, 8 and smaller." in warning
    assert "other 154 selected cells get no pseudotime" in warning


@pytest.mark.parametrize("small_ring_first", [True, False])
def test_equal_sizes_score_the_component_with_the_lowest_cell(
    tmp_path, small_ring_first
):
    # Two rings of 8 cells whose cells alternate, and a ring of 5 cells before or after them
    first = 5 if small_ring_first else 0
    lower = np.arange(first, first + 16, 2)
    higher = lower + 1
    small = np.arange(5) if small_ring_first else np.arange(16, 21)
    # The ring with the higher cells is listed first
    edges = ring_edges(higher) + ring_edges(small) + ring_edges(lower)
    ds = store_with_graph(tmp_path / "tie.zarr", 21, edges)
    vector = opposite_pairs_vector(21, lower) + opposite_pairs_vector(21, higher)

    with logged() as messages:
        ptime = score(ds, ss_vec=vector, n_singular_vals=7)

    np.testing.assert_allclose(
        ptime[lower], opposite_pairs_pseudotime(8), rtol=0, atol=1e-9
    )
    assert np.isnan(ptime[higher]).all()
    assert np.isnan(ptime[small]).all()
    assert "sizes: 8 (2 times), 5." in " ".join(messages)


def test_labels_are_balanced_within_the_scored_component(tmp_path):
    ds = island_store(tmp_path)
    labels = np.array(["mid"] * N_ISLAND_CELLS, dtype=object)
    labels[LARGE[[0, 1]]] = "start"
    labels[LARGE[[6, 7]]] = "end"
    # Three more source cells in the small ring. Balancing over all selected
    # cells would give the unlabelled cells of the large ring a positive value.
    labels[[1, 2, 3]] = "start"
    ds.cells.insert("stage", labels, overwrite=True)

    ptime = score(
        ds,
        source_sink_key="stage",
        sources=["start"],
        sinks=["end"],
        n_singular_vals=11,
    )

    assert_only_the_large_component_is_scored(ptime, opposite_pairs_pseudotime(12))


def test_labels_with_only_sinks_in_the_scored_component(tmp_path):
    ds = island_store(tmp_path, large_edges=path_edges)
    labels = np.array(["mid"] * N_ISLAND_CELLS, dtype=object)
    labels[[1, 2]] = "start"
    labels[[18, 19]] = "end"
    ds.cells.insert("stage", labels, overwrite=True)

    ptime = score(
        ds,
        source_sink_key="stage",
        sources=["start"],
        sinks=["end"],
        n_singular_vals=11,
    )

    # Two sinks at the end of the path, and its ten other cells share the balancing value
    vector = np.r_[np.full(10, -0.2), 1, 1]
    graph = adjacency(12, path_edges(np.arange(12)))
    assert_only_the_large_component_is_scored(
        ptime, scaled(dense_potential(graph, vector, 11))
    )
    assert np.argmax(ptime[LARGE]) == 11
    assert np.all(np.diff(ptime[LARGE]) > 0)


def test_labels_without_a_source_or_sink_in_the_scored_component_are_refused(tmp_path):
    ds = island_store(tmp_path)
    labels = np.array(["mid"] * N_ISLAND_CELLS, dtype=object)
    labels[[1, 2]] = "start"
    labels[[5, 0]] = "end"
    ds.cells.insert("stage", labels, overwrite=True)

    with pytest.raises(ValueError, match="No source cell and no sink cell") as error:
        score(
            ds,
            source_sink_key="stage",
            sources=["start"],
            sinks=["end"],
            n_singular_vals=11,
        )

    assert "12 cells in the largest connected component" in str(error.value)
    assert "RNA_pseudotime" not in ds.cells.columns


def test_custom_vector_that_is_unbalanced_on_the_scored_component(tmp_path):
    ds = island_store(tmp_path, large_edges=path_edges)
    vector = np.zeros(N_ISLAND_CELLS)
    vector[[8, 9]] = -1
    vector[19] = 1
    # The sink that balances the whole vector is in the small ring
    vector[3] = 1
    assert vector.sum() == 0

    with logged() as messages:
        ptime = score(ds, ss_vec=vector, n_singular_vals=11)

    graph = adjacency(12, path_edges(np.arange(12)))
    assert_only_the_large_component_is_scored(
        ptime, scaled(dense_potential(graph, vector[LARGE], 11))
    )
    assert np.argmax(ptime[LARGE]) == 11
    warnings = " ".join(messages)
    assert "sum to -1, not to zero" in warnings
    assert "pseudo-inverse centers the vector" in warnings


def test_custom_vector_that_is_constant_on_the_scored_component_is_refused(tmp_path):
    ds = island_store(tmp_path)
    vector = np.zeros(N_ISLAND_CELLS)
    vector[1] = -1
    vector[4] = 1

    with pytest.raises(ValueError, match="marks no source and no sink") as error:
        score(ds, ss_vec=vector, n_singular_vals=11)

    assert "12 cells in the largest connected component" in str(error.value)
    assert "RNA_pseudotime" not in ds.cells.columns


def test_custom_vector_must_balance_over_the_whole_selection(tmp_path):
    ds = island_store(tmp_path)
    vector = opposite_pairs_vector(N_ISLAND_CELLS, LARGE)
    vector[3] = 1

    with pytest.raises(ValueError, match="`ss_vec` should"):
        score(ds, ss_vec=vector, n_singular_vals=11)


def test_no_source_or_sink_input_scores_with_a_warning(tmp_path):
    ds = island_store(tmp_path, large_edges=path_edges)

    with logged() as messages:
        ptime = score(ds, min_max_norm_ptime=False, n_singular_vals=11)

    # A vector of ones on the path
    graph = adjacency(12, path_edges(np.arange(12)))
    expected = dense_potential(graph, np.ones(12), 11)
    assert np.ptp(expected) > 1
    assert_only_the_large_component_is_scored(ptime, expected)
    assert "No source/sink info" in " ".join(messages)


RING_CELLS = np.arange(12)
RING_VECTOR = opposite_pairs_vector(12, RING_CELLS)
RING_PSEUDOTIME = opposite_pairs_pseudotime(12)


def ring_store(tmp_path, n_cells=12):
    """A connected selection: one ring of cells."""
    return store_with_graph(
        tmp_path / "ring.zarr", n_cells, ring_edges(np.arange(n_cells))
    )


def test_ring_scores_rise_in_equal_steps_from_sources_to_sinks(tmp_path):
    ds = ring_store(tmp_path)

    with logged() as messages:
        ptime = score(ds, ss_vec=RING_VECTOR, n_singular_vals=11)

    # Written out, to check the helper that the other tests rely on
    np.testing.assert_allclose(
        ptime, [0, 0, 0.2, 0.4, 0.6, 0.8, 1, 1, 0.8, 0.6, 0.4, 0.2], rtol=0, atol=1e-9
    )
    np.testing.assert_allclose(RING_PSEUDOTIME, ptime, rtol=0, atol=1e-9)
    assert messages == []


def test_labels_on_every_cell_cannot_be_balanced(tmp_path):
    ds = ring_store(tmp_path)
    ds.cells.insert("stage", np.array(["start"] * 3 + ["end"] * 9), overwrite=True)

    with pytest.raises(ValueError, match="no unlabelled cell is left") as error:
        score(ds, source_sink_key="stage", sources=["start"], sinks=["end"])

    assert "3 sources and 9 sinks" in str(error.value)
    assert "RNA_pseudotime" not in ds.cells.columns


def test_labels_on_every_cell_are_scored_when_sources_and_sinks_balance(tmp_path):
    ds = ring_store(tmp_path)
    ds.cells.insert("stage", np.array(["start"] * 6 + ["end"] * 6), overwrite=True)

    ptime = score(
        ds,
        source_sink_key="stage",
        sources=["start"],
        sinks=["end"],
        n_singular_vals=11,
    )

    vector = np.r_[-np.ones(6), np.ones(6)]
    graph = adjacency(12, ring_edges(RING_CELLS))
    np.testing.assert_allclose(
        ptime, scaled(dense_potential(graph, vector, 11)), rtol=0, atol=1e-9
    )
    # Lowest in the middle of the six sources, highest in the middle of the six sinks
    assert set(np.flatnonzero(ptime == 0)) <= {2, 3}
    assert set(np.flatnonzero(ptime == 1)) <= {8, 9}
    assert ptime[2] == pytest.approx(ptime[3], abs=1e-9)


def test_labels_that_match_no_cell_are_refused(tmp_path):
    ds = ring_store(tmp_path)
    ds.cells.insert("stage", np.array(["mid"] * 12), overwrite=True)

    with pytest.raises(ValueError, match="No source cell and no sink cell") as error:
        score(ds, source_sink_key="stage", sources=["start"], sinks=["end"])

    assert "12 selected cells" in str(error.value)


@pytest.mark.parametrize(
    "scale, excess",
    [(1, -3.0), (1, 3.0), (1, -1e-9), (1, 1e-9), (1e6, -1e-3), (1e6, 1e-3)],
)
def test_custom_vector_with_a_nonzero_sum_is_refused(tmp_path, scale, excess):
    ds = ring_store(tmp_path)
    # The four values add up to 4 * scale in size, so sums beyond 4e-10 * scale are refused
    vector = RING_VECTOR * scale
    vector[4] = excess

    with pytest.raises(ValueError, match="`ss_vec` should"):
        score(ds, ss_vec=vector, n_singular_vals=11)

    assert "RNA_pseudotime" not in ds.cells.columns


@pytest.mark.parametrize("excess", [4e-9, -4e-9, 1e-5])
def test_custom_vector_with_the_rounding_error_of_a_large_selection_is_accepted(
    tmp_path, excess
):
    # Rounding leaves a sum of about 1e-10 in a balanced vector of a million
    # cells: 1.3e-10 was measured for 150,000 sources, 20,000 sinks and a
    # balancing value on the other cells. Scarf 0.32.5 refused every sum above
    # 1e-10. The values here add up to 4e6 in size, so their sum may reach 4e-4.
    ds = ring_store(tmp_path)
    vector = RING_VECTOR * 1e6
    vector[4] = excess
    assert abs(vector.sum()) > 1e-10

    ptime = score(ds, ss_vec=vector, n_singular_vals=11)

    np.testing.assert_allclose(ptime, RING_PSEUDOTIME, rtol=0, atol=1e-9)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_custom_vector_with_a_value_that_is_not_finite_is_refused(tmp_path, bad_value):
    ds = ring_store(tmp_path)
    vector = RING_VECTOR.copy()
    vector[4] = bad_value

    with pytest.raises(ValueError, match="NaN or infinite"):
        score(ds, ss_vec=vector, n_singular_vals=11)


@pytest.mark.parametrize("shape", [11, 13, (12, 2)])
def test_custom_vector_of_the_wrong_size_is_refused(tmp_path, shape):
    ds = ring_store(tmp_path)
    size = int(np.prod(shape))

    with pytest.raises(ValueError, match=rf"Size mismatch between `ss_vec` \({size}\)"):
        score(ds, ss_vec=np.zeros(shape), n_singular_vals=11)


def test_custom_vector_of_zeros_is_refused(tmp_path):
    ds = ring_store(tmp_path)

    with pytest.raises(ValueError, match="marks no source and no sink") as error:
        score(ds, ss_vec=np.zeros(12), n_singular_vals=11)

    assert "12 selected cells" in str(error.value)


@pytest.mark.parametrize("as_column", [False, True])
def test_custom_vector_as_list_or_column_is_scored(tmp_path, as_column):
    ds = ring_store(tmp_path)
    vector = [int(value) for value in RING_VECTOR]
    if as_column:
        vector = np.array(vector).reshape(-1, 1)

    ptime = score(ds, ss_vec=vector, n_singular_vals=11)

    np.testing.assert_allclose(ptime, RING_PSEUDOTIME, rtol=0, atol=1e-9)


def test_too_many_singular_values_for_a_connected_selection_are_reduced(tmp_path):
    ds = ring_store(tmp_path)

    with logged() as messages:
        ptime = score(ds, ss_vec=RING_VECTOR, n_singular_vals=12)

    assert "Reducing `n_singular_vals` from 12 to 11" in " ".join(messages)
    np.testing.assert_allclose(ptime, RING_PSEUDOTIME, rtol=0, atol=1e-9)


def test_four_connected_cells_are_scored(tmp_path):
    ds = ring_store(tmp_path, n_cells=4)

    ptime = score(ds, ss_vec=[-1, -1, 1, 1], n_singular_vals=3)

    np.testing.assert_allclose(ptime, [0, 0, 1, 1], rtol=0, atol=1e-9)


def test_fewer_than_four_connected_cells_are_refused(tmp_path):
    # A path of 3 cells beside two pairs
    ds = store_with_graph(
        tmp_path / "small.zarr", 7, path_edges([0, 1, 2]) + [(3, 4), (5, 6)]
    )

    with pytest.raises(ValueError, match="at least 4 connected cells") as error:
        score(ds, ss_vec=[-1, 0, 1, 0, 0, 0, 0], n_singular_vals=2)

    assert "3 cells in the largest connected component" in str(error.value)

    ds.cells.insert("triple", np.arange(7) < 3, overwrite=True)
    with pytest.raises(ValueError, match="only 3 selected cells"):
        score(ds, ss_vec=[-1, 0, 1], n_singular_vals=2, subset_cell_key="triple")


def test_second_singular_value_near_zero_is_refused(tmp_path):
    # Two groups of 30 cells, each cell joined to every other cell of its
    # group, and one edge between the groups that is too weak to register in
    # the Laplacian. The cells count as connected, but two singular values are
    # zero in floating point.
    edges = [(a, b) for a in range(30) for b in range(a + 1, 30)]
    edges += [(a + 30, b + 30) for a, b in edges]
    weights = np.r_[np.ones(len(edges)), 1e-300]
    ds = store_with_graph(tmp_path / "bridge.zarr", 60, edges + [(0, 30)], weights)
    vector = np.zeros(60)
    vector[0], vector[45] = -1, 1

    with (
        logged() as messages,
        pytest.raises(ValueError, match="2 singular values of the graph Laplacian"),
    ):
        score(ds, ss_vec=vector, n_singular_vals=6)

    assert messages == []
    assert "RNA_pseudotime" not in ds.cells.columns


def test_decomposition_without_a_singular_value_near_zero_is_refused(
    tmp_path, monkeypatch
):
    ds = ring_store(tmp_path)
    real_svds = scipy.sparse.linalg.svds

    def largest_singular_values(lap, k, which, v0):
        return real_svds(lap, k=k, which="LM", v0=v0)

    # A decomposition that returns the wrong end of the spectrum
    monkeypatch.setattr(scipy.sparse.linalg, "svds", largest_singular_values)

    with pytest.raises(ValueError, match="a value near zero was expected"):
        score(ds, ss_vec=RING_VECTOR, n_singular_vals=4)


def connected_store(path):
    """A connected graph of 60 cells with unequal weights, and the columns its scoring reads."""
    cells = np.arange(60)
    edges, weights, order = random_connected_graph(cells, seed=3)
    ds = store_with_graph(path, 60, edges, weights)
    stage = np.array(["mid"] * 60, dtype=object)
    stage[order[:5]] = "early"
    stage[order[-9:]] = "late"
    ds.cells.insert("stage", stage, overwrite=True)
    # The first 40 cells of the random path through the cells are connected
    subset = np.zeros(60, dtype=bool)
    subset[order[:40]] = True
    ds.cells.insert("connected_subset", subset, overwrite=True)
    return ds, order


def connected_vector(order):
    vector = np.full(60, -2 / 48)
    vector[order[:5]] = -1
    vector[order[-7:]] = 1
    return vector


def connected_selection_scores(ds, order):
    """Scores of the graph of `connected_store` for four kinds of input."""
    subset_vector = np.full(40, 3 / 33)
    subset_vector[:5] = -1
    subset_vector[-2:] = 1
    return {
        "custom_vector": score(
            ds, ss_vec=connected_vector(order), label="custom_vector"
        ),
        "labels": score(
            ds,
            source_sink_key="stage",
            sources=["early"],
            sinks=["late"],
            label="labels",
        ),
        "no_input": score(
            ds, n_singular_vals=12, min_max_norm_ptime=False, label="no_input"
        ),
        "connected_subset": score(
            ds,
            ss_vec=subset_vector,
            subset_cell_key="connected_subset",
            n_singular_vals=10,
            random_seed=7,
        ),
    }


def test_connected_selection_scores_as_before(tmp_path):
    ds, order = connected_store(tmp_path / "connected.zarr")

    with logged() as messages:
        scores = connected_selection_scores(ds, order)

    reference = np.genfromtxt(
        CONNECTED_REFERENCE, delimiter=",", names=True, encoding="utf-8"
    )
    assert set(reference.dtype.names) == set(scores)
    for name, values in scores.items():
        np.testing.assert_allclose(
            values, reference[name], rtol=1e-7, atol=1e-9, err_msg=name
        )
    assert np.isnan(scores["connected_subset"]).sum() == 20
    assert not np.isnan(scores["custom_vector"]).any()
    # Only the scoring without source and sink input warns
    assert len(messages) == 1
    assert "No source/sink info" in messages[0]


@pytest.mark.parametrize("layout", ["connected", "islands"])
def test_two_runs_give_identical_scores(tmp_path, layout):
    if layout == "connected":
        ds, order = connected_store(tmp_path / "connected.zarr")
        vector = connected_vector(order)
    else:
        ds = island_store(tmp_path)
        vector = opposite_pairs_vector(N_ISLAND_CELLS, LARGE)
        vector[[10, 3]] = -1, 1

    first = score(ds, ss_vec=vector, n_singular_vals=8, random_seed=4444)
    second = score(ds, ss_vec=vector, n_singular_vals=8, random_seed=4444)
    other_label = score(
        ds, ss_vec=vector, n_singular_vals=8, random_seed=4444, label="again"
    )

    assert np.isfinite(first).sum() == (60 if layout == "connected" else 12)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first, other_label)


# The store for the methods that read a pseudotime column. Cells 0 to 3 are
# outside the selected trajectory. Of the 36 selected cells, cells 4 to 27
# form a path. Cells 28 to 35 form a ring and cells 36 to 39 have no edge to
# another selected cell, so scoring gives those 12 cells no pseudotime.
N_TRAJECTORY_CELLS = 40
SELECTED = np.arange(4, 40)
SCORED = np.arange(4, 28)
UNSCORED = np.arange(28, 40)
GENES = ["up", "down", "only_unscored"] + [f"noise{i}" for i in range(10)] + ["filler"]
COUNTS_PER_CELL = 3000
TRAJECTORY_PTIME = "RNA_trajectory_pseudotime"


def trajectory_counts():
    rng = np.random.default_rng(21)
    counts = rng.integers(1, 60, size=(N_TRAJECTORY_CELLS, len(GENES)))
    position = np.arange(len(SCORED))
    counts[SCORED, GENES.index("up")] = 10 + 4 * position
    counts[SCORED, GENES.index("down")] = 110 - 4 * position
    # Counts that stand out at either end of an ordering
    counts[UNSCORED, GENES.index("up")] = 300
    counts[UNSCORED, GENES.index("down")] = 300
    counts[:, GENES.index("only_unscored")] = 0
    counts[UNSCORED, GENES.index("only_unscored")] = 50
    # Every cell gets the same total, so normalized values are proportional to counts
    counts[:, -1] = 0
    counts[:, -1] = COUNTS_PER_CELL - counts.sum(axis=1)
    assert counts.min() >= 0
    return counts


def trajectory_store(path):
    counts = trajectory_counts()
    # Cells 3 and 36 are joined to the path through cells outside the selection only
    outside_edges = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 36)]
    ds = store_with_graph(
        path,
        N_TRAJECTORY_CELLS,
        path_edges(SCORED) + ring_edges(np.arange(28, 36)) + outside_edges,
        counts=counts,
    )
    for key, cells in (("trajectory", SELECTED), ("scored_only", SCORED)):
        mask = np.zeros(N_TRAJECTORY_CELLS, dtype=bool)
        mask[cells] = True
        ds.cells.insert(key, mask, overwrite=True)
    return ds, counts


@pytest.fixture
def trajectory(tmp_path):
    """A store with the pseudotime column that scoring writes for a split trajectory.

    The column is written by hand: equal steps from 0 to 1 along the path, and
    NaN for the selected cells off the path and for the cells outside the selection.
    """
    ds, counts = trajectory_store(tmp_path / "trajectory.zarr")
    ptime = np.full(N_TRAJECTORY_CELLS, np.nan)
    ptime[SCORED] = np.arange(len(SCORED)) / (len(SCORED) - 1)
    ds.cells.insert(TRAJECTORY_PTIME, ptime[SELECTED], key="trajectory")
    np.testing.assert_array_equal(ds.cells.fetch_all(TRAJECTORY_PTIME), ptime)
    return ds, counts, ptime


def test_marker_search_leaves_out_cells_without_pseudotime(trajectory):
    ds, counts, ptime = trajectory

    with logged() as messages:
        ds.run_pseudotime_marker_search(
            from_assay="RNA",
            cell_key="trajectory",
            feat_key="I",
            pseudotime_key=TRAJECTORY_PTIME,
            min_cells=3,
        )

    r_values = ds.RNA.feats.fetch_all(f"trajectory__{TRAJECTORY_PTIME}__r")
    p_values = ds.RNA.feats.fetch_all(f"trajectory__{TRAJECTORY_PTIME}__p")
    # Along the path, counts of `up` rise and counts of `down` fall in equal
    # steps, like pseudotime. The 12 cells without pseudotime break that line.
    assert r_values[GENES.index("up")] == pytest.approx(1, abs=1e-9)
    assert r_values[GENES.index("down")] == pytest.approx(-1, abs=1e-9)
    # No scored cell has counts of this gene, so the gene is not tested
    assert r_values[GENES.index("only_unscored")] == 0
    assert p_values[GENES.index("only_unscored")] == 1
    for gene in set(range(len(GENES))) - {GENES.index("only_unscored")}:
        expected = pearsonr(ptime[SCORED], counts[SCORED, gene])
        assert r_values[gene] == pytest.approx(expected[0], abs=1e-9)
        assert p_values[gene] == pytest.approx(expected[1], abs=1e-9)
    assert "12 of the 36 cells of cell key 'trajectory' have no regressor value" in (
        " ".join(messages)
    )

    # The same values as a search over the scored cells alone
    ds.run_pseudotime_marker_search(
        from_assay="RNA",
        cell_key="scored_only",
        feat_key="I",
        pseudotime_key=TRAJECTORY_PTIME,
        min_cells=3,
    )
    np.testing.assert_array_equal(
        r_values, ds.RNA.feats.fetch_all(f"scored_only__{TRAJECTORY_PTIME}__r")
    )


def aggregate(ds, cell_key, cluster_label, **settings):
    """Aggregates with typical arguments, in sizes that fit 24 scored cells."""
    arguments = dict(
        from_assay="RNA",
        cell_key=cell_key,
        feat_key="I",
        pseudotime_key=TRAJECTORY_PTIME,
        cluster_label=cluster_label,
        min_exp=1e-3,
        window_size=4,
        chunk_size=6,
        smoothen=True,
        z_scale=True,
        n_neighbours=3,
        n_clusters=2,
        batch_size=100,
        ann_params=None,
        nan_cluster_value=-1,
    )
    ds.run_pseudotime_aggregation(**(arguments | settings))
    group = ds.zw[f"RNA/aggregated_{cell_key}_I_{TRAJECTORY_PTIME}"]
    return group["data"][:], group["feature_indices"][:], group["valid_features"][:]


def test_aggregation_leaves_out_cells_without_pseudotime(trajectory):
    ds, _, _ = trajectory

    with logged() as messages:
        data, feature_indices, valid = aggregate(ds, "trajectory", "modules")

    # One row per feature of the feature key, in feature order, and one column per bin
    assert data.shape == (len(GENES), 6)
    np.testing.assert_array_equal(feature_indices, np.arange(len(GENES)))
    # Along the scored path `up` rises and `down` falls. The 12 cells without
    # pseudotime have their highest counts in both genes.
    assert np.all(np.diff(data[GENES.index("up")]) > 0)
    assert np.all(np.diff(data[GENES.index("down")]) < 0)
    # No scored cell has counts of this gene
    assert not valid[GENES.index("only_unscored")]
    assert valid.sum() == len(GENES) - 1
    assert "12 of the 36 cells of cell key 'trajectory' have no value (NaN)" in (
        " ".join(messages)
    )

    # The same values and feature clusters as an aggregation of the scored cells alone
    scored_data, _, scored_valid = aggregate(ds, "scored_only", "scored_modules")
    np.testing.assert_allclose(data, scored_data, rtol=1e-12, equal_nan=True)
    np.testing.assert_array_equal(valid, scored_valid)
    modules = ds.RNA.feats.fetch_all("modules")
    np.testing.assert_array_equal(modules, ds.RNA.feats.fetch_all("scored_modules"))
    assert modules[GENES.index("only_unscored")] == -1
    assert set(modules[valid]) == {1, 2}


def test_aggregation_is_reused_when_cells_have_no_pseudotime(trajectory):
    ds, _, _ = trajectory
    data, _, _ = aggregate(ds, "trajectory", "modules")

    with logged("INFO") as messages:
        again, _, _ = aggregate(ds, "trajectory", "modules")

    assert "Using existing aggregated data" in " ".join(messages)
    np.testing.assert_array_equal(data, again)


def test_aggregation_without_missing_pseudotime_keeps_its_stored_hashes(trajectory):
    ds, _, ptime = trajectory

    aggregate(ds, "scored_only", "modules")

    # The hashes of cells, features and ordering values that Scarf 0.32.5 stores.
    # A stored aggregation is reused, and can be plotted, only when they match.
    group = ds.zw[f"RNA/aggregated_scored_only_I_{TRAJECTORY_PTIME}"]
    assert group.attrs["hashes"] == [
        hash(tuple(x)) for x in (SCORED, np.arange(len(GENES)), ptime[SCORED])
    ]


def test_scoring_then_aggregation_of_a_split_trajectory(tmp_path):
    # The calls of a trajectory analysis
    ds, _ = trajectory_store(tmp_path / "trajectory.zarr")
    vector = np.zeros(len(SELECTED))
    vector[0], vector[23] = -1, 1

    ptime = score(ds, ss_vec=vector, subset_cell_key="trajectory")

    # Not selected, or selected and not connected to the path
    assert np.isnan(ptime[:4]).all()
    assert np.isnan(ptime[UNSCORED]).all()
    # Pseudotime rises along the path from the source end to the sink end
    assert ptime[SCORED][0] == 0
    assert ptime[SCORED][-1] == 1
    assert np.all(np.diff(ptime[SCORED]) > 0)
    graph = adjacency(24, path_edges(np.arange(24)))
    np.testing.assert_allclose(
        ptime[SCORED],
        scaled(dense_potential(graph, vector[:24], 23)),
        rtol=0,
        atol=1e-9,
    )

    data, feature_indices, valid = aggregate(ds, "trajectory", "modules")

    assert data.shape == (len(GENES), 6)
    np.testing.assert_array_equal(feature_indices, np.arange(len(GENES)))
    assert np.all(np.diff(data[GENES.index("up")]) > 0)
    assert np.all(np.diff(data[GENES.index("down")]) < 0)
    assert np.isfinite(data[valid]).all()
    modules = ds.RNA.feats.fetch_all("modules")
    assert modules[GENES.index("only_unscored")] == -1
    assert set(modules[valid]) == {1, 2}


def test_no_cell_with_pseudotime_is_refused(trajectory):
    ds, _, _ = trajectory
    unscored = np.zeros(N_TRAJECTORY_CELLS, dtype=bool)
    unscored[UNSCORED] = True
    ds.cells.insert("unscored_only", unscored, overwrite=True)
    message = "None of the 12 cells of cell key 'unscored_only'"

    with pytest.raises(ValueError, match=message):
        aggregate(ds, "unscored_only", "modules")
    with pytest.raises(ValueError, match=message):
        ds.run_pseudotime_marker_search(
            from_assay="RNA",
            cell_key="unscored_only",
            feat_key="I",
            pseudotime_key=TRAJECTORY_PTIME,
        )


def test_heatmap_is_drawn_when_cells_have_no_pseudotime(trajectory):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ds, _, ptime = trajectory
    aggregate(ds, "trajectory", "modules")

    try:
        with logged("INFO") as messages:
            ds.plot_pseudotime_heatmap(
                from_assay="RNA",
                cell_key="trajectory",
                feat_key="I",
                feature_cluster_key="modules",
                pseudotime_key=TRAJECTORY_PTIME,
                show_fig=False,
            )
        # The pseudotime bar is the last axis: one mean per bin of scored cells
        bar = np.asarray(plt.gcf().axes[-1].images[0].get_array()).ravel()
    finally:
        plt.close("all")

    assert "12 of the 36 cells of cell key 'trajectory' have no value (NaN)" in (
        " ".join(messages)
    )
    expected = np.sort(ptime[SCORED]).reshape(6, 4).mean(axis=1)
    np.testing.assert_allclose(bar, expected, rtol=0, atol=1e-9)


def test_fewer_ordered_cells_than_two_windows_are_refused(trajectory):
    ds, _, _ = trajectory
    # 24 of the 36 selected cells have pseudotime. The rolling mean gives the first
    # and the last `window_size` cells one value each, so 12 is the largest window
    # that leaves a cell a window of its own.
    message = (
        "Smoothing with `window_size`=13 needs at least 26 ordered cells, but only 24 of the 36 "
        f"cells of cell key 'trajectory' have a value in '{TRAJECTORY_PTIME}'"
    )

    with pytest.raises(ValueError, match=re.escape(message)) as error:
        aggregate(ds, "trajectory", "modules", window_size=13)

    assert "use a `window_size` of at most 12" in str(error.value)
    # Nothing is stored for the refused call
    assert "modules" not in ds.RNA.feats.columns
    assert f"aggregated_trajectory_I_{TRAJECTORY_PTIME}" not in ds.zw["RNA"]

    data, _, valid = aggregate(ds, "trajectory", "modules", window_size=12)
    assert np.isfinite(data[valid]).all()
    modules = ds.RNA.feats.fetch_all("modules")
    assert set(modules[valid]) == {1, 2}
    assert modules[GENES.index("up")] != modules[GENES.index("down")]


@pytest.mark.parametrize("smoothen", [True, False])
def test_more_bins_than_ordered_cells_are_refused(trajectory, smoothen):
    ds, _, _ = trajectory
    message = (
        "`chunk_size`=25 bins need at least 25 ordered cells, but only 24 of the 36 cells of "
        f"cell key 'trajectory' have a value in '{TRAJECTORY_PTIME}'"
    )

    with pytest.raises(ValueError, match=re.escape(message)) as error:
        aggregate(ds, "trajectory", "modules", chunk_size=25, smoothen=smoothen)

    assert "use a `chunk_size` of at most 24" in str(error.value)

    # With as many bins as ordered cells, each bin holds one cell
    data, _, valid = aggregate(
        ds, "trajectory", "modules", chunk_size=24, smoothen=smoothen
    )
    assert data.shape == (len(GENES), 24)
    assert np.isfinite(data[valid]).all()


def test_without_smoothing_the_window_does_not_limit_the_cells(trajectory):
    ds, _, _ = trajectory

    data, _, valid = aggregate(
        ds, "trajectory", "modules", smoothen=False, window_size=200
    )

    # Each of the 6 bins holds 4 cells of the path, along which `up` rises and `down` falls
    assert np.all(np.diff(data[GENES.index("up")]) > 0)
    assert np.all(np.diff(data[GENES.index("down")]) < 0)
    assert set(ds.RNA.feats.fetch_all("modules")[valid]) == {1, 2}
