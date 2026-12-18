"""Pseudotime scoring of the cells of a store, and the methods that read the scores.

Each test writes a small graph into a new store and scores it with
`DataStore.run_pseudotime_scoring`. Expected scores are derived by hand for
rings of cells, and come from a dense decomposition of the graph Laplacian
for other graphs. CyteArc calculates the scores and tests the calculation, so
the tests here cover the cells and labels that Scarf reads from the store and
the column that it writes. The last tests cover what
`run_pseudotime_marker_search`, `run_pseudotime_aggregation` and
`plot_pseudotime_heatmap` do with selected cells that have no pseudotime.
"""

import re
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.stats import pearsonr

import scarf
from scarf.stored_results import digest, new_result
from scarf.utils import logger, set_attrs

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
    # The results that `make_graph` stores, each below the one it is made from
    made_from = {
        "n_cells": n_cells,
        "cells": digest(np.arange(n_cells)),
        "features": digest(np.arange(counts.shape[1])),
    }
    names = {
        "reduction": "reduction__pca__2__I",
        "ann": "ann__l2__50__50__48__1",
        "knn": "knn__1",
        "graph": "graph__1.0__1.5",
    }
    group, name = ds.zw["RNA"], "normed__I__I"
    for kind, below in names.items():
        with new_result(group, name, made_from) as result:
            set_attrs(result, {f"latest_{kind}": f"{result.path}/{below}"})
        group, name = result, below
    group.create_array("indices", data=np.zeros((n_cells, 1), dtype=np.uint64))
    with new_result(group, name, made_from) as graph:
        graph.create_array("edges", data=np.asarray(edges, dtype=np.uint64))
        graph.create_array("weights", data=np.asarray(weights, dtype=np.float64))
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
    """Collects the messages that Scarf and CyteArc log at `level` or above."""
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


def dense_potential(graph, source_sink):
    """Unscaled pseudotime of connected cells, from a dense decomposition.

    The method documents the calculation: the pseudo-inverse of the Laplacian
    I - A/D applied to the source and sink vector.
    """
    laplacian = np.eye(len(graph)) - graph / graph.sum(axis=1, keepdims=True)
    u, s, vt = np.linalg.svd(laplacian)
    # Singular values come largest first, and the last one is zero
    return vt[:-1].T @ ((u[:, :-1].T @ source_sink) / s[:-1])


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


def test_two_rings_score_the_larger_ring_only(tmp_path):
    # The layout that gave pseudotime near 1e14 in Scarf 0.32.5
    small, large = np.arange(12), np.arange(12, 42)
    ds = store_with_graph(
        tmp_path / "rings.zarr", 42, ring_edges(small) + ring_edges(large)
    )
    vector = opposite_pairs_vector(42, large)

    with logged() as messages:
        ptime = score(ds, ss_vec=vector)

    assert np.isnan(ptime[small]).all()
    np.testing.assert_allclose(
        ptime[large], opposite_pairs_pseudotime(30), rtol=0, atol=1e-9
    )
    # One warning from the two libraries together
    assert len(messages) == 1
    assert "2 connected components" in messages[0]
    assert "30, 12" in messages[0]


def test_ring_scores_rise_in_equal_steps_from_sources_to_sinks(tmp_path):
    ds = store_with_graph(tmp_path / "ring.zarr", 12, ring_edges(np.arange(12)))

    with logged() as messages:
        ptime = score(ds, ss_vec=opposite_pairs_vector(12, np.arange(12)))

    # Written out, to check the helper that the other tests rely on
    np.testing.assert_allclose(
        ptime, [0, 0, 0.2, 0.4, 0.6, 0.8, 1, 1, 0.8, 0.6, 0.4, 0.2], rtol=0, atol=1e-9
    )
    np.testing.assert_allclose(opposite_pairs_pseudotime(12), ptime, rtol=0, atol=1e-9)
    assert messages == []


@pytest.mark.parametrize("min_max_norm_ptime", [True, False])
@pytest.mark.parametrize("given", ["labels", "custom_vector"])
def test_default_scores_of_a_split_selection(tmp_path, given, min_max_norm_ptime):
    # 36 of the 50 selected cells are connected, 12 others are connected, and 2
    # have no edge to a selected cell. The 10 cells that are not selected join
    # them all. The groups are spread over the rows of the store.
    n_cells = 60
    rng = np.random.default_rng(8)
    large, small, single, outside = np.split(rng.permutation(n_cells), [36, 48, 50])
    edges, weights = [], []
    for seed, cells in enumerate([large, small, outside]):
        group_edges, group_weights, _ = random_connected_graph(cells, seed)
        edges += group_edges
        weights += list(group_weights)
    for cells in (large[:8], small[:4], single):
        edges += [(int(cell), int(rng.choice(outside))) for cell in cells]
    weights += [1.0] * (len(edges) - len(weights))
    ds = store_with_graph(tmp_path / "split.zarr", n_cells, edges, weights)
    selected = np.ones(n_cells, dtype=bool)
    selected[outside] = False
    ds.cells.insert("trajectory", selected, overwrite=True)

    vector = np.zeros(n_cells)
    if given == "labels":
        stage = np.array(["mid"] * n_cells, dtype=object)
        stage[np.r_[large[:4], small[:3], outside[:2]]] = "early"
        stage[np.r_[large[-7:], small[-1:], outside[-1:]]] = "late"
        ds.cells.insert("stage", stage, overwrite=True)
        inputs = dict(source_sink_key="stage", sources=["early"], sinks=["late"])
        # The 25 unlabelled cells of the large component balance its 4 sources and 7 sinks
        vector[large] = -3 / 25
        vector[large[:4]] = -1
        vector[large[-7:]] = 1
    else:
        # One value per selected cell. They sum to zero over the selection only.
        vector[selected] = rng.normal(size=50)
        vector[selected] -= vector[selected].mean()
        inputs = dict(ss_vec=vector[selected])

    ptime = score(
        ds,
        subset_cell_key="trajectory",
        min_max_norm_ptime=min_max_norm_ptime,
        **inputs,
    )

    graph = adjacency(n_cells, edges, weights)[np.ix_(large, large)]
    expected = dense_potential(graph, vector[large])
    np.testing.assert_allclose(
        ptime[large],
        scaled(expected) if min_max_norm_ptime else expected,
        rtol=0,
        atol=1e-9,
    )
    assert np.isnan(ptime[np.r_[small, single, outside]]).all()


def assert_refused(ds, message, **kwargs):
    """Checks that scoring raises, in the terms of its own arguments, and changes no column."""
    columns = list(ds.cells.columns)
    before = ds.cells.fetch_all("RNA_pseudotime")

    with pytest.raises(ValueError, match=message) as error:
        score(ds, **kwargs)

    # `source_sink` is the name that CyteArc gives to the labels
    assert not re.search(r"source_sink(?!_key)", str(error.value))
    assert list(ds.cells.columns) == columns
    np.testing.assert_array_equal(ds.cells.fetch_all("RNA_pseudotime"), before)


NO_LABELS = dict(source_sink_key=None, sources=None, sinks=None)


@pytest.mark.parametrize(
    "change, message",
    [
        pytest.param(NO_LABELS, "`source_sink_key`.*`ss_vec`", id="no_input"),
        pytest.param(dict(sources=None, sinks=None), "sources", id="no_label"),
        pytest.param(
            dict(source_sink_key=None, sinks=None),
            "Provide `source_sink_key` with them",
            id="sources_without_their_column",
        ),
        pytest.param(
            dict(
                source_sink_key=None,
                sources=None,
                ss_vec=opposite_pairs_vector(19, np.arange(7, 19)),
            ),
            "Provide `source_sink_key` with them",
            id="sinks_without_their_column_beside_a_vector",
        ),
        pytest.param(
            dict(method="truncated", n_singular_vals=1),
            "n_singular_vals",
            id="one_singular_value",
        ),
        pytest.param(
            dict(n_singular_vals=30),
            "n_singular_vals.*method='truncated'",
            id="singular_values_without_their_method",
        ),
        pytest.param(
            dict(sinks=["end", "start"]), "start", id="source_that_is_also_a_sink"
        ),
        pytest.param(
            dict(sources=["start", "absent"]), "absent", id="label_of_no_cell"
        ),
        pytest.param(
            dict(sources=["start", "beside"]), "beside", id="label_of_no_scored_cell"
        ),
    ],
)
def test_input_that_cannot_be_scored_is_refused(tmp_path, change, message):
    # A ring of 7 cells beside the ring of 12 cells that is scored
    small, large = np.arange(7), np.arange(7, 19)
    ds = store_with_graph(
        tmp_path / "rings.zarr", 19, ring_edges(small) + ring_edges(large)
    )
    stage = np.array(["mid"] * 19, dtype=object)
    stage[large[[0, 1]]] = "start"
    stage[large[[6, 7]]] = "end"
    stage[small[[1, 2]]] = "beside"
    ds.cells.insert("stage", stage, overwrite=True)
    accepted = dict(source_sink_key="stage", sources=["start"], sinks=["end"])
    ptime = score(ds, **accepted)
    np.testing.assert_allclose(
        ptime[large], opposite_pairs_pseudotime(12), rtol=0, atol=1e-9
    )

    assert_refused(ds, message, **(accepted | change))


def test_negative_graph_weight_is_refused(tmp_path):
    weights = np.ones(12)
    weights[4] = -0.5
    ds = store_with_graph(
        tmp_path / "ring.zarr", 12, ring_edges(np.arange(12)), weights
    )
    ds.cells.insert("RNA_pseudotime", np.linspace(0, 1, 12), overwrite=True)

    assert_refused(ds, "negative", ss_vec=opposite_pairs_vector(12, np.arange(12)))


def test_subset_with_a_cell_outside_the_cell_key_is_refused(tmp_path):
    ds = store_with_graph(tmp_path / "ring.zarr", 12, ring_edges(np.arange(12)))
    ds.cells.insert("RNA_pseudotime", np.linspace(0, 1, 12), overwrite=True)
    ds.cells.insert("subset", np.arange(12) < 6, overwrite=True)
    ds.cells.update_key(np.arange(12) > 0, "I")

    assert_refused(
        ds, "subset_cell_key", ss_vec=[-1, 0, 0, 0, 1], subset_cell_key="subset"
    )


@pytest.mark.parametrize("subset", [None, "subset"])
def test_a_graph_of_other_cells_is_refused_with_what_to_do(tmp_path, subset):
    ds = store_with_graph(tmp_path / "ring.zarr", 12, ring_edges(np.arange(12)))
    ds.cells.insert("cluster", np.arange(12) % 3)
    # As `filter_cells` does after the graph is made
    ds.cells.update_key(np.arange(12) > 2, "I")
    ds.cells.insert("subset", np.arange(12) > 5)

    with pytest.raises(
        ValueError,
        match="graph was made from 12 cells, and `I` now selects 9. Run .* again",
    ):
        score(
            ds,
            source_sink_key="cluster",
            sources=[0],
            sinks=[1],
            subset_cell_key=subset,
        )
    assert "RNA_pseudotime" not in ds.cells.columns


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
    """Truncated scores of the graph of `connected_store` for three kinds of input."""
    subset_vector = np.full(40, 3 / 33)
    subset_vector[:5] = -1
    subset_vector[-2:] = 1
    return {
        "custom_vector": score(
            ds,
            ss_vec=connected_vector(order),
            label="custom_vector",
            method="truncated",
        ),
        "labels": score(
            ds,
            source_sink_key="stage",
            sources=["early"],
            sinks=["late"],
            label="labels",
            method="truncated",
        ),
        "connected_subset": score(
            ds,
            ss_vec=subset_vector,
            subset_cell_key="connected_subset",
            n_singular_vals=10,
            random_seed=7,
            method="truncated",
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
    assert messages == []


def test_truncated_method_uses_30_singular_values_and_seed_4444_by_default(tmp_path):
    ds, order = connected_store(tmp_path / "connected.zarr")
    vector = connected_vector(order)

    default = score(ds, ss_vec=vector, method="truncated")
    documented = score(
        ds,
        ss_vec=vector,
        n_singular_vals=30,
        random_seed=4444,
        method="truncated",
        label="documented",
    )
    other_seed = score(
        ds, ss_vec=vector, random_seed=1, method="truncated", label="other_seed"
    )

    np.testing.assert_array_equal(default, documented)
    # Another start changes the rounding of the scores and nothing else
    assert np.any(other_seed != default)
    np.testing.assert_allclose(other_seed, default, rtol=0, atol=1e-7)


@pytest.fixture
def two_rings(tmp_path):
    """Rings of 12 and 8 cells, whose scoring warns about the smaller one and shows a bar."""
    edges = np.vstack([ring_edges(np.arange(12)), ring_edges(np.arange(12, 20))])
    ds = store_with_graph(tmp_path / "rings.zarr", 20, edges)
    ds.cells.insert("cluster", np.r_[[1, 1], [0] * 4, [2, 2], [0] * 12], overwrite=True)
    yield ds
    scarf.set_verbosity("INFO")


TWO_RINGS = dict(source_sink_key="cluster", sources=[1], sinks=[2])


def test_set_verbosity_silences_the_scoring(two_rings, capsys):
    scarf.set_verbosity("ERROR")
    capsys.readouterr()

    score(two_rings, **TWO_RINGS)

    assert capsys.readouterr() == ("", "")


def test_the_scoring_prints_its_warning_once_and_a_bar(two_rings, capsys):
    scarf.set_verbosity("INFO")
    capsys.readouterr()

    score(two_rings, **TWO_RINGS)

    stdout, stderr = capsys.readouterr()
    assert stdout.count("WARNING") == 1 and "12" in stdout and "8" in stdout
    assert "WARNING" not in stderr and "Pseudotime solve" in stderr


def test_the_warning_of_the_scoring_goes_to_the_file_of_set_verbosity(
    two_rings, tmp_path, capsys
):
    scarf.set_verbosity("INFO", filepath=str(tmp_path / "scarf.log"))
    capsys.readouterr()

    score(two_rings, **TWO_RINGS)

    assert (tmp_path / "scarf.log").read_text().count("WARNING") == 1
    stdout, stderr = capsys.readouterr()
    assert "WARNING" not in stdout + stderr


def test_custom_vector_is_used_instead_of_labels(tmp_path):
    ds, order = connected_store(tmp_path / "connected.zarr")
    vector = connected_vector(order)

    with logged() as messages:
        ptime = score(
            ds,
            ss_vec=vector,
            source_sink_key="stage",
            sources=["early"],
            sinks=["late"],
        )

    assert len(messages) == 1
    assert "`source_sink_key` will not be used" in messages[0]
    np.testing.assert_array_equal(ptime, score(ds, ss_vec=vector, label="vector"))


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
        scaled(dense_potential(graph, vector[:24])),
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


def draw_heatmap(ds, modules):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    try:
        ds.plot_pseudotime_heatmap(
            from_assay="RNA",
            cell_key="trajectory",
            feat_key="I",
            feature_cluster_key=modules,
            pseudotime_key=TRAJECTORY_PTIME,
            show_fig=False,
        )
    finally:
        plt.close("all")


@pytest.mark.parametrize("change", ["pseudotime", "settings"])
def test_modules_of_an_earlier_aggregation_are_not_drawn(trajectory, change):
    ds, _, ptime = trajectory
    aggregate(ds, "trajectory", "modules")
    own = np.arange(len(GENES)) % 2 + 1
    ds.RNA.feats.insert("own_modules", own)
    # Another set of modules from the same aggregated values
    aggregate(ds, "trajectory", "second_modules", n_clusters=3)
    for modules in ("modules", "second_modules", "own_modules"):
        draw_heatmap(ds, modules)

    if change == "pseudotime":
        ds.cells.insert(
            TRAJECTORY_PTIME, 1 - ptime[SELECTED], key="trajectory", overwrite=True
        )
        aggregate(ds, "trajectory", "new_modules")
    else:
        aggregate(ds, "trajectory", "new_modules", window_size=3)

    for modules in ("modules", "second_modules"):
        with pytest.raises(
            ValueError, match=f"modules in `{modules}` were made before"
        ):
            draw_heatmap(ds, modules)
    draw_heatmap(ds, "new_modules")
    # A column of the user has no record of an aggregation.
    draw_heatmap(ds, "own_modules")
    aggregate(
        ds,
        "trajectory",
        "modules",
        **({"window_size": 3} if change == "settings" else {}),
    )
    draw_heatmap(ds, "modules")


def test_modules_of_an_older_release_are_drawn(trajectory):
    ds, _, _ = trajectory
    aggregate(ds, "trajectory", "modules")
    # Scarf 0.36.0 wrote the column without a record
    modules = ds.RNA.feats.fetch_all("modules")
    ds.RNA.feats.insert("modules", modules, fill_value=-1, overwrite=True)
    assert "aggregation" not in ds.RNA.z["featureData/modules"].attrs

    draw_heatmap(ds, "modules")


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


def test_bins_without_smoothing_hold_the_cells_in_order_of_pseudotime(trajectory):
    ds, counts, ptime = trajectory
    # Along the path the cells are stored in order, which would hide a missing sort.
    shuffled = np.random.default_rng(5).permutation(len(SCORED))
    ptime[SCORED] = ptime[SCORED][shuffled]
    ds.cells.insert(TRAJECTORY_PTIME, ptime[SELECTED], key="trajectory", overwrite=True)

    # A window wider than the cells is no limit without smoothing.
    settings = dict(smoothen=False, window_size=200)
    data, _, valid = aggregate(ds, "trajectory", "modules", z_scale=False, **settings)

    # Each of the 6 bins holds the mean of 4 cells, of the share of their counts
    # times the size factor of the assay.
    normed = 1000 * counts[SCORED] / COUNTS_PER_CELL
    by_pseudotime = normed[np.argsort(ptime[SCORED])]
    expected = by_pseudotime.reshape(6, 4, len(GENES)).mean(axis=1).T
    np.testing.assert_allclose(data, expected, rtol=1e-6)
    assert not np.allclose(data, normed.reshape(6, 4, len(GENES)).mean(axis=1).T)
    aggregate(ds, "trajectory", "modules", **settings)
    assert set(ds.RNA.feats.fetch_all("modules")[valid]) == {1, 2}


@pytest.mark.parametrize("smoothen", [True, False])
def test_unsmoothed_bins_of_an_older_release_are_made_again(trajectory, smoothen):
    ds, _, _ = trajectory
    made, _, _ = aggregate(ds, "trajectory", "modules", smoothen=smoothen)
    group = ds.RNA.z[f"aggregated_trajectory_I_{TRAJECTORY_PTIME}"]
    params = dict(group.attrs["params"])
    # What 0.36.0 recorded, with values of its own
    params.pop("cells_ordered", None)
    set_attrs(group, {"params": params})
    group["data"][:] = made + 1

    again, _, _ = aggregate(ds, "trajectory", "modules", smoothen=smoothen)

    np.testing.assert_allclose(again, made + 1 if smoothen else made)


def test_marker_search_of_some_features_keeps_to_them(trajectory):
    ds, _, _ = trajectory
    searched = np.isin(GENES, ["down", "noise3", "up"])
    ds.RNA.feats.insert("I__some", searched)
    settings = dict(
        from_assay="RNA",
        cell_key="trajectory",
        pseudotime_key=TRAJECTORY_PTIME,
        min_cells=3,
    )
    columns = [f"trajectory__{TRAJECTORY_PTIME}__{x}" for x in "rp"]
    ds.run_pseudotime_marker_search(**settings)
    of_all = [ds.RNA.feats.fetch_all(x) for x in columns]

    ds.run_pseudotime_marker_search(feat_key="I__some", **settings)

    for column, expected in zip(columns, of_all):
        found = ds.RNA.feats.fetch_all(column)
        np.testing.assert_allclose(found[searched], expected[searched])
        assert np.isnan(found[~searched]).all()


@pytest.mark.parametrize("stored_by_older", [False, True])
def test_no_feature_above_min_exp_is_refused(trajectory, stored_by_older):
    ds, _, _ = trajectory
    location = f"aggregated_trajectory_I_{TRAJECTORY_PTIME}"
    if stored_by_older:
        aggregate(ds, "trajectory", "modules", min_exp=1e-3)
        group = ds.RNA.z[location]
        group["valid_features"][:] = False
        set_attrs(group, {"params": group.attrs["params"] | {"min_exp": 1e6}})
        # What Scarf 0.36.0 did with such a result
        assert not group["valid_features"][:].any()

    with pytest.raises(
        ValueError, match="None of the 14 features.*`min_exp`=1000000.0"
    ) as error:
        aggregate(ds, "trajectory", "modules", min_exp=1e6)

    assert location not in ds.RNA.z
    highest = float(str(error.value).split("highest mean is ")[1].split(". Use")[0])
    with pytest.raises(ValueError, match="`min_exp`"):
        aggregate(ds, "trajectory", "modules", min_exp=highest * 1.1)
    values, features = ds.RNA.save_aggregated_ordering(
        "trajectory",
        "I",
        TRAJECTORY_PTIME,
        min_exp=highest * 0.9,
        window_size=4,
        chunk_size=6,
    )
    assert values.shape == (1, 6) and len(features) == 1


def test_aggregation_without_a_graph_needs_the_cell_key_only(tmp_path):
    ds, _ = trajectory_store(tmp_path / "trajectory.zarr")
    ptime = np.arange(N_TRAJECTORY_CELLS) / N_TRAJECTORY_CELLS
    ds.cells.insert(TRAJECTORY_PTIME, ptime)
    attrs = dict(ds.RNA.z.attrs)
    ds.RNA.z.attrs.put({k: v for k, v in attrs.items() if not k.startswith("latest_")})
    ds = scarf.DataStore(tmp_path / "trajectory.zarr", default_assay="RNA", nthreads=1)

    with pytest.raises(
        KeyError, match="`cell_key` was not given, and assay 'RNA' has no graph"
    ):
        aggregate(ds, None, "modules", feat_key=None)

    ds.run_pseudotime_aggregation(
        cell_key="I",
        pseudotime_key=TRAJECTORY_PTIME,
        cluster_label="modules",
        window_size=4,
        chunk_size=6,
        n_neighbours=3,
        n_clusters=2,
    )
    assert set(ds.RNA.feats.fetch("modules")) == {1, 2}


def test_heatmap_takes_the_defaults_of_the_aggregation(trajectory):
    ds, _, _ = trajectory
    set_attrs(ds.RNA.z, {"latest_cell_key": "trajectory", "latest_feat_key": "other"})
    ds.run_pseudotime_aggregation(
        pseudotime_key=TRAJECTORY_PTIME,
        cluster_label="modules",
        window_size=4,
        chunk_size=6,
        n_neighbours=3,
        n_clusters=2,
    )
    assert f"aggregated_trajectory_I_{TRAJECTORY_PTIME}" in ds.RNA.z

    ds.plot_pseudotime_heatmap(
        feature_cluster_key="modules", pseudotime_key=TRAJECTORY_PTIME, show_fig=False
    )

    for left_out in ("feature_cluster_key", "pseudotime_key"):
        given = {"feature_cluster_key": "modules", "pseudotime_key": TRAJECTORY_PTIME}
        del given[left_out]
        with pytest.raises(ValueError, match=f"parameter `{left_out}`"):
            ds.plot_pseudotime_heatmap(show_fig=False, **given)
