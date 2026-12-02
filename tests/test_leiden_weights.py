"""Leiden clustering uses the edge weights of the cell graph.

Each test writes a small graph into a new store, clusters it with
`DataStore.run_leiden_clustering`, and compares the clusters with a partition
derived by hand and with `leidenalg` called directly on the same edges.
"""

import numpy as np
import pytest
from scipy.sparse import coo_matrix, csr_matrix

import scarf

igraph = pytest.importorskip("igraph")
leidenalg = pytest.importorskip("leidenalg")

GRAPH_LABEL = "handmade"

# Cells 0 to 2 and cells 3 to 5 form two triangles. The edge between cells 2
# and 3 joins them. Edges are listed row by row, the order Scarf loads them in.
TRIANGLE_EDGES = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5)]
JOINING_EDGE = TRIANGLE_EDGES.index((2, 3))


def store_with_graph(path, n_cells, edges, weights):
    """Opens a new store of `n_cells` cells that holds the given graph."""
    counts = np.random.default_rng(0).integers(1, 5, size=(n_cells, 4))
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
    return ds


def scarf_clusters(ds, **kwargs):
    ds.run_leiden_clustering(
        integrated_graph=GRAPH_LABEL, cell_key="I", feat_key="I", **kwargs
    )
    return ds.cells.fetch_all(f"{GRAPH_LABEL}_leiden_cluster")


def leidenalg_clusters(n_cells, edges, weights, resolution=1.0, seed=4444):
    """Clusters from `leidenalg` itself. `weights=None` ignores the weights."""
    graph = igraph.Graph()
    graph.add_vertices(n_cells)
    graph.add_edges([(int(a), int(b)) for a, b in edges])
    partition = leidenalg.find_partition(
        graph,
        leidenalg.RBConfigurationVertexPartition,
        weights=None if weights is None else [float(w) for w in weights],
        resolution_parameter=resolution,
        seed=seed,
    )
    return np.array(partition.membership) + 1


def ring_of_cliques(n_cliques, clique_size):
    """Fully connected groups of cells, each joined to the next by one edge."""
    edges = []
    for clique in range(n_cliques):
        first = clique * clique_size
        for a in range(first, first + clique_size):
            for b in range(a + 1, first + clique_size):
                edges.append((a, b))
    for clique in range(n_cliques - 1):
        edges.append(((clique + 1) * clique_size - 1, (clique + 1) * clique_size))
    edges.append((0, n_cliques * clique_size - 1))
    return sorted(edges)


def test_heavy_edge_pulls_its_two_cells_out_of_their_triangles(tmp_path):
    weights = [0.1] * len(TRIANGLE_EDGES)
    weights[JOINING_EDGE] = 50.0
    ds = store_with_graph(tmp_path / "store.zarr", 6, TRIANGLE_EDGES, weights)

    clusters = scarf_clusters(ds)

    # The joining edge carries 50 of the 50.6 total weight, so modularity is
    # highest when cells 2 and 3 share a cluster and each leftover pair forms
    # its own. Without weights the two triangles win instead.
    assert clusters[2] == clusters[3]
    assert clusters[0] == clusters[1]
    assert clusters[4] == clusters[5]
    assert len(set(clusters)) == 3
    np.testing.assert_array_equal(
        clusters, leidenalg_clusters(6, TRIANGLE_EDGES, weights)
    )
    assert not np.array_equal(clusters, leidenalg_clusters(6, TRIANGLE_EDGES, None))


def test_light_edge_leaves_each_triangle_in_one_cluster(tmp_path):
    weights = [5.0] * len(TRIANGLE_EDGES)
    weights[JOINING_EDGE] = 0.1
    ds = store_with_graph(tmp_path / "store.zarr", 6, TRIANGLE_EDGES, weights)

    clusters = scarf_clusters(ds)

    assert len(set(clusters[:3])) == 1
    assert len(set(clusters[3:])) == 1
    assert clusters[0] != clusters[3]
    np.testing.assert_array_equal(
        clusters, leidenalg_clusters(6, TRIANGLE_EDGES, weights)
    )


def test_equal_weights_give_the_clusters_of_the_unweighted_graph(tmp_path):
    n_cliques, clique_size = 5, 6
    n_cells = n_cliques * clique_size
    edges = ring_of_cliques(n_cliques, clique_size)
    ds = store_with_graph(tmp_path / "store.zarr", n_cells, edges, [0.37] * len(edges))

    clusters = scarf_clusters(ds)

    # Scarf 0.32.5 clustered every graph as if all weights were equal
    np.testing.assert_array_equal(clusters, leidenalg_clusters(n_cells, edges, None))
    by_clique = clusters.reshape(n_cliques, clique_size)
    assert np.all(by_clique == by_clique[:, :1])
    assert len(set(by_clique[:, 0])) == n_cliques


@pytest.mark.parametrize(
    "symmetric_graph, graph_upper_only",
    [(False, False), (True, False), (True, True)],
)
def test_weights_are_used_for_every_form_of_the_loaded_graph(
    tmp_path, symmetric_graph, graph_upper_only
):
    weights = [0.1] * len(TRIANGLE_EDGES)
    weights[JOINING_EDGE] = 50.0
    ds = store_with_graph(tmp_path / "store.zarr", 6, TRIANGLE_EDGES, weights)

    clusters = scarf_clusters(
        ds, symmetric_graph=symmetric_graph, graph_upper_only=graph_upper_only
    )

    rows, cols = np.array(TRIANGLE_EDGES).T
    if symmetric_graph and not graph_upper_only:
        # Both directions of each edge, row by row
        both = coo_matrix((weights + weights, (np.r_[rows, cols], np.r_[cols, rows])))
        both = both.tocsr().tocoo()
        expected = leidenalg_clusters(6, zip(both.row, both.col), both.data)
    else:
        expected = leidenalg_clusters(6, TRIANGLE_EDGES, weights)
    np.testing.assert_array_equal(clusters, expected)
    assert clusters[2] == clusters[3]
    assert clusters[0] != clusters[2]


@pytest.mark.parametrize("resolution", [0.2, 1.0, 3.0])
def test_weighted_clusters_match_leidenalg_at_each_resolution(tmp_path, resolution):
    n_cells = 40
    rng = np.random.default_rng(7)
    dense = np.triu(rng.random((n_cells, n_cells)) < 0.15, k=1)
    rows, cols = np.nonzero(dense)
    edges = list(zip(rows.tolist(), cols.tolist()))
    # Weights spread over three orders of magnitude
    weights = 10 ** rng.uniform(-2, 1, size=len(edges))
    ds = store_with_graph(tmp_path / "store.zarr", n_cells, edges, weights)

    clusters = scarf_clusters(ds, resolution=resolution)

    np.testing.assert_array_equal(
        clusters, leidenalg_clusters(n_cells, edges, weights, resolution=resolution)
    )
    assert not np.array_equal(
        clusters, leidenalg_clusters(n_cells, edges, None, resolution=resolution)
    )
