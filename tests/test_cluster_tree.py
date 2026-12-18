"""The tree of clusters, which is stored when it is drawn and read when it is drawn again."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

import scarf.plots

N_CELLS = 60
GENES = [f"g{i}" for i in range(10)]


@pytest.fixture
def ds(write_store, load_datastore):
    counts = np.random.default_rng(0).poisson(4.0, (N_CELLS, 10)).astype(np.uint32) + 1
    path = write_store(
        "s.zarr", [f"c{i}" for i in range(N_CELLS)], {"RNA": (counts, GENES, GENES)}
    )
    ds = load_datastore(path, default_assay="RNA")
    ds.RNA.feats.insert("I__all", np.ones(10, dtype=bool))
    ds.make_graph(feat_key="all", k=5, dims=4, n_centroids=4)
    ds.run_clustering(n_clusters=4)
    # Clusters from 1
    assert set(ds.cells.fetch("RNA_cluster")) == {1, 2, 3, 4}
    return ds


@pytest.fixture
def drawn(monkeypatch):
    """Collects the tree and the axes of each drawing."""
    drawings, draw = [], scarf.plots.plot_cluster_hierarchy

    def plot(tree, *args, **kwargs):
        drawings.append((tree, draw(tree, *args, **kwargs)))

    monkeypatch.setattr(scarf.plots, "plot_cluster_hierarchy", plot)
    yield drawings
    plt.close("all")


def described(drawing):
    """Edges, leaves below each node, and the cluster of the nodes that hold one."""
    tree, _ = drawing
    return (
        sorted((int(a), int(b)) for a, b in tree.edges),
        {int(n): int(d["nleaves"]) for n, d in tree.nodes(data=True)},
        {
            int(n): d["partition_id"]
            for n, d in tree.nodes(data=True)
            if "partition_id" in d
        },
    )


def nodes(drawing):
    """Place, colour and size of each node of the picture."""
    _, axes = drawing
    (points,) = [x for x in axes.collections if len(x.get_sizes())]
    columns = points.get_offsets(), points.get_facecolors(), points.get_sizes()
    return np.array(sorted(np.column_stack(columns).round(9).tolist()))


LABELS = {
    "integers": lambda x: x,
    "from -1": lambda x: x - 2,
    "text": lambda x: np.array(["", "T/NK", "10", "2", "-1"])[x % 5],
    "fractions": lambda x: x / 4,
}


@pytest.mark.parametrize("labels", LABELS)
def test_a_tree_is_drawn_the_same_every_time(ds, drawn, labels):
    clusters = ds.cells.fetch("RNA_cluster").astype(int)
    ds.cells.insert("named", LABELS[labels](clusters), fill_value=-9)

    for _ in range(3):
        ds.plot_cluster_tree(cluster_key="named", show_fig=False)

    first, *again = [described(x) for x in drawn]
    assert set(first[2].values()) == set(ds.cells.fetch("named"))
    assert again == [first, first]
    assert len(nodes(drawn[0])) == len(first[1])
    np.testing.assert_array_equal(nodes(drawn[1]), nodes(drawn[0]))


def test_values_other_than_clusters_are_drawn_again_too(ds, drawn):
    for _ in range(2):
        ds.plot_cluster_tree(
            cluster_key="RNA_cluster", fill_by_value="RNA_nCounts", show_fig=False
        )
    assert described(drawn[0]) == described(drawn[1])


def test_another_clustering_of_as_many_clusters_gets_its_own_tree(ds, drawn):
    clusters = ds.cells.fetch("RNA_cluster").astype(int)
    other = clusters.copy()
    # The same labels in another order, so each belongs to another branch
    other = np.array([0, 2, 3, 4, 1])[other]
    ds.cells.insert("other", other)

    for key in ("RNA_cluster", "other", "RNA_cluster"):
        ds.plot_cluster_tree(cluster_key=key, show_fig=False)

    first, second, third = [described(x)[2] for x in drawn]
    assert second == {n: [0, 2, 3, 4, 1][c] for n, c in first.items()}
    assert third == first != second


def test_a_tree_of_an_older_release_is_made_again(ds, drawn):
    ds.plot_cluster_tree(cluster_key="RNA_cluster", show_fig=False)
    (name,) = [x for x, _ in ds.z.members(max_depth=None) if x.endswith("_coalesced_4")]
    tree = ds.z[name]
    # Scarf 0.36.0 stored the labels themselves, and no record
    attrs = {k: v for k, v in tree.attrs.items() if k not in ("made_from", "finished")}
    tree.attrs.put(attrs)
    stored = tree["partition_id"][:]
    tree["partition_id"][:] = [x if x == "-1" else str(int(x) + 1) for x in stored]

    ds.plot_cluster_tree(cluster_key="RNA_cluster", show_fig=False)

    assert described(drawn[0]) == described(drawn[1])


@pytest.mark.parametrize("stored", [False, True])
def test_a_tree_is_drawn_in_a_store_that_is_read_only(
    ds, drawn, load_datastore, stored
):
    path = ds.z.store.root
    ds.plot_cluster_tree(cluster_key="RNA_cluster", show_fig=False)
    (name,) = [x for x, _ in ds.z.members(max_depth=None) if x.endswith("_coalesced_4")]
    if not stored:
        # A tree of Scarf 0.36.0, which has no record
        attrs = dict(ds.z[name].attrs)
        del attrs["made_from"], attrs["finished"]
        ds.z[name].attrs.put(attrs)
    files = {p: p.stat().st_mtime_ns for p in path.rglob("*")}

    reader = load_datastore(path, zarr_mode="r")
    for _ in range(2):
        reader.plot_cluster_tree(cluster_key="RNA_cluster", show_fig=False)

    first, *again = [described(x) for x in drawn]
    assert again == [first, first]
    assert {p: p.stat().st_mtime_ns for p in path.rglob("*")} == files
