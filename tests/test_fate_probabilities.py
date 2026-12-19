"""`DataStore.run_fate_probabilities`, against walks that are solved here as dense linear systems."""

import numpy as np
import pytest

import scarf
from tests.graph_stores import store_with_graph

N_CELLS = 90
SINKS = ["B", "T/NK", "Mono"]
COLUMNS = ["RNA_fate__B", "RNA_fate__T_NK", "RNA_fate__Mono"]


def solved(weights, pseudotime, groups, sinks, beta):
    """The probabilities of a walk from each cell to meet each sink first, NaN where there is none.

    An edge to a cell of lower pseudotime keeps 2 / (1 + exp(beta * d)) of its weight, where d is the drop in
    pseudotime, rescaled to between 0 and 1 over the cells that get probabilities.
    """
    n = len(weights)
    reach = np.linalg.matrix_power((weights > 0) + np.eye(n), n) > 0
    is_sink = np.isin(groups, sinks)
    mapped = (reach[:, is_sink & ~np.isnan(pseudotime)]).any(axis=1)
    mapped &= ~np.isnan(pseudotime)
    found = np.full((n, len(sinks)), np.nan)
    t = pseudotime[mapped]
    t = (t - t.min()) / (t.max() - t.min())
    drop = t[:, None] - t[None, :]
    kept = np.where(drop > 0, 2 / (1 + np.exp(beta * np.maximum(drop, 0))), 1.0)
    walk = weights[np.ix_(mapped, mapped)] * kept
    np.fill_diagonal(walk, 0)
    walk /= walk.sum(axis=1, keepdims=True)
    ends = is_sink[mapped]
    reached = (groups[mapped][:, None] == np.array(sinks)[None, :]).astype(float)
    inner = np.eye((~ends).sum()) - walk[np.ix_(~ends, ~ends)]
    reached[~ends] = np.linalg.solve(inner, walk[np.ix_(~ends, ends)] @ reached[ends])
    found[mapped] = reached
    return found


def dense_graph(ds, cell_key):
    """The graph that Scarf loads, with a row and a column for every cell of the store."""
    graph = ds.load_graph(
        from_assay="RNA", cell_key=cell_key, symmetric=True, upper_only=False
    ).toarray()
    cells = np.flatnonzero(ds.cells.fetch_all(cell_key))
    whole = np.zeros((ds.cells.N, ds.cells.N))
    whole[np.ix_(cells, cells)] = graph
    return whole


@pytest.fixture
def ds(tmp_path):
    """A branching graph of 70 cells, 10 cells apart with a sink, and 10 cells apart without a pseudotime."""
    rng = np.random.default_rng(5)
    time = np.sort(rng.random(70))
    branch = np.where(time > 0.4, rng.integers(0, 3, 70), 0)
    place = np.column_stack(
        [time, np.where(time > 0.4, (branch - 1) * (time - 0.4), 0)]
    )
    edges = set()
    for i in range(70):
        distance = np.linalg.norm(place - place[i], axis=1)
        edges |= {tuple(sorted((i, int(j)))) for j in np.argsort(distance)[1:6]}
    edges |= {(i, i + 1) for i in range(69)}
    edges |= {(i, i + 1) for i in [*range(70, 79), *range(80, 89)]}
    edges = sorted(edges)
    ds = store_with_graph(
        tmp_path / "s.zarr", N_CELLS, edges, weights=rng.uniform(0.1, 1, len(edges))
    )
    groups = np.full(N_CELLS, "progenitor", dtype="<U10")
    late = time > 0.85
    groups[:70][late] = np.array(SINKS)[branch[late]]
    groups[78:80] = "B"
    groups[88:] = "Mono"
    assert set(SINKS) <= set(groups[:70])
    ptime = np.concatenate([time * 3 + 1, np.linspace(1, 4, 10), np.full(10, np.nan)])
    ds.cells.insert("ptime", ptime)
    ds.cells.insert("group", groups)
    return ds


def fate(ds, **kwargs):
    settings = dict(
        from_assay="RNA",
        pseudotime_key="ptime",
        source_sink_key="group",
        sinks=SINKS,
    )
    ds.run_fate_probabilities(**settings | kwargs)


def stored(ds, columns=COLUMNS):
    return np.column_stack([ds.cells.fetch_all(x) for x in columns])


def files(ds):
    """The content of the cell table."""
    folder = ds.z.store.root / "cellData"
    return {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}


@pytest.mark.parametrize("beta", [0, 1, 10, 40])
def test_probabilities_solve_the_walk(ds, beta):
    fate(ds, beta=beta)

    expected = solved(
        dense_graph(ds, "I"),
        ds.cells.fetch_all("ptime"),
        ds.cells.fetch_all("group"),
        SINKS,
        beta,
    )
    found = stored(ds)
    np.testing.assert_allclose(found, expected, atol=5e-6, rtol=0)
    assert found.dtype == np.float32
    np.testing.assert_allclose(np.nansum(found[:80], axis=1), 1, atol=1e-6)
    # The part without a pseudotime has a sink, and still no probabilities
    assert np.isnan(found[80:]).all() and not np.isnan(found[:80]).any()
    # The cells between the branches are undecided
    assert ((found[:30] > 0.05) & (found[:30] < 0.95)).any()


def test_beta_sets_how_much_the_pseudotime_counts(ds):
    fate(ds)
    directed = stored(ds)
    fate(ds, beta=0)
    undirected = stored(ds)
    assert np.nanmax(np.abs(directed - undirected)) > 0.05

    # At 0, another order of the cells gives the same probabilities
    ptime = ds.cells.fetch_all("ptime")
    ptime[:80] = np.random.default_rng(0).permutation(ptime[:80])
    ds.cells.insert("ptime", ptime, overwrite=True)
    fate(ds, beta=0)
    np.testing.assert_allclose(stored(ds), undirected, atol=5e-6)
    fate(ds)
    assert np.nanmax(np.abs(stored(ds) - directed)) > 0.05


# The cells that are used


@pytest.fixture
def scattered(write_store, load_datastore):
    """A graph that `make_graph` made of 100 cells, which lie between others in the store."""
    rng = np.random.default_rng(2)
    n_cells, n_genes = 150, 24
    used = np.ones(n_cells, dtype=bool)
    used[::3] = False
    time = rng.random(n_cells)
    branch = rng.integers(0, 2, n_cells)
    rate = np.full((n_cells, n_genes), 2.0)
    rate[:, :8] += 12 * (1 - time)[:, None]
    for i in (0, 1):
        rate[:, 8 * (i + 1) : 8 * (i + 2)] += (14 * time * (branch == i))[:, None]
    counts = rng.poisson(rate).astype(np.uint32) + 1
    genes = [f"g{i}" for i in range(n_genes)]
    path = write_store(
        "cells.zarr", [f"c{i}" for i in range(n_cells)], {"RNA": (counts, genes, genes)}
    )
    ds = load_datastore(path, default_assay="RNA")
    ds.cells.insert("used", used)
    # Leaves out the first and the last cells that are used
    inner = used.copy()
    inner[np.flatnonzero(used)[[0, 1, 2, -1]]] = False
    ds.cells.insert("inner", inner)
    ds.RNA.feats.insert("used__all", np.ones(n_genes, dtype=bool))
    ds.make_graph(cell_key="used", feat_key="all", k=12, dims=4, n_centroids=5)
    group = np.select([time > 0.75, time < 0.25], [branch + 1, 0], 3)
    ds.cells.insert("group", group)
    ds.cells.insert("ptime", time)
    return ds


@pytest.mark.parametrize("subset", [None, "inner"])
def test_probabilities_lie_on_the_cells_of_the_keys(scattered, subset):
    ds, key = scattered, subset or "used"

    fate(ds, sinks=[2, 1], cell_key="used", subset_cell_key=subset)

    cells = ds.cells.fetch_all(key)
    expected = np.full((ds.cells.N, 2), np.nan)
    expected[cells] = solved(
        dense_graph(ds, "used")[np.ix_(cells, cells)],
        ds.cells.fetch_all("ptime")[cells],
        ds.cells.fetch_all("group")[cells],
        [2, 1],
        10,
    )
    found = stored(ds, [f"RNA_{key}_fate__2", f"RNA_{key}_fate__1"])
    np.testing.assert_allclose(found, expected, atol=5e-6, rtol=0)
    assert np.isnan(found[~cells]).all() and not np.isnan(found[cells]).any()


def test_probabilities_follow_the_pseudotime_of_the_same_cells(scattered):
    ds = scattered
    settings = dict(from_assay="RNA", cell_key="used", source_sink_key="group")
    ds.run_pseudotime_scoring(
        **settings, subset_cell_key="inner", sources=[0], sinks=[1, 2]
    )
    ptime = "RNA_inner_pseudotime"

    # All cells of the graph include some that the pseudotime left out
    before = files(ds)
    with pytest.raises(ValueError, match="no finite value for 4 "):
        fate(ds, pseudotime_key=ptime, sinks=[1, 2], cell_key="used")
    assert files(ds) == before

    fate(
        ds,
        pseudotime_key=ptime,
        sinks=[1, 2],
        cell_key="used",
        subset_cell_key="inner",
    )
    found = stored(ds, ["RNA_inner_fate__1", "RNA_inner_fate__2"])
    scored = ~np.isnan(ds.cells.fetch_all(ptime))
    np.testing.assert_array_equal(~np.isnan(found).any(axis=1), scored)


# The groups and their columns


def test_groups_match_as_those_of_the_pseudotime_do(ds):
    codes = np.select([ds.cells.fetch_all("group") == x for x in SINKS], [1, 2, 3], 0)
    ds.cells.insert("code", codes)
    ds.cells.insert("is_b", codes == 1)
    fate(ds)
    expected = stored(ds)

    for sinks in ([1, 2, 3], [np.int64(1), np.int8(2), 3], list(np.arange(1, 4))):
        fate(ds, source_sink_key="code", sinks=sinks, label="coded")
        found = stored(ds, [f"RNA_coded__{i}" for i in (1, 2, 3)])
        np.testing.assert_array_equal(found, expected)
    for sinks in ([True, False], [np.True_, np.False_]):
        fate(ds, source_sink_key="is_b", sinks=sinks, label="flag")
        ends = ds.cells.fetch_all("is_b")[:80]
        assert ds.cells.fetch_all("RNA_flag__True")[:80].tolist() == ends.tolist()

    # Text is not taken for a number, by either method
    for key, sinks in (("code", ["1"]), ("is_b", ["True"])):
        with pytest.raises(ValueError, match="not found in the selected cells"):
            fate(ds, source_sink_key=key, sinks=sinks)
        with pytest.raises(ValueError, match="not found in the selected cells"):
            ds.run_pseudotime_scoring(
                from_assay="RNA", source_sink_key=key, sinks=sinks
            )


def assert_one_result(ds, prefix, sinks):
    """Only the columns of these sinks have the prefix, and those of a cell add up to 1."""
    columns = {x for x in ds.cells.columns if x.startswith(prefix)}
    assert columns == {f"{prefix}{x}" for x in sinks}
    total = np.nansum(stored(ds, sorted(columns)), axis=1)
    np.testing.assert_allclose(total[total > 0], 1, atol=1e-6)


def test_another_run_replaces_the_columns_of_its_label_only(ds):
    cells = ds.cells
    cells.insert("sub", np.arange(N_CELLS) < 80)
    # Labels that begin like this one, one of which made the same name before
    fate(ds, label="fate_T")
    fate(ds, label="fat")
    fate(ds, subset_cell_key="sub")
    for name in ("RNA_fate_notes", "RNA_fate", "my_RNA_fate__B"):
        cells.insert(name, np.arange(N_CELLS))
    others = {x: cells.fetch_all(x) for x in cells.columns}
    groups = cells.fetch_all("group")
    groups[60], groups[61] = "a__b", "_c"
    cells.insert("odd", groups, overwrite=True)
    others["odd"] = groups

    for key, sinks in (
        ("group", SINKS[::2]),
        ("odd", ["a__b", "_c", "B"]),
        ("group", ["B", "progenitor"]),
    ):
        fate(ds, source_sink_key=key, sinks=sinks)

        assert_one_result(ds, "RNA_fate__", sinks)
        kept = {x for x in cells.columns if not x.startswith("RNA_fate__")}
        assert kept == set(others)
    for name, values in others.items():
        np.testing.assert_array_equal(cells.fetch_all(name), values, err_msg=name)


def test_labels_that_meet_have_columns_of_their_own(ds):
    groups = ds.cells.fetch_all("group")
    groups[60:62], groups[62:64] = "T_reg", "reg"
    ds.cells.insert("group", groups, overwrite=True)
    fate(ds, sinks=["T_reg", "B"])
    first = stored(ds, ["RNA_fate__T_reg", "RNA_fate__B"])

    fate(ds, sinks=["reg", "Mono"], label="fate_T")

    assert_one_result(ds, "RNA_fate__", ["T_reg", "B"])
    assert_one_result(ds, "RNA_fate_T__", ["reg", "Mono"])
    again = stored(ds, ["RNA_fate__T_reg", "RNA_fate__B"])
    np.testing.assert_array_equal(again, first)


@pytest.mark.parametrize("stop", ["dropping", "inserting"])
def test_a_run_that_stops_while_it_saves_leaves_one_result(ds, monkeypatch, stop):
    fate(ds)
    former = stored(ds)
    method, done = ("drop", "insert")[stop == "inserting"], []
    original = getattr(type(ds.cells), method)

    def stopped(self, name, *args, **kwargs):
        if done:
            raise KeyboardInterrupt
        done.append(name)
        return original(self, name, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(type(ds.cells), method, stopped)
        with pytest.raises(KeyboardInterrupt):
            fate(ds, sinks=["Mono", "progenitor"])

    left = [x for x in ds.cells.columns if x.startswith("RNA_fate__")]
    if stop == "inserting":
        assert left == ["RNA_fate__Mono"]
    else:
        for name in left:
            np.testing.assert_array_equal(
                ds.cells.fetch_all(name), former[:, COLUMNS.index(name)]
            )
    fate(ds, sinks=["B", "progenitor"])
    assert_one_result(ds, "RNA_fate__", ["B", "progenitor"])


def test_fates_of_a_subset_store_replace_those_of_its_parent(
    scattered, load_datastore, tmp_path
):
    settings = dict(feat_key="all", k=12, dims=4, n_centroids=5)
    parent, source = scattered, dict(source_sink_key="group")
    parent.RNA.feats.insert("I__all", np.ones(parent.RNA.feats.N, dtype=bool))
    parent.make_graph(**settings)
    fate(parent, **source, sinks=[0, 1, 2])
    scarf.SubsetZarr(
        str(tmp_path / "part.zarr"), assays=[parent.RNA], cell_idx=np.arange(0, 150, 2)
    ).dump()
    part = load_datastore(tmp_path / "part.zarr", default_assay="RNA")
    assert "RNA_fate__0" in part.cells.columns

    part.RNA.feats.insert("I__all", np.ones(part.RNA.feats.N, dtype=bool))
    part.make_graph(**settings)
    fate(part, **source, sinks=[1, 2])

    assert_one_result(part, "RNA_fate__", [1, 2])


def test_clip_fraction_clips_probabilities(ds):
    fate(ds)
    values = ds.cells.fetch_all("RNA_fate__Mono")
    assert values.dtype == np.float32 and np.isnan(values).sum() == 10

    found = ds.get_cell_vals(
        from_assay="RNA", cell_key="I", k="RNA_fate__Mono", clip_fraction=0.2
    )

    low, high = np.nanpercentile(values, [20, 80])
    assert low < high < values[:80].max()
    np.testing.assert_allclose(found, np.clip(values, low, high))


def test_the_columns_that_are_dropped_are_named(ds):
    messages = []
    sink = scarf.utils.logger.add(
        lambda message: messages.append(message.record["message"]), level="INFO"
    )
    try:
        fate(ds)
        assert not [x for x in messages if "Dropped" in x]
        fate(ds, sinks=["B"])
    finally:
        scarf.utils.logger.remove(sink)

    (dropped,) = [x for x in messages if "Dropped" in x]
    assert "RNA_fate__T_NK" in dropped and "RNA_fate__Mono" in dropped
    assert "RNA_fate__B" not in dropped


REFUSED = {
    "names that differ in case": (
        dict(sinks=["late", "LATE"]),
        "same|saved in the column",
    ),
    "a slash and its replacement": (dict(sinks=["a/b", "a_b"]), "saved in the column"),
    "a sink twice": (dict(sinks=["B", "B"]), "saved in the column"),
    "an unknown sink": (dict(sinks=["B", "none"]), "not found.*none"),
    "no sink": (dict(sinks=[]), "at least one label"),
    "text for a list": (dict(sinks="B"), "`sinks` must be a list"),
    "sinks left out": (dict(sinks=None), "parameter `sinks`"),
    "pseudotime left out": (dict(pseudotime_key=None), "parameter `pseudotime_key`"),
    "groups left out": (dict(source_sink_key=None), "parameter `source_sink_key`"),
    "a label with the separator": (dict(label="fate__T"), "must not hold '__'"),
    "a label that ends in its half": (dict(label="fate_"), "must not hold '__'"),
    "a label with a slash": (dict(label="a/b"), "`label` must not hold a slash"),
    "pseudotime of some cells": (dict(pseudotime_key="some"), "no finite value for 5"),
    "pseudotime that is text": (dict(pseudotime_key="group"), "must hold real numbers"),
    "a negative beta": (dict(beta=-1), "beta must be at least 0"),
}


@pytest.mark.parametrize("case", REFUSED)
def test_a_call_that_fails_leaves_the_cell_table_as_it_was(ds, case):
    arguments, message = REFUSED[case]
    groups = ds.cells.fetch_all("group")
    groups[[60, 61, 62, 63]] = ["late", "LATE", "a/b", "a_b"]
    ds.cells.insert("group", groups, overwrite=True)
    some = ds.cells.fetch_all("ptime")
    some[:5] = np.nan
    ds.cells.insert("some", some)
    fate(ds)
    before = files(ds)

    with pytest.raises((ValueError, TypeError), match=message):
        fate(ds, **arguments)

    assert files(ds) == before


def test_set_verbosity_decides_about_the_warning(ds, capsys):
    try:
        for level, n in (("INFO", 1), ("ERROR", 0)):
            scarf.set_verbosity(level)
            capsys.readouterr()
            fate(ds)
            stdout, stderr = capsys.readouterr()
            assert stdout.count("without a pseudotime") == n
            assert "pseudotime" not in stderr
    finally:
        scarf.set_verbosity("INFO")
