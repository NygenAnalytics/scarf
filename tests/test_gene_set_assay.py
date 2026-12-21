"""`DataStore.add_gene_set_assay`, against scores that are calculated here from the definition of AUCell."""

from pathlib import Path

import cytearc.regulons
import numpy as np
import pandas as pd
import pytest

import scarf
from scarf.datastore import datastore

N_CELLS, N_GENES = 45, 200
GENES = [f"Gene{i}" for i in range(N_GENES)]
# Each cell ranks the genes in its own order, without a tie
COUNTS = np.argsort(np.random.default_rng(1).random((N_CELLS, N_GENES)), axis=1) + 1
COUNTS = COUNTS.astype(np.uint32)
SETS = {"large": GENES[:60], "small": GENES[60:66], "last": GENES[180:]}
SCORED = sorted(SETS)


def table(sets):
    rows = [(name, gene) for name, genes in sets.items() for gene in genes]
    return pd.DataFrame(rows, columns=["source", "target"])


def defined(counts, genes, sets):
    """The area under the curve that counts a set's genes along the first 5% of a cell's genes, over the largest one."""
    top = int(np.ceil(0.05 * len(genes)))
    scores = np.zeros((len(counts), len(sets)))
    for i, cell in enumerate(counts):
        ranked = [genes[x] for x in np.argsort(-cell.astype(float))]
        for j, name in enumerate(sorted(sets)):
            found = area = largest = 0
            for rank in range(1, top):
                found += ranked[rank - 1] in sets[name]
                area += found
                largest += min(rank, len(sets[name]))
            scores[i, j] = area / largest
    return scores


def cell_ids(n):
    return [f"c{i}" for i in range(n)]


@pytest.fixture
def open_store(write_store, load_datastore):
    """Returns a function that writes a store of RNA and ADT and opens it."""

    def _open(counts=COUNTS, genes=GENES, chunk_size=(10, 30), **kwargs):
        assays = {
            "RNA": (counts, [f"id{i}" for i in range(len(genes))], genes),
            "ADT": (counts[:, :3], genes[:3], genes[:3]),
        }
        path = write_store("s.zarr", cell_ids(len(counts)), assays, chunk_size)
        types = {"RNA": "RNA", "ADT": "ADT"}
        return load_datastore(path, default_assay="RNA", assay_types=types, **kwargs)

    return _open


def reopened(ds):
    return scarf.DataStore(str(ds.z.store.root), default_assay="RNA", nthreads=1)


def stored_files(ds):
    root = Path(ds.z.store.root)
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    "chunk_size, cells_per_table, nthreads",
    [((10, 30), 10**6, 1), ((7, 200), 14, 3), ((45, 11), 1, 2)],
)
def test_scores_follow_the_definition(
    open_store, monkeypatch, chunk_size, cells_per_table, nthreads
):
    monkeypatch.setattr(datastore, "SCORES_PER_TABLE", 3 * cells_per_table)
    compute, lengths = cytearc.regulons.compute_aucell, []

    def recorded(*args, **kwargs):
        assert kwargs["nthreads"] == nthreads
        scores = compute(*args, **kwargs)
        lengths.append(len(scores))
        return scores

    monkeypatch.setattr(cytearc.regulons, "compute_aucell", recorded)
    ds = open_store(chunk_size=chunk_size)
    ds.nthreads = nthreads
    # Cells that a filter left out are scored too
    ds.cells.update_key(np.arange(N_CELLS) > 4, "I")

    ds.add_gene_set_assay(gene_sets=table(SETS), assay_label="SETS")

    expected = defined(COUNTS, GENES, SETS)
    assert (expected > 0).any(axis=0).all() and (expected < 1).any(axis=0).all()
    np.testing.assert_allclose(ds.SETS.rawData.compute(), expected, atol=1e-6)
    assert ds.SETS.feats.fetch_all("names").tolist() == SCORED
    # A table holds as many whole chunks of cells as the limit allows, and at least one
    longest = max(chunk_size[0], cells_per_table // chunk_size[0] * chunk_size[0])
    starts = range(0, N_CELLS, longest)
    assert lengths == [min(longest, N_CELLS - x) for x in starts]


def test_only_valid_genes_are_ranked(open_store):
    ds = open_store()
    valid = np.random.default_rng(2).random(N_GENES) < 0.6
    ds.RNA.feats.update_key(valid, "I")

    ds.add_gene_set_assay(gene_sets=table(SETS), assay_label="SETS")

    genes = [x for x, keep in zip(GENES, valid) if keep]
    sets = {name: [x for x in members if x in genes] for name, members in SETS.items()}
    assert len(sets["small"]) < 5
    del sets["small"]
    np.testing.assert_allclose(
        ds.SETS.rawData.compute(), defined(COUNTS[:, valid], genes, sets), atol=1e-6
    )
    assert ds.SETS.feats.fetch_all("names").tolist() == ["large", "last"]


def test_equal_counts_are_ranked_in_one_order_for_all_cells(open_store, monkeypatch):
    # Two kinds of cells, whose genes have only two counts. One call scores 10 cells.
    monkeypatch.setattr(datastore, "SCORES_PER_TABLE", 1)
    kinds = np.random.default_rng(3).integers(1, 3, (2, N_GENES))
    ds = open_store(counts=np.tile(kinds, (20, 1)).astype(np.uint32))

    found = {}
    for seed in (1, 1, 2):
        ds.add_gene_set_assay(
            gene_sets=table(SETS), assay_label="SETS", random_seed=seed
        )
        scores = ds.SETS.rawData.compute()
        np.testing.assert_array_equal(scores, np.tile(scores[:2], (20, 1)))
        assert not np.array_equal(scores[0], scores[1])
        np.testing.assert_array_equal(scores, found.setdefault(seed, scores))
    assert not np.array_equal(found[1], found[2])


def test_genes_are_found_by_name(open_store):
    names = GENES.copy()
    # Two genes are named Gene60, and the name of one differs from Gene71 only in case
    names[61], names[70] = names[60], "GENE71"
    ds = open_store(genes=names)
    small = ["gene60", "GENE71", *(x.upper() for x in GENES[62:66])]

    ds.add_gene_set_assay(gene_sets=table(SETS | {"small": small}), assay_label="SETS")

    # gene60 has two genes to go to, and GENE71 has one of its own name
    kept = SETS | {"small": ["GENE71", *GENES[62:66]]}
    expected = defined(COUNTS, names, kept)
    np.testing.assert_allclose(ds.SETS.rawData.compute(), expected, atol=1e-6)


@pytest.mark.parametrize("min_targets, scored", [(6, 3), (7, 2), (21, 1)])
def test_small_sets_are_left_out(open_store, min_targets, scored):
    ds = open_store()

    ds.add_gene_set_assay(
        gene_sets=table(SETS), assay_label="SETS", min_targets=min_targets
    )

    kept = [x for x in SCORED if len(SETS[x]) >= min_targets]
    assert len(kept) == scored
    assert ds.SETS.feats.fetch_all("names").tolist() == kept


def test_the_store_tells_what_the_scores_were_made_from(open_store):
    ds = open_store()
    gene_sets = table(SETS).assign(weight=1.5).sample(frac=1, random_state=0)

    ds.add_gene_set_assay(
        gene_sets=gene_sets, assay_label="SETS", min_targets=7, random_seed=3
    )

    record = ds.zw["SETS/gene_sets"]
    for column in ("source", "target"):
        assert record[column][:].tolist() == gene_sets[column].tolist()
    assert dict(record.attrs) == {
        "from_assay": "RNA",
        "min_targets": 7,
        "n_up": 10,
        "random_seed": 3,
    }


@pytest.mark.parametrize("workspace", [None, "w"])
def test_an_assay_is_replaced_under_its_own_name(open_store, tmp_path, workspace):
    if workspace is None:
        ds = open_store()
    else:
        ds = store_with_workspace(tmp_path / "w.zarr", workspace)
    ds.RNA.sf = 500
    rna = ds.RNA
    ds.add_gene_set_assay(gene_sets=table(SETS), assay_label="SETS")
    # As results of the assay, such as markers, are
    ds.zw.create_group("SETS/markers")

    # Also in a later session, which knows the assay from the store only
    later = scarf.DataStore(
        str(ds.z.store.root), default_assay="RNA", nthreads=1, workspace=workspace
    )
    fewer = {"last": SETS["last"], "new": GENES[100:110]}
    for session in (ds, later):
        session.add_gene_set_assay(gene_sets=table(fewer), assay_label="SETS")

        scores = session.SETS.rawData.compute()
        np.testing.assert_allclose(scores, defined(COUNTS, GENES, fewer), atol=1e-6)
        np.testing.assert_allclose(
            session.cells.fetch_all("SETS_nCounts"), scores.sum(axis=1), rtol=1e-6
        )
        assert "markers" not in session.zw["SETS"]
        assert set(session.zw["SETS/gene_sets/source"][:]) == set(fewer)
    assert ds.RNA is rna and rna.sf == 500


def store_with_workspace(path, workspace):
    root = scarf.load_zarr(path, "w")
    cells = np.array(cell_ids(N_CELLS))
    scarf.writers.create_cell_data(root, workspace, cells, cells)
    stored = scarf.writers.create_zarr_count_assay(
        root, "RNA", workspace, (10, 30), N_CELLS, GENES, GENES
    )
    stored[:] = COUNTS
    return scarf.DataStore(
        str(path),
        nthreads=1,
        workspace=workspace,
        min_features_per_cell=0,
        min_cells_per_feature=0,
    )


@pytest.mark.parametrize("label", ["RNA", "ADT", "cellData"])
def test_the_name_of_something_else_is_refused(open_store, label):
    ds = open_store()
    before = stored_files(ds)

    with pytest.raises(ValueError, match=f"`{label}` already exists"):
        ds.add_gene_set_assay(gene_sets=table(SETS), assay_label=label)

    assert stored_files(ds) == before


def test_an_assay_is_not_made_from_itself(open_store):
    ds = open_store()
    ds.add_gene_set_assay(gene_sets=table(SETS), assay_label="SETS")
    before = stored_files(ds)

    with pytest.raises(ValueError, match="`SETS` already exists"):
        ds.add_gene_set_assay(
            from_assay="SETS",
            gene_sets=table({"all": SCORED}),
            assay_label="SETS",
            min_targets=1,
        )

    assert stored_files(ds) == before


def test_wrong_input_changes_nothing(open_store, subtests):
    ds = open_store()
    ds.add_gene_set_assay(gene_sets=table(SETS), assay_label="SETS")
    before = stored_files(ds)
    columns = "`source` and `target` for parameter `gene_sets`"
    cases = [
        (ValueError, {"gene_sets": None}, columns),
        (ValueError, {"gene_sets": SETS}, columns),
        (ValueError, {"gene_sets": table(SETS)[["target"]]}, columns),
        (ValueError, {"assay_label": None}, "parameter `assay_label`"),
        (ValueError, {"assay_label": "a/b"}, "`assay_label` must not hold a slash"),
        (ValueError, {"gene_sets": table({})}, "no targets"),
        (
            ValueError,
            {"gene_sets": table({"ids": ["id1", "id2", "id3"]})},
            "no targets",
        ),
        (ValueError, {"gene_sets": table({"few": GENES[:4]})}, "tmin=5"),
        (
            ValueError,
            {"gene_sets": table({"twice": [*GENES[:6], GENES[0]]})},
            "duplicate",
        ),
        (TypeError, {"min_targets": 2.5}, "`min_targets` must be an integer, not 2.5"),
        (
            ValueError,
            {"min_targets": np.int64(0)},
            "`min_targets` must be at least 1, not 0",
        ),
        (TypeError, {"random_seed": "1"}, "`random_seed` must be an integer, not '1'"),
        (ValueError, {"random_seed": -1}, "`random_seed` must be at least 0, not -1"),
    ]
    for error, changes, message in cases:
        with subtests.test(message), pytest.raises(error, match=message):
            ds.add_gene_set_assay(
                **{"gene_sets": table(SETS), "assay_label": "SETS"} | changes
            )

    assert stored_files(ds) == before


@pytest.mark.parametrize("stop_at", [0, 3, 5])
def test_an_interrupted_assay_does_not_count(open_store, monkeypatch, stop_at):
    """Stops at the first array of the new group, at the first array of its record, or after the first 20 cells."""
    monkeypatch.setattr(datastore, "SCORES_PER_TABLE", 3 * 20)
    steps = []

    def stopping(function):
        def step(*args, **kwargs):
            if len(steps) == stop_at:
                raise KeyboardInterrupt
            steps.append(function.__name__)
            return function(*args, **kwargs)

        return step

    ds = open_store()
    ds.add_gene_set_assay(gene_sets=table(SETS), assay_label="SETS")
    others = {x: GENES[i * 20 : i * 20 + 9] for i, x in enumerate("xyz")}
    with monkeypatch.context() as patch:
        # The arrays of the new assay, then those of its record
        for module in (scarf.writers, datastore):
            patch.setattr(
                module, "create_zarr_obj_array", stopping(module.create_zarr_obj_array)
            )
        compute, tables = cytearc.regulons.compute_aucell, []

        def second_table_stops(*args, **kwargs):
            if tables:
                raise KeyboardInterrupt
            tables.append(compute(*args, **kwargs))
            return tables[0]

        patch.setattr(cytearc.regulons, "compute_aucell", second_table_stops)
        with pytest.raises(KeyboardInterrupt):
            ds.add_gene_set_assay(gene_sets=table(others), assay_label="SETS")

    for session in (ds, reopened(ds)):
        assert session.assay_names == ["ADT", "RNA"]
        with pytest.raises(ValueError, match="SETS not found"):
            session.get_assay("SETS")

    session.add_gene_set_assay(gene_sets=table(SETS), assay_label="SETS")
    np.testing.assert_allclose(
        session.SETS.rawData.compute(), defined(COUNTS, GENES, SETS), atol=1e-6
    )
    assert reopened(ds).assay_names == ["ADT", "RNA", "SETS"]


def test_existing_methods_take_the_assay(open_store):
    """Each set is high in one group of cells, so it must be the first marker of that group."""
    groups = np.repeat(["a", "b", "c"], 15)
    counts = np.random.default_rng(4).integers(0, 9, (N_CELLS, N_GENES))
    for group, name in zip("abc", SCORED):
        members = [GENES.index(x) for x in SETS[name]]
        counts[np.ix_(groups == group, members)] += 50
    ds = open_store(counts=counts.astype(np.uint32))
    ds.cells.insert("group", groups)

    ds.add_gene_set_assay(gene_sets=table(SETS), assay_label="SETS")
    ds.run_marker_search(from_assay="SETS", group_key="group")

    markers = ds.get_markers(from_assay="SETS", group_key="group", min_score=0.5)
    assert dict(zip(markers["group_id"], markers["feature_name"])) == dict(
        zip("abc", SCORED)
    )
    values = ds.get_cell_vals("SETS", "I", "small")
    assert values[groups == "c"].min() > values[groups != "c"].max()
    ds.make_graph(from_assay="SETS", feat_key="I", k=3, dims=2, n_centroids=3)
    graph = ds.load_graph(
        from_assay="SETS", cell_key="I", feat_key="I", symmetric=True, upper_only=False
    ).tocoo()
    assert (groups[graph.row] == groups[graph.col]).all()
