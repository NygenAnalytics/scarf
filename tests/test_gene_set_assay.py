"""`DataStore.add_gene_set_assay`, against scores that are calculated here from the definition of AUCell."""

import shutil
import weakref
from pathlib import Path

import cytearc.regulons
import numpy as np
import pandas as pd
import pytest

import scarf
from scarf.assay import Assay
from scarf.datastore import base_datastore, datastore
from tests.test_interrupted_runs import Stops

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


def reopened(ds, **kwargs):
    path = str(ds.z.store.root)
    return scarf.DataStore(path, default_assay="RNA", nthreads=1, **kwargs)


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
    compute, lengths, tables = cytearc.regulons.compute_aucell, [], []

    def recorded(*args, **kwargs):
        assert kwargs["nthreads"] == nthreads
        # The former table is freed before the next one takes memory
        assert all(former() is None for former in tables)
        scores = compute(*args, **kwargs)
        lengths.append(len(scores))
        tables.append(weakref.ref(scores))
        return scores

    monkeypatch.setattr(cytearc.regulons, "compute_aucell", recorded)
    ds = open_store(chunk_size=chunk_size)
    ds.nthreads = nthreads
    # Cells that a filter left out are scored too, and stay left out
    selected = np.arange(N_CELLS) > 4
    ds.cells.update_key(selected, "I")

    ds.add_gene_set_assay(gene_sets=table(SETS), assay_label="SETS")

    expected = defined(COUNTS, GENES, SETS)
    assert (expected > 0).any(axis=0).all() and (expected < 1).any(axis=0).all()
    np.testing.assert_allclose(ds.SETS.rawData.compute(), expected, atol=1e-6)
    assert ds.SETS.feats.fetch_all("names").tolist() == SCORED
    assert ds.cells.fetch_all("I").tolist() == selected.tolist()
    assert ds.zw["SETS/counts"].chunks == chunk_size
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


def test_few_genes_are_scored_by_the_two_highest(open_store):
    """5% of 20 genes is one gene, and the area below its curve starts at the second."""
    counts = COUNTS[:, :20]
    ds = open_store(counts=counts, genes=GENES[:20])

    ds.add_gene_set_assay(gene_sets=table({"half": GENES[:10]}), assay_label="SETS")

    highest_is_in_set = counts.argmax(axis=1) < 10
    assert 0 < highest_is_in_set.sum() < N_CELLS
    scores = ds.SETS.rawData.compute()[:, 0]
    np.testing.assert_array_equal(scores, highest_is_in_set)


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
def test_small_sets_are_left_out(open_store, scarf_messages, min_targets, scored):
    ds = open_store()
    del scarf_messages[:]

    ds.add_gene_set_assay(
        gene_sets=table(SETS), assay_label="SETS", min_targets=min_targets
    )

    kept = [x for x in SCORED if len(SETS[x]) >= min_targets]
    assert len(kept) == scored
    assert ds.SETS.feats.fetch_all("names").tolist() == kept
    left_out = f"of the 3 gene sets have fewer than {min_targets} valid genes in RNA"
    assert scarf_messages == [f"{3 - scored} {left_out} and are left out"] * (
        scored < 3
    )


def test_the_genes_of_each_set_are_counted_as_they_are_scored(
    open_store, scarf_messages
):
    """Names in another case, names that two genes have, unknown names and repeated index labels, in random sets."""
    rng = np.random.default_rng(5)
    names = GENES.copy()
    # Gene1 and GENE1, and two genes with the name Gene3
    names[0], names[2] = "GENE1", "Gene3"
    ds = open_store(genes=names)
    pool = [*GENES[:9], *(x.upper() for x in GENES[:9]), *(f"no{i}" for i in range(18))]
    n_warned = 0
    for i in range(7):
        sets, found = {}, {}
        for j in range(4):
            chosen = rng.choice(pool, rng.integers(3, 16), replace=False).tolist()
            if j == 3:
                # Just half of these are in the assay
                chosen = [*GENES[10:14], *pool[-4:]]
            # Without two names of one gene, which are refused
            chosen = list({x.upper(): x for x in chosen}.values())
            sets[f"s{j}"] = [f" {x} " if rng.random() < 0.2 else x for x in chosen]
            hits = [
                [n for n in names if n == x]
                or [n for n in names if n.upper() == x.upper()]
                for x in chosen
            ]
            found[f"s{j}"] = sum(len(x) == 1 for x in hits)
        # Tables that are joined keep their index labels and their other columns
        halves = [{x: sets[x] for x in y} for y in (("s0", "s1"), ("s2", "s3"))]
        joined = pd.concat([table(halves[0]).assign(weight=1.0), table(halves[1])])
        kept = [x for x in sets if found[x] >= 3]
        few = [x for x in kept if 2 * found[x] < len(sets[x])]
        n_warned += len(few)
        del scarf_messages[:]
        arguments = {"gene_sets": joined, "assay_label": f"A{i}", "min_targets": 3}
        if not kept:
            with pytest.raises(
                ValueError, match="No gene set has 3 valid genes in RNA"
            ):
                ds.add_gene_set_assay(**arguments)
            continue
        ds.add_gene_set_assay(**arguments)
        assert getattr(ds, f"A{i}").feats.fetch_all("names").tolist() == kept
        told = [x for x in scarf_messages if "less than half of their genes" in x]
        assert len(told) == bool(few)
        for x in few:
            assert f"'{x}' ({found[x]} of {len(sets[x])})" in told[0]
        assert not few or told[0].startswith(f"{len(few)} of the 4 gene sets have")
    assert n_warned > 3


def test_messages_on_gene_names_come_once(open_store, monkeypatch, scarf_messages):
    """One call of CyteArc scores 10 of the 45 cells."""
    monkeypatch.setattr(datastore, "SCORES_PER_TABLE", 1)
    names = GENES.copy()
    names[61] = names[60]
    ds = open_store(genes=names)
    other_case = {"other": [x.lower() for x in GENES[100:120]]}
    del scarf_messages[:]

    ds.add_gene_set_assay(gene_sets=table(SETS | other_case), assay_label="SETS")

    # On a name that two genes have, and on names in another case
    for name in ("Gene60", "gene100"):
        assert len([x for x in scarf_messages if name in x]) == 1
    assert len(scarf_messages) == len(set(scarf_messages))


def test_the_store_tells_what_the_scores_were_made_from(open_store):
    ds = open_store()
    ds.set_default_assay("ADT")
    gene_sets = table(SETS).assign(weight=1.5).sample(frac=1, random_state=0)

    # NumPy integers are taken as integers
    ds.add_gene_set_assay(
        from_assay="RNA",
        gene_sets=gene_sets,
        assay_label="SETS",
        min_targets=np.int64(7),
        random_seed=np.int64(3),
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
        ({"gene_sets": None}, columns),
        ({"gene_sets": SETS}, columns),
        ({"gene_sets": table(SETS)[["target"]]}, columns),
        ({"assay_label": None}, "parameter `assay_label`"),
        ({"assay_label": "a/b"}, "`assay_label` must not hold a slash"),
        ({"gene_sets": table({})}, "No gene set has 5 valid genes in RNA"),
        (
            {"gene_sets": table({"ids": [f"id{i}" for i in range(9)]})},
            "`min_targets` allows. The sets have genes such as 'id0', .* RNA has 'Gene0'",
        ),
        ({"min_targets": 61}, "No gene set has 61 valid genes in RNA"),
        ({"gene_sets": table({"twice": [*GENES[:6], GENES[0]]})}, "duplicate"),
        ({"min_targets": 2.5}, "min_targets must be an integer of at least 1, got 2.5"),
        ({"min_targets": 0}, "min_targets must be an integer of at least 1, got 0"),
        ({"random_seed": "1"}, "random_seed must be an integer of at least 0, got '1'"),
        ({"random_seed": -1}, "random_seed must be an integer of at least 0, got -1"),
    ]
    for changes, message in cases:
        with subtests.test(message), pytest.raises(ValueError, match=message):
            ds.add_gene_set_assay(
                **{"gene_sets": table(SETS), "assay_label": "SETS"} | changes
            )

    assert stored_files(ds) == before


def test_a_read_only_store_is_refused_before_the_scoring(open_store, monkeypatch):
    ds = open_store()
    before = stored_files(ds)
    monkeypatch.setattr(cytearc.regulons, "compute_aucell", None)

    with pytest.raises(ValueError, match="open only for reading.*'r\\+'"):
        reopened(ds, zarr_mode="r").add_gene_set_assay(
            gene_sets=table(SETS), assay_label="SETS"
        )

    assert stored_files(ds) == before


@pytest.mark.parametrize("change", ["another assay", "reopened", "stopped"])
def test_scores_filter_neither_cells_nor_sets(open_store, monkeypatch, change):
    """The scores of the default assay are 0 for all sets in 10 cells, and one set has scores in 5 cells only."""
    rng = np.random.default_rng(6)
    counts = COUNTS.copy()
    # The highest genes of the first cells are in no set, and those of the last cells are the rare set
    counts[:10, 150:] += 1000
    counts[:, 145:150] = 0
    counts[40:, 145:150] = 1000
    sets = {f"s{i:02}": rng.choice(GENES[:145], 40, replace=False) for i in range(25)}
    sets["rare"] = GENES[145:150]
    ds = open_store(counts=counts)

    if change == "stopped":
        real = base_datastore.show_dask_progress

        def stopping(arrays, message, nthreads):
            if message.startswith("(SETS) Computing nCells"):
                raise KeyboardInterrupt
            return real(arrays, message, nthreads)

        monkeypatch.setattr(base_datastore, "show_dask_progress", stopping)
        with pytest.raises(KeyboardInterrupt):
            ds.add_gene_set_assay(gene_sets=table(sets), assay_label="SETS")
        monkeypatch.undo()
    else:
        ds.add_gene_set_assay(gene_sets=table(sets), assay_label="SETS")
    if change == "another assay":
        ds.set_default_assay("SETS")
        ds.add_gene_set_assay("RNA", table({"few": GENES[:5]}), "FEW")
    else:
        # With the filters that a store is opened with by default
        ds = scarf.DataStore(str(ds.z.store.root), default_assay="SETS", nthreads=1)

    n_sets = (ds.SETS.rawData.compute() > 0).sum(axis=1)
    assert (n_sets[:10] == 0).all() and 10 < np.median(n_sets)
    assert ds.cells.fetch_all("SETS_nFeatures").tolist() == n_sets.tolist()
    assert ds.SETS.feats.fetch_all("nCells")[0] == 5
    assert ds.cells.fetch_all("I").all()
    assert ds.SETS.feats.fetch_all("I").all()


def test_a_store_is_sound_after_each_step_of_a_replacement(
    open_store, tmp_path, monkeypatch
):
    """A killed process leaves the store as it is after one of its writes or deletions."""
    monkeypatch.setattr(datastore, "SCORES_PER_TABLE", 2 * 25)
    ds = open_store(chunk_size=(25, 200))
    # By the first of their sets
    sets = {x: {x: SETS[x], "last": SETS["last"]} for x in ("large", "small")}
    whole = {x: defined(COUNTS, GENES, sets[x]) for x in sets}
    ds.add_gene_set_assay(gene_sets=table(sets["large"]), assay_label="SETS")
    # Another result of the former assay
    ds.zw.create_group("SETS/markers/of_the_former_assay")

    with Stops(Path(ds.z.store.root), tmp_path, monkeypatch) as copies:
        ds.add_gene_set_assay(gene_sets=table(sets["small"]), assay_label="SETS")
    groups = [copy / "SETS" for copy in copies]
    marks = [
        x.read_bytes() if x.exists() else b"" for x in (g / ".zattrs" for g in groups)
    ]
    listed = []
    for i, (copy, group) in enumerate(zip(copies, groups)):
        # Where the mark of the assay changes, and some of the states between
        if i % 6 and marks[i] == marks[i - 1]:
            continue
        if [x.name for x in group.glob("*")] == [".zgroup"]:
            # Zarr writes the two files of a new group at the same time
            continue
        later = open_copy(copy)
        listed.append("SETS" in later.assay_names)
        if listed[-1]:
            made_from = later.zw["SETS/gene_sets/source"][:].tolist()[0]
            scores = later.SETS.rawData.compute()
            np.testing.assert_allclose(scores, whole[made_from], atol=1e-6)
        if len(listed) % 2:
            later.add_gene_set_assay(gene_sets=table(sets["small"]), assay_label="SETS")
            scores = later.SETS.rawData.compute()
            np.testing.assert_allclose(scores, whole["small"], atol=1e-6)
            assert not (group / "markers").exists()
    # The former scores, then none, then the new ones
    assert listed[0] and listed[-1] and listed.count(False) > 4


@pytest.mark.parametrize(
    "workspace, gone", [(None, "featureData"), ("w", ".zattrs"), ("w", ".zgroup")]
)
def test_a_half_deleted_assay_is_left_out_and_replaced(
    open_store, tmp_path, workspace, gone
):
    """The file system decides which part of the former assay goes first."""
    if workspace is None:
        ds = open_store()
    else:
        ds = store_with_workspace(tmp_path / "w.zarr", workspace)
    ds.add_gene_set_assay(gene_sets=table(SETS), assay_label="SETS")
    ds.zw.create_group("SETS/markers")
    scarf.utils.set_attrs(ds.zw, {"deleting": ["SETS"]})
    path = Path(ds.z.store.root)
    shutil.move(path / (workspace or "") / "SETS" / gone, tmp_path / "gone")

    later = open_copy(path, workspace)
    assert "SETS" not in later.assay_names
    later.add_gene_set_assay(gene_sets=table(SETS), assay_label="SETS")

    assert "SETS" in open_copy(path, workspace).assay_names
    np.testing.assert_allclose(
        later.SETS.rawData.compute(), defined(COUNTS, GENES, SETS), atol=1e-6
    )
    assert "markers" not in later.zw["SETS"]


def open_copy(path, workspace=None):
    return scarf.DataStore(
        str(path),
        nthreads=1,
        default_assay="RNA",
        workspace=workspace,
        min_features_per_cell=0,
        min_cells_per_feature=0,
    )


def test_an_assay_of_another_kind_survives_an_interrupted_deletion(open_store):
    """The store still tells that the former gene set assay is being deleted when the name goes to another assay."""
    ds = open_store()
    ds.add_gene_set_assay(gene_sets=table(SETS), assay_label="OTHER")
    ds.RNA.feats.insert("half", np.arange(N_GENES) % 2)
    ds.z.create_group("SETS/markers")
    scarf.utils.set_attrs(ds.z, {"deleting": ["SETS"]})
    # Its own metadata was deleted first
    shutil.move(Path(ds.z.store.root, "SETS/.zgroup"), Path(ds.z.store.root).parent)

    ds.add_grouped_assay(group_key="half", assay_label="SETS")
    grouped = ds.SETS.rawData.compute()
    # Finishes interrupted deletions too
    ds.add_gene_set_assay(gene_sets=table(SETS), assay_label="OTHER")

    later = reopened(ds)
    assert later.assay_names == ["ADT", "OTHER", "RNA", "SETS"]
    np.testing.assert_array_equal(later.SETS.rawData.compute(), grouped)
    assert "markers" not in later.zw["SETS"]
    with pytest.raises(ValueError, match="`SETS` already exists"):
        later.add_gene_set_assay(gene_sets=table(SETS), assay_label="SETS")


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
        # Neither the former scores nor zeros for the cells that were not scored yet
        with pytest.raises(AttributeError, match="SETS"):
            session.get_cell_vals("SETS", "I", "large")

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
    # The scores are used as they are, without a normalization, also later
    for session in (ds, reopened(ds)):
        assert type(session.SETS) is Assay
        np.testing.assert_array_equal(
            session.get_cell_vals("SETS", "I", "small"),
            session.zw["SETS/counts"][:, SCORED.index("small")],
        )
    ds.make_graph(from_assay="SETS", feat_key="I", k=3, dims=2, n_centroids=3)
    graph = ds.load_graph(
        from_assay="SETS", cell_key="I", feat_key="I", symmetric=True, upper_only=False
    ).tocoo()
    assert (groups[graph.row] == groups[graph.col]).all()
