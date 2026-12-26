"""`DataStore.add_receptors` and `get_receptors`, against labels derived by hand and those of scirpy on real cells."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import scarf
import scarf.receptors
from scarf.stored_results import find_result
from tests import receptor_files as files
from tests.test_interrupted_runs import Stops

DATA = Path(__file__).parent / "data" / "receptors"
REAL = [DATA / "pbmc10k_tcr_contigs.csv", DATA / "pbmc10k_bcr_contigs.csv"]
LABEL_COLUMNS = ["receptor_type", "receptor_subtype", "chain_pairing"]


@pytest.fixture
def open_store(write_store, load_datastore):
    """Returns a function that writes a store of the cells with these IDs, in this order, and opens it."""
    n_stores = 0

    def _open(ids=None, **kwargs):
        nonlocal n_stores
        n_stores += 1
        ids = files.cell_ids() if ids is None else list(ids)
        counts = (np.arange(3 * len(ids)).reshape(-1, 3) % 5 + 1).astype(np.uint32)
        assays = {"RNA": (counts, ["g0", "g1", "g2"], ["G0", "G1", "G2"])}
        path = write_store(f"s{n_stores}.zarr", ids, assays)
        return load_datastore(path, default_assay="RNA", **kwargs)

    return _open


@pytest.fixture
def contigs(tmp_path):
    """The hand-written contigs as Cell Ranger's CSV file and as an AIRR file."""
    rows = files.contig_rows()
    return {
        "csv": [files.write_cellranger(tmp_path / "contigs.csv", rows)],
        "airr": [files.write_airr(tmp_path / "contigs.tsv", rows)],
    }


def expected_labels(ids, position):
    return [files.LABELS[files.name_of(x)][position] for x in ids]


def stored_files(ds):
    root = Path(ds.z.store.root)
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("kind", ["csv", "airr"])
def test_each_cell_gets_the_labels_of_its_chains(open_store, contigs, kind):
    ds = open_store()

    ds.add_receptors(contigs[kind])

    ids = ds.cells.fetch_all("ids")
    for position, column in enumerate(LABEL_COLUMNS):
        assert ds.cells.fetch_all(column).tolist() == expected_labels(ids, position)
    # The table holds the same labels, by cell ID, and a store opened again finds the receptors
    table = scarf.DataStore(str(ds.z.store.root), nthreads=1).get_receptors()
    assert table.index.tolist() == ids.tolist()
    assert table["receptor_type"].astype(str).tolist() == expected_labels(ids, 0)


@pytest.mark.parametrize("kind", ["csv", "airr"])
def test_the_slots_hold_the_chains_ranked_by_umis(open_store, contigs, kind):
    ds = open_store()
    ds.add_receptors(contigs[kind])

    table = ds.get_receptors()

    for name, junctions in files.SLOT_JUNCTIONS.items():
        row = table.loc[files.BARCODES[name]]
        found = [
            row[f"{slot}_junction_aa"] for slot in ("VJ_1", "VJ_2", "VDJ_1", "VDJ_2")
        ]
        assert [None if pd.isna(x) else x for x in found] == [
            None if x is None else files.JUNCTIONS[x][0] for x in junctions
        ]
    # A cell without a chain has empty slots
    empty = table.loc[files.WITHOUT_CONTIGS]
    assert (
        empty[[f"{s}_junction" for s in ("VJ_1", "VJ_2", "VDJ_1", "VDJ_2")]]
        .isna()
        .all()
    )


def test_both_formats_give_the_same_chains(open_store, contigs):
    tables = {}
    for kind in ("csv", "airr"):
        ds = open_store()
        ds.add_receptors(contigs[kind])
        tables[kind] = ds.get_receptors()

    shared = [
        x
        for x in tables["csv"].columns
        if x in tables["airr"].columns
        and isinstance(tables["csv"][x].dtype, pd.CategoricalDtype)
    ]
    assert len(shared) >= 20
    for column in shared:
        a, b = (
            tables[k][column].astype(object).where(tables[k][column].notna(), None)
            for k in ("csv", "airr")
        )
        assert a.tolist() == b.tolist(), column


def test_real_cells_get_the_labels_that_scirpy_gives_them(open_store):
    expected = pd.read_csv(DATA / "pbmc10k_scirpy.csv", index_col="barcode")
    extra = ["AAAAAAAAAAAAAAAA-1", "CCCCCCCCCCCCCCCC-1"]
    ids = list(np.random.default_rng(5).permutation([*expected.index, *extra]))
    ds = open_store(ids)

    ds.add_receptors(REAL)

    found = ds.cells.to_pandas_dataframe(["ids", *LABEL_COLUMNS]).set_index("ids")
    for column in LABEL_COLUMNS:
        assert (
            found.loc[expected.index, column].tolist() == expected[column].tolist()
        ), column
    assert found.loc[extra, "receptor_type"].tolist() == ["no IR", "no IR"]
    assert set(expected["receptor_type"]) == {"TCR", "BCR", "ambiguous", "multichain"}


def test_get_receptors_returns_the_cells_of_a_key_as_categories_and_counts(
    open_store, contigs
):
    ds = open_store()
    ds.add_receptors(contigs["csv"])
    kept = np.isin(
        ds.cells.fetch_all("ids"), [files.BARCODES["two_betas"], files.WITHOUT_CONTIGS]
    )
    ds.cells.insert("kept", kept, overwrite=True)

    table = ds.get_receptors(cell_key="kept")

    assert table.index.tolist() == ds.cells.fetch("ids", key="kept").tolist()
    assert isinstance(table["VDJ_2_junction_aa"].dtype, pd.CategoricalDtype)
    # The categories of a field are the values that its slots hold, in code point order, shared by its four slots
    categories = table["VJ_1_junction_aa"].cat.categories
    assert list(categories) == sorted({x[0] for x in files.JUNCTIONS.values()})
    assert table["VDJ_2_junction_aa"].cat.categories.equals(categories)
    # Labels keep the order of their categories, which is not alphabetic
    assert list(table["receptor_type"].cat.categories)[:2] == ["TCR", "BCR"]
    two_betas = table.loc[files.BARCODES["two_betas"]]
    assert (two_betas["VDJ_1_umi_count"], two_betas["VDJ_2_umi_count"]) == (4, 1)
    assert pd.isna(two_betas["VJ_2_umi_count"])
    assert table["VDJ_1_umi_count"].dtype == "Int64"
    assert table.loc[
        [files.BARCODES["two_betas"], files.WITHOUT_CONTIGS], "n_vdj"
    ].tolist() == [2, 0]


@pytest.mark.parametrize(
    "form, options",
    [
        ("{}", {}),
        ("sample1__{}", {"barcode_prefix": "sample1__"}),
        ("{}_rep", {"barcode_suffix": "_rep"}),
        ("{}", {"barcode_pattern": r"^(?P<barcode>[ACGT]{16})"}),
    ],
)
def test_cells_are_found_by_their_prefix_suffix_or_pattern(
    open_store, contigs, form, options
):
    barcodes = files.cell_ids()
    if "barcode_pattern" in options:
        # Cell IDs without Cell Ranger's '-1'
        barcodes = [x[:-2] for x in barcodes]
    ds = open_store([form.format(x) for x in barcodes])

    ds.add_receptors(contigs["csv"], **options)

    ids = ds.cells.fetch_all("ids")
    named = [
        files.name_of(x if "barcode_pattern" not in options else f"{x}-1") for x in ids
    ]
    assert ds.cells.fetch_all("receptor_type").tolist() == [
        files.LABELS[x][0] for x in named
    ]


def test_the_files_of_each_sample_take_their_own_prefix(open_store, tmp_path):
    rows = files.contig_rows()
    first = files.write_cellranger(tmp_path / "first.csv", rows)
    # The second sample has the B cells only
    second = files.write_cellranger(
        tmp_path / "second.csv", [x for x in rows if x[2].startswith("IG")]
    )
    barcodes = files.cell_ids()
    ds = open_store([f"s1__{x}" for x in barcodes] + [f"s2__{x}" for x in barcodes])

    ds.add_receptors([first, second], barcode_prefix=["s1__", "s2__"])

    types = dict(zip(ds.cells.fetch_all("ids"), ds.cells.fetch_all("receptor_type")))
    for x in barcodes:
        assert types[f"s1__{x}"] == files.LABELS[files.name_of(x)][0]
        # The cell of a T and a B cell chain keeps its heavy chain alone
        expected = (
            "BCR" if files.name_of(x) in ("kappa", "lambda", "t_and_b") else "no IR"
        )
        assert types[f"s2__{x}"] == expected


def test_barcodes_that_name_no_cell_are_counted_in_a_warning(open_store, tmp_path):
    ds = open_store()
    path = files.write_cellranger(
        tmp_path / "contigs.csv", files.contig_rows(unmatched=True)
    )

    with pytest.warns(UserWarning, match=files.NO_CELL) as caught:
        ds.add_receptors([path])

    assert len(caught) == 1
    assert ds.cells.fetch_all("receptor_type").tolist() == expected_labels(
        ds.cells.fetch_all("ids"), 0
    )


@pytest.mark.parametrize("form", ["sample1__{}", "{}_rep"])
def test_files_whose_barcodes_name_no_cell_are_refused_with_examples(
    open_store, contigs, form
):
    ds = open_store([form.format(x) for x in files.cell_ids()])
    before = stored_files(ds)

    with (
        pytest.warns(UserWarning),
        pytest.raises(ValueError, match="No barcode of the files") as error,
    ):
        ds.add_receptors(contigs["csv"])

    # A barcode and a cell ID are shown, so that the prefix or suffix to give can be read off
    message = str(error.value)
    assert any(x in message for x in [*files.BARCODES.values(), files.NO_CELL])
    assert form.format(files.cell_ids()[0]) in message
    assert stored_files(ds) == before


def test_files_without_contigs_are_refused(open_store, tmp_path):
    empty = files.write_cellranger(tmp_path / "empty.csv", [])
    ds = open_store()
    before = stored_files(ds)

    with pytest.raises(ValueError, match="hold no contig"):
        ds.add_receptors([empty])

    assert stored_files(ds) == before


def test_files_that_give_no_cell_a_chain_are_refused(open_store, tmp_path):
    unproductive = files.write_cellranger(
        tmp_path / "unproductive.csv",
        files.contig_rows({"unproductive": files.CONTIGS["unproductive"]}),
    )
    ds = open_store()
    before = stored_files(ds)

    with pytest.raises(ValueError, match="No contig of the files counts as a chain"):
        ds.add_receptors([unproductive])
    assert stored_files(ds) == before
    ds.add_receptors([unproductive], productive_only=False)

    labels = dict(zip(ds.cells.fetch_all("ids"), ds.cells.fetch_all("chain_pairing")))
    assert labels[files.BARCODES["unproductive"]] == "orphan VDJ"


def test_wrong_files_are_refused_and_change_nothing(open_store, tmp_path, subtests):
    rows = files.contig_rows()
    good = files.write_cellranger(tmp_path / "good.csv", rows)
    table = pd.read_csv(good, dtype=str, keep_default_na=False)
    repeated = tmp_path / "repeated.csv"
    pd.concat([table, table.iloc[:1]]).to_csv(repeated, index=False)
    without = tmp_path / "without_productive.csv"
    table.drop(columns="productive").to_csv(without, index=False)
    other = tmp_path / "other.tsv"
    pd.DataFrame({"cell": ["a", "b"], "cluster": [1, 2]}).to_csv(
        other, sep="\t", index=False
    )
    cases = {
        "a contig ID repeats": ([repeated], ValueError, "repeats"),
        "a file is listed twice": ([good, good], ValueError, "twice"),
        "a needed column is missing": ([without], ValueError, "productive"),
        "a table is no contig file": ([other], ValueError, "neither"),
        "a file does not exist": (
            [tmp_path / "missing.csv"],
            FileNotFoundError,
            "missing.csv",
        ),
        "no path is given": (None, ValueError, "`paths`"),
    }
    ds = open_store()
    before = stored_files(ds)
    for case, (paths, error, message) in cases.items():
        with subtests.test(case):
            with pytest.raises(error, match=message):
                ds.add_receptors(paths)
            assert stored_files(ds) == before


def test_productive_only_decides_whether_unproductive_contigs_count(
    open_store, contigs
):
    ds = open_store()
    ds.add_receptors(contigs["csv"], productive_only=False)

    labels = dict(zip(ds.cells.fetch_all("ids"), ds.cells.fetch_all("chain_pairing")))

    assert labels[files.BARCODES["unproductive"]] == "orphan VDJ"
    assert labels[files.BARCODES["pair"]] == "single pair"


def test_a_second_import_needs_overwrite_and_drops_former_clonotypes(
    open_store, contigs, tmp_path
):
    ds = open_store()
    ds.add_receptors(contigs["csv"])
    ds.run_clonotypes()
    ds.run_clonotypes(label="cluster", metric="hamming", max_distance=1, sequence="aa")
    b_cells = [x for x in files.contig_rows() if x[2].startswith("IG")]
    second = files.write_cellranger(tmp_path / "b_cells.csv", b_cells)

    with pytest.raises(ValueError, match="contigs.csv. Pass the TCR and BCR files"):
        ds.add_receptors([second])
    assert "clonotype" in ds.cells.columns
    ds.add_receptors([second], overwrite=True)

    assert not {"clonotype", "clonotype_size", "cluster", "cluster_size"} & set(
        ds.cells.columns
    )
    types = dict(zip(ds.cells.fetch_all("ids"), ds.cells.fetch_all("receptor_type")))
    assert (
        types[files.BARCODES["kappa"]] == "BCR"
        and types[files.BARCODES["pair"]] == "no IR"
    )


def test_a_column_of_the_same_name_needs_overwrite(open_store, contigs):
    ds = open_store()
    ds.cells.insert("chain_pairing", np.repeat("mine", ds.cells.N), overwrite=True)

    with pytest.raises(ValueError, match="the cell columns chain_pairing"):
        ds.add_receptors(contigs["csv"])
    assert set(ds.cells.fetch_all("chain_pairing")) == {"mine"}
    ds.add_receptors(contigs["csv"], overwrite=True)

    assert "single pair" in ds.cells.fetch_all("chain_pairing")


def test_a_read_only_store_is_refused_before_the_files_are_read(
    open_store, contigs, monkeypatch
):
    ds = open_store()
    ds.add_receptors(contigs["csv"])
    expected = ds.get_receptors()
    read_only = scarf.DataStore(str(ds.z.store.root), nthreads=1, zarr_mode="r")
    before = stored_files(ds)
    monkeypatch.setattr("cytearc.readers.read_receptors", None)

    for call in (
        lambda: read_only.add_receptors(contigs["csv"], overwrite=True),
        lambda: read_only.run_clonotypes(),
    ):
        with pytest.raises(ValueError, match="open only for reading"):
            call()
    pd.testing.assert_frame_equal(read_only.get_receptors(), expected)
    assert stored_files(ds) == before


def test_receptors_of_other_cells_are_refused(open_store, contigs):
    ds = open_store()
    ds.add_receptors(contigs["csv"])
    ids = ds.cells.fetch_all("ids")
    # As a writer would leave a store whose cell table it replaced
    ds.cells.insert("ids", ids[::-1], overwrite=True, force=True)

    for call in (ds.get_receptors, ds.run_clonotypes):
        with pytest.raises(ValueError, match="other cells"):
            call()
    ds.add_receptors(contigs["csv"], overwrite=True)
    assert ds.get_receptors().index.tolist() == ids[::-1].tolist()


def test_a_store_without_receptors_says_so(open_store):
    ds = open_store()

    for call in (ds.get_receptors, ds.run_clonotypes):
        with pytest.raises(KeyError, match="add_receptors"):
            call()


@pytest.mark.slow
@pytest.mark.parametrize("attributes_first", [True, False])
def test_a_stopped_import_is_never_read_by_halves(
    open_store, contigs, tmp_path, monkeypatch, attributes_first
):
    ds = open_store()
    t_cells = files.write_cellranger(
        tmp_path / "t.csv", [x for x in files.contig_rows() if x[2].startswith("TR")]
    )
    ds.add_receptors([t_cells])
    ds.run_clonotypes()
    former = (ds.get_receptors(), ds.cells.to_pandas_dataframe(LABEL_COLUMNS))
    path = Path(ds.z.store.root)

    # A deletion that removes the files of the former receptors in either order
    with Stops(path, tmp_path / "stops", monkeypatch, attributes_first) as copies:
        ds.add_receptors(contigs["csv"], overwrite=True)
    new = (ds.get_receptors(), ds.cells.to_pandas_dataframe(LABEL_COLUMNS))
    assert len(copies) > 20

    seen = {"former": 0, "new": 0, "refused": 0}
    ids = ds.cells.fetch_all("ids")
    for n, copy in enumerate(copies):
        group = scarf.utils.load_zarr(str(copy), "r")
        try:
            stored = scarf.receptors.stored_receptors(group, ids)
        except (RuntimeError, KeyError):
            seen["refused"] += 1
        else:
            # The receptors are read whole, the former or the new ones
            table = scarf.receptors.receptor_table(stored, np.arange(len(ids)), ids)
            which = "former" if table.equals(former[0]) else "new"
            pd.testing.assert_frame_equal(
                table, (former if which == "former" else new)[0]
            )
            seen[which] += 1
            # A clonotype of the former receptors is never beside the new ones
            assert which == "former" or "clonotype" not in group["cellData"]
        if n % 10 == 0 or n == len(copies) - 1:
            # The next import repairs the store
            stopped = scarf.DataStore(str(copy), nthreads=1)
            stopped.add_receptors(contigs["csv"], overwrite=True)
            pd.testing.assert_frame_equal(stopped.get_receptors(), new[0])
            assert stopped.cells.to_pandas_dataframe(LABEL_COLUMNS).equals(new[1])
    assert all(seen.values()), seen


@pytest.mark.parametrize("workspace", [None, "w"])
def test_a_subset_keeps_the_receptors_of_its_cells(
    open_store, contigs, tmp_path, workspace
):
    ds = open_store()
    ds.add_receptors(contigs["csv"])
    ds.run_clonotypes()
    kept = np.isin(ds.cells.fetch_all("receptor_type"), ["TCR", "no IR"])
    kept[0] = True
    ds.cells.insert("kept", kept, overwrite=True)
    target = tmp_path / "subset.zarr"

    scarf.SubsetZarr(
        zarr_loc=str(target), assays=[ds.RNA], cell_key="kept", out_workspace=workspace
    ).dump()

    subset = scarf.DataStore(
        str(target),
        nthreads=1,
        workspace=workspace,
        min_features_per_cell=0,
        min_cells_per_feature=0,
    )
    expected = ds.get_receptors(cell_key="kept")
    pd.testing.assert_frame_equal(subset.get_receptors(), expected)
    assert (
        subset.cells.fetch_all("clonotype").tolist()
        == ds.cells.fetch("clonotype", key="kept").tolist()
    )
    # Clonotypes can be defined again from the copied receptors
    subset.run_clonotypes(label="again")
    assert "again_size" in subset.cells.columns


def test_a_subset_of_a_stopped_import_has_no_receptors(
    open_store, contigs, tmp_path, monkeypatch, scarf_warnings
):
    ds = open_store()
    with monkeypatch.context() as patch:
        calls = []

        def stopping(*args, **kwargs):
            if len(calls) == 3:
                raise KeyboardInterrupt
            calls.append(args[1])
            return scarf.writers.create_zarr_obj_array(*args, **kwargs)

        patch.setattr(scarf.receptors, "create_zarr_obj_array", stopping)
        with pytest.raises(KeyboardInterrupt):
            ds.add_receptors(contigs["csv"])
    target = tmp_path / "subset.zarr"

    scarf.SubsetZarr(zarr_loc=str(target), assays=[ds.RNA], cell_key="I").dump()

    assert any("not copied" in x for x in scarf_warnings)
    subset = scarf.DataStore(
        str(target), nthreads=1, min_features_per_cell=0, min_cells_per_feature=0
    )
    with pytest.raises(KeyError, match="add_receptors"):
        subset.get_receptors()


def test_the_store_tells_what_the_receptors_were_read_from(open_store, contigs):
    ds = open_store()

    ds.add_receptors(contigs["csv"], barcode_suffix=None, productive_only=False)

    made_from = ds.zw["receptors"].attrs["made_from"]
    assert made_from["productive_only"] is False
    assert len(made_from["files"]) == 1
    assert ds.zw["receptors"].attrs["paths"] == [str(contigs["csv"][0])]


@pytest.mark.parametrize("kind", ["csv", "airr", "real"])
def test_the_stored_table_is_the_one_that_cytearc_reads(open_store, contigs, kind):
    from cytearc.readers import read_receptors

    if kind == "real":
        expected_ids = pd.read_csv(
            DATA / "pbmc10k_scirpy.csv", index_col="barcode"
        ).index
        ds, paths = open_store(np.random.default_rng(6).permutation(expected_ids)), REAL
    else:
        ds, paths = open_store(), contigs[kind]
    ds.add_receptors(paths)

    ids = ds.cells.fetch_all("ids")
    expected = read_receptors(paths, ids).cells
    pd.testing.assert_frame_equal(ds.get_receptors(), expected, check_index_type=False)


def test_a_stopped_import_says_so_until_the_next_one(open_store, contigs, monkeypatch):
    ds = open_store()
    with monkeypatch.context() as patch:
        written = []

        def stopping(group, name, *args, **kwargs):
            if len(written) == 5:
                raise KeyboardInterrupt
            written.append(name)
            return scarf.writers.create_zarr_obj_array(group, name, *args, **kwargs)

        patch.setattr(scarf.receptors, "create_zarr_obj_array", stopping)
        with pytest.raises(KeyboardInterrupt):
            ds.add_receptors(contigs["csv"])

    for call in (ds.get_receptors, ds.run_clonotypes):
        with pytest.raises(RuntimeError, match="incomplete"):
            call()
    # The same call again finishes the import
    ds.add_receptors(contigs["csv"])
    assert ds.get_receptors().shape[0] == ds.cells.N


@pytest.mark.parametrize(
    "column, values, error, message",
    [
        # The slots of a field share one set of values in CyteArc's table
        (
            "VJ_2_junction",
            pd.Categorical(["CAVF", None], categories=["CAVF"]),
            ValueError,
            "different values",
        ),
        # Numbers other than flags and counts
        ("n_contigs", np.array([1.5, 2.0]), TypeError, "float64"),
        # Text that is not categorical
        (
            "receptor_type",
            pd.array(["TCR", "no IR"], dtype="string"),
            TypeError,
            "string",
        ),
    ],
)
def test_tables_unlike_cytearcs_are_refused(tmp_path, column, values, error, message):
    table = pd.DataFrame(
        {
            "receptor_type": pd.Categorical(["TCR", "no IR"]),
            "n_contigs": np.array([2, 0], dtype=np.int32),
            "VJ_1_junction": pd.Categorical(
                ["CAVF", None], categories=["CAVF", "CASF"]
            ),
            "VJ_2_junction": pd.Categorical([None, None], categories=["CAVF", "CASF"]),
        },
        index=["a", "b"],
    )
    table[column] = values
    group = scarf.utils.load_zarr(str(tmp_path / "s.zarr"), "w")

    with pytest.raises(error, match=message):
        scarf.receptors.write_receptors(group, table, {"cells": "x"}, {})

    assert find_result(group, scarf.receptors.GROUP) is None


def test_receptors_whose_deletion_stopped_are_refused(open_store, contigs):
    ds = open_store()
    ds.add_receptors(contigs["csv"])
    expected = ds.get_receptors()
    # As a replacement leaves them that stopped while it deleted them: noted in the workspace, an array gone and
    # the attributes, with `made_from`, still there
    scarf.utils.set_attrs(ds.zw, {"deleting": ["receptors"]})
    shutil.rmtree(Path(ds.z.store.root) / "receptors" / "junction_aa")
    assert "made_from" in ds.zw["receptors"].attrs

    for call in (ds.get_receptors, ds.run_clonotypes):
        with pytest.raises(RuntimeError, match="incomplete"):
            call()
    ds.add_receptors(contigs["csv"], overwrite=True)
    pd.testing.assert_frame_equal(ds.get_receptors(), expected)
    assert ds.zw.attrs["deleting"] == []
