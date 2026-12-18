"""Text columns whose values are all empty strings.

Releases up to 0.32.5 stored such a column, when its values came as Python
objects, in a zarr array of zero width (`<U0`). The write succeeded and zarr
could not read the array back. New columns are at least one character wide,
and a zero-width column of an older store reads as empty strings.
"""

import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import zarr

import scarf
from scarf import _zero_width_text
from scarf.metadata import MetaData
from scarf.utils import load_zarr, member_names
from scarf.writers import create_cell_data, create_zarr_obj_array

N_CELLS = 12
GENE_IDS = ["ENSG1", "ENSG2", "ENSG3", "ENSG4"]
GENE_NAMES = ["Actb", "Gapdh", "Lyz2", "Cd3e"]


def make_counts(seed):
    rng = np.random.default_rng(seed)
    return rng.poisson(2.0, size=(N_CELLS, len(GENE_IDS))).astype(np.uint32) + 1


def make_cell_table(tmp_path):
    root = load_zarr(str(tmp_path / "table.zarr"), "w")
    ids = np.array([f"cell{i}" for i in range(N_CELLS)])
    return MetaData(create_cell_data(root, None, ids, ids))


# The metadata that Zarr 2 wrote for a column of N_CELLS empty strings that
# 0.32.5 stored, as `create_zarr_obj_array` called it then.
ZERO_WIDTH_ZARRAY = {
    "chunks": [100000],
    "compressor": {
        "blocksize": 0,
        "clevel": 5,
        "cname": "lz4",
        "id": "blosc",
        "shuffle": 2,
    },
    "dtype": "<U0",
    "fill_value": "",
    "filters": None,
    "order": "C",
    "shape": [N_CELLS],
    "zarr_format": 2,
}


def add_zero_width_column(group, name):
    """Adds a column of empty strings the way 0.32.5 stored it, as `<U0`.

    Zarr 3 cannot create such an array, so its files are written directly: the
    metadata that Zarr 2 wrote, and a chunk, which the repair removes unread.
    """
    directory = Path(group.store.root, group.path, name)
    directory.mkdir()
    (directory / ".zarray").write_text(json.dumps(ZERO_WIDTH_ZARRAY, indent=4))
    (directory / "0").write_bytes(b"\x02\x01$\x04 a Blosc frame")
    return directory


@pytest.mark.parametrize(
    ("values", "dtype", "stored_dtype"),
    [
        (np.array(["", "", ""], dtype=object), object, "<U1"),
        (np.array(["", "", ""], dtype=object), None, "<U1"),
        (["", "", ""], None, "<U1"),
        (np.array(["", "", ""]), np.dtype("<U1"), "<U1"),
        (np.array(["", "a", ""], dtype=object), object, "<U1"),
        (np.array(["", "abc", ""], dtype=object), object, "<U3"),
        (np.array([7, 1234, 56], dtype=object), object, "<U4"),
        # h5py reads variable-length text as byte strings. Their stored width
        # is that of `str(b"")`, three characters, and never was zero.
        (np.array([b"", b"", b""], dtype=object), object, "<U3"),
        (np.array([b"", b"", b""]), np.dtype("S1"), "<U1"),
    ],
    ids=[
        "empty objects",
        "empty objects without a dtype",
        "empty list without a dtype",
        "empty fixed-width text",
        "objects up to one character",
        "objects up to three characters",
        "numbers as objects",
        "empty byte objects",
        "empty fixed-width bytes",
    ],
)
def test_text_is_stored_at_least_one_character_wide(
    tmp_path, values, dtype, stored_dtype
):
    path = str(tmp_path / "columns.zarr")

    create_zarr_obj_array(load_zarr(path, "w"), "note", values, dtype)

    stored = zarr.open(path, mode="r")["note"]
    assert stored.dtype == np.dtype(stored_dtype)
    expected = [v.decode() if isinstance(v, bytes) else str(v) for v in values]
    assert stored[:].tolist() == expected


def test_inserted_column_of_empty_strings_reads_back(tmp_path):
    cells = make_cell_table(tmp_path)

    cells.insert("note", np.array([""] * N_CELLS, dtype=object))

    assert cells.get_dtype("note") == np.dtype("<U1")
    assert cells.fetch_all("note").tolist() == [""] * N_CELLS
    reopened = zarr.open(str(tmp_path / "table.zarr"), mode="r")["cellData/note"]
    assert reopened[:].tolist() == [""] * N_CELLS


def test_zero_width_column_of_an_older_store_is_repaired_on_opening(
    tmp_path, scarf_warnings
):
    root = load_zarr(str(tmp_path / "table.zarr"), "w")
    ids = np.array([f"cell{i}" for i in range(N_CELLS)])
    group = create_cell_data(root, None, ids, ids)
    column = add_zero_width_column(group, "note")
    cells = MetaData(group)
    zattrs_before = (column.parent / "ids" / ".zarray").read_bytes()
    kept = np.arange(N_CELLS) % 3 == 0
    cells.update_key(kept, "I")
    ids = [f"cell{i}" for i in range(N_CELLS)]

    assert cells.fetch_all("note").tolist() == [""] * N_CELLS
    assert cells.fetch_all("note").dtype.kind == "U"
    assert cells.fetch("note").tolist() == [""] * 4
    frame = cells.to_pandas_dataframe(["ids", "note"])
    assert frame["note"].tolist() == [""] * N_CELLS
    assert frame["ids"].tolist() == ids
    assert cells.to_pandas_dataframe(["note"], key="I")["note"].tolist() == [""] * 4
    table = cells.to_polars_dataframe(["ids", "note"])
    assert table["note"].to_list() == [""] * N_CELLS
    assert table["ids"].to_list() == ids
    assert cells.head(2)["note"].tolist() == ["", ""]
    # Opening the table repaired the column, once, and said so.
    assert cells.get_dtype("note") == np.dtype("<U1")
    assert len(scarf_warnings) == 1
    assert "note" in scarf_warnings[0] and "cellData" in scarf_warnings[0]
    # Only the metadata changed, to `<U1` and "", and the chunk is gone.
    assert json.loads((column / ".zarray").read_text()) == {
        **ZERO_WIDTH_ZARRAY,
        "dtype": "<U1",
    }
    assert sorted(p.name for p in column.iterdir()) == [".zarray"]
    assert (column.parent / "ids" / ".zarray").read_bytes() == zattrs_before


def test_repaired_store_opens_without_a_second_repair(
    tmp_path, write_store, load_datastore, scarf_warnings
):
    path = write_store(
        "full.zarr",
        [f"cell{i}" for i in range(N_CELLS)],
        {"RNA": (make_counts(7), GENE_IDS, GENE_NAMES)},
    )
    add_zero_width_column(zarr.open(str(path), mode="r+")["cellData"], "note")

    first = load_datastore(path)
    repaired = {p: p.read_bytes() for p in Path(path).rglob("*") if p.is_file()}
    second = load_datastore(path)

    assert first.cells.fetch_all("note").tolist() == [""] * N_CELLS
    assert second.cells.fetch_all("note").tolist() == [""] * N_CELLS
    assert sum(w.startswith("Repaired") for w in scarf_warnings) == 1
    assert {p: p.read_bytes() for p in Path(path).rglob("*") if p.is_file()} == repaired


def test_read_only_store_with_a_zero_width_column_is_not_written(tmp_path, write_store):
    path = write_store(
        "full.zarr",
        [f"cell{i}" for i in range(N_CELLS)],
        {"RNA": (make_counts(8), GENE_IDS, GENE_NAMES)},
    )
    column = add_zero_width_column(zarr.open(str(path), mode="r+")["cellData"], "note")
    files = {p: p.read_bytes() for p in Path(path).rglob("*") if p.is_file()}

    with pytest.raises(ValueError, match=r"note .*mode 'r\+'"):
        scarf.DataStore(str(path), zarr_mode="r", nthreads=1)

    assert {p: p.read_bytes() for p in Path(path).rglob("*") if p.is_file()} == files
    assert json.loads((column / ".zarray").read_text())["dtype"] == "<U0"


def test_a_column_that_another_process_repaired_first_is_listed(tmp_path, monkeypatch):
    root = load_zarr(str(tmp_path / "table.zarr"), "w")
    ids = np.array([f"cell{i}" for i in range(N_CELLS)])
    group = create_cell_data(root, None, ids, ids)
    add_zero_width_column(group, "note")
    repair = _zero_width_text.repair_zero_width_text
    repaired = []

    def repair_after_another_process(group):
        repaired.append(repair(group))
        repaired.append(repair(group))
        return repaired[-1]

    monkeypatch.setattr(
        _zero_width_text, "repair_zero_width_text", repair_after_another_process
    )

    assert member_names(group) == ["I", "ids", "names", "note"]
    # The repair that this process tried found nothing left to repair.
    assert repaired == [["note"], []]


def test_a_repair_of_several_columns_leaves_no_error_behind(tmp_path, caplog):
    root = load_zarr(str(tmp_path / "table.zarr"), "w")
    ids = np.array([f"cell{i}" for i in range(N_CELLS)])
    group = create_cell_data(root, None, ids, ids)
    for name in ("note", "treatment", "comment"):
        add_zero_width_column(group, name)

    assert len(member_names(group)) == 6

    # asyncio logs an error that nobody looked at once its task is collected.
    gc.collect()
    assert [r.message for r in caplog.records if r.name == "asyncio"] == []


@pytest.mark.parametrize(
    "broken",
    [json.dumps({**ZERO_WIDTH_ZARRAY, "dtype": "<X9"}), "{not json"],
    ids=["unknown dtype", "invalid JSON"],
)
def test_other_broken_metadata_is_not_repaired(tmp_path, write_store, broken):
    path = write_store(
        "full.zarr",
        [f"cell{i}" for i in range(N_CELLS)],
        {"RNA": (make_counts(9), GENE_IDS, GENE_NAMES)},
    )
    cell_data = zarr.open(str(path), mode="r+")["cellData"]
    zero_width = add_zero_width_column(cell_data, "note")
    (add_zero_width_column(cell_data, "other") / ".zarray").write_text(broken)
    files = {p: p.read_bytes() for p in Path(path).rglob("*") if p.is_file()}

    with pytest.raises(ValueError) as from_scarf:
        scarf.DataStore(str(path), nthreads=1)

    # The zero-width column was repaired and the other one is named, with the
    # reason that Zarr gives.
    with pytest.raises(ValueError) as from_zarr:
        zarr.open(str(path), mode="r")["cellData/other"]
    assert "Cannot read 'other' in" in str(from_scarf.value)
    assert str(from_zarr.value) in str(from_scarf.value)
    assert json.loads((zero_width / ".zarray").read_text())["dtype"] == "<U1"
    changed = {p for p in files if not p.exists() or p.read_bytes() != files[p]}
    assert changed == {zero_width / ".zarray", zero_width / "0"}


def test_other_columns_read_as_they_are_stored(tmp_path):
    cells = make_cell_table(tmp_path)
    cells.insert("label", np.array(["a", "", "ccc"] * 4, dtype=object))
    cells.insert("score", np.arange(N_CELLS) / 4)

    assert cells.fetch_all("label").tolist() == ["a", "", "ccc"] * 4
    assert cells.fetch_all("label").dtype == np.dtype("<U3")
    assert cells.fetch_all("score").tolist() == [i / 4 for i in range(N_CELLS)]
    assert cells.fetch_all("I").dtype == np.dtype("bool")
    with pytest.raises(KeyError, match="missing"):
        cells.fetch_all("missing")


def test_stores_with_a_zero_width_column_merge(tmp_path, write_store, load_datastore):
    counts, datasets = {}, []
    for name, seed in [("a", 1), ("b", 2)]:
        counts[name] = make_counts(seed)
        path = write_store(
            f"{name}.zarr",
            [f"{name}{i}" for i in range(N_CELLS)],
            {"RNA": (counts[name], GENE_IDS, GENE_NAMES)},
        )
        add_zero_width_column(zarr.open(str(path), mode="r+")["cellData"], "note")
        datasets.append(load_datastore(path))
    merged_path = tmp_path / "merged.zarr"

    scarf.AssayMerge(
        zarr_path=str(merged_path),
        assays=[ds.RNA for ds in datasets],
        names=["a", "b"],
        merge_assay_name="RNA",
    ).dump(nthreads=1)

    merged = zarr.open(str(merged_path), mode="r")
    assert merged["cellData/orig_note"].dtype == np.dtype("<U1")
    assert merged["cellData/orig_note"][:].tolist() == [""] * (2 * N_CELLS)
    assert merged["RNA/featureData/ids"][:].tolist() == GENE_IDS
    rows = {
        cell_id: row
        for cell_id, row in zip(merged["cellData/ids"][:], merged["RNA/counts"][:])
    }
    for name in ["a", "b"]:
        for i in range(N_CELLS):
            assert rows[f"{name}__{name}{i}"].tolist() == counts[name][i].tolist()


def test_store_with_a_zero_width_column_can_be_subset(
    tmp_path, write_store, load_datastore
):
    x = make_counts(3)
    cell_ids = [f"cell{i}" for i in range(N_CELLS)]
    path = write_store("full.zarr", cell_ids, {"RNA": (x, GENE_IDS, GENE_NAMES)})
    add_zero_width_column(zarr.open(str(path), mode="r+")["cellData"], "note")
    ds = load_datastore(path)
    subset_path = tmp_path / "subset.zarr"

    scarf.SubsetZarr(
        zarr_loc=str(subset_path), assays=[ds.RNA], cell_idx=np.array([0, 3, 7])
    ).dump()

    subset = zarr.open(str(subset_path), mode="r")
    assert subset["cellData/note"].dtype == np.dtype("<U1")
    assert subset["cellData/note"][:].tolist() == ["", "", ""]
    assert subset["cellData/ids"][:].tolist() == ["cell0", "cell3", "cell7"]
    np.testing.assert_array_equal(subset["RNA/counts"][:], x[[0, 3, 7]])


def test_feature_names_that_are_all_empty_can_be_read(tmp_path, load_datastore):
    x = make_counts(4)
    path = tmp_path / "unnamed.zarr"

    scarf.SparseToZarr(
        sp.csr_matrix(x),
        zarr_loc=str(path),
        cell_ids=[f"cell{i}" for i in range(N_CELLS)],
        feature_ids=GENE_IDS,
        feature_names=[""] * len(GENE_IDS),
        chunk_size=(5, 4),
    ).dump()

    assert zarr.open(str(path), mode="r")["RNA/featureData/names"].dtype == "<U1"
    ds = load_datastore(path)
    assert ds.RNA.feats.fetch_all("names").tolist() == [""] * len(GENE_IDS)
    np.testing.assert_array_equal(ds.cells.fetch_all("RNA_nCounts"), x.sum(axis=1))


def test_h5ad_byte_strings_that_are_all_empty_import_as_before(
    write_h5ad, import_h5ad, load_datastore
):
    """h5py reads this column as byte strings, which 0.32.5 stores as `<U3`."""
    x = sp.csr_matrix(make_counts(5).astype(np.float32))
    obs = pd.DataFrame(
        {"note": [""] * N_CELLS}, index=[f"cell{i}" for i in range(N_CELLS)]
    )
    path = write_h5ad(x, obs=obs, convert_strings_to_categoricals=False)

    store = import_h5ad(path)

    assert store["cellData/note"].dtype == np.dtype("<U3")
    assert store["cellData/note"][:].tolist() == [""] * N_CELLS
    ds = load_datastore(str(store.store.root))
    assert ds.cells.fetch_all("note").tolist() == [""] * N_CELLS


def test_h5ad_categorical_of_empty_strings_imports(write_h5ad, import_h5ad):
    x = sp.csr_matrix(make_counts(6).astype(np.float32))
    obs = pd.DataFrame(
        {"note": pd.Categorical([""] * N_CELLS)},
        index=[f"cell{i}" for i in range(N_CELLS)],
    )
    path = write_h5ad(x, obs=obs)

    store = import_h5ad(path)

    assert store["cellData/note"].dtype == np.dtype("<U1")
    assert store["cellData/note"][:].tolist() == [""] * N_CELLS


def test_a_long_text_column_is_written_without_a_copy():
    """Writing a text column holds it once: a copy of millions of labels doubles the memory."""
    import tracemalloc

    from scarf.writers import create_zarr_obj_array

    values = np.full(400_000, "x" * 50)
    group = load_zarr(zarr.storage.MemoryStore(), "w")
    tracemalloc.start()
    try:
        create_zarr_obj_array(group, "label", values, values.dtype)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # A copy alone would take values.nbytes (76 MiB); one chunk of 100,000
    # values takes a quarter of it.
    assert peak < values.nbytes / 2
    assert group["label"][:].tolist() == values.tolist()


def test_broken_metadata_of_a_store_without_zero_width_columns_changes_nothing(
    write_store,
):
    path = write_store(
        "full.zarr",
        [f"cell{i}" for i in range(N_CELLS)],
        {"RNA": (make_counts(10), GENE_IDS, GENE_NAMES)},
    )
    column = Path(path, "cellData", "broken")
    column.mkdir()
    (column / ".zarray").write_text(json.dumps({**ZERO_WIDTH_ZARRAY, "dtype": "<X9"}))
    files = {p: p.read_bytes() for p in Path(path).rglob("*") if p.is_file()}

    with pytest.raises(ValueError, match="Cannot read 'broken' in .*<X9"):
        scarf.DataStore(str(path), nthreads=1)

    assert {p: p.read_bytes() for p in Path(path).rglob("*") if p.is_file()} == files
