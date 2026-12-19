"""How Scarf opens Zarr stores and writes arrays, attributes and members in them.

Scarf writes Zarr format 2 with Zarr 3. The expected metadata of arrays and
columns was read from the `.zarray` files that Scarf 0.36.0 wrote with Zarr
2.18.7 for the same calls, so that a store written now is the store that
releases on Zarr 2 wrote and read.
"""

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import zarr
from zarr.storage import LocalStore, MemoryStore

import scarf
from scarf.utils import (
    group_members,
    load_zarr,
    member_name,
    member_names,
    set_attrs,
)
from scarf.writers import (
    create_zarr_count_assay,
    create_zarr_dataset,
    create_zarr_obj_array,
)
from tests.recording_store import RecordingStore

# The compressor of every array that Scarf wrote with Zarr 2, as `.zarray` holds it.
BLOSC = {"blocksize": 0, "clevel": 5, "cname": "lz4", "id": "blosc", "shuffle": 2}


def zarray(path: Path) -> dict:
    return json.loads((path / ".zarray").read_text())


def expected_zarray(shape, chunks, dtype, fill_value) -> dict:
    """The `.zarray` that Scarf wrote with Zarr 2, and the separator that Zarr 3 adds."""
    return {
        "chunks": list(chunks),
        "compressor": BLOSC,
        "dimension_separator": ".",
        "dtype": dtype,
        "fill_value": fill_value,
        "filters": None,
        "order": "C",
        "shape": list(shape),
        "zarr_format": 2,
    }


@pytest.mark.parametrize(
    ("chunks", "dtype", "shape", "stored_chunks", "stored_dtype", "fill_value"),
    [
        ((2000, 1000), "uint32", (4500, 2500), (2000, 1000), "<u4", 0),
        ([10, 20], "float64", (50, 40), (10, 20), "<f8", 0.0),
        ((100, 100), "float64", (5, 4), (100, 100), "<f8", 0.0),
        # An axis that the chunks leave out is one chunk.
        ((1000,), "float64", (2500, 2), (1000, 2), "<f8", 0.0),
        ((1000,), "int64", (2500,), (1000,), "<i8", 0),
        ((1000,), bool, (2500,), (1000,), "|b1", False),
        ((1000,), "float64", (0, 3), (1000, 3), "<f8", 0.0),
        ((10,), "S4", (5,), (10,), "|S4", ""),
        # One number is the chunk size of every axis.
        (1000, "float32", (2500, 3), (1000, 1000), "<f4", 0.0),
        (1000, "float32", (2500, 3000), (1000, 1000), "<f4", 0.0),
        (np.int64(1000), "float32", (500, 3), (1000, 1000), "<f4", 0.0),
        (1000, "float64", (0, 3), (1000, 1000), "<f8", 0.0),
        # None and -1 stand for all of an axis.
        ((None, 2), "float64", (5, 4), (5, 2), "<f8", 0.0),
        ((50, -1), "uint32", (100, 400), (50, 400), "<u4", 0),
        ((-1,), "uint32", (100, 400), (100, 400), "<u4", 0),
        (-1, "uint32", (100, 400), (100, 400), "<u4", 0),
        (False, "float64", (3000, 2000), (3000, 2000), "<f8", 0.0),
        # Without chunks, Zarr chooses them.
        (None, "uint16", (7, 3), (7, 3), "<u2", 0),
        (None, "float64", (3000, 2000), (375, 250), "<f8", 0.0),
        (None, "float64", (100000,), (25000,), "<f8", 0.0),
        (None, "float64", (0, 3), (1, 3), "<f8", 0.0),
    ],
)
def test_arrays_are_written_as_scarf_wrote_them_with_zarr_2(
    tmp_path, chunks, dtype, shape, stored_chunks, stored_dtype, fill_value
):
    root = load_zarr(str(tmp_path / "s.zarr"), "w")

    array = create_zarr_dataset(root, "RNA/data", chunks, dtype, shape)

    assert zarray(tmp_path / "s.zarr" / "RNA" / "data") == expected_zarray(
        shape, stored_chunks, stored_dtype, fill_value
    )
    assert json.loads((tmp_path / "s.zarr" / ".zgroup").read_text()) == {
        "zarr_format": 2
    }
    assert json.loads((tmp_path / "s.zarr" / "RNA" / ".zgroup").read_text()) == {
        "zarr_format": 2
    }
    assert array.shape == shape


@pytest.mark.parametrize(
    ("values", "dtype", "chunk_size", "stored_chunks", "stored_dtype", "fill_value"),
    [
        (np.array(["a", "bcd", ""]), None, 100000, (100000,), "<U3", ""),
        (np.array(["a", "bcd", ""]), None, None, (3,), "<U3", ""),
        (np.array(["a", "bcd", ""]), None, False, (3,), "<U3", ""),
        (np.arange(25) * 1.5, np.float64, 10, (10,), "<f8", 0.0),
        (np.arange(6).reshape(3, 2), "i8", 100000, (100000, 2), "<i8", 0),
        (np.array([1.5, 2.5]), np.float64, 100000, (100000,), "<f8", 0.0),
        (np.array([True, False]), bool, 100000, (100000,), "|b1", False),
    ],
)
def test_columns_are_written_as_scarf_wrote_them_with_zarr_2(
    tmp_path, values, dtype, chunk_size, stored_chunks, stored_dtype, fill_value
):
    root = load_zarr(str(tmp_path / "s.zarr"), "w")

    create_zarr_obj_array(root, "column", values, dtype, chunk_size=chunk_size)

    found = zarray(tmp_path / "s.zarr" / "column")
    assert found == expected_zarray(
        values.shape, stored_chunks, stored_dtype, fill_value
    )
    assert zarr.open(str(tmp_path / "s.zarr"), mode="r")["column"][:].tolist() == (
        values.tolist()
    )


def test_a_chunk_is_at_least_one_element_long(tmp_path):
    # Zarr 2 stored chunks of 0, which Zarr 3 refuses.
    root = load_zarr(str(tmp_path / "s.zarr"), "w")

    create_zarr_dataset(root, "empty", (0,), "uint64", (0,))

    assert zarray(tmp_path / "s.zarr" / "empty")["chunks"] == [1]
    assert root["empty"][:].shape == (0,)


def test_a_column_is_written_one_chunk_at_a_time(tmp_path):
    store = RecordingStore()
    root = load_zarr(store, "w")
    values = np.arange(25) * 1.5

    create_zarr_obj_array(root, "column", values, np.float64, chunk_size=10)

    chunk_writes = [
        k for k in store.writes if k.startswith("column/") and "/." not in k
    ]
    assert sorted(chunk_writes) == ["column/0", "column/1", "column/2"]
    assert root["column"][:].tolist() == values.tolist()


@pytest.mark.parametrize("name", [3, np.int64(3), np.uint8(3), "3", np.str_("3")])
def test_an_integer_names_the_member_of_its_digits(tmp_path, name):
    root = load_zarr(str(tmp_path / "s.zarr"), "w")

    create_zarr_obj_array(root, name, np.arange(3), np.int64)

    assert member_name(name, "name") == "3"
    assert member_names(root) == ["3"]


@pytest.mark.parametrize(
    "name, stored",
    [("a/", "a"), ("/a", "a"), ("//a\\", "a"), ("a/b/", "a/b"), ("a b", "a b")],
)
def test_slashes_at_the_ends_are_no_part_of_a_name(tmp_path, name, stored):
    root = load_zarr(str(tmp_path / "s.zarr"), "w")

    root.create_group(name)

    assert member_name(name, "name") == stored
    # Zarr names the member the same
    assert member_names(root) == [stored.split("/")[0]] and stored in root


@pytest.mark.parametrize(
    "name", [None, True, np.bool_(True), 1.5, b"x", ("a", "b")], ids=repr
)
def test_a_name_of_another_type_is_refused(tmp_path, name):
    root = load_zarr(str(tmp_path / "s.zarr"), "w")

    with pytest.raises(TypeError, match="`name` must be text or an integer, not"):
        create_zarr_dataset(root, name, (10,), "float64", (10,))
    with pytest.raises(TypeError, match="`label` must be text or an integer, not"):
        member_name(name, "label")
    assert member_names(root) == []


# Names that Zarr reads as the group itself
NAMES_OF_THE_GROUP = ["", "/", "\\", "//", "/\\/"]


@pytest.mark.parametrize("name", NAMES_OF_THE_GROUP)
def test_a_name_of_the_group_itself_is_refused_and_the_group_kept(tmp_path, name):
    root = load_zarr(str(tmp_path / "s.zarr"), "w")
    cells = scarf.writers.create_cell_data(root, None, np.array(["c"]), np.array(["c"]))

    with pytest.raises(ValueError, match="`name` must be a name, not"):
        create_zarr_obj_array(cells, name, np.arange(1))
    with pytest.raises(ValueError, match="`assay_name` must be a name, not"):
        create_zarr_count_assay(root, name, None, (1, 1), 1, ["g"], ["g"])
    with pytest.raises(ValueError, match="`workspace` must be a name, not"):
        create_zarr_count_assay(root, "RNA", name, (1, 1), 1, ["g"], ["g"])
    with pytest.raises(ValueError, match="`workspace` must be a name, not"):
        scarf.writers.create_cell_data(root, name, np.array(["c"]), np.array(["c"]))

    assert member_names(root) == ["cellData"]
    assert member_names(cells) == ["I", "ids", "names"]


def test_an_array_is_written_only_in_a_zarr_format_2_group(tmp_path):
    root = zarr.open_group(str(tmp_path / "v3.zarr"), mode="w", zarr_format=3)

    with pytest.raises(
        ValueError, match="Zarr format 2, and the group / is Zarr format 3"
    ):
        create_zarr_dataset(root, "data", (10,), "float64", (10,))
    assert list(root.keys()) == []


def test_an_empty_column_needs_a_shape(tmp_path):
    root = load_zarr(str(tmp_path / "s.zarr"), "w")

    with pytest.raises(ValueError, match="needs `shape` when `data` is None"):
        create_zarr_obj_array(root, "column", None, "int64")
    create_zarr_obj_array(root, "column", None, "int64", chunk_size=4, shape=7)
    assert zarray(tmp_path / "s.zarr" / "column") == expected_zarray(
        (7,), (4,), "<i8", 0
    )


def test_more_chunk_axes_than_shape_axes_are_refused(tmp_path):
    root = load_zarr(str(tmp_path / "s.zarr"), "w")

    with pytest.raises(
        ValueError, match=r"chunks \(5, 5\) has more axes than shape \(10,\)"
    ):
        create_zarr_dataset(root, "data", (5, 5), "float64", 10)


# Opening stores


def test_each_mode_opens_or_creates_as_zarr_does(tmp_path):
    path = str(tmp_path / "s.zarr")
    with pytest.raises(FileNotFoundError, match="no Zarr group"):
        load_zarr(path, "r")
    with pytest.raises(FileNotFoundError, match="no Zarr group"):
        load_zarr(path, "r+")
    assert not Path(path).exists()

    created = load_zarr(path, "a")
    created.create_group("kept")
    assert member_names(load_zarr(path, "a")) == ["kept"]
    assert member_names(load_zarr(path, "r+")) == ["kept"]
    read_only = load_zarr(path, "r")
    assert read_only.read_only
    with pytest.raises(ValueError, match="read-only"):
        read_only.create_group("refused")
    with pytest.raises(FileExistsError):
        load_zarr(path, "w-")
    assert member_names(load_zarr(path, "w")) == []
    assert json.loads(Path(path, ".zgroup").read_text()) == {"zarr_format": 2}


@pytest.mark.parametrize("mode", ["w-", "a"])
def test_a_new_group_is_zarr_format_2(tmp_path, mode):
    load_zarr(str(tmp_path / "s.zarr"), mode)

    assert json.loads((tmp_path / "s.zarr" / ".zgroup").read_text()) == {
        "zarr_format": 2
    }
    assert not (tmp_path / "s.zarr" / "zarr.json").exists()


def test_a_group_is_created_beside_files(tmp_path):
    (tmp_path / "s.zarr").mkdir()
    (tmp_path / "s.zarr" / "index.json").write_text("mine")
    path = str(tmp_path / "s.zarr")

    with pytest.raises(FileExistsError):
        load_zarr(path, "w-")
    load_zarr(path, "a").create_group("new")

    assert (tmp_path / "s.zarr" / "index.json").read_text() == "mine"
    assert member_names(load_zarr(path, "r")) == ["new"]


@pytest.mark.parametrize("mode", ["r", "r+", "a"])
def test_a_group_of_another_format_is_refused_untouched(tmp_path, mode):
    path = tmp_path / "v3.zarr"
    zarr.open_group(str(path), mode="w", zarr_format=3)
    files = sorted(p.name for p in path.iterdir())

    with pytest.raises(ValueError, match="holds a Zarr format 3 group"):
        load_zarr(str(path), mode)
    assert sorted(p.name for p in path.iterdir()) == files


@pytest.mark.parametrize("mode", ["x", "rw", "W", ""])
def test_an_unknown_mode_is_refused(tmp_path, mode):
    with pytest.raises(ValueError, match=re.escape(f"not {mode!r}")):
        load_zarr(str(tmp_path / "s.zarr"), mode)
    assert not (tmp_path / "s.zarr").exists()


def test_modes_mean_the_same_for_a_store(tmp_path):
    store = MemoryStore()
    with pytest.raises(FileNotFoundError):
        load_zarr(store, "r")
    load_zarr(store, "a").create_group("kept")
    assert member_names(load_zarr(store, "r")) == ["kept"]
    # "w" replaces what a store holds, as it does at a path.
    assert member_names(load_zarr(store, "w")) == []

    local = LocalStore(str(tmp_path / "local.zarr"))
    load_zarr(local, "w").create_group("kept")
    assert member_names(load_zarr(str(tmp_path / "local.zarr"), "r")) == ["kept"]


def test_a_synchronizer_is_refused(tmp_path):
    with pytest.raises(ValueError, match="synchronizer must be None"):
        load_zarr(str(tmp_path / "s.zarr"), "w", synchronizer=object())
    with pytest.raises(ValueError, match="synchronizer must be None"):
        scarf.DataStore(str(tmp_path / "s.zarr"), synchronizer=object())
    assert not (tmp_path / "s.zarr").exists()


# Attributes


def test_numpy_values_are_stored_as_json_values(tmp_path):
    root = load_zarr(str(tmp_path / "s.zarr"), "w")

    set_attrs(
        root,
        {
            "count": np.int64(7),
            "small": np.int32(-2),
            "ratio": np.float32(0.5),
            "flag": np.bool_(True),
            "name": np.str_("RNA"),
            "vector": np.array([1, 2, 3], dtype=np.uint8),
            "matrix": np.array([[1.5, 2.0], [3.0, 4.5]]),
            "params": {"dims": np.int64(15), "keys": (np.str_("a"), "b"), "none": None},
        },
    )

    assert json.loads((tmp_path / "s.zarr" / ".zattrs").read_text()) == {
        "count": 7,
        "small": -2,
        "ratio": 0.5,
        "flag": True,
        "name": "RNA",
        "vector": [1, 2, 3],
        "matrix": [[1.5, 2.0], [3.0, 4.5]],
        "params": {"dims": 15, "keys": ["a", "b"], "none": None},
    }
    stored = json.loads((tmp_path / "s.zarr" / ".zattrs").read_text())
    assert type(stored["count"]) is int and type(stored["flag"]) is bool


@pytest.mark.parametrize(
    ("value", "named"),
    [
        (object(), "value of type object"),
        ({1, 2}, "value of type set"),
        ({"inner": object()}, "value of type object"),
        ([np.datetime64("2026-01-01")], "value of type date"),
        ({3: "key that is not text"}, "dict whose keys are not all text"),
    ],
)
def test_a_value_json_cannot_hold_is_refused_and_the_node_stays_writable(
    tmp_path, value, named
):
    root = load_zarr(str(tmp_path / "s.zarr"), "w")
    set_attrs(root, {"kept": 1})

    with pytest.raises(TypeError, match=f"'bad' holds a {named}"):
        set_attrs(root, {"bad": value, "other": 2})

    set_attrs(root, {"later": 3})
    assert dict(load_zarr(str(tmp_path / "s.zarr"), "r").attrs) == {
        "kept": 1,
        "later": 3,
    }


def test_attributes_stored_by_another_session_are_kept(tmp_path):
    path = str(tmp_path / "s.zarr")
    create_zarr_obj_array(load_zarr(path, "w"), "x", np.arange(3))
    first, second = load_zarr(path, "r+"), load_zarr(path, "r+")
    for a, b in ((first, second), (first["x"], second["x"])):
        set_attrs(a, {"shared": 1, "of_a": 1})
        set_attrs(b, {"shared": 2, "of_b": 2})
        # Zarr 2 gave the open group what it found on disk too.
        assert dict(b.attrs) == {"shared": 2, "of_a": 1, "of_b": 2}
        set_attrs(a, {"later": 3})

        expected = {"shared": 2, "of_a": 1, "of_b": 2, "later": 3}
        assert dict(a.attrs) == expected
        stored = json.loads((tmp_path / "s.zarr" / a.path / ".zattrs").read_text())
        assert stored == expected


def test_attributes_that_could_not_be_stored_are_not_shown(tmp_path):
    path = str(tmp_path / "s.zarr")
    set_attrs(load_zarr(path, "w"), {"kept": 1})
    root = load_zarr(path, "r")

    with pytest.raises(ValueError, match="read-only"):
        set_attrs(root, {"refused": 2})

    assert dict(root.attrs) == {"kept": 1}


# Members


class ReversedListingStore(RecordingStore):
    """A store that lists the members of a group in reverse order of name."""

    async def list_dir(self, prefix):
        names = [name async for name in super().list_dir(prefix)]
        for name in sorted(names, reverse=True):
            yield name

    def with_read_only(self, read_only=False):
        return ReversedListingStore(self._store.with_read_only(read_only))


def test_members_are_listed_sorted_whatever_order_the_store_lists(tmp_path):
    store = ReversedListingStore()
    root = load_zarr(store, "w")
    for name in ["b", "c", "a"]:
        root.create_group(name)
    create_zarr_obj_array(root, "d", np.arange(3))
    assert [name for name, _ in root.members()] == ["d", "c", "b", "a"]

    assert member_names(root) == ["a", "b", "c", "d"]
    assert [(name, type(node).__name__) for name, node in group_members(root)] == [
        ("a", "Group"),
        ("b", "Group"),
        ("c", "Group"),
        ("d", "Array"),
    ]


def test_files_beside_the_members_are_left_out(tmp_path, recwarn):
    root = load_zarr(str(tmp_path / "s.zarr"), "w")
    create_zarr_obj_array(root, "x", np.arange(3))
    root.create_group("sub")
    (tmp_path / "s.zarr" / ".DS_Store").write_text("x")
    (tmp_path / "s.zarr" / "notes.txt").write_text("x")
    (tmp_path / "s.zarr" / "folder").mkdir()

    assert member_names(root) == ["sub", "x"]
    assert [str(w.message) for w in recwarn] == []


@pytest.mark.parametrize(
    ("zarray", "reason"),
    [
        ('{"chunks": [3', "JSONDecodeError: Expecting"),
        ("", "JSONDecodeError: Expecting value"),
        # Zarr's own listing takes this one for a file that is no member.
        ('{"shape": [3], "zarr_format": 2}', "KeyError: 'dtype'"),
    ],
    ids=["cut", "empty", "without a dtype"],
)
def test_a_member_that_cannot_be_read_is_named(tmp_path, zarray, reason):
    root = load_zarr(str(tmp_path / "s.zarr"), "w")
    for name in ("a", "broken", "c"):
        create_zarr_obj_array(root, f"cellData/{name}", np.arange(3))
    (tmp_path / "s.zarr" / "cellData" / "broken" / ".zarray").write_text(zarray)

    with pytest.raises(ValueError) as error:
        group_members(root["cellData"])

    message = str(error.value)
    assert message.startswith(
        f"Cannot read 'broken' in file://{tmp_path}/s.zarr/cellData: {reason}"
    )
    assert "move the folder out of the store to open the rest" in message
    # What the message says to do works.
    (tmp_path / "s.zarr" / "cellData" / "broken").rename(tmp_path / "broken")
    assert member_names(root["cellData"]) == ["a", "c"]


def test_a_store_listed_in_reverse_gives_sorted_assays_columns_and_markers():
    store = ReversedListingStore()
    root = load_zarr(store, "w")
    ids = np.array([f"cell{i}" for i in range(30)])
    scarf.writers.create_cell_data(root, None, ids, ids)
    rng = np.random.default_rng(0)
    for name in ["RNA", "ADT"]:
        counts = scarf.writers.create_zarr_count_assay(
            root,
            name,
            None,
            (10, 4),
            30,
            [f"{name}{i}" for i in range(8)],
            [f"{name}{i}" for i in range(8)],
        )
        counts[:] = rng.integers(0, 5, size=(30, 8))
    for column in ["zeta", "alpha", "mid"]:
        create_zarr_obj_array(root["cellData"], column, np.arange(30))

    ds = scarf.DataStore(
        store,
        default_assay="RNA",
        nthreads=1,
        min_features_per_cell=0,
        min_cells_per_feature=0,
        assay_types={"ADT": "ADT"},
    )

    assert ds.assay_names == ["ADT", "RNA"]
    columns = ds.cells.columns
    assert columns[:3] == ["I", "ids", "names"]
    stored = [c for c in columns if c in ("zeta", "alpha", "mid")]
    assert stored == ["alpha", "mid", "zeta"]


def test_prenormed_batches_are_read_in_the_order_of_their_names():
    from scarf.markers import read_prenormed_batches

    store = ReversedListingStore()
    root = load_zarr(store, "w")
    for name in ["2", "10", "0", "1"]:
        create_zarr_obj_array(root, name, np.arange(5) * int(name), np.float64)

    batches = list(read_prenormed_batches(root, np.array([1, 3]), 3, "reading"))

    # Names sort as text, as Zarr 2 listed them: 0, 1, 10, 2
    assert [list(b.columns) for b in batches] == [[0, 1, 10], [2]]
    assert batches[0][10].tolist() == [10.0, 30.0]


def test_attributes_that_threads_store_are_all_kept(tmp_path, monkeypatch):
    group = load_zarr(tmp_path / "s.zarr", "w")
    set_attrs(group, {"first": 0})
    opened = zarr.open

    def slowly(*args, **kwargs):
        # The time between reading the attributes and writing them back
        node = opened(*args, **kwargs)
        time.sleep(0.005)
        return node

    monkeypatch.setattr(zarr, "open", slowly)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda i: set_attrs(group, {f"k{i}": i}), range(20)))

    expected = {"first": 0} | {f"k{i}": i for i in range(20)}
    assert dict(load_zarr(tmp_path / "s.zarr", "r").attrs) == expected
    assert dict(group.attrs) == expected


def test_percentages_that_threads_add_are_all_recorded(write_store, load_datastore):
    genes = [f"g{i}" for i in range(10)]
    counts = np.ones((20, 10), dtype=np.uint32)
    path = write_store(
        "s.zarr", [f"c{i}" for i in range(20)], {"RNA": (counts, genes, genes)}
    )
    ds = load_datastore(path, default_assay="RNA")

    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(
                lambda i: ds.RNA.add_percent_feature(f"g{i}$", f"RNA_p{i}"), range(10)
            )
        )

    recorded = load_datastore(path).RNA.attrs["percentFeatures"]
    assert {f"RNA_p{i}" for i in range(10)} <= set(recorded)
