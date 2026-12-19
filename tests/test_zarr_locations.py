"""Which place a location names: paths, addresses, mappers, zipped stores and Zarr stores.

Zarr 3 reads a path as an address, keeps a relative path relative, needs hard
links to add a file, and trusts consolidated metadata. Scarf opens every
location through `load_zarr`, which does none of that. The expected places and
values are those of Scarf 0.36.0 on Zarr 2, unless a test says otherwise.
"""

import asyncio
import errno
import os
import shutil
import zipfile
from pathlib import Path

import fsspec
import numpy as np
import pytest
import zarr
from fsspec.asyn import AsyncFileSystem, sync
from fsspec.implementations.local import LocalFileSystem
from fsspec.implementations.memory import MemoryFileSystem
from fsspec.spec import AbstractBufferedFile
from zarr.storage import FsspecStore, LocalStore, MemoryStore

import scarf
from scarf.utils import (
    load_zarr,
    location_in_use,
    member_names,
    set_attrs,
)
from scarf.writers import create_zarr_obj_array

N_CELLS = 24
GENES = [f"G{i}" for i in range(12)]
COUNTS = np.random.default_rng(0).poisson(3.0, size=(N_CELLS, 12)).astype(np.uint32)


@pytest.fixture
def store(write_store):
    cells = [f"cell{i}" for i in range(N_CELLS)]
    return write_store("s.zarr", cells, {"RNA": (COUNTS, GENES, GENES)})


def open_store(location, **kwargs):
    return scarf.DataStore(
        location, nthreads=1, min_features_per_cell=0, min_cells_per_feature=0, **kwargs
    )


def contents(folder):
    """The bytes of each file below `folder`."""
    return {p: p.read_bytes() for p in Path(folder).rglob("*") if p.is_file()}


LOCAL_LOCATIONS = {
    "text": str,
    "path": Path,
    "file address": lambda path: f"file://{path}",
    "local address": lambda path: f"local://{path}",
    "mapper": lambda path: fsspec.get_mapper(str(path)),
    "mapper of an address": lambda path: fsspec.get_mapper(f"file://{path}"),
    "Zarr store": lambda path: LocalStore(str(path)),
}


@pytest.mark.parametrize("kind", LOCAL_LOCATIONS)
def test_each_kind_of_local_location_is_the_same_folder(store, kind):
    location = LOCAL_LOCATIONS[kind](store)

    ds = open_store(location)
    ds.cells.insert("new", np.arange(N_CELLS))
    ds.cells.insert("new", np.arange(N_CELLS) + 5, overwrite=True)

    assert ds.z.store.root == store
    again = open_store(str(store))
    assert again.cells.fetch_all("new").tolist() == list(range(5, 5 + N_CELLS))
    np.testing.assert_array_equal(again.RNA.rawData.compute(), COUNTS)


@pytest.mark.parametrize("kind", LOCAL_LOCATIONS)
def test_a_store_is_created_at_each_kind_of_local_location(tmp_path, kind):
    path = tmp_path / "below" / "new.zarr"

    create_zarr_obj_array(
        load_zarr(LOCAL_LOCATIONS[kind](path), "w"), "x", np.arange(3), np.int64
    )

    assert (path / "x" / ".zarray").is_file()
    assert zarr.open(str(path), mode="r")["x"][:].tolist() == [0, 1, 2]


@pytest.mark.parametrize("kind", ["text", "path"])
@pytest.mark.parametrize("mark", ["#2", "?v=2", ";2", "%202", ":2", "::2", " 2"])
def test_characters_of_an_address_are_part_of_a_path(tmp_path, mark, kind):
    # What an address would leave of the path is the folder of another project.
    other = tmp_path / "project"
    other.mkdir()
    (other / "raw_counts.csv").write_text("irreplaceable")
    path = tmp_path / f"project{mark}" / f"cells{mark}.zarr"

    load_zarr(LOCAL_LOCATIONS[kind](path), "w").create_group("kept")

    assert (path / "kept" / ".zgroup").is_file()
    assert member_names(load_zarr(LOCAL_LOCATIONS[kind](path), "r")) == ["kept"]
    assert (other / "raw_counts.csv").read_text() == "irreplaceable"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["project", f"project{mark}"]


def test_a_path_object_is_never_an_address(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    load_zarr(Path("memory://m/a.zarr"), "w").create_group("kept")

    assert (tmp_path / "memory:" / "m" / "a.zarr" / "kept" / ".zgroup").is_file()


def test_a_store_stays_where_it_was_opened_when_the_directory_changes(
    store, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    ds = open_store("s.zarr")
    (tmp_path / "figures").mkdir()
    monkeypatch.chdir(tmp_path / "figures")

    np.testing.assert_array_equal(ds.RNA.rawData.compute(), COUNTS)
    ds.cells.insert("curated", np.arange(N_CELLS))

    assert list((tmp_path / "figures").iterdir()) == []
    again = open_store(str(store))
    assert again.cells.fetch_all("curated").tolist() == list(range(N_CELLS))


def test_empty_text_is_no_location(tmp_path, monkeypatch):
    # 0.36.0 took it for the working directory, and replaced what that held.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("kept")

    for mode in ("r", "r+", "a", "w", "w-"):
        with pytest.raises(ValueError, match="must not be empty text"):
            load_zarr("", mode)
    assert [p.name for p in tmp_path.iterdir()] == ["notes.txt"]


def test_a_read_only_store_stays_read_only(store):
    before = contents(store)

    with pytest.raises(ValueError, match="read-only"):
        load_zarr(LocalStore(str(store), read_only=True), "r+")
    with pytest.raises(ValueError, match="read-only"):
        load_zarr(LocalStore(str(store), read_only=True), "w")
    assert contents(store) == before


# Drives without hard links


def test_a_store_changes_on_a_drive_without_hard_links(store, monkeypatch):
    def refuse(*args, **kwargs):
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "link", refuse)
    ds = open_store(store)

    ds.cells.insert("note", np.arange(N_CELLS))
    ds.cells.insert("note", np.arange(N_CELLS) + 1, overwrite=True)
    ds.cells.update_key(np.arange(N_CELLS) % 2 == 0, "I")
    ds.make_graph(feat_key="I", k=4, dims=3, n_centroids=4)
    ds.set_default_assay("RNA")

    again = open_store(store)
    assert again.cells.fetch_all("note").tolist() == list(range(1, N_CELLS + 1))
    assert again.cells.fetch_all("I").tolist() == [True, False] * (N_CELLS // 2)
    assert again.load_graph(symmetric=False, upper_only=False).shape == (12, 12)


# Places that fsspec reaches


class NoNewFolders(MemoryFileSystem):
    """Files in memory that, as over SFTP, can only be written into a folder that exists."""

    protocol = "nonewfolders"
    store: dict = {}
    pseudo_dirs = [""]

    def pipe_file(self, path, value, *args, **kwargs):
        if not self.isdir(self._parent(path)):
            raise FileNotFoundError(path)
        return super().pipe_file(path, value, *args, **kwargs)


def test_files_get_the_folders_that_they_need():
    files = NoNewFolders()
    with pytest.raises(FileNotFoundError):
        files.pipe_file("/missing/file", b"")
    place = fsspec.FSMap("/s.zarr", files)

    create_zarr_obj_array(load_zarr(place, "w"), "deep/down/x", np.arange(3), np.int64)
    set_attrs(load_zarr(place, "r+")["deep/down/x"], {"note": 1})

    stored = load_zarr(place, "r")["deep/down/x"]
    assert stored[:].tolist() == [0, 1, 2] and stored.attrs["note"] == 1


@pytest.mark.parametrize("cache", ["simplecache", "filecache", "blockcache"])
def test_a_store_is_only_read_through_a_cache(store, cache):
    address = f"{cache}::file://{store}"
    # The first time it is opened, a store gets its statistics
    open_store(store)
    before = contents(store)

    for location in (address, fsspec.get_mapper(address)):
        for mode in ("r+", "a", "w", "w-"):
            with pytest.raises(ValueError, match="through a cache.*mode 'r'"):
                load_zarr(location, mode)
        # The other caches of fsspec sometimes fail when threads read through them
        if cache == "simplecache":
            ds = open_store(location, zarr_mode="r")
            np.testing.assert_array_equal(ds.RNA.rawData.compute(), COUNTS)

    assert contents(store) == before


class RemoteFiles(AsyncFileSystem):
    """Local files that are reached as s3fs reaches those on S3.

    Its connections belong to the event loop of fsspec, unless it is made for
    the loop of its caller with `asynchronous=True`.
    """

    protocol = "remote"
    files = LocalFileSystem()

    def _connect(self):
        if not self.asynchronous and asyncio.get_running_loop() is not self.loop:
            raise RuntimeError("The connection is attached to a different loop")

    async def _info(self, path, **_):
        self._connect()
        return self.files.info(self._strip_protocol(path))

    async def _ls(self, path, detail=True, **_):
        self._connect()
        return self.files.ls(self._strip_protocol(path), detail=detail)

    async def _cat_file(self, path, start=None, end=None, **_):
        self._connect()
        return self.files.cat_file(self._strip_protocol(path), start, end)

    async def _get_file(self, rpath, lpath, **_):
        self._connect()
        shutil.copyfile(self._strip_protocol(rpath), lpath)

    def _open(self, path, mode="rb", **kwargs):
        return RemoteFile(self, path, mode, **kwargs)


class RemoteFile(AbstractBufferedFile):
    def _fetch_range(self, start, end):
        return sync(self.fs.loop, self.fs._cat_file, self.path, start, end)


@pytest.fixture
def remote(store):
    """The address of the store on a file system that works as that of S3 does."""
    fsspec.register_implementation("remote", RemoteFiles, clobber=True)
    # The first time it is opened, a store gets its statistics
    open_store(store)
    return f"remote://{store}"


@pytest.mark.parametrize("cache", ["", "simplecache::", "filecache::", "blockcache::"])
def test_a_remote_store_is_read_directly_and_through_a_cache(remote, cache):
    address = f"{cache}{remote}"

    # One chunk at a time, because only `simplecache` is safe for threads
    with zarr.config.set({"async.concurrency": 1}):
        for location in (
            address,
            fsspec.get_mapper(address),
            FsspecStore.from_url(address),
        ):
            ds = open_store(location, zarr_mode="r")
            np.testing.assert_array_equal(ds.z["RNA/counts"][:], COUNTS)
            assert ds.cells.fetch_all("ids")[-1] == f"cell{N_CELLS - 1}"


def test_an_address_in_memory_holds_a_store():
    address = "memory://scarf-locations/a.zarr"
    with pytest.raises(FileNotFoundError, match="no Zarr group"):
        load_zarr(address, "r+")

    load_zarr(address, "w").create_group("kept")

    assert member_names(load_zarr(address, "r")) == ["kept"]
    assert member_names(load_zarr(fsspec.get_mapper(address), "r+")) == ["kept"]


# Zipped stores


@pytest.fixture
def zipped(store, tmp_path):
    path = tmp_path / "zipped.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for file in contents(store):
            archive.write(file, file.relative_to(store))
    return path


@pytest.mark.parametrize("kind", ["text", "path"])
def test_a_zipped_store_is_read_by_its_path(store, zipped, kind):
    open_store(store)  # stores what a first opening adds, which a zip cannot take
    zipped.unlink()
    shutil.make_archive(str(zipped.with_suffix("")), "zip", store)
    before = zipped.read_bytes()

    ds = open_store(LOCAL_LOCATIONS[kind](zipped), zarr_mode="r")

    np.testing.assert_array_equal(ds.RNA.rawData.compute(), COUNTS)
    np.testing.assert_array_equal(ds.cells.fetch_all("RNA_nCounts"), COUNTS.sum(axis=1))
    assert zipped.read_bytes() == before


@pytest.mark.parametrize("mode", ["r+", "a", "w-"])
def test_a_zipped_store_is_not_opened_for_changes(zipped, mode):
    before = zipped.read_bytes()

    with pytest.raises(ValueError, match="zipped store.*Unpack it to change it"):
        load_zarr(str(zipped), mode)
    assert zipped.read_bytes() == before


def test_a_zipped_store_is_written_anew(tmp_path):
    root = load_zarr(str(tmp_path / "new.zip"), "w")
    create_zarr_obj_array(root, "x", np.arange(3), np.int64)
    root.store.close()

    assert zipfile.is_zipfile(tmp_path / "new.zip")
    assert load_zarr(str(tmp_path / "new.zip"), "r")["x"][:].tolist() == [0, 1, 2]


# Consolidated metadata


def test_consolidated_metadata_is_not_used(store):
    ds = open_store(store)
    ds.cells.insert("batch", np.arange(N_CELLS))
    zarr.consolidate_metadata(str(store), zarr_format=2)
    consolidated = (store / ".zmetadata").read_bytes()
    # What the store got later is not in the consolidated metadata.
    ds.cells.insert("batch", np.arange(N_CELLS) + 0.5, overwrite=True)
    ds.cells.insert("later", np.arange(N_CELLS))

    again = open_store(store)
    again.cells.insert("note", np.array(["x"] * N_CELLS))
    again.mark_hvgs(top_n=4, min_cells=1, show_plot=False)
    set_attrs(again.z, {"session": 2})

    assert again.cells.fetch_all("batch")[:2].tolist() == [0.5, 1.5]
    assert {"batch", "later", "note"} <= set(again.cells.columns)
    assert again.cells.fetch_all("note").tolist() == ["x"] * N_CELLS
    # Other programs may read it, so it stays as it was.
    assert (store / ".zmetadata").read_bytes() == consolidated


# What is already at a location


@pytest.mark.parametrize("kind", LOCAL_LOCATIONS)
def test_existing_data_is_not_replaced_unasked(store, tmp_path, kind):
    rna = open_store(store).RNA
    subset = tmp_path / "subset.zarr"
    scarf.SubsetZarr(subset, assays=[rna], cell_idx=np.arange(6)).dump()
    open_store(subset).cells.insert("curated", np.arange(6))
    results = tmp_path / "results"
    results.mkdir()
    (results / "raw_counts.csv").write_text("irreplaceable")
    before = contents(subset)

    with pytest.raises(ValueError, match="already exists"):
        scarf.SubsetZarr(
            LOCAL_LOCATIONS[kind](subset), assays=[rna], cell_idx=np.arange(6)
        )
    with pytest.raises(ValueError, match="exists"):
        scarf.AssayMerge(
            zarr_path=LOCAL_LOCATIONS[kind](results),
            assays=[rna, rna],
            names=["a", "b"],
            merge_assay_name="RNA",
        )

    assert contents(subset) == before
    assert [p.name for p in results.iterdir()] == ["raw_counts.csv"]
    scarf.SubsetZarr(
        LOCAL_LOCATIONS[kind](subset),
        assays=[rna],
        cell_idx=np.arange(3),
        overwrite_existing_file=True,
    ).dump()
    assert open_store(subset).cells.N == 3


def test_data_in_a_zarr_store_is_not_replaced_unasked(store):
    rna = open_store(store).RNA
    memory = MemoryStore()
    assert not location_in_use(memory)
    load_zarr(memory, "w").create_group("curated")

    with pytest.raises(ValueError, match="already exists"):
        scarf.SubsetZarr(memory, assays=[rna], cell_idx=np.arange(6))
    assert member_names(load_zarr(memory, "r")) == ["curated"]


def test_a_store_without_cells_is_named_in_the_error(tmp_path):
    load_zarr(str(tmp_path / "empty.zarr"), "w").create_group("ws")

    with pytest.raises(KeyError, match=r"cellData not found .*empty\.zarr"):
        open_store(tmp_path / "empty.zarr")
    with pytest.raises(KeyError, match=r"cellData not found .*empty\.zarr/ws"):
        open_store(tmp_path / "empty.zarr", workspace="ws")


@pytest.mark.parametrize("writer", ["SubsetZarr", "AssayMerge"])
def test_files_at_an_address_are_not_replaced_unasked(store, writer):
    rna = open_store(store).RNA
    files = fsspec.filesystem("memory")
    address = f"memory://scarf-locations/{writer}"
    assert not location_in_use(address)
    names = [f"/scarf-locations/{writer}/{x}" for x in ("notes.txt", "raw/a.csv")]
    for name in names:
        files.pipe(name, b"irreplaceable")
    assert location_in_use(address)

    with pytest.raises(ValueError, match="exists"):
        if writer == "SubsetZarr":
            scarf.SubsetZarr(address, assays=[rna], cell_idx=np.arange(6))
        else:
            scarf.AssayMerge(
                zarr_path=address,
                assays=[rna, rna],
                names=["a", "b"],
                merge_assay_name="RNA",
            )

    assert [files.cat(x) for x in names] == [b"irreplaceable"] * 2
