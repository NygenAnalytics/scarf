"""Where a writer puts its dataset, and what it leaves as it was.

A path or an address is a place, which a writer empties or refuses. A store
object, such as a mapper of fsspec, is a store that the caller has opened: a
writer adds its dataset and changes nothing else, whether that is another
dataset or a file of the caller. The expected behaviour is that of Scarf
0.36.0 on Zarr 2, unless a test says otherwise.
"""

import fsspec
import numpy as np
import pytest
import zarr
from scipy.sparse import csr_matrix
from zarr.core.buffer.cpu import Buffer
from zarr.core.sync import sync
from zarr.storage import LocalStore, MemoryStore

import scarf
from scarf.utils import load_zarr
from tests.test_import_batches import write_10x_h5, write_loom, write_nabo_h5
from tests.test_seurat_import import (
    CELLS,
    COUNTS,
    GENES,
    _Wire,
    rna_and_adt_object,
    rna_assay,
    seurat_object,
    write_rds,
)

N_CELLS = len(CELLS)


# Store objects, and the files in them as a caller sees them


class FilesInMemory:
    """The files of a `MemoryStore`, read and written as those of a mapper are."""

    def __init__(self, store):
        self.store = store

    def __setitem__(self, name, content):
        sync(self.store.set(name, Buffer.from_bytes(content)))

    def __iter__(self):
        return iter(list(self.store._store_dict))

    def __getitem__(self, name):
        return self.store._store_dict[name].to_bytes()


class Place:
    """One location: `store()` is a new store object for it, and `files` maps names to bytes."""

    def __init__(self, kind, path):
        self.name = str(path)
        if kind == "MemoryStore":
            memory = MemoryStore()
            self.store, self.files = lambda: memory, FilesInMemory(memory)
            self.name = str(memory)
            return
        address = f"memory://{path}" if kind == "mapper in memory" else str(path)
        self.files = fsspec.get_mapper(address)
        self.store = {
            "mapper": lambda: fsspec.get_mapper(address),
            "mapper in memory": lambda: fsspec.get_mapper(address),
            "LocalStore": lambda: LocalStore(address),
        }[kind]

    def content(self):
        return {name: self.files[name] for name in self.files}

    def kept(self, before):
        """Returns whether everything in `before` is there with the same bytes."""
        now = self.content()
        return all(now.get(name) == content for name, content in before.items())


KINDS = ["mapper", "mapper in memory", "LocalStore", "MemoryStore"]


@pytest.fixture(params=KINDS)
def place(request, tmp_path):
    return Place(request.param, tmp_path / "shared.zarr")


@pytest.fixture(
    params=[("mapper", None), *((kind, "datasets/new") for kind in KINDS)], ids=str
)
def destination(request, tmp_path):
    """A location and the workspace that gets the new dataset."""
    kind, workspace = request.param
    return Place(kind, tmp_path / "shared.zarr"), workspace


@pytest.fixture
def folder(tmp_path):
    """A folder that is written through mappers, as most callers have it."""
    return Place("mapper", tmp_path / "shared.zarr")


# One import of the same counts for each importer


def import_10x(tmp_path, store, workspace):
    write_10x_h5(tmp_path / "in.h5", COUNTS)
    reader = scarf.CrH5Reader(str(tmp_path / "in.h5"))
    try:
        scarf.CrToZarr(reader, store, chunk_size=(4, 3), workspace=workspace).dump()
    finally:
        reader.close()


def import_h5ad(tmp_path, store, workspace):
    import anndata

    anndata.AnnData(X=csr_matrix(COUNTS.astype(np.float32))).write_h5ad(
        tmp_path / "in.h5ad"
    )
    reader = scarf.H5adReader(str(tmp_path / "in.h5ad"))
    try:
        scarf.H5adToZarr(reader, store, workspace=workspace, chunk_size=(4, 3)).dump()
    finally:
        reader.h5.close()


def import_seurat(tmp_path, store, workspace):
    wire = _Wire()
    path = write_rds(tmp_path / "in.rds", seurat_object(wire, {"RNA": rna_assay(wire)}))
    scarf.SeuratToZarr(
        scarf.SeuratReader(path), store, workspace=workspace, chunk_size=(4, 3)
    ).dump()


def import_nabo(tmp_path, store, workspace):
    write_nabo_h5(tmp_path / "nabo.h5", COUNTS)
    reader = scarf.NaboH5Reader(str(tmp_path / "nabo.h5"))
    try:
        scarf.NaboH5ToZarr(reader, store, workspace=workspace, chunk_size=(4, 3)).dump()
    finally:
        reader.h5.close()


def import_loom(tmp_path, store, workspace):
    write_loom(tmp_path / "in.loom", COUNTS)
    reader = scarf.LoomReader(
        str(tmp_path / "in.loom"),
        cell_names_key="obs_names",
        feature_names_key="var_names",
    )
    try:
        scarf.LoomToZarr(reader, store, workspace=workspace, chunk_size=(4, 3)).dump()
    finally:
        reader.h5.close()


def import_sparse(tmp_path, store, workspace, counts=COUNTS, assay="RNA", ids=None):
    scarf.SparseToZarr(
        csr_matrix(counts),
        store,
        cell_ids=[f"cell{i}" for i in range(len(counts))],
        feature_ids=ids or [f"gene{i}" for i in range(counts.shape[1])],
        assay_name=assay,
        workspace=workspace,
        chunk_size=(4, 3),
    ).dump()


def import_csv(tmp_path, store, workspace):
    lines = [",".join(["", *GENES])]
    lines += [",".join([c, *map(str, row)]) for c, row in zip(CELLS, COUNTS)]
    (tmp_path / "in.csv").write_text("\n".join(lines) + "\n")
    reader = scarf.CSVReader(str(tmp_path / "in.csv"), id_column=0)
    scarf.CSVtoZarr(
        reader, store, assay_name="RNA", workspace=workspace, chunk_size=(4, 3)
    ).dump()


IMPORTERS = {
    "CrToZarr": import_10x,
    "H5adToZarr": import_h5ad,
    "SeuratToZarr": import_seurat,
    "NaboH5ToZarr": import_nabo,
    "LoomToZarr": import_loom,
    "SparseToZarr": import_sparse,
    "CSVtoZarr": import_csv,
}


@pytest.fixture(params=IMPORTERS)
def run_import(request, tmp_path):
    return lambda store, workspace: IMPORTERS[request.param](tmp_path, store, workspace)


def put_files(place, workspace):
    """Puts files of the caller beside the dataset-to-be and into its folders."""
    inside = "" if workspace is None else f"{workspace}/"
    for name in (
        "index.json",
        "other/vectors/1",
        f"{inside}analyses/vectors/RNA/1",
        f"{inside}cellData/notes.txt",
        f"{inside}RNA/notes.txt",
        "matrices/RNA/notes.txt",
    ):
        place.files[name] = f"mine: {name}".encode()


def counts_of(place, workspace, assay="RNA"):
    folder = assay if workspace is None else f"matrices/{assay}"
    return load_zarr(place.store(), "r")[f"{folder}/counts"][:]


def open_store(place, workspace=None, **options):
    return scarf.DataStore(
        place.store(),
        workspace=workspace,
        nthreads=1,
        min_features_per_cell=0,
        min_cells_per_feature=0,
        **{"default_assay": "RNA", **options},
    )


# Importers


def assert_import_adds_its_dataset_once(place, workspace, run_import):
    # No group is there yet, only files
    put_files(place, workspace)
    before = place.content()

    run_import(place.store(), workspace)

    assert place.kept(before)
    np.testing.assert_array_equal(counts_of(place, workspace), COUNTS)
    assert open_store(place, workspace).cells.N == N_CELLS

    before = place.content()
    with pytest.raises(zarr.errors.ContainsGroupError) as error:
        run_import(place.store(), workspace)
    assert place.content() == before
    assert place.name in str(error.value)
    assert "object at 0x" not in str(error.value)
    assert "overwrit" not in str(error.value)


@pytest.mark.parametrize("workspace", [None, "datasets/new"])
def test_each_importer_adds_its_dataset_to_a_store_once(folder, run_import, workspace):
    assert_import_adds_its_dataset_once(folder, workspace, run_import)


def test_an_import_adds_its_dataset_to_each_kind_of_store_once(tmp_path, destination):
    place, workspace = destination
    assert_import_adds_its_dataset_once(
        place, workspace, lambda store, name: import_sparse(tmp_path, store, name)
    )


def test_datasets_of_one_store_stay_as_they_are(tmp_path, folder, run_import):
    # One without a workspace, and two whose counts have other names
    import_sparse(tmp_path, folder.store(), None, COUNTS[:3])
    import_sparse(tmp_path, folder.store(), "datasets/a", COUNTS[:4], assay="ADT")
    import_sparse(tmp_path, folder.store(), "b", COUNTS[:5], assay="HTO")
    before = folder.content()

    run_import(folder.store(), "datasets/new")

    assert folder.kept(before)
    np.testing.assert_array_equal(counts_of(folder, "datasets/new"), COUNTS)


@pytest.mark.parametrize("other", ["w", "datasets/w", "datasets/new/w"])
def test_an_import_does_not_replace_the_counts_of_another_workspace(
    tmp_path, folder, run_import, other
):
    # 0.36.0 replaced them, so the other dataset had the counts of these cells.
    import_sparse(tmp_path, folder.store(), other, COUNTS[:4] + 1)
    before = folder.content()

    with pytest.raises(ValueError, match=f"workspace `{other}` .* assay `RNA` too"):
        run_import(folder.store(), "datasets/new")

    assert folder.content() == before


def test_an_import_is_refused_as_a_whole(tmp_path, folder):
    import_sparse(tmp_path, folder.store(), "w", COUNTS[:4], assay="ADT")
    before = folder.content()
    reader = scarf.SeuratReader(
        write_rds(tmp_path / "cite.rds", rna_and_adt_object(_Wire()))
    )

    with pytest.raises(ValueError, match="workspace `w` .* assay `ADT` too"):
        scarf.SeuratToZarr(reader, folder.store(), workspace="new")

    assert folder.content() == before


def test_counts_that_no_dataset_uses_are_replaced(tmp_path, folder, run_import):
    # Callers delete a dataset by deleting the folder of its workspace.
    import_sparse(tmp_path, folder.store(), "datasets/old", COUNTS[:4] + 1)
    for name in list(folder.files):
        if name.startswith("datasets/old/"):
            del folder.files[name]

    run_import(folder.store(), "datasets/new")

    np.testing.assert_array_equal(counts_of(folder, "datasets/new"), COUNTS)


def test_a_workspace_with_the_name_of_the_assay_is_not_replaced(
    tmp_path, folder, run_import
):
    import_sparse(tmp_path, folder.store(), "RNA", COUNTS[:4], assay="ADT")
    before = folder.content()

    with pytest.raises(ValueError, match="holds `RNA`, which is not an assay"):
        run_import(folder.store(), None)

    assert folder.content() == before


@pytest.mark.parametrize("workspace", [None, "new"])
@pytest.mark.parametrize("kind", [str, "file://{}".format, lambda path: path])
def test_an_import_replaces_what_a_path_holds(tmp_path, run_import, kind, workspace):
    path = tmp_path / "s.zarr"
    import_sparse(tmp_path, str(path), "old", COUNTS[:4])
    (path / "notes.txt").write_text("mine")

    run_import(kind(path), workspace)

    members = ["RNA", "cellData"] if workspace is None else ["matrices", "new"]
    assert sorted(x.name for x in path.iterdir() if x.name[0] != ".") == members
    run_import(kind(path), workspace)


@pytest.mark.parametrize(
    "names", [{"workspace": "/"}, {"workspace": None, "assay": ""}]
)
def test_a_refused_name_does_not_cost_what_a_path_holds(tmp_path, names):
    path = tmp_path / "s.zarr"
    import_sparse(tmp_path, path, None)
    before = Place("mapper", path).content()

    with pytest.raises(ValueError, match="must be a name"):
        import_sparse(tmp_path, path, **names)

    assert Place("mapper", path).content() == before


# Subsets


@pytest.fixture(params=[None, "datasets/source"])
def source(request, tmp_path):
    place = Place("mapper", tmp_path / "source.zarr")
    import_sparse(tmp_path, place.store(), request.param)
    ds = open_store(place, request.param)
    ds.cells.insert("picked", np.arange(N_CELLS) % 2 == 0)
    return ds


def subset(ds, zarr_loc, workspace, cells=None, **options):
    scarf.SubsetZarr(
        zarr_loc,
        assays=[ds.RNA],
        cell_key="picked" if cells is None else None,
        cell_idx=cells,
        in_workspace=ds.workspace,
        out_workspace=workspace,
        **options,
    ).dump()


def test_a_subset_is_added_to_a_store(destination, source):
    place, workspace = destination
    # The order of a web platform, which saves results of the new dataset first
    put_files(place, workspace)
    before = place.content()

    subset(source, place.store(), workspace)

    assert place.kept(before)
    np.testing.assert_array_equal(counts_of(place, workspace), COUNTS[::2])
    ds = open_store(place, workspace)
    assert ds.cells.fetch_all("ids").tolist() == [
        f"cell{i}" for i in range(0, N_CELLS, 2)
    ]


def test_a_subset_replaces_the_counts_of_the_same_cells_only(folder, source):
    place, workspace = folder, source.workspace and "datasets/new"
    subset(source, place.store(), workspace)
    ds = open_store(place, workspace)
    ds.cells.insert("note", np.arange(ds.cells.N))
    ds.cells.insert("picked", np.arange(ds.cells.N) > 2, overwrite=True)
    table = "cellData/" if workspace is None else f"{workspace}/cellData/"
    cells = {k: v for k, v in place.content().items() if k.startswith(table)}
    source.RNA.rawData = source.RNA.rawData + 1

    subset(source, place.store(), workspace)

    assert place.kept(cells)
    np.testing.assert_array_equal(counts_of(place, workspace), COUNTS[::2] + 1)

    subset(source, place.store(), workspace, overwrite_cell_data=True)

    ds = open_store(place, workspace)
    assert ds.cells.fetch_all("picked").all()
    assert ds.cells.fetch_all("note").tolist() == list(range(ds.cells.N))

    # 0.36.0 put the counts of other cells beside the cell table
    before = place.content()
    for options in ({}, {"overwrite_existing_file": True, "overwrite_cell_data": True}):
        for cells in (np.arange(3), np.arange(0, N_CELLS, 2)[::-1]):
            with pytest.raises(ValueError, match="holds other cells") as error:
                subset(source, place.store(), workspace, cells, **options)
            assert place.name in str(error.value)
            assert "object at 0x" not in str(error.value)
    assert place.content() == before


def test_a_subset_is_not_added_to_an_unfinished_cell_table(folder, source):
    # 0.36.0 kept the columns that were there, also one whose values were not written yet
    subset(source, folder.store(), "new")
    for name in list(folder.files):
        if name.startswith("new/cellData/ids/"):
            del folder.files[name]
    before = folder.content()

    with pytest.raises(ValueError, match="holds an unfinished cell table"):
        subset(source, folder.store(), "new")

    assert folder.content() == before


def test_a_subset_does_not_replace_the_counts_of_another_workspace(
    tmp_path, folder, source
):
    import_sparse(tmp_path, folder.store(), "w", COUNTS[:4] + 1)
    before = folder.content()

    for options in ({}, {"overwrite_existing_file": True}):
        with pytest.raises(ValueError, match="workspace `w` .* assay `RNA` too"):
            subset(source, folder.store(), "new", **options)

    assert folder.content() == before


@pytest.mark.parametrize("workspace", [None, "w"])
@pytest.mark.parametrize("mode", ["r", "r+"])
def test_a_subset_does_not_replace_its_source(tmp_path, place, workspace, mode):
    # 0.36.0 deleted the counts before it read them, and stored zeros.
    import_sparse(tmp_path, place.store(), workspace)
    open_store(place, workspace)
    before = place.content()
    ds = open_store(place, workspace, zarr_mode=mode)

    with pytest.raises(ValueError, match="holds the data that the subset is taken"):
        subset(ds, place.store(), workspace, np.arange(N_CELLS))

    assert place.content() == before


@pytest.mark.parametrize("to", [None, "w", "new"])
def test_a_subset_does_not_empty_the_path_of_its_source(
    tmp_path, folder, monkeypatch, to
):
    import_sparse(tmp_path, folder.store(), "w")
    ds = open_store(folder, "w")
    before = folder.content()
    monkeypatch.chdir(tmp_path)

    for path in ("shared.zarr", tmp_path / "shared.zarr"):
        with pytest.raises(ValueError, match="holds the data that the subset is taken"):
            subset(ds, path, to, np.arange(3), overwrite_existing_file=True)

    assert folder.content() == before


def test_a_subset_that_cannot_be_made_leaves_a_path_as_it_is(tmp_path, source):
    path = tmp_path / "subset.zarr"
    subset(source, path, None)
    before = Place("mapper", path).content()

    with pytest.raises(ValueError, match="nowhere was not found"):
        scarf.SubsetZarr(
            path,
            assays=[source.RNA],
            cell_key="nowhere",
            overwrite_existing_file=True,
        )

    assert Place("mapper", path).content() == before


# Merges


@pytest.fixture
def parts(tmp_path):
    """Two datasets with RNA, the second of which also has ADT."""
    opened = []
    for name, assays in (("one", ["RNA"]), ("two", ["RNA", "ADT"])):
        part = Place("mapper", tmp_path / f"{name}.zarr")
        root = load_zarr(part.store(), "w")
        ids = np.array([f"{name}{i}" for i in range(N_CELLS)])
        scarf.writers.create_cell_data(root, None, ids, ids)
        for assay in assays:
            scarf.writers.create_zarr_count_assay(
                root, assay, None, (4, 3), N_CELLS, GENES, GENES
            )[:] = COUNTS
        opened.append(open_store(part))
    return opened


def merge(parts, store, workspace, **options):
    scarf.DatasetMerge(
        parts,
        store,
        ["one", "two"],
        out_workspace=workspace,
        chunk_size=(4, 3),
        **options,
    ).dump(nthreads=1)


def test_a_merge_is_added_to_a_store(destination, parts):
    place, workspace = destination
    put_files(place, workspace)
    files = place.content()

    merge(parts, place.store(), workspace)

    assert place.kept(files)
    counts = counts_of(place, workspace)
    assert counts.shape == (2 * N_CELLS, len(GENES))
    np.testing.assert_array_equal(counts.sum(axis=0), 2 * COUNTS.sum(axis=0))
    assert open_store(place, workspace).assay_names == ["ADT", "RNA"]

    # 0.36.0 wrote it again
    before = place.content()
    with pytest.raises(ValueError, match="already contains") as error:
        merge(parts, place.store(), workspace)
    assert place.content() == before
    assert "object at 0x" not in str(error.value)
    with pytest.raises(ValueError, match="holds other cells") as error:
        merge(parts[::-1], place.store(), workspace, overwrite=True)
    assert place.content() == before
    assert place.name in str(error.value)

    merge(parts, place.store(), workspace, overwrite=True)
    np.testing.assert_array_equal(counts_of(place, workspace), counts)


@pytest.mark.parametrize("taken", ["RNA", "ADT"])
@pytest.mark.parametrize("overwrite", [False, True])
def test_a_merge_is_refused_as_a_whole(tmp_path, folder, parts, taken, overwrite):
    import_sparse(tmp_path, folder.store(), "w", COUNTS[:4] + 1, assay=taken)
    before = folder.content()

    with pytest.raises(ValueError, match=f"workspace `w` .* assay `{taken}` too"):
        merge(parts, folder.store(), "new", overwrite=overwrite)

    assert folder.content() == before


def test_a_merge_is_not_added_to_the_datasets_of_a_path(tmp_path, folder, parts):
    import_sparse(tmp_path, folder.store(), "w", COUNTS[:4], assay="HTO")
    before = folder.content()

    with pytest.raises(ValueError, match="exists but seems corrupted"):
        merge(parts, tmp_path / "shared.zarr", "new", overwrite=True)

    assert folder.content() == before


@pytest.mark.parametrize("merged", ["RNA", "ADT"])
def test_a_merge_does_not_replace_one_of_its_assays_unasked(folder, parts, merged):
    ds = parts[1]
    scarf.AssayMerge(
        folder.store(),
        [getattr(ds, merged)] * 2,
        ["one", "two"],
        merged,
        chunk_size=(4, 3),
    ).dump(nthreads=1)
    before = folder.content()

    with pytest.raises(ValueError, match=f"already contains {merged}"):
        scarf.DatasetMerge([ds, ds], folder.store(), ["one", "two"], chunk_size=(4, 3))

    assert folder.content() == before


# Assays that are added to a dataset


def add_grouped_assay(ds, tmp_path):
    ds.RNA.feats.insert("module", np.arange(5) // 2, overwrite=True)
    ds.add_grouped_assay(group_key="module", assay_label="Scores")


def add_melded_assay(ds, tmp_path):
    (tmp_path / "genes.bed").write_text("chr1\t0\t60\ta\ta\nchr1\t200\t360\tb\tb\n")
    ds.add_melded_assay(
        external_bed_fn=str(tmp_path / "genes.bed"), assay_label="Scores"
    )


@pytest.mark.parametrize("add_assay", [add_grouped_assay, add_melded_assay])
def test_an_added_assay_does_not_replace_that_of_another_workspace(
    tmp_path, folder, add_assay
):
    # 0.36.0 replaced the counts of the other one too.
    peaks = [f"chr1:{i * 100}-{i * 100 + 50}" for i in range(5)]
    import_sparse(tmp_path, folder.store(), "sets/a", ids=peaks)

    def copy(workspace):
        for name in list(folder.files):
            if name.startswith("sets/a/"):
                folder.files[name.replace("sets/a/", workspace)] = folder.files[name]

    copy("sets/b/")
    add_assay(open_store(folder, "sets/a"), tmp_path)
    # Its own assay is replaced while no other workspace has it
    add_assay(open_store(folder, "sets/a"), tmp_path)
    scores = counts_of(folder, "sets/a", "Scores")
    other = open_store(folder, "sets/b")
    other.RNA.feats.insert("module", np.arange(5) // 2)
    before = folder.content()

    with pytest.raises(ValueError, match="workspace `sets/a` .* assay `Scores` too"):
        add_assay(other, tmp_path)

    assert folder.content() == before

    # A copy shares the counts, so neither of the two replaces them
    copy("copy/")
    before = folder.content()
    for workspace, name in (("sets/a", "copy"), ("copy", "sets/a")):
        with pytest.raises(ValueError, match=f"workspace `{name}` .* `Scores` too"):
            add_assay(open_store(folder, workspace), tmp_path)
    assert folder.content() == before
    np.testing.assert_array_equal(counts_of(folder, "copy", "Scores"), scores)


# Locations in errors


def test_errors_name_the_location_of_a_mapper(tmp_path):
    for address in (str(tmp_path / "missing.zarr"), "memory://missing.zarr"):
        for mode in ("r", "r+"):
            with pytest.raises(FileNotFoundError, match=r"missing\.zarr$"):
                load_zarr(fsspec.get_mapper(address), mode)

    cached = fsspec.get_mapper("simplecache::memory://cached.zarr")
    with pytest.raises(ValueError, match=r"cached\.zarr is read through a cache"):
        load_zarr(cached, "w")
