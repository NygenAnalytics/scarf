"""Importing counts in batches: the default batch, the store requests and the stored chunks.

Every import writes into a store that records the chunk requests of the
count matrix. The expected chunks are built in the tests from the dense
matrix with numpy.
"""

import inspect
from collections import Counter

import h5py
import numpy as np
import pytest
import scipy.sparse as sp
import zarr

import scarf
from scarf import writers
from scarf.utils import load_zarr
from tests.recording_store import RecordingStore


def chunk_requests(keys, array_path="RNA/counts"):
    """Counts the requests for each chunk of an array, such as `2.0`."""
    prefix = array_path + "/"
    names = [x[len(prefix) :] for x in keys if x.startswith(prefix)]
    return Counter(x for x in names if not x.startswith("."))


def stored_chunks(store, array_path="RNA/counts"):
    """Returns the decoded values of every stored chunk, padding included."""
    array = zarr.open_array(store=store, path=array_path, mode="r")
    (compressor,) = array.compressors
    prefix = array_path + "/"
    chunks = {}
    for key in store.stored_keys():
        name = key[len(prefix) :]
        if key.startswith(prefix) and not name.startswith("."):
            raw = compressor.decode(store.stored_bytes(key))
            chunks[name] = np.frombuffer(raw, dtype=array.dtype).reshape(array.chunks)
    return chunks


def expected_chunks(x, chunk_shape):
    """Builds the chunks that hold `x`: zeros beyond the matrix, and no chunk of zeros only.

    Zarr 3 does not store a chunk whose values all equal the fill value, zero,
    even one that holds a stored zero. Such a chunk reads as zeros.

    Args:
        x: The dense matrix.
        chunk_shape: Rows and columns of a chunk.
    """
    rows, cols = chunk_shape
    chunks = {}
    for i in range(0, x.shape[0], rows):
        for j in range(0, x.shape[1], cols):
            block = x[i : i + rows, j : j + cols]
            if block.any():
                chunk = np.zeros(chunk_shape, dtype=x.dtype)
                chunk[: block.shape[0], : block.shape[1]] = block
                chunks[f"{i // rows}.{j // cols}"] = chunk
    return chunks


def assert_same_chunks(found, expected):
    assert sorted(found) == sorted(expected)
    for name, chunk in expected.items():
        assert found[name].dtype == chunk.dtype
        np.testing.assert_array_equal(found[name], chunk, err_msg=f"chunk {name}")


def make_counts(n_cells, n_features, seed=0, dtype=np.uint32):
    """Returns sparse-looking counts with one 4 x 4 corner of zeros."""
    rng = np.random.default_rng(seed)
    x = rng.integers(1, 50, size=(n_cells, n_features))
    x[rng.random(x.shape) < 0.5] = 0
    # Every chunk keeps an entry apart from the one that the zeros cover
    x[::2, ::2] = np.maximum(x[::2, ::2], 1)
    x[:4, -4:] = 0
    return x.astype(dtype)


def write_10x_h5(path, x):
    matrix = sp.csc_matrix(x.T)
    with h5py.File(path, "w") as h5:
        group = h5.create_group("matrix")
        barcodes = [f"cell{i}" for i in range(x.shape[0])]
        group.create_dataset("barcodes", data=np.array(barcodes, dtype="S"))
        group.create_dataset("data", data=matrix.data)
        group.create_dataset("indices", data=matrix.indices)
        group.create_dataset("indptr", data=matrix.indptr)
        group.create_dataset("shape", data=np.array(matrix.shape))
        features = group.create_group("features")
        genes = np.array([f"gene{i}" for i in range(x.shape[1])], dtype="S")
        features.create_dataset("id", data=genes)
        features.create_dataset("name", data=genes)
        features.create_dataset(
            "feature_type", data=np.array(["Gene Expression"] * x.shape[1], dtype="S")
        )


def write_loom(path, x):
    with h5py.File(path, "w") as h5:
        h5.create_dataset("matrix", data=x.T)
        cells = np.array([f"cell{i}" for i in range(x.shape[0])], dtype="S")
        h5.create_group("col_attrs").create_dataset("obs_names", data=cells)
        genes = np.array([f"gene{i}" for i in range(x.shape[1])], dtype="S")
        h5.create_group("row_attrs").create_dataset("var_names", data=genes)


def write_nabo_h5(path, x):
    with h5py.File(path, "w") as h5:
        cell_data = h5.create_group("cell_data")
        h5.create_group("gene_data")
        for i, row in enumerate(x):
            idx = np.flatnonzero(row)
            values = np.zeros(len(idx), dtype=[("idx", "i8"), ("val", "i8")])
            values["idx"], values["val"] = idx, row[idx]
            # Names that sort in the order of the cells
            cell_data.create_dataset(f"cell{i:05d}", data=values)
        names = h5.create_group("names")
        cells = [f"cell{i:05d}" for i in range(x.shape[0])]
        names.create_dataset("cells", data=np.array(cells, dtype="S"))
        genes = [f"gene{i}_x" for i in range(x.shape[1])]
        names.create_dataset("genes", data=np.array(genes, dtype="S"))


def dump(writer, batch_size):
    if batch_size is None:
        writer.dump()
    else:
        writer.dump(batch_size=batch_size)


def import_10x(tmp_path, x, chunk_size, batch_size=None):
    write_10x_h5(tmp_path / "matrix.h5", x)
    store = RecordingStore()
    reader = scarf.CrH5Reader(str(tmp_path / "matrix.h5"))
    try:
        writer = scarf.CrToZarr(
            reader, store, chunk_size=chunk_size, dtype=str(x.dtype)
        )
        dump(writer, batch_size)
    finally:
        reader.close()
    return store


def import_h5ad_file(tmp_path, x, chunk_size, batch_size=None, write_h5ad=None):
    store = RecordingStore()
    reader = scarf.H5adReader(str(write_h5ad(x)))
    try:
        dump(scarf.H5adToZarr(reader, store, chunk_size=chunk_size), batch_size)
    finally:
        reader.h5.close()
    return store


def import_loom(tmp_path, x, chunk_size, batch_size=None):
    write_loom(tmp_path / "matrix.loom", x)
    store = RecordingStore()
    reader = scarf.LoomReader(str(tmp_path / "matrix.loom"))
    try:
        dump(scarf.LoomToZarr(reader, store, chunk_size=chunk_size), batch_size)
    finally:
        reader.h5.close()
    return store


def import_sparse(tmp_path, x, chunk_size, batch_size=None):
    store = RecordingStore()
    writer = scarf.SparseToZarr(
        sp.csr_matrix(x),
        store,
        cell_ids=[f"cell{i}" for i in range(x.shape[0])],
        feature_ids=[f"gene{i}" for i in range(x.shape[1])],
        chunk_size=chunk_size,
    )
    dump(writer, batch_size)
    return store


@pytest.fixture(params=["10x", "h5ad_sparse", "h5ad_dense", "loom", "sparse"])
def import_counts(request, tmp_path, write_h5ad):
    """Returns a function that imports a dense matrix with one of the writers of sparse batches."""

    def _import(x, chunk_size, batch_size=None):
        if request.param == "10x":
            return import_10x(tmp_path, x, chunk_size, batch_size)
        if request.param == "h5ad_sparse":
            return import_h5ad_file(
                tmp_path, sp.csr_matrix(x), chunk_size, batch_size, write_h5ad
            )
        if request.param == "h5ad_dense":
            return import_h5ad_file(tmp_path, x, chunk_size, batch_size, write_h5ad)
        if request.param == "loom":
            return import_loom(tmp_path, x, chunk_size, batch_size)
        return import_sparse(tmp_path, x, chunk_size, batch_size)

    return _import


@pytest.mark.parametrize(
    "writer",
    [scarf.CrToZarr, scarf.H5adToZarr, scarf.LoomToZarr, scarf.NaboH5ToZarr],
)
def test_batch_size_defaults_to_the_row_chunk(writer):
    assert inspect.signature(writer.dump).parameters["batch_size"].default is None


def test_default_import_writes_each_chunk_once_and_reads_none(import_counts):
    # 12 x 8 in chunks of 4 x 4: no chunk reaches past the matrix
    x = make_counts(12, 8)

    store = import_counts(x, chunk_size=(4, 4))

    assert chunk_requests(store.reads) == {}
    written = chunk_requests(store.writes)
    # The chunk that holds only zeros is not written
    assert sorted(written) == ["0.0", "1.0", "1.1", "2.0", "2.1"]
    assert set(written.values()) == {1}
    assert_same_chunks(stored_chunks(store), expected_chunks(x, (4, 4)))


def test_default_import_reads_no_chunk_where_chunks_reach_past_the_matrix(
    import_counts,
):
    # 10 x 7 in chunks of 4 x 3: the last row and the last column of chunks
    # are not full. Zarr writes them without reading them first, as the batch
    # covers their part of the matrix.
    x = make_counts(10, 7, seed=1)
    x[:4, -4:] = 1

    store = import_counts(x, chunk_size=(4, 3))

    assert set(chunk_requests(store.writes).values()) == {1}
    assert sorted(chunk_requests(store.writes)) == [
        f"{i}.{j}" for i in range(3) for j in range(3)
    ]
    assert chunk_requests(store.reads) == {}
    assert_same_chunks(stored_chunks(store), expected_chunks(x, (4, 3)))


@pytest.mark.parametrize("batch_size", [None, 1, 3, 4, 5, 8, 12, 1000])
@pytest.mark.parametrize("dtype", [np.uint32, np.float32])
def test_every_batch_size_stores_the_same_chunks(import_counts, batch_size, dtype):
    x = make_counts(14, 11, seed=2, dtype=dtype)
    if dtype == np.float32:
        x = x / 4

    store = import_counts(x, chunk_size=(4, 3), batch_size=batch_size)

    array = zarr.open_array(store=store, path="RNA/counts", mode="r")
    assert array.chunks == (4, 3)
    assert_same_chunks(stored_chunks(store), expected_chunks(x, (4, 3)))


@pytest.mark.parametrize("batch_size", [3, 5, 7])
def test_batches_that_split_a_row_chunk_read_it_back(tmp_path, batch_size):
    x = make_counts(12, 8)

    store = import_10x(tmp_path, x, (8, 4), batch_size=batch_size)

    # No batch covers whole row chunks, so each one reads every chunk that
    # it writes, as before
    reads = chunk_requests(store.reads)
    writes = chunk_requests(store.writes)
    assert reads == writes
    assert sum(writes.values()) > len(writes)
    assert_same_chunks(stored_chunks(store), expected_chunks(x, (8, 4)))


def test_a_batch_of_several_row_chunks_is_written_without_reads(tmp_path):
    x = make_counts(12, 8)

    store = import_10x(tmp_path, x, (2, 4), batch_size=6)

    assert chunk_requests(store.reads) == {}
    assert set(chunk_requests(store.writes).values()) == {1}
    assert_same_chunks(stored_chunks(store), expected_chunks(x, (2, 4)))


def test_chunk_with_only_a_stored_zero_reads_as_zeros_with_every_batch_size(tmp_path):
    x = make_counts(8, 8, seed=3)
    matrix = sp.csr_matrix(x)
    # A stored zero in the corner that holds no other entry
    matrix = sp.csr_matrix(
        (
            np.append(matrix.data, 0).astype(x.dtype),
            (np.append(matrix.nonzero()[0], 0), np.append(matrix.nonzero()[1], 7)),
        ),
        shape=x.shape,
    )
    assert matrix.nnz == np.count_nonzero(x) + 1

    found = []
    for batch_size in (None, 3):
        store = RecordingStore()
        writer = scarf.SparseToZarr(
            matrix,
            store,
            cell_ids=[f"cell{i}" for i in range(8)],
            feature_ids=[f"gene{i}" for i in range(8)],
            chunk_size=(4, 4),
        )
        dump(writer, batch_size)
        found.append(stored_chunks(store))
        array = zarr.open_array(store=store, path="RNA/counts", mode="r")
        np.testing.assert_array_equal(array[:], x)

    # The chunk of the stored zero holds zeros only, which Zarr 3 does not store
    assert "0.1" not in found[0]
    for chunks in found:
        assert_same_chunks(chunks, expected_chunks(x, (4, 4)))


def test_nabo_import_writes_one_row_chunk_per_batch(tmp_path):
    # 23 cells in chunks of 6 rows: the batches of 500 cells that were the
    # default cover all cells at once, so the batch sizes are recorded.
    x = make_counts(23, 5, seed=4).astype(np.int64)
    write_nabo_h5(tmp_path / "nabo.h5", x)
    store = RecordingStore()
    reader = scarf.NaboH5Reader(str(tmp_path / "nabo.h5"))
    try:
        writer = scarf.NaboH5ToZarr(reader, store, chunk_size=(6, 5))
        batches = []

        def consume(batch_size, original=reader.consume):
            batches.append(batch_size)
            return original(batch_size)

        reader.consume = consume
        writer.dump()
    finally:
        reader.h5.close()

    assert batches == [6]
    assert chunk_requests(store.writes) == {"0.0": 1, "1.0": 1, "2.0": 1, "3.0": 1}
    # No chunk is read first, also the last one, which reaches past the 23 cells
    assert chunk_requests(store.reads) == {}
    array = zarr.open_array(store=store, path="RNA/counts", mode="r")
    np.testing.assert_array_equal(array[:], x)


def new_counts_array(shape, chunks, dtype=np.uint32):
    store = RecordingStore()
    root = load_zarr(store, "a")
    array = writers.create_zarr_dataset(root, "RNA/counts", chunks, dtype, shape)
    return store, array


def random_batch(rng, first_cell, n_cells, n_features, n_entries):
    rows = rng.integers(first_cell, first_cell + n_cells, size=n_entries)
    cols = rng.integers(0, n_features, size=n_entries)
    values = rng.integers(1, 1000, size=n_entries).astype(np.uint32)
    return rows, cols, values


@pytest.mark.parametrize("seed", range(8))
def test_repeated_coordinates_are_stored_as_a_write_by_coordinates_stores_them(seed):
    rng = np.random.default_rng(seed)
    # 40 entries on a 4 x 9 batch, so most coordinates repeat
    rows, cols, values = random_batch(rng, 4, 4, 9, n_entries=40)
    # One entry in the last column, whose chunk reaches past the matrix
    cols[0] = 8
    assert len(set(zip(rows.tolist(), cols.tolist()))) < 40

    by_coordinates_store, by_coordinates = new_counts_array((12, 9), (4, 2))
    by_coordinates.set_coordinate_selection((rows.copy(), cols.copy()), values.copy())
    by_chunks_store, by_chunks = new_counts_array((12, 9), (4, 2))
    writers.write_cell_batch(by_chunks, 4, 4, rows, cols, values)

    assert chunk_requests(by_chunks_store.reads) == {}
    assert_same_chunks(
        stored_chunks(by_chunks_store), stored_chunks(by_coordinates_store)
    )


def test_batch_rows_are_placed_at_the_cells_of_the_batch():
    store, array = new_counts_array((8, 4), (4, 2))
    rows = np.array([4, 4, 5, 7, 7])
    cols = np.array([0, 3, 1, 2, 3])
    values = np.array([1, 2, 3, 4, 5], dtype=np.uint32)

    writers.write_cell_batch(array, 4, 4, rows, cols, values)

    assert chunk_requests(store.reads) == {}
    assert chunk_requests(store.writes) == {"1.0": 1, "1.1": 1}
    expected = np.zeros((8, 4), dtype=np.uint32)
    expected[rows, cols] = values
    np.testing.assert_array_equal(array[:], expected)


@pytest.mark.parametrize(
    "first_cell, n_cells",
    [
        (1, 4),  # starts inside a row chunk
        (0, 3),  # ends inside a row chunk, before the last cell
        (4, 5),  # ends inside the next row chunk
    ],
)
def test_batch_that_does_not_cover_whole_row_chunks_is_written_by_coordinates(
    first_cell, n_cells
):
    rng = np.random.default_rng(5)
    rows, cols, values = random_batch(rng, first_cell, n_cells, 6, n_entries=30)
    store, array = new_counts_array((12, 6), (4, 3))
    reference_store, reference = new_counts_array((12, 6), (4, 3))
    reference.set_coordinate_selection((rows.copy(), cols.copy()), values.copy())

    writers.write_cell_batch(array, first_cell, n_cells, rows, cols, values)

    reads = chunk_requests(store.reads)
    assert reads == chunk_requests(reference_store.reads)
    assert sum(reads.values()) > 0
    np.testing.assert_array_equal(array[:], reference[:])


def test_last_batch_may_end_at_the_last_cell_inside_a_row_chunk():
    store, array = new_counts_array((10, 4), (4, 4))
    rows = np.array([8, 9, 9])
    cols = np.array([0, 1, 3])
    values = np.array([7, 8, 9], dtype=np.uint32)

    writers.write_cell_batch(array, 8, 2, rows, cols, values)

    assert chunk_requests(store.writes) == {"2.0": 1}
    assert stored_chunks(store)["2.0"].tolist() == [
        [7, 0, 0, 0],
        [0, 8, 0, 9],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ]


@pytest.mark.parametrize(
    "rows, cols",
    [
        ([4, 8], [0, 1]),  # a row after the batch
        ([3, 4], [0, 1]),  # a row before the batch
        ([4, 5], [0, 6]),  # a column past the matrix
    ],
)
def test_entries_outside_the_batch_are_handled_by_zarr_as_before(rows, cols):
    rows, cols = np.array(rows), np.array(cols)
    values = np.array([1, 2], dtype=np.uint32)
    store, array = new_counts_array((12, 6), (4, 3))
    reference_store, reference = new_counts_array((12, 6), (4, 3))

    outcomes = []
    for target in (reference, array):
        try:
            if target is reference:
                target.set_coordinate_selection((rows.copy(), cols.copy()), values)
            else:
                writers.write_cell_batch(target, 4, 4, rows, cols, values)
            outcomes.append(target[:].tolist())
        except IndexError as error:
            outcomes.append(type(error).__name__)

    assert outcomes[0] == outcomes[1]
    assert chunk_requests(store.writes) == chunk_requests(reference_store.writes)
    assert chunk_requests(store.reads) == chunk_requests(reference_store.reads)


def test_batch_without_entries_writes_nothing():
    store, array = new_counts_array((8, 4), (4, 2))
    empty = np.array([], dtype=np.int64)

    writers.write_cell_batch(array, 0, 4, empty, empty, empty.astype(np.uint32))

    assert chunk_requests(store.writes) == {}
    assert not array[:].any()


def test_values_are_cast_to_the_dtype_of_the_array_as_a_write_by_coordinates_casts():
    rows = np.array([0, 1, 3])
    cols = np.array([0, 2, 3])
    values = np.array([1.9, 2.0, 200.7])
    _, array = new_counts_array((4, 4), (4, 4), dtype=np.uint8)
    _, reference = new_counts_array((4, 4), (4, 4), dtype=np.uint8)
    reference.set_coordinate_selection((rows, cols), values)

    writers.write_cell_batch(array, 0, 4, rows, cols, values)

    assert array.dtype == np.uint8
    np.testing.assert_array_equal(array[:], reference[:])
    assert array[:][rows, cols].tolist() == [1, 2, 200]


def test_more_cells_than_the_file_declares_are_reported(tmp_path):
    # Zarr 2 refused rows past the end of an array, and Zarr 3 leaves them out,
    # so the count of the cells after the import is what reports them.
    x = make_counts(23, 5, seed=4).astype(np.int64)
    write_nabo_h5(tmp_path / "nabo.h5", x)
    reader = scarf.NaboH5Reader(str(tmp_path / "nabo.h5"))
    try:
        writer = scarf.NaboH5ToZarr(reader, RecordingStore(), chunk_size=(6, 5))

        def consume(batch_size, original=reader.consume):
            yield from original(batch_size)
            yield x[:2]

        reader.consume = consume
        with pytest.raises(AssertionError, match="bug in NaboH5ToZarr"):
            writer.dump()
    finally:
        reader.h5.close()
