"""H5AD import: a count matrix stored by columns (CSC).

The inputs are written with anndata and h5py. Each result is compared with the
matrix that went into the file, and with what the reader gives for the same
matrix stored by rows (CSR), which scipy converts and the reader reads without
any of the code for CSC.
"""

import os
import tempfile

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import zarr

import scarf

N_FEATURES = 7
BATCH_SIZE = 10


def make_counts(n_cells, n_features=N_FEATURES, empty_rows=(), empty_columns=()):
    """Returns dense float32 values, with fractions, in which only `empty_rows`
    and `empty_columns` hold nothing."""
    rng = np.random.default_rng(n_cells)
    x = rng.poisson(0.6, size=(n_cells, n_features)).astype(np.float32) * 1.5
    x[:, n_cells % n_features] += 0.25
    x[0] += 2
    x[list(empty_rows)] = 0
    x[:, list(empty_columns)] = 0
    return x


def read_batches(open_h5ad, path, batch_size=BATCH_SIZE, **reader_kwargs):
    with open_h5ad(path, **reader_kwargs) as reader:
        return list(reader.consume(batch_size))


def assert_batches_hold(batches, x, batch_size=BATCH_SIZE):
    """Checks batches without repeated coordinates against the dense matrix."""
    assert [batch.shape for batch in batches] == [
        (min(batch_size, x.shape[0] - start), x.shape[1])
        for start in range(0, x.shape[0], batch_size)
    ]
    assert all(isinstance(batch, sp.coo_matrix) for batch in batches)
    assert all(batch.data.dtype == x.dtype for batch in batches)
    stacked = np.vstack([batch.toarray() for batch in batches])
    np.testing.assert_array_equal(stacked, x)
    assert sum(batch.nnz for batch in batches) == np.count_nonzero(x)


def assert_same_batches(found, expected):
    """Checks that two reads give the same entries in the same order."""
    assert len(found) == len(expected)
    for a, b in zip(found, expected):
        assert type(a) is type(b)
        assert a.shape == b.shape
        assert a.data.dtype == b.data.dtype
        np.testing.assert_array_equal(a.row, b.row)
        np.testing.assert_array_equal(a.col, b.col)
        np.testing.assert_array_equal(a.data, b.data)


def store_arrays(group):
    found = {}

    def collect(name, node):
        if isinstance(node, zarr.Array):
            found[name] = node

    for name, node in group.members(max_depth=None):
        collect(name, node)
    return found


def assert_same_store(a, b):
    """Checks that two imports wrote the same arrays, values and attributes."""
    arrays_a, arrays_b = store_arrays(a), store_arrays(b)
    assert sorted(arrays_a) == sorted(arrays_b)
    assert "RNA/counts" in arrays_a
    for name, array in arrays_a.items():
        other = arrays_b[name]
        assert (array.dtype, array.shape, array.chunks) == (
            other.dtype,
            other.shape,
            other.chunks,
        ), name
        np.testing.assert_array_equal(array[:], other[:], err_msg=name)
        assert array.attrs.asdict() == other.attrs.asdict(), name


def write_sparse_group(path, key, matrix, attrs):
    """Writes the arrays of a scipy sparse matrix as the group `key` with h5py.

    The group gets only the attributes in `attrs`, so a test decides what
    names the layout.
    """
    with h5py.File(path, "a") as h5:
        if key in h5:
            del h5[key]
        group = h5.create_group(key)
        group.create_dataset("data", data=matrix.data)
        group.create_dataset("indices", data=matrix.indices.astype(np.int64))
        group.create_dataset("indptr", data=matrix.indptr.astype(np.int64))
        for name, value in attrs.items():
            group.attrs[name] = value


@pytest.fixture
def spill_folder(tmp_path, monkeypatch, recwarn):
    """The folder in which Python creates temporary files during the test.

    The test fails if a temporary folder was left to the garbage collector,
    which removes it with a warning, instead of being removed by the reader.
    """
    folder = tmp_path / "spill"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    yield folder
    left_to_collector = [
        str(warning.message)
        for warning in recwarn
        if "Implicitly cleaning up" in str(warning.message)
    ]
    assert left_to_collector == []


@pytest.fixture
def conversions(monkeypatch, spill_folder):
    """Records each conversion of a CSC matrix to rows.

    A record holds the entries of every window that the reader passed, the
    number of row buckets that the conversion made, and whether the spill
    folder held files while the windows were read.
    """
    from scarf._readers._sparse import SparseRowStore

    records = []
    convert = SparseRowStore.from_entries.__func__

    def recording(cls, chunks, *args, **kwargs):
        record = {"windows": [], "spilled": False}
        records.append(record)

        def counted():
            for chunk in chunks:
                record["windows"].append(chunk.nnz)
                record["spilled"] = record["spilled"] or bool(os.listdir(spill_folder))
                yield chunk

        store = convert(cls, counted(), *args, **kwargs)
        record["buckets"] = store.bucket_starts.size - 1
        return store

    monkeypatch.setattr(SparseRowStore, "from_entries", classmethod(recording))
    return records


CSC_CASES = {
    # Cell counts around one, two and three batches of ten cells.
    "5 cells": (5, (), ()),
    "9 cells": (9, (), ()),
    "10 cells": (10, (), ()),
    "11 cells": (11, (), ()),
    "20 cells": (20, (), ()),
    "21 cells": (21, (), ()),
    "30 cells": (30, (), ()),
    "31 cells": (31, (), ()),
    # As many cells as features, so that `indptr` fits both layouts.
    "7 cells": (7, (), ()),
    # Fewer cells than features and far more.
    "3 cells": (3, (), ()),
    "64 cells": (64, (), ()),
    # Empty cells at the start, in the middle and at the end.
    "first 10 cells empty": (31, range(10), ()),
    "first 15 cells empty": (31, range(15), ()),
    "second batch empty": (35, range(10, 20), ()),
    "last 12 cells empty": (31, range(19, 31), ()),
    "every other cell empty": (30, range(0, 30, 2), ()),
    "all 25 cells empty": (25, range(25), ()),
    # Empty features at the start, in the middle and at the end.
    "first and last features empty": (31, (), (0, 6)),
    "middle features empty": (20, (), (2, 3, 4)),
    "one feature with counts": (31, (), (0, 1, 2, 4, 5, 6)),
    "empty cells and features": (30, range(5, 25), (1, 5)),
}


@pytest.mark.parametrize(
    "n_cells, empty_rows, empty_columns", CSC_CASES.values(), ids=CSC_CASES.keys()
)
def test_csc_batches_reproduce_the_matrix_and_equal_those_of_a_csr_copy(
    write_h5ad, open_h5ad, spill_folder, n_cells, empty_rows, empty_columns
):
    x = make_counts(n_cells, empty_rows=empty_rows, empty_columns=empty_columns)
    csc = sp.csc_matrix(x)
    csc_path = write_h5ad(csc, name="csc.h5ad")
    csr_path = write_h5ad(csc.tocsr(), name="csr.h5ad")
    with h5py.File(csc_path, "r") as h5:
        assert h5["X"].attrs["encoding-type"] == "csc_matrix"
        assert h5["X/indptr"].shape == (N_FEATURES + 1,)

    with open_h5ad(csc_path) as reader:
        assert (reader.nCells, reader.nFeatures) == x.shape
        assert reader.matrixDtype == np.float32
        batches = list(reader.consume(BATCH_SIZE))

    assert_batches_hold(batches, x)
    assert_same_batches(batches, read_batches(open_h5ad, csr_path))
    assert os.listdir(spill_folder) == []


VALUE_CASES = {
    "float64": lambda x: x.astype(np.float64) / 3,
    "float32 whole numbers": lambda x: np.rint(x).astype(np.float32),
    "int64 with negative values": lambda x: np.rint(x).astype(np.int64) * -(2**40),
    "int32": lambda x: np.rint(x).astype(np.int32) * 70_000,
    "int8 with negative values": lambda x: np.rint(x).astype(np.int8) - 2,
    "uint16": lambda x: np.rint(x).astype(np.uint16) * 300,
    "bool": lambda x: x > 1,
}


@pytest.mark.parametrize("convert", VALUE_CASES.values(), ids=VALUE_CASES.keys())
def test_csc_batches_keep_the_stored_values_and_dtype(write_h5ad, open_h5ad, convert):
    x = convert(make_counts(23))
    csc = sp.csc_matrix(x)
    assert 0 < csc.nnz < x.size
    csc_path = write_h5ad(csc, name="csc.h5ad")
    csr_path = write_h5ad(csc.tocsr(), name="csr.h5ad")

    with open_h5ad(csc_path) as reader:
        assert reader.matrixDtype == x.dtype
        batches = list(reader.consume(BATCH_SIZE))

    assert_batches_hold(batches, x)
    assert_same_batches(batches, read_batches(open_h5ad, csr_path))


@pytest.mark.parametrize("batch_size", [1, 4, 31, 1000])
def test_csc_batches_follow_the_batch_size(write_h5ad, open_h5ad, batch_size):
    x = make_counts(31, empty_rows=(3, 4, 30))
    path = write_h5ad(sp.csc_matrix(x))

    batches = read_batches(open_h5ad, path, batch_size)

    assert_batches_hold(batches, x, batch_size)


@pytest.mark.parametrize(
    "convert",
    [VALUE_CASES["float64"], VALUE_CASES["int64 with negative values"]],
    ids=["float64", "int64"],
)
def test_import_writes_the_same_store_for_a_csc_and_a_csr_copy(
    write_h5ad, import_h5ad, spill_folder, convert
):
    x = convert(make_counts(31, empty_rows=range(8, 21), empty_columns=(3,)))
    csc = sp.csc_matrix(x)
    obs = pd.DataFrame(
        {"cluster": [f"k{i % 3}" for i in range(31)]},
        index=[f"cell{i}" for i in range(31)],
    )
    csc_path = write_h5ad(csc, obs=obs, name="csc.h5ad")
    csr_path = write_h5ad(csc.tocsr(), obs=obs, name="csr.h5ad")

    from_csc = import_h5ad(csc_path)
    from_csr = import_h5ad(csr_path)

    counts = from_csc["RNA/counts"]
    assert counts.dtype == x.dtype
    np.testing.assert_array_equal(counts[:], x)
    assert from_csc["cellData/ids"][:].tolist() == [f"cell{i}" for i in range(31)]
    assert from_csc["RNA/featureData/ids"][:].tolist() == [
        f"gene{i}" for i in range(N_FEATURES)
    ]
    assert_same_store(from_csc, from_csr)
    assert os.listdir(spill_folder) == []


def duplicated_csc():
    """Returns a 5 x 4 CSC matrix whose arrays no canonical matrix holds.

    Feature 0 lists its cells out of order and holds cell 2 twice. Feature 2
    holds cell 4 three times, the last time with a stored zero. Feature 3
    stores a zero for cell 0. Feature 1 and cell 3 are empty.
    """
    data = np.array([1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 0.0, 0.0, 9.5], np.float32)
    indices = np.array([2, 0, 2, 4, 4, 1, 4, 4, 0, 1])
    indptr = np.array([0, 4, 4, 8, 10])
    return sp.csc_matrix((data, indices, indptr), shape=(5, 4))


def test_csc_entries_that_repeat_a_coordinate_stay_separate_in_stored_order(
    write_h5ad, open_h5ad
):
    csc = duplicated_csc()
    csc_path = write_h5ad(csc, name="csc.h5ad")
    csr_path = write_h5ad(csc.tocsr(), name="csr.h5ad")
    with h5py.File(csc_path, "r") as h5:
        # anndata wrote the arrays as they are.
        np.testing.assert_array_equal(h5["X/indices"][:], csc.indices)
        np.testing.assert_array_equal(h5["X/data"][:], csc.data)

    batches = read_batches(open_h5ad, csc_path, batch_size=3)

    # Cells 0 to 2, then 3 and 4. Each cell's entries are ordered by feature,
    # and the entries of one coordinate keep the order of the file.
    assert [batch.shape for batch in batches] == [(3, 4), (2, 4)]
    assert batches[0].row.tolist() == [0, 0, 1, 1, 2, 2]
    assert batches[0].col.tolist() == [0, 3, 2, 3, 0, 0]
    assert batches[0].data.tolist() == [2.5, 0.0, 6.5, 9.5, 1.5, 3.5]
    assert batches[1].row.tolist() == [1, 1, 1, 1]
    assert batches[1].col.tolist() == [0, 2, 2, 2]
    assert batches[1].data.tolist() == [4.5, 5.5, 7.5, 0.0]
    assert_same_batches(batches, read_batches(open_h5ad, csr_path, batch_size=3))


def test_import_of_repeated_coordinates_matches_the_csr_copy(write_h5ad, import_h5ad):
    csc = duplicated_csc()
    csc_path = write_h5ad(csc, name="csc.h5ad")
    csr_path = write_h5ad(csc.tocsr(), name="csr.h5ad")

    from_csc = import_h5ad(csc_path, batch_size=3, chunk_size=(2, 2))
    from_csr = import_h5ad(csr_path, batch_size=3, chunk_size=(2, 2))

    assert_same_store(from_csc, from_csr)
    counts = from_csc["RNA/counts"][:]
    # The store keeps one of the values of a repeated coordinate, not their sum.
    assert counts[2, 0] in (1.5, 3.5)
    assert counts[4, 2] in (5.5, 7.5, 0.0)
    counts[2, 0] = counts[4, 2] = 0
    np.testing.assert_array_equal(
        counts,
        np.array(
            [
                [2.5, 0, 0, 0],
                [0, 0, 6.5, 9.5],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [4.5, 0, 0, 0],
            ],
            dtype=np.float32,
        ),
    )


def test_import_keeps_the_last_stored_value_of_a_coordinate_for_both_layouts(
    write_h5ad, import_h5ad
):
    # A CSR matrix whose cells list their features out of order and repeat
    # coordinates, and the CSC copy that scipy makes of it.
    data = np.array([1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5], np.float32)
    indices = np.array([3, 0, 3, 2, 2, 1, 2])
    indptr = np.array([0, 3, 3, 7])
    csr = sp.csr_matrix((data, indices, indptr), shape=(3, 4))
    csr_path = write_h5ad(csr, name="csr.h5ad")
    csc_path = write_h5ad(csr.tocsc(), name="csc.h5ad")

    # One chunk holds the matrix, so that zarr writes the entries of a batch
    # in the order it receives them.
    from_csr = import_h5ad(csr_path, batch_size=2, chunk_size=(3, 4))
    from_csc = import_h5ad(csc_path, batch_size=2, chunk_size=(3, 4))

    expected = np.array(
        [[2.5, 0, 0, 3.5], [0, 0, 0, 0], [0, 6.5, 7.5, 0]], dtype=np.float32
    )
    np.testing.assert_array_equal(from_csr["RNA/counts"][:], expected)
    np.testing.assert_array_equal(from_csc["RNA/counts"][:], expected)
    assert_same_store(from_csc, from_csr)


def test_raw_matrix_and_layer_stored_as_csc_are_read(tmp_path, open_h5ad):
    x = make_counts(23)
    raw_x = make_counts(23, n_features=11, empty_columns=(4,)) * 2
    layer = make_counts(23, empty_rows=(0, 22)) * 3
    obs = pd.DataFrame(index=[f"cell{i}" for i in range(23)])
    adata = ad.AnnData(
        X=sp.csr_matrix(x),
        obs=obs,
        var=pd.DataFrame(index=[f"gene{i}" for i in range(N_FEATURES)]),
    )
    adata.raw = ad.AnnData(
        X=sp.csc_matrix(raw_x),
        obs=obs,
        var=pd.DataFrame(index=[f"raw{i}" for i in range(11)]),
    )
    adata.layers["spliced"] = sp.csc_matrix(layer)
    path = tmp_path / "input.h5ad"
    adata.write_h5ad(path)
    with h5py.File(path, "r") as h5:
        assert h5["X"].attrs["encoding-type"] == "csr_matrix"
        assert h5["raw/X"].attrs["encoding-type"] == "csc_matrix"
        assert h5["layers/spliced"].attrs["encoding-type"] == "csc_matrix"

    with open_h5ad(path, matrix_key="raw/X", feature_attrs_key="raw/var") as reader:
        assert reader.matrixOrientation == "csc"
        assert (reader.nCells, reader.nFeatures) == (23, 11)
        assert [i.decode() for i in reader.feat_ids()] == [f"raw{i}" for i in range(11)]
        raw_batches = list(reader.consume(BATCH_SIZE))
    with open_h5ad(path, matrix_key="layers/spliced") as reader:
        assert reader.matrixOrientation == "csc"
        layer_batches = list(reader.consume(BATCH_SIZE))
    with open_h5ad(path) as reader:
        assert reader.matrixOrientation == "csr"
        x_batches = list(reader.consume(BATCH_SIZE))

    assert_batches_hold(raw_batches, raw_x)
    assert_batches_hold(layer_batches, layer)
    assert_batches_hold(x_batches, x)


@pytest.mark.parametrize(
    "key, attrs",
    [
        ("X", {"h5sparse_format": "csc", "h5sparse_shape": (23, N_FEATURES)}),
        ("X", {"h5sparse_format": np.bytes_(b"csc")}),
        ("raw.X", {"h5sparse_format": "csc", "h5sparse_shape": (23, N_FEATURES)}),
        ("X", {"encoding-type": np.bytes_(b"csc_matrix")}),
        ("X", {"encoding-type": "CSC_MATRIX", "h5sparse_format": "csr"}),
    ],
    ids=[
        "h5sparse_format",
        "h5sparse_format as bytes",
        "raw.X of anndata before 0.7",
        "encoding-type as bytes",
        "encoding-type wins over h5sparse_format",
    ],
)
def test_csc_group_written_with_h5py_is_read_by_its_attribute(
    write_h5ad, open_h5ad, import_h5ad, key, attrs
):
    x = make_counts(23, empty_rows=(5,), empty_columns=(6,))
    path = write_h5ad(sp.csr_matrix(make_counts(23) + 1))
    write_sparse_group(path, key, sp.csc_matrix(x), attrs)

    with open_h5ad(path, matrix_key=key) as reader:
        assert reader.matrixOrientation == "csc"
        batches = list(reader.consume(BATCH_SIZE))

    assert_batches_hold(batches, x)
    np.testing.assert_array_equal(import_h5ad(path, matrix_key=key)["RNA/counts"][:], x)


def test_small_memory_limit_reads_csc_in_several_windows_and_buckets(
    write_h5ad, open_h5ad, monkeypatch, conversions
):
    limit = 48 * 1024
    monkeypatch.setattr(scarf.readers, "_CSC_MEMORY_BYTES", limit)
    rng = np.random.default_rng(3)
    x = (rng.random((240, 30)) < 0.2) * rng.integers(1, 50, (240, 30))
    # Feature 4 has a count in every cell, and cells 100 to 111 in every
    # feature, far more than the other cells.
    x[:, 4] = rng.integers(1, 9, 240)
    x[100:112] = rng.integers(1, 9, (12, 30))
    x = x.astype(np.int32)
    csc = sp.csc_matrix(x)
    csc_path = write_h5ad(csc, name="csc.h5ad")
    csr_path = write_h5ad(csc.tocsr(), name="csr.h5ad")

    batches = read_batches(open_h5ad, csc_path, batch_size=50)

    assert_batches_hold(batches, x, batch_size=50)
    assert_same_batches(batches, read_batches(open_h5ad, csr_path, batch_size=50))
    (conversion,) = conversions
    # A window holds the entries that half of the limit holds at 384 bytes
    # each, whatever the features they belong to.
    window = limit // 2 // 384
    assert window < 240 == np.count_nonzero(x[:, 4])
    assert conversion["windows"] == [
        min(window, csc.nnz - start) for start in range(0, csc.nnz, window)
    ]
    assert len(conversion["windows"]) > 10
    assert conversion["buckets"] > 10
    assert conversion["spilled"]


@pytest.mark.parametrize(
    "dtype, whole, other",
    [(np.float32, 70_000.0, 0.5), (np.int32, 70_000, -1), (np.int64, 2**33, -1)],
    ids=["float32", "int32", "int64"],
)
def test_csc_cells_far_denser_than_the_rest_keep_their_values(
    write_h5ad, open_h5ad, monkeypatch, conversions, dtype, whole, other
):
    # The conversion splits the row buckets of cells 100 to 107, which hold a
    # value for every feature while every other cell holds one. Their first
    # features arrive as whole numbers, which the row store keeps in an
    # unsigned dtype, and the later ones as values that need the stored dtype.
    # The split joins both kinds, and once wrote them in a third dtype.
    monkeypatch.setattr(scarf.readers, "_CSC_MEMORY_BYTES", 16 * 1024)
    x = np.zeros((208, 40), dtype=dtype)
    x[100:108, :20] = whole
    x[100:108, 20:] = other
    rest = np.r_[0:100, 108:208]
    x[rest, np.random.default_rng(0).integers(0, 40, rest.size)] = other
    path = write_h5ad(sp.csc_matrix(x))

    batches = read_batches(open_h5ad, path, batch_size=50)

    assert_batches_hold(batches, x, batch_size=50)
    # Buckets of two cells were planned, and those of the dense cells split.
    assert conversions[0]["buckets"] > 104


def test_each_read_of_a_csc_matrix_converts_it_again(
    write_h5ad, open_h5ad, conversions, spill_folder
):
    x = make_counts(31)
    path = write_h5ad(sp.csc_matrix(x))

    with open_h5ad(path) as reader:
        first = list(reader.consume(BATCH_SIZE))
        assert os.listdir(spill_folder) == []
        second = list(reader.consume(BATCH_SIZE))

    assert_batches_hold(first, x)
    assert_same_batches(second, first)
    assert len(conversions) == 2
    assert os.listdir(spill_folder) == []


def test_csr_and_dense_matrices_are_read_without_temporary_files(
    write_h5ad, open_h5ad, conversions, spill_folder
):
    x = make_counts(31)
    csr_path = write_h5ad(sp.csr_matrix(x), name="csr.h5ad")
    dense_path = write_h5ad(x, name="dense.h5ad")

    for path, orientation in ((csr_path, "csr"), (dense_path, "dense")):
        with open_h5ad(path) as reader:
            assert reader.matrixOrientation == orientation
            batches = reader.consume(BATCH_SIZE)
            first = next(batches)
            assert os.listdir(spill_folder) == []
            assert_batches_hold([first, *batches], x)

    assert conversions == []


def test_temporary_files_exist_only_while_csc_batches_are_read(
    write_h5ad, open_h5ad, spill_folder
):
    x = make_counts(31)
    path = write_h5ad(sp.csc_matrix(x))

    with open_h5ad(path) as reader:
        batches = reader.consume(BATCH_SIZE)
        # Nothing is converted before the first batch is asked for.
        assert os.listdir(spill_folder) == []
        first = next(batches)
        assert len(os.listdir(spill_folder)) == 1
        rest = list(batches)
        assert os.listdir(spill_folder) == []

    assert_batches_hold([first, *rest], x)


def test_closing_csc_batches_early_removes_the_temporary_files(
    write_h5ad, open_h5ad, spill_folder
):
    x = make_counts(31)
    path = write_h5ad(sp.csc_matrix(x))

    with open_h5ad(path) as reader:
        batches = reader.consume(BATCH_SIZE)
        first = next(batches)
        assert len(os.listdir(spill_folder)) == 1
        batches.close()
        assert os.listdir(spill_folder) == []
        with pytest.raises(StopIteration):
            next(batches)

    np.testing.assert_array_equal(first.toarray(), x[:BATCH_SIZE])


def test_error_raised_into_csc_batches_removes_the_temporary_files(
    write_h5ad, open_h5ad, spill_folder
):
    path = write_h5ad(sp.csc_matrix(make_counts(31)))

    with open_h5ad(path) as reader:
        batches = reader.consume(BATCH_SIZE)
        next(batches)
        assert len(os.listdir(spill_folder)) == 1
        with pytest.raises(RuntimeError, match="the consumer failed"):
            batches.throw(RuntimeError("the consumer failed"))
        assert os.listdir(spill_folder) == []


def test_failed_import_of_a_csc_matrix_removes_the_temporary_files(
    write_h5ad, open_h5ad, tmp_path, monkeypatch, spill_folder
):
    path = write_h5ad(sp.csc_matrix(make_counts(31)))
    seen = []

    def failing_writer(store, data_stream, n_cells, batch_size):
        next(data_stream)
        seen.append(os.listdir(spill_folder))
        raise RuntimeError("the store refused the write")

    monkeypatch.setattr(scarf.writers, "sparse_writer", failing_writer)

    with open_h5ad(path) as reader:
        writer = scarf.H5adToZarr(reader, zarr_loc=str(tmp_path / "out.zarr"))
        with pytest.raises(RuntimeError, match="the store refused the write") as error:
            writer.dump(batch_size=BATCH_SIZE)
        # The error still holds the frames that were reading the batches.
        assert error.value.__traceback__ is not None
        assert len(seen[0]) == 1
        assert os.listdir(spill_folder) == []


def test_cell_outside_the_matrix_fails_and_removes_the_temporary_files(
    write_h5ad, open_h5ad, monkeypatch, conversions, spill_folder
):
    monkeypatch.setattr(scarf.readers, "_CSC_MEMORY_BYTES", 48 * 1024)
    x = make_counts(101)
    x[100] = 0
    # The last feature has a count in a cell that the file has no row for.
    x[100, N_FEATURES - 1] = 3
    path = write_h5ad(sp.csr_matrix(x[:100]))
    write_sparse_group(path, "X", sp.csc_matrix(x), {"encoding-type": "csc_matrix"})

    with open_h5ad(path) as reader:
        assert reader.nCells == 100
        with pytest.raises(ValueError, match=r"cells \d+ to 100 .* from 0 to 99"):
            list(reader.consume(BATCH_SIZE))

    # Earlier windows had been written when the last one was refused.
    assert len(conversions[0]["windows"]) > 1
    assert conversions[0]["spilled"]
    assert os.listdir(spill_folder) == []


def test_csc_pointers_that_decrease_are_refused(write_h5ad, open_h5ad, spill_folder):
    x = make_counts(23)
    path = write_h5ad(sp.csr_matrix(x))
    csc = sp.csc_matrix(x)
    csc.indptr = csc.indptr.copy()
    csc.indptr[3], csc.indptr[4] = csc.indptr[4], csc.indptr[3] - 1
    write_sparse_group(path, "X", csc, {"encoding-type": "csc_matrix"})

    with pytest.raises(ValueError, match="`indptr` of the CSC matrix `X` must rise"):
        read_batches(open_h5ad, path)

    assert os.listdir(spill_folder) == []


def test_csc_pointers_beyond_the_entries_are_refused(write_h5ad, open_h5ad):
    x = make_counts(23)
    path = write_h5ad(sp.csr_matrix(x))
    csc = sp.csc_matrix(x)
    csc.indptr = csc.indptr.copy()
    csc.indptr[-1] += 1
    write_sparse_group(path, "X", csc, {"encoding-type": "csc_matrix"})

    with pytest.raises(ValueError, match=f"at most the {csc.data.size} entries"):
        read_batches(open_h5ad, path)


@pytest.mark.parametrize("batch_size", [0, -5])
def test_csc_batch_size_below_one_is_refused_before_anything_is_converted(
    write_h5ad, open_h5ad, conversions, batch_size
):
    path = write_h5ad(sp.csc_matrix(make_counts(23)))

    with pytest.raises(ValueError, match="batch_size must be at least 1"):
        read_batches(open_h5ad, path, batch_size)

    assert conversions == []


def test_full_disk_fails_with_advice_and_leaves_no_temporary_files(
    write_h5ad, open_h5ad, monkeypatch, spill_folder
):
    import shutil

    path = write_h5ad(sp.csc_matrix(make_counts(31)))
    usage = shutil.disk_usage(spill_folder)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage._replace(free=64))

    with pytest.raises(OSError, match="temporary bytes") as error:
        read_batches(open_h5ad, path)

    assert "Conversion of the CSC matrix `X` to rows needs" in str(error.value)
    assert any("TMPDIR" in note for note in error.value.__notes__)
    assert os.listdir(spill_folder) == []


def test_cell_with_more_entries_than_the_memory_limit_reads_is_refused(
    write_h5ad, open_h5ad, monkeypatch, spill_folder
):
    # Half of the limit reads a cell of 13 float32 entries at 92 bytes each
    # beside 64 bytes of pointers, and cell 0 holds 40.
    monkeypatch.setattr(scarf.readers, "_CSC_MEMORY_BYTES", 2 * (13 * 92 + 64))
    x = make_counts(23, n_features=40, empty_columns=range(8, 40))
    x[0] = 1.5
    path = write_h5ad(sp.csc_matrix(x))

    with pytest.raises(MemoryError, match="One row of the conversion of the CSC"):
        read_batches(open_h5ad, path)

    assert os.listdir(spill_folder) == []


def test_memory_limit_that_holds_no_window_is_refused(
    write_h5ad, open_h5ad, monkeypatch, spill_folder
):
    monkeypatch.setattr(scarf.readers, "_CSC_MEMORY_BYTES", 700)
    path = write_h5ad(sp.csc_matrix(make_counts(23)))

    with pytest.raises(MemoryError, match="exceeds the memory limit"):
        read_batches(open_h5ad, path)

    assert os.listdir(spill_folder) == []


@pytest.mark.parametrize(
    "attribute, encoding",
    [
        ("encoding-type", "coo_matrix"),
        ("encoding-type", np.bytes_(b"coo_matrix")),
        ("h5sparse_format", "coo_matrix"),
    ],
    ids=["encoding-type", "encoding-type as bytes", "h5sparse_format"],
)
def test_unknown_sparse_encoding_is_read_by_the_length_of_its_pointers(
    write_h5ad, open_h5ad, scarf_warnings, attribute, encoding
):
    """A file that names another encoding over CSR arrays imports as before."""
    x = make_counts(23)
    path = write_h5ad(sp.csr_matrix(x + 1))
    write_sparse_group(path, "X", sp.csr_matrix(x), {attribute: encoding})

    with open_h5ad(path) as reader:
        assert reader.matrixOrientation == "csr"
        assert_batches_hold(list(reader.consume(BATCH_SIZE)), x)

    (warning,) = [message for message in scarf_warnings if "encoding" in message]
    assert "names the encoding `coo_matrix`, which is neither CSR nor CSC" in warning


def test_unknown_sparse_encoding_over_column_arrays_is_read_by_columns(
    write_h5ad, open_h5ad, scarf_warnings
):
    x = make_counts(23)
    path = write_h5ad(sp.csr_matrix(x + 1))
    write_sparse_group(path, "X", sp.csc_matrix(x), {"encoding-type": "coo_matrix"})

    with open_h5ad(path) as reader:
        assert reader.matrixOrientation == "csc"
        assert_batches_hold(list(reader.consume(BATCH_SIZE)), x)

    assert len([message for message in scarf_warnings if "encoding" in message]) == 1


def test_row_arrays_under_the_csc_name_are_read_by_rows_with_a_warning(
    write_h5ad, open_h5ad, conversions, scarf_warnings
):
    """0.32.5 read every sparse group by rows, so such a file imports today."""
    x = make_counts(23)
    path = write_h5ad(sp.csr_matrix(x + 1))
    # The arrays of a CSR matrix under the name of the CSC layout.
    write_sparse_group(path, "X", sp.csr_matrix(x), {"encoding-type": "csc_matrix"})

    with open_h5ad(path) as reader:
        assert reader.matrixOrientation == "csr"
        assert_batches_hold(list(reader.consume(BATCH_SIZE)), x)

    assert conversions == []
    (warning,) = [message for message in scarf_warnings if "CSC layout" in message]
    assert "`indptr` of 24 entries fits the 23 cells and not the 7 features" in warning


def test_csc_matrix_whose_pointers_fit_neither_layout_is_refused_and_closed(
    write_h5ad,
):
    x = make_counts(25)
    path = write_h5ad(sp.csr_matrix(x[:20] + 1))
    # 26 pointers for a file of 20 cells and 7 features.
    write_sparse_group(path, "X", sp.csr_matrix(x), {"encoding-type": "csc_matrix"})

    with pytest.raises(
        ValueError, match="`indptr` of 26 entries. Expected an `indptr` of 8 entries"
    ) as refusal:
        scarf.H5adReader(str(path))

    # The refused file is closed, so it opens for writing while the error
    # still holds the reader.
    assert refusal.value.__traceback__ is not None
    with h5py.File(path, "a") as h5:
        h5["X"].attrs["encoding-type"] = "csr_matrix"


@pytest.mark.parametrize("pointers", ["missing", "a table"])
def test_csc_matrix_without_pointers_is_refused(write_h5ad, pointers):
    path = write_h5ad(sp.csc_matrix(make_counts(23)))
    with h5py.File(path, "a") as h5:
        del h5["X/indptr"]
        if pointers == "a table":
            h5["X"].create_dataset("indptr", data=np.zeros((8, 2), dtype=np.int64))

    with pytest.raises(
        ValueError, match="has no `indptr` array. Expected an `indptr` of 8 entries"
    ):
        scarf.H5adReader(str(path))


def test_group_without_encoding_and_pointers_fails_when_it_is_read(
    write_h5ad, open_h5ad
):
    path = write_h5ad(sp.csr_matrix(make_counts(23)))
    with h5py.File(path, "a") as h5:
        del h5["X/indptr"]
        del h5["X"].attrs["encoding-type"]

    with open_h5ad(path) as reader:
        assert (reader.nCells, reader.nFeatures) == (23, N_FEATURES)
        with pytest.raises(KeyError, match="indptr"):
            list(reader.consume(BATCH_SIZE))


def test_file_without_the_matrix_opens_with_a_dtype_and_fails_at_import(
    write_h5ad, open_h5ad, tmp_path
):
    path = write_h5ad(sp.csc_matrix(make_counts(23)))

    with open_h5ad(path, matrix_key="layers/absent", dtype="float32") as reader:
        assert reader.matrixOrientation is None
        assert reader.consume(BATCH_SIZE) is None
        writer = scarf.H5adToZarr(reader, zarr_loc=str(tmp_path / "out.zarr"))
        with pytest.raises(TypeError, match="'NoneType' object is not iterable"):
            writer.dump(batch_size=BATCH_SIZE)


def test_group_without_encoding_is_read_by_the_length_of_its_pointers(
    write_h5ad, open_h5ad, scarf_warnings
):
    x = make_counts(23, empty_rows=(22,), empty_columns=(0,))
    csc_path = write_h5ad(sp.csr_matrix(x + 1), name="csc.h5ad")
    write_sparse_group(csc_path, "X", sp.csc_matrix(x), {})
    csr_path = write_h5ad(sp.csr_matrix(x + 1), name="csr.h5ad")
    write_sparse_group(csr_path, "X", sp.csr_matrix(x), {})

    with open_h5ad(csc_path) as reader:
        assert reader.matrixOrientation == "csc"
        assert_batches_hold(list(reader.consume(BATCH_SIZE)), x)
    with open_h5ad(csr_path) as reader:
        assert reader.matrixOrientation == "csr"
        assert_batches_hold(list(reader.consume(BATCH_SIZE)), x)
    assert not [message for message in scarf_warnings if "encoding" in message]


def test_square_group_without_encoding_is_read_by_rows(
    write_h5ad, open_h5ad, conversions, scarf_warnings
):
    x = make_counts(N_FEATURES)
    assert not np.array_equal(x, x.T)
    path = write_h5ad(sp.csr_matrix(x + 1))
    write_sparse_group(path, "X", sp.csr_matrix(x), {})

    batches = read_batches(open_h5ad, path, batch_size=3)

    assert_batches_hold(batches, x, batch_size=3)
    assert conversions == []
    assert not [message for message in scarf_warnings if "encoding" in message]


def test_pointers_that_fit_neither_layout_are_read_by_rows_with_a_warning(
    write_h5ad, open_h5ad, import_h5ad, scarf_warnings
):
    x = make_counts(25)
    # The file has 20 cells, two whole batches, and a matrix of 25 rows. Such a
    # file imports its first 20 rows.
    path = write_h5ad(sp.csr_matrix(x[:20] + 1))
    write_sparse_group(path, "X", sp.csr_matrix(x), {})

    with open_h5ad(path) as reader:
        assert reader.nCells == 20
        batches = list(reader.consume(BATCH_SIZE))

    assert_batches_hold(batches, x[:20])
    (warning,) = [message for message in scarf_warnings if "encoding" in message]
    assert (
        "`indptr` of 26 entries fits neither the 20 cells nor the 7 features" in warning
    )
    np.testing.assert_array_equal(import_h5ad(path)["RNA/counts"][:], x[:20])
