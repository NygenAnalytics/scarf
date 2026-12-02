"""Summary statistics of a store: their values and the number of times the counts are read.

The stores are written in each test from a small count matrix into a store
that records every chunk read. The expected statistics are computed from that
matrix with numpy.
"""

import itertools
from collections import Counter

import dask.array as da
import numpy as np
import pytest
import zarr

import scarf
from scarf.assay import Assay, RNAassay
from scarf.metadata import MetaData
from scarf.utils import controlled_compute, show_dask_progress
from scarf.writers import create_cell_data, create_zarr_count_assay

GENES = [
    "MT-CO1",  # 0: mitochondrial
    "ACTB",  # 1
    "RPS6",  # 2: ribosomal
    "mt-Nd1",  # 3: mitochondrial
    "MTOR",  # 4
    "GAPDH",  # 5
    "CD3E",  # 6
    "RPL13",  # 7: ribosomal
    "LYZ",  # 8
    "RARE1",  # 9: found in two cells
    "NONE1",  # 10: found in no cell
]
MITOCHONDRIAL = [0, 3]
RIBOSOMAL = [2, 7]
N_CELLS = 14
CHUNKS = (4, 3)
# 4 row chunks and 4 column chunks; the last of each reaches past the matrix
ALL_CHUNKS = sorted(f"{i}.{j}" for i in range(4) for j in range(4))
# numpy counts in the integer of the platform, which numpy 1.26 makes 32 bits
# wide on Windows
COUNT_DTYPE = np.zeros(1, dtype=bool).sum().dtype


class RecordingStore(zarr.storage.KVStore):
    """An in-memory store that records every key that is read."""

    def __init__(self):
        super().__init__({})
        self.reads = []

    def __getitem__(self, key):
        self.reads.append(key)
        return super().__getitem__(key)


def chunk_reads(store, array_path="RNA/counts"):
    """Counts the reads of each chunk of an array, such as `2.0`."""
    prefix = array_path + "/"
    names = [x[len(prefix) :] for x in store.reads if x.startswith(prefix)]
    return Counter(x for x in names if not x.startswith("."))


def make_counts(dtype=np.uint32, seed=7):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 60, size=(N_CELLS, len(GENES)))
    x[rng.random(x.shape) < 0.3] = 0
    x[:, 1] += 1200  # every cell has more than 1,000 counts
    x[:, 9] = 0
    x[[2, 11], 9] = [3, 5]
    x[:, 10] = 0
    if np.dtype(dtype).kind == "f":
        return (x / 8).astype(dtype)
    return x.astype(dtype)


def write_counts(root, assay_name, x, names, workspace=None, chunks=CHUNKS):
    counts = create_zarr_count_assay(
        root,
        assay_name,
        workspace,
        chunks,
        x.shape[0],
        [f"id{i}" for i in range(x.shape[1])],
        names,
        dtype=str(x.dtype),
    )
    counts[:] = x


def write_store(x, workspace=None, adt=None, chunks=CHUNKS):
    """Writes a store with an RNA assay, and an ADT assay when `adt` holds its counts."""
    store = RecordingStore()
    root = zarr.group(store)
    ids = np.array([f"cell{i}" for i in range(x.shape[0])])
    create_cell_data(root, workspace, ids, ids)
    write_counts(root, "RNA", x, GENES[: x.shape[1]], workspace, chunks)
    if adt is not None:
        names = [f"ab{i}" for i in range(adt.shape[1])]
        write_counts(root, "ADT", adt, names, workspace, chunks)
    store.reads.clear()
    return store


def open_store(store, **kwargs):
    kwargs.setdefault("min_features_per_cell", 0)
    kwargs.setdefault("min_cells_per_feature", 2)
    kwargs.setdefault("mito_pattern", "^MT-")
    kwargs.setdefault("ribo_pattern", "^RPS|^RPL")
    return scarf.DataStore(store, default_assay="RNA", nthreads=2, **kwargs)


def column(store, path):
    return zarr.open_array(store=store, path=path, mode="r")


def assert_column(store, path, expected, dtype):
    found = column(store, path)
    assert found.dtype == np.dtype(dtype), path
    if np.dtype(dtype).kind == "f":
        np.testing.assert_allclose(found[:], expected, rtol=1e-12, atol=0, err_msg=path)
    else:
        np.testing.assert_array_equal(found[:], expected, err_msg=path)


def assert_cell_and_feature_statistics(store, x, min_cells=2, prefix=""):
    n_cells = (x > 0).sum(axis=0)
    assert_column(store, f"{prefix}RNA/featureData/nCells", n_cells, COUNT_DTYPE)
    assert_column(
        store, f"{prefix}RNA/featureData/dropOuts", x.shape[0] - n_cells, COUNT_DTYPE
    )
    assert_column(store, f"{prefix}RNA/featureData/I", n_cells > min_cells, "bool")
    totals = x.sum(axis=1).astype(np.float64)
    assert_column(store, f"{prefix}cellData/RNA_nCounts", totals, "float64")
    assert_column(
        store, f"{prefix}cellData/RNA_nFeatures", (x > 0).sum(axis=1), "float64"
    )
    mito = x[:, MITOCHONDRIAL].astype(np.float64).sum(axis=1)
    assert_column(
        store, f"{prefix}cellData/RNA_percentMito", 100 * mito / totals, "float64"
    )
    ribo = x[:, RIBOSOMAL].astype(np.float64).sum(axis=1)
    assert_column(
        store, f"{prefix}cellData/RNA_percentRibo", 100 * ribo / totals, "float64"
    )


def expected_feature_stats(x, cells, features):
    """Returns the statistics that `set_feature_stats` saves, with NaN for the other features."""
    totals = x.sum(axis=1).astype(np.float64)
    normed = 1000 * x[np.ix_(cells, features)] / totals[cells].reshape(-1, 1)
    n = (normed > 0).sum(axis=0).astype(np.float64)
    tot = normed.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        nz_mean = np.where(n > 0, tot / n, 0)
    values = {
        "normed_n": n,
        "normed_tot": tot,
        "avg": tot / x.shape[0],
        "nz_mean": nz_mean,
        "sigmas": normed.var(axis=0),
    }
    full = {}
    for name, value in values.items():
        full[name] = np.full(x.shape[1], np.nan)
        full[name][features] = value
    return full


@pytest.mark.parametrize("dtype", [np.uint32, np.float32, np.float64])
def test_opening_a_new_store_reads_each_chunk_once(dtype):
    x = make_counts(dtype)
    store = write_store(x)

    open_store(store)

    assert chunk_reads(store) == dict.fromkeys(ALL_CHUNKS, 1)
    assert_cell_and_feature_statistics(store, x)


@pytest.mark.parametrize("dtype", [np.uint32, np.float64])
def test_a_new_store_is_read_one_row_chunk_after_the_other(dtype, monkeypatch):
    # Statistics of cells are complete for a row chunk once its chunks are
    # read. A pass that moves on before that keeps partial results in memory
    # for every chunk it has read. One thread runs the tasks in planned order.
    x = make_counts(dtype)
    store = write_store(x)
    # Two of the four stored column chunks of a row chunk fit in one block
    chunk_bytes = CHUNKS[0] * CHUNKS[1] * np.dtype(dtype).itemsize
    monkeypatch.setattr(scarf.assay, "STATISTICS_BLOCK_BYTES", 2 * chunk_bytes)

    scarf.DataStore(
        store,
        default_assay="RNA",
        nthreads=1,
        min_features_per_cell=0,
        mito_pattern="^MT-",
        ribo_pattern="^RPS|^RPL",
    )

    prefix = "RNA/counts/"
    names = [key[len(prefix) :] for key in store.reads if key.startswith(prefix)]
    row_chunks = [int(name.split(".")[0]) for name in names if name[0] != "."]
    assert sorted(row_chunks) == [0] * 4 + [1] * 4 + [2] * 4 + [3] * 4
    changes = sum(a != b for a, b in itertools.pairwise(row_chunks))
    assert changes == 3


@pytest.mark.parametrize("dtype", [np.uint32, np.float64])
def test_cells_per_feature_equals_the_sum_of_detected_values(dtype):
    x = make_counts(dtype)
    counts = da.from_array(x, chunks=CHUNKS)

    lazy = scarf.assay.cells_per_feature(counts)

    reference = (counts > 0).sum(axis=0)
    assert lazy.dtype == reference.dtype
    assert lazy.shape == (len(GENES),)
    found, expected = da.compute(lazy, reference)
    assert found.dtype == expected.dtype
    assert found.tolist() == expected.tolist() == (x > 0).sum(axis=0).tolist()


def test_each_assay_of_a_new_store_is_read_once():
    x = make_counts()
    adt = np.random.default_rng(1).integers(0, 9, size=(N_CELLS, 5)).astype(np.uint32)
    store = write_store(x, adt=adt)

    open_store(store)

    assert chunk_reads(store) == dict.fromkeys(ALL_CHUNKS, 1)
    adt_chunks = [f"{i}.{j}" for i in range(4) for j in range(2)]
    assert chunk_reads(store, "ADT/counts") == dict.fromkeys(adt_chunks, 1)
    assert_cell_and_feature_statistics(store, x)
    n_cells = (adt > 0).sum(axis=0)
    assert_column(store, "ADT/featureData/nCells", n_cells, COUNT_DTYPE)
    assert_column(store, "ADT/featureData/I", n_cells > 2, "bool")
    assert_column(store, "cellData/ADT_nCounts", adt.sum(axis=1), "float64")
    assert_column(store, "cellData/ADT_nFeatures", (adt > 0).sum(axis=1), "float64")
    # Percentages are computed for RNA assays only
    assert "ADT_percentMito" not in zarr.group(store)["cellData"]


def test_a_store_in_a_workspace_is_read_once():
    x = make_counts()
    store = write_store(x, workspace="ws")

    open_store(store, workspace="ws")

    assert chunk_reads(store, "matrices/RNA/counts") == dict.fromkeys(ALL_CHUNKS, 1)
    assert_cell_and_feature_statistics(store, x, prefix="ws/")


def test_opening_saves_the_same_columns_and_patterns_as_before():
    store = write_store(make_counts())

    ds = open_store(store)

    # The patterns are saved in the order mitochondrial, ribosomal
    assert list(ds.RNA.attrs["percentFeatures"].items()) == [
        ("RNA_percentMito", "^MT-"),
        ("RNA_percentRibo", "^RPS|^RPL"),
    ]
    assert sorted(ds.cells.columns) == [
        "I",
        "RNA_nCounts",
        "RNA_nFeatures",
        "RNA_percentMito",
        "RNA_percentRibo",
        "ids",
        "names",
    ]
    assert sorted(ds.RNA.feats.columns) == ["I", "dropOuts", "ids", "nCells", "names"]


def test_reopening_a_store_reads_no_chunk():
    store = write_store(make_counts())
    open_store(store)
    store.reads.clear()

    open_store(store)
    # A different threshold does not change statistics that are saved
    open_store(store, min_cells_per_feature=5)

    assert chunk_reads(store) == {}
    assert column(store, "RNA/featureData/I")[:].sum() == 9


def test_a_new_pattern_reads_only_the_chunks_of_its_features():
    x = make_counts()
    store = write_store(x)
    open_store(store)
    store.reads.clear()

    open_store(store, mito_pattern="^MTOR|^LYZ")

    # MTOR is feature 4 and LYZ feature 8: column chunks 1 and 2
    expected = [f"{i}.{j}" for i in range(4) for j in (1, 2)]
    assert chunk_reads(store) == dict.fromkeys(expected, 1)
    percent = 100 * x[:, [4, 8]].sum(axis=1) / x.sum(axis=1)
    assert_column(store, "cellData/RNA_percentMito", percent, "float64")
    assert zarr.group(store)["RNA"].attrs["percentFeatures"] == {
        "RNA_percentMito": "^MTOR|^LYZ",
        "RNA_percentRibo": "^RPS|^RPL",
    }


def test_two_new_patterns_share_one_pass_over_their_chunks():
    x = make_counts()
    store = write_store(x)
    open_store(store, mito_pattern="", ribo_pattern="")
    store.reads.clear()

    # ACTB is feature 1, GAPDH 5 and CD3E 6: column chunks 0, 1 and 2
    open_store(store, mito_pattern="^ACTB|^GAPDH", ribo_pattern="^GAPDH|^CD3E")

    expected = [f"{i}.{j}" for i in range(4) for j in (0, 1, 2)]
    assert chunk_reads(store) == dict.fromkeys(expected, 1)
    totals = x.sum(axis=1)
    assert_column(
        store,
        "cellData/RNA_percentMito",
        100 * x[:, [1, 5]].sum(axis=1) / totals,
        "float64",
    )
    assert_column(
        store,
        "cellData/RNA_percentRibo",
        100 * x[:, [5, 6]].sum(axis=1) / totals,
        "float64",
    )


def test_only_the_missing_statistics_are_computed_again():
    x = make_counts()
    store = write_store(x)
    ds = open_store(store)
    ds.cells.drop("RNA_nFeatures")
    # A marker in a saved column shows that the column is not written again
    marked = ds.cells.fetch_all("RNA_nCounts")
    marked[0] = -1
    ds.cells.insert("RNA_nCounts", marked, overwrite=True)
    store.reads.clear()

    ds = open_store(store)

    assert chunk_reads(store) == dict.fromkeys(ALL_CHUNKS, 1)
    assert_column(store, "cellData/RNA_nFeatures", (x > 0).sum(axis=1), "float64")
    assert ds.cells.fetch_all("RNA_nCounts")[0] == -1


@pytest.mark.parametrize(
    "pattern, message",
    [
        ("^ZZZ", "No matches found for pattern ^ZZZ"),
        # NONE1 has no counts in any cell
        ("^NONE1", "RNA_percentMito not added because not detected in any cell"),
    ],
)
def test_pattern_without_counts_is_saved_without_a_column(
    pattern, message, scarf_warnings
):
    store = write_store(make_counts())

    ds = open_store(store, mito_pattern=pattern)

    assert any(message in x for x in scarf_warnings)
    assert "RNA_percentMito" not in ds.cells.columns
    assert "RNA_percentRibo" in ds.cells.columns
    # The patterns are saved in the order mitochondrial, ribosomal
    assert list(ds.RNA.attrs["percentFeatures"].items()) == [
        ("RNA_percentMito", pattern),
        ("RNA_percentRibo", "^RPS|^RPL"),
    ]
    store.reads.clear()
    open_store(store, mito_pattern=pattern)
    assert chunk_reads(store) == {}


def test_interrupted_pass_saves_no_pattern_and_the_next_opening_computes_all(
    monkeypatch,
):
    x = make_counts()
    store = write_store(x)

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr("scarf.datastore.base_datastore.show_dask_progress", interrupted)
        patch.setattr("scarf.assay.show_dask_progress", interrupted)
        with pytest.raises(KeyboardInterrupt):
            open_store(store)

    root = zarr.group(store)
    assert dict(root["RNA"].attrs["percentFeatures"]) == {}
    assert "RNA_nCounts" not in root["cellData"]
    assert "nCells" not in root["RNA/featureData"]
    open_store(store)
    assert_cell_and_feature_statistics(store, x)


def test_minimum_count_warning_is_given_for_rna_assays_only(scarf_warnings):
    x = make_counts()
    x[3] = 0
    x[3, 1] = 7  # a cell with 7 counts, below the size factor of 1,000
    adt = np.ones((N_CELLS, 5), dtype=np.uint32)
    store = write_store(x, adt=adt)

    open_store(store)

    warnings = [x for x in scarf_warnings if "Minimum cell count" in x]
    assert warnings == [
        "Minimum cell count (7) is lower than size factor multiplier (1000)"
    ]


def test_cells_with_too_few_features_are_filtered_on_opening():
    x = make_counts()
    x[5, :] = 0
    x[5, [1, 5]] = 1500  # two features
    store = write_store(x)

    ds = open_store(store, min_features_per_cell=3)

    keep = np.ones(N_CELLS, dtype=bool)
    keep[5] = False
    assert ds.cells.fetch_all("I").tolist() == keep.tolist()
    assert_cell_and_feature_statistics(store, x)


@pytest.mark.parametrize("assay_class", [Assay, RNAassay])
def test_assay_built_on_its_own_has_feature_statistics(assay_class):
    x = make_counts()
    store = write_store(x)
    root = zarr.group(store)

    assay = assay_class(
        z=root,
        workspace=None,
        name="RNA",
        cell_data=MetaData(root["cellData"]),
        nthreads=2,
        min_cells_per_feature=5,
    )

    n_cells = (x > 0).sum(axis=0)
    assert sorted(assay.feats.columns) == ["I", "dropOuts", "ids", "nCells", "names"]
    assert assay.feats.fetch_all("nCells").tolist() == n_cells.tolist()
    assert assay.feats.fetch_all("dropOuts").tolist() == (N_CELLS - n_cells).tolist()
    assert assay.feats.fetch_all("I").tolist() == (n_cells > 5).tolist()
    assert chunk_reads(store) == dict.fromkeys(ALL_CHUNKS, 1)
    # Cell statistics belong to the DataStore
    assert sorted(root["cellData"].keys()) == ["I", "ids", "names"]


def test_percent_feature_added_later_reads_only_its_chunks():
    x = make_counts()
    store = write_store(x)
    ds = open_store(store)
    store.reads.clear()

    ds.RNA.add_percent_feature("^CD3E", "RNA_percentCD3")

    assert chunk_reads(store) == dict.fromkeys([f"{i}.2" for i in range(4)], 1)
    percent = 100 * x[:, 6] / x.sum(axis=1)
    assert_column(store, "cellData/RNA_percentCD3", percent, "float64")
    assert list(ds.RNA.attrs["percentFeatures"]) == [
        "RNA_percentMito",
        "RNA_percentRibo",
        "RNA_percentCD3",
    ]
    store.reads.clear()
    ds.RNA.add_percent_feature("^CD3E", "RNA_percentCD3")
    assert chunk_reads(store) == {}


@pytest.mark.parametrize("dtype", [np.uint32, np.float32, np.float64])
def test_feature_stats_read_each_chunk_once(dtype):
    x = make_counts(dtype)
    store = write_store(x)
    ds = open_store(store)
    store.reads.clear()

    ds.RNA.set_feature_stats("I")

    # NONE1 and RARE1, in column chunk 3, are not valid features: their
    # chunks hold no other feature and are not read.
    expected = [f"{i}.{j}" for i in range(4) for j in range(3)]
    assert chunk_reads(store) == dict.fromkeys(expected, 1)
    features = np.flatnonzero((x > 0).sum(axis=0) > 2)
    assert features.tolist() == list(range(9))
    stats = expected_feature_stats(x, np.arange(N_CELLS), features)
    for name, values in stats.items():
        assert_column(store, f"RNA/summary_stats_I/{name}", values, "float64")
    assert sorted(zarr.group(store)["RNA/summary_stats_I"].keys()) == sorted(stats)


def test_feature_stats_of_a_cell_selection_use_those_cells_only():
    x = make_counts()
    store = write_store(x)
    ds = open_store(store)
    selected = np.zeros(N_CELLS, dtype=bool)
    # No cell of the third row chunk (cells 8 to 11) is selected
    selected[[0, 1, 5, 6, 7, 12]] = True
    ds.cells.insert("chosen", selected)
    store.reads.clear()

    ds.RNA.set_feature_stats("chosen")

    expected = [f"{i}.{j}" for i in (0, 1, 3) for j in range(3)]
    assert chunk_reads(store) == dict.fromkeys(expected, 1)
    stats = expected_feature_stats(x, np.flatnonzero(selected), np.arange(9))
    # `avg` divides by the number of all cells
    for name, values in stats.items():
        assert_column(store, f"RNA/summary_stats_chosen/{name}", values, "float64")


def test_saved_feature_stats_are_not_computed_again():
    store = write_store(make_counts())
    ds = open_store(store)
    ds.RNA.set_feature_stats("I")
    store.reads.clear()

    ds.RNA.set_feature_stats("I")
    open_store(store).RNA.set_feature_stats("I")

    assert chunk_reads(store) == {}


def test_several_arrays_are_computed_with_one_read_of_shared_chunks():
    x = make_counts()
    store = write_store(x)
    counts = da.from_zarr(column(store, "RNA/counts"), inline_array=True)
    store.reads.clear()

    results = controlled_compute(
        [counts.sum(axis=1), (counts > 0).sum(axis=0), counts[:, :3].max()], 2
    )

    assert chunk_reads(store) == dict.fromkeys(ALL_CHUNKS, 1)
    assert isinstance(results, tuple) and len(results) == 3
    assert results[0].tolist() == x.sum(axis=1).tolist()
    assert results[1].tolist() == (x > 0).sum(axis=0).tolist()
    assert results[2] == x[:, :3].max()
    with_progress = show_dask_progress((counts.sum(axis=1), counts.sum(axis=0)), "", 2)
    assert with_progress[1].tolist() == x.sum(axis=0).tolist()


def test_one_array_is_computed_as_before():
    x = make_counts()
    counts = da.from_array(x, chunks=CHUNKS)

    result = controlled_compute(counts.sum(axis=0), 2)

    assert isinstance(result, np.ndarray)
    assert result.tolist() == x.sum(axis=0).tolist()
    assert show_dask_progress(counts.sum(), "", 1) == x.sum()
