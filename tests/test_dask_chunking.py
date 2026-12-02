"""Blocks of several stored chunks in the passes that compute summary statistics.

The statistics must equal, bit for bit, those computed from one block per
stored chunk, which is how every release before read the counts. The tests
compute both from the same store and compare the stored bytes, and count the
requests that reach the store.
"""

import itertools

import dask.array as da
import numpy as np
import pytest
import zarr

import scarf
import scarf.assay
from scarf.writers import create_cell_data, create_zarr_count_assay


class RecordingStore(zarr.storage.KVStore):
    """An in-memory store that records the keys of every batched read."""

    def __init__(self):
        super().__init__({})
        self.requests = []

    def getitems(self, keys, **kwargs):
        keys = list(keys)
        self.requests.append(keys)
        return super().getitems(keys, **kwargs)

    def copy(self):
        other = RecordingStore()
        other._mutable_mapping.update(self._mutable_mapping)
        return other


def chunk_requests(store, array_path="RNA/counts"):
    """Returns the chunk names of each request for chunks of an array."""
    prefix = array_path + "/"
    requests = []
    for keys in store.requests:
        names = [x[len(prefix) :] for x in keys if x.startswith(prefix)]
        names = [x for x in names if not x.startswith(".")]
        if names:
            requests.append(names)
    return requests


def make_counts(rng, n_cells, n_features, dtype):
    """Returns counts in which no cell holds features 8 to 10 and 12 to 15.

    Feature 11 is then the only valid feature of its stored chunk when a
    chunk holds 2 to 5 columns, and the chunk after it holds no valid feature.
    Float values are not exact in binary, so their sums depend on the order
    of the additions.
    """
    x = rng.gamma(0.5, 4.0, size=(n_cells, n_features))
    x[rng.random(x.shape) < 0.6] = 0
    rare = rng.random(n_features) < 0.25
    x[:, rare] *= rng.random((n_cells, int(rare.sum()))) < 0.08
    x[:, 8:11] = 0
    x[:, 12:16] = 0
    x[:, 11] += 0.7
    # Every cell holds counts
    x[:, 0] += 1.5
    if np.dtype(dtype).kind in "ui":
        return np.ceil(x * 3).astype(dtype)
    return x.astype(dtype)


def gene_names(n_features):
    """Every fifth feature and features 16 to 31 are mitochondrial; features 0, 3, 4 and 7 are ribosomal.

    The run of mitochondrial features fills whole stored chunks of up to 16
    columns, so that their percentage sums many columns of one chunk.
    """
    names = []
    for i in range(n_features):
        if i % 5 == 1 or 16 <= i < 32:
            names.append(f"MT-G{i}")
        elif i in (0, 3, 4, 7):
            names.append(f"RPS{i}")
        else:
            names.append(f"GENE{i}")
    return names


def write_store(x, chunks):
    store = RecordingStore()
    root = zarr.group(store)
    ids = np.array([f"cell{i}" for i in range(x.shape[0])])
    create_cell_data(root, None, ids, ids)
    counts = create_zarr_count_assay(
        root,
        "RNA",
        None,
        chunks,
        x.shape[0],
        [f"id{i}" for i in range(x.shape[1])],
        gene_names(x.shape[1]),
        dtype=str(x.dtype),
    )
    counts[:] = x
    store.requests.clear()
    return store


def open_store(store, min_cells=3):
    return scarf.DataStore(
        store,
        default_assay="RNA",
        nthreads=2,
        min_features_per_cell=0,
        min_cells_per_feature=min_cells,
        mito_pattern="^MT-",
        ribo_pattern="^RPS",
    )


def stored_bytes(store):
    """Returns dtype, shape and bytes of every array that the statistics write."""
    root = zarr.group(store)
    arrays = {}

    def visit(name, node):
        if isinstance(node, zarr.Array) and not name.endswith("/counts"):
            values = node[:]
            arrays[name] = (str(node.dtype), node.shape, node.chunks, values.tobytes())

    root.visititems(visit)
    return arrays


def run_statistics(store, block_bytes, monkeypatch, cell_fraction=None):
    """Opens a copy of a store and computes feature statistics with blocks of a given size."""
    store = store.copy()
    with monkeypatch.context() as patch:
        patch.setattr(scarf.assay, "STATISTICS_BLOCK_BYTES", block_bytes)
        ds = open_store(store)
        ds.RNA.set_feature_stats("I")
        if cell_fraction is not None:
            rng = np.random.default_rng(5)
            ds.cells.insert("chosen", rng.random(ds.cells.N) < cell_fraction)
            ds.RNA.set_feature_stats("chosen")
    return store


@pytest.mark.parametrize(
    "n_cols, col_chunk, chunks_per_block, expected",
    [
        (10, 3, 2, (6, 4)),
        (10, 3, 3, (9, 1)),
        (10, 3, 4, (10,)),
        (10, 3, 100, (10,)),
        (9, 3, 2, (6, 3)),
        (4, 5, 2, (4,)),
        (6, 1, 4, (4, 2)),
    ],
)
def test_blocks_hold_neighboring_stored_chunks(
    n_cols, col_chunk, chunks_per_block, expected
):
    assert (
        scarf.assay.wide_column_blocks(n_cols, col_chunk, chunks_per_block) == expected
    )


def test_blocks_keep_apart_chunks_with_one_selected_feature_and_chunks_with_none():
    # Seven stored chunks of 2 columns, with 2, 2, 1, 0, 2, 2 and 1 selected columns
    feat_idx = np.array([0, 1, 2, 3, 5, 8, 9, 10, 11, 12])

    assert scarf.assay.wide_column_blocks(14, 2, 3, feat_idx) == (4, 2, 2, 4, 2)
    # Runs of chunks of one kind are cut at the largest block
    assert scarf.assay.wide_column_blocks(14, 2, 1, feat_idx) == (2,) * 7
    assert scarf.assay.wide_column_blocks(8, 2, 3, np.arange(8)) == (6, 2)
    assert scarf.assay.wide_column_blocks(8, 2, 3, np.array([], dtype=int)) == (6, 2)
    # Every chunk holds one selected feature
    assert scarf.assay.wide_column_blocks(8, 2, 3, np.array([1, 2, 5, 6])) == (
        2,
        2,
        2,
        2,
    )


@pytest.mark.parametrize("seed", range(20))
def test_blocks_follow_their_rules_for_any_selection(seed):
    rng = np.random.default_rng(seed)
    n_cols = int(rng.integers(1, 200))
    col_chunk = int(rng.integers(1, 12))
    chunks_per_block = int(rng.integers(1, 9))
    feat_idx = np.flatnonzero(rng.random(n_cols) < rng.choice([0.05, 0.4, 0.95]))

    blocks = scarf.assay.wide_column_blocks(
        n_cols, col_chunk, chunks_per_block, feat_idx
    )

    assert sum(blocks) == n_cols
    edges = np.cumsum((0, *blocks))
    selected = np.zeros(n_cols, dtype=bool)
    selected[feat_idx] = True
    for start, end in itertools.pairwise(edges):
        # A block starts on a stored chunk and holds whole chunks
        assert start % col_chunk == 0
        assert end % col_chunk == 0 or end == n_cols
        n_chunks = -(-(end - start) // col_chunk)
        assert n_chunks <= chunks_per_block
        per_chunk = [
            int(selected[i : i + col_chunk].sum()) for i in range(start, end, col_chunk)
        ]
        if n_chunks > 1:
            # Chunks in one block all hold no selected feature, or two or more each
            assert all(x == 0 for x in per_chunk) or all(x >= 2 for x in per_chunk)


def test_raw_data_keeps_one_block_per_stored_chunk():
    x = make_counts(np.random.default_rng(0), 23, 31, np.uint32)
    ds = open_store(write_store(x, (5, 4)))

    assert ds.RNA.rawData.chunksize == (5, 4)
    assert ds.RNA.rawData.chunks == ((5, 5, 5, 5, 3), (4,) * 7 + (3,))
    assert ds.RNA.rawData.npartitions == 40
    normed = ds.RNA.normed()
    assert normed.chunks[0] == (5, 5, 5, 5, 3)
    assert len(normed.chunks[1]) <= 8


def test_wide_blocks_keep_the_rows_of_the_stored_chunks(monkeypatch):
    x = make_counts(np.random.default_rng(0), 23, 31, np.uint32)
    ds = open_store(write_store(x, (5, 4)))
    # 5 x 4 values of 4 bytes are 80 bytes: three stored chunks fit in 250
    monkeypatch.setattr(scarf.assay, "STATISTICS_BLOCK_BYTES", 250)

    wide = ds.RNA._wide_raw_data()

    assert wide.chunks == ((5, 5, 5, 5, 3), (12, 12, 7))
    assert wide.dtype == ds.RNA.rawData.dtype
    np.testing.assert_array_equal(wide.compute(), x)
    assert ds.RNA._in_stored_column_chunks(wide) is wide


def test_float_counts_are_cut_back_to_stored_chunks_for_sums_along_features(
    monkeypatch,
):
    x = make_counts(np.random.default_rng(0), 23, 31, np.float64)
    ds = open_store(write_store(x, (5, 4)))
    monkeypatch.setattr(scarf.assay, "STATISTICS_BLOCK_BYTES", 500)

    wide = ds.RNA._wide_raw_data()
    stored = ds.RNA._in_stored_column_chunks(wide)

    assert wide.chunks == ((5, 5, 5, 5, 3), (12, 12, 7))
    assert stored.chunks == ds.RNA.rawData.chunks
    np.testing.assert_array_equal(stored.compute(), x)


def test_a_stored_chunk_larger_than_a_block_is_read_as_before(monkeypatch):
    x = make_counts(np.random.default_rng(0), 23, 31, np.uint32)
    ds = open_store(write_store(x, (5, 4)))
    # Fewer than two stored chunks of 80 bytes fit
    monkeypatch.setattr(scarf.assay, "STATISTICS_BLOCK_BYTES", 159)

    assert ds.RNA._wide_raw_data() is ds.RNA.rawData
    assert ds.RNA._wide_raw_data(np.arange(31)) is ds.RNA.rawData


def test_opening_a_store_reads_several_chunks_with_one_request(monkeypatch):
    x = make_counts(np.random.default_rng(1), 23, 31, np.uint32)
    store = write_store(x, (5, 4))
    monkeypatch.setattr(scarf.assay, "STATISTICS_BLOCK_BYTES", 250)

    open_store(store)

    requests = chunk_requests(store)
    # 5 row chunks, and blocks of 3, 3 and 2 column chunks
    assert sorted(len(x) for x in requests) == [2] * 5 + [3] * 10
    assert sorted(x for names in requests for x in names) == sorted(
        f"{i}.{j}" for i in range(5) for j in range(8)
    )
    for names in requests:
        rows = {x.split(".")[0] for x in names}
        cols = sorted(int(x.split(".")[1]) for x in names)
        assert len(rows) == 1
        assert cols == list(range(cols[0], cols[0] + len(cols)))


def test_feature_statistics_read_only_the_chunks_of_valid_features(monkeypatch):
    rng = np.random.default_rng(2)
    x = make_counts(rng, 23, 31, np.uint32)
    # No cell holds the features of the third and fourth column chunks
    x[:, 8:16] = 0
    store = write_store(x, (5, 4))
    monkeypatch.setattr(scarf.assay, "STATISTICS_BLOCK_BYTES", 10_000)
    ds = open_store(store, min_cells=0)
    valid = ds.RNA.feats.fetch_all("I")
    assert not valid[8:16].any()
    store.requests.clear()

    ds.RNA.set_feature_stats("I")

    read = sorted(x for names in chunk_requests(store) for x in names)
    with_valid_feature = sorted(
        f"{i}.{j}" for i in range(5) for j in range(8) if valid[j * 4 : j * 4 + 4].any()
    )
    assert read == with_valid_feature
    assert len(chunk_requests(store)) < len(read)


@pytest.mark.parametrize(
    "dtype, shape, chunks",
    [
        (np.uint32, (20, 29), (5, 4)),
        (np.float32, (20, 29), (5, 4)),
        (np.float64, (20, 29), (5, 4)),
        (np.float64, (20, 37), (5, 16)),
        (np.float32, (12, 23), (12, 3)),
        (np.float64, (10, 19), (5, 1)),
    ],
)
def test_statistics_equal_those_from_one_block_per_stored_chunk(
    dtype, shape, chunks, monkeypatch
):
    x = make_counts(np.random.default_rng(shape[0] + chunks[1]), *shape, dtype)
    store = write_store(x, chunks)

    # 1 byte: no two stored chunks fit, so `rawData` is used throughout
    reference = stored_bytes(run_statistics(store, 1, monkeypatch, cell_fraction=0.6))
    chunk_bytes = chunks[0] * chunks[1] * np.dtype(dtype).itemsize
    for chunks_per_block in (2, 1000):
        found = stored_bytes(
            run_statistics(
                store, chunks_per_block * chunk_bytes, monkeypatch, cell_fraction=0.6
            )
        )
        assert sorted(found) == sorted(reference)
        for name in reference:
            assert found[name] == reference[name], (name, chunks_per_block)
    assert "RNA/summary_stats_chosen/sigmas" in reference
    assert "cellData/RNA_percentRibo" in reference


def test_compared_matrices_hold_chunks_with_one_and_with_no_valid_feature():
    # The comparison above only means something when its matrices hold the
    # case that wider blocks would round differently.
    x = make_counts(np.random.default_rng(20 + 4), 20, 29, np.float64)
    ds = open_store(write_store(x, (5, 4)))
    valid = ds.RNA.feats.fetch_all("I")
    per_chunk = [int(valid[i : i + 4].sum()) for i in range(0, 29, 4)]
    assert per_chunk[2] == 1 and per_chunk[3] == 0 and max(per_chunk) >= 2


def test_single_selected_feature_of_a_chunk_is_summed_as_in_a_stored_chunk():
    # Values whose sum depends on the order of the additions
    rng = np.random.default_rng(3)
    x = rng.random((200, 10)) * 10.0 ** rng.integers(-6, 6, size=(200, 10))
    store = RecordingStore()
    array = zarr.create(shape=x.shape, chunks=(200, 2), dtype="f8", store=store)
    array[:] = x
    # Five stored chunks: the third holds one selected column, the others two
    feat_idx = np.array([0, 1, 2, 3, 5, 6, 7, 8, 9])
    cell_idx = np.arange(0, 200, 2)

    def reduced(counts):
        # Features, then cells, are selected as an assay normalizes them
        selected = counts[:, feat_idx][cell_idx, :]
        total, variance = da.compute(selected.sum(axis=0), selected.var(axis=0))
        return total.tobytes() + variance.tobytes()

    def in_blocks(blocks):
        return da.from_zarr(array, chunks=(200, blocks), name=f"wide-{blocks}")

    stored = reduced(da.from_zarr(array, inline_array=True))
    # A block that joins the third chunk with others adds its column row by
    # row, where a block of one column is added in pairs
    assert reduced(in_blocks((10,))) != stored
    assert reduced(in_blocks((4, 6))) != stored
    blocks = scarf.assay.wide_column_blocks(10, 2, 4, feat_idx)
    assert blocks == (4, 2, 4)
    assert reduced(in_blocks(blocks)) == stored


def test_subset_of_a_store_keeps_the_chunks_of_the_counts(tmp_path):
    x = make_counts(np.random.default_rng(4), 23, 31, np.uint32)
    ds = open_store(write_store(x, (5, 4)))
    ds.RNA.set_feature_stats("I")
    cells = np.array([0, 3, 4, 9, 15, 22])

    scarf.SubsetZarr(
        zarr_loc=str(tmp_path / "subset.zarr"), assays=[ds.RNA], cell_idx=cells
    ).dump()

    counts = zarr.open(str(tmp_path / "subset.zarr"), mode="r")["RNA/counts"]
    assert counts.chunks == (5, 4)
    np.testing.assert_array_equal(counts[:], x[cells])


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int16])
def test_narrow_counts_read_as_many_values_per_block_as_32_bit_counts(
    monkeypatch, dtype
):
    """The statistics work on 64-bit float copies, whatever the stored dtype.

    A block of narrow counts holds as many values as a block of 32-bit counts,
    so the memory a thread holds does not grow when the counts are narrower.
    """
    rng = np.random.default_rng(0)
    narrow = make_counts(rng, 23, 31, np.uint32).astype(dtype)
    wide_counts = narrow.astype(np.uint32)
    # 5 x 4 values of 4 bytes are 80 bytes: three stored chunks fit in 250
    monkeypatch.setattr(scarf.assay, "STATISTICS_BLOCK_BYTES", 250)

    narrow_blocks = open_store(write_store(narrow, (5, 4))).RNA._wide_raw_data()
    wide_blocks = open_store(write_store(wide_counts, (5, 4))).RNA._wide_raw_data()

    assert narrow_blocks.chunks == wide_blocks.chunks == ((5, 5, 5, 5, 3), (12, 12, 7))
    np.testing.assert_array_equal(narrow_blocks.compute(), narrow)


def test_statistics_follow_a_replaced_raw_data():
    """A caller may replace `rawData`; the statistics then read the new array."""
    x = make_counts(np.random.default_rng(2), 23, 31, np.uint32)
    ds = open_store(write_store(x, (5, 4)))
    assay = ds.RNA
    assay.set_feature_stats("I")
    tot_before = assay.z["summary_stats_I/normed_tot"][:]

    assay.rawData = assay.rawData * 2
    assert assay._wide_raw_data() is assay.rawData
    ds.cells.insert("doubled", np.ones(x.shape[0], dtype=bool), overwrite=True)
    assay.set_feature_stats("doubled")
    tot_after = assay.z["summary_stats_doubled/normed_tot"][:]

    # nCounts of the cells is unchanged, so normalized totals double.
    np.testing.assert_allclose(tot_after, 2 * tot_before)
