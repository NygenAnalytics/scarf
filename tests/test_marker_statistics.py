import math
from collections import Counter
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import zarr
from scipy.sparse import csc_matrix
from scipy.stats import mannwhitneyu, rankdata

from scarf import marker_statistics as kernels_module
from scarf import markers
from scarf.assay import norm_dummy, norm_lib_size
from scarf.marker_statistics import (
    DIGIT_BITS,
    N_DIGITS,
    STATISTICS,
    marker_statistics,
)

KERNEL_NAMES = (
    "nonzeros_by_feature",
    "sort_with_groups",
    "feature_statistics",
    "rank_features",
)
SIZE_FACTOR = 1000
ROUNDED = [name for name in STATISTICS if name != "p_value"]


@pytest.fixture(params=["compiled", "python"])
def kernels(request, monkeypatch):
    """Runs a test with the compiled kernels and with their Python source.

    Coverage traces the Python source only, and the two have to agree.
    """
    if request.param == "python":
        for name in KERNEL_NAMES:
            kernel = getattr(kernels_module, name)
            monkeypatch.setattr(
                kernels_module, name, getattr(kernel, "py_func", kernel)
            )
    return kernels_module


def example_counts(dtype="uint32"):
    """Counts of 150 cells and 30 features in 4 groups, with the edge cases of ranking."""
    rng = np.random.default_rng(11)
    n_cells, n_feats = 150, 30
    x = rng.poisson(0.4, (n_cells, n_feats))
    groups = rng.integers(0, 4, n_cells)
    # Counts in one group only
    x[:, 3] = 0
    x[groups == 2, 3] = 1
    # A single cell with a count
    x[:, 4] = 0
    x[17, 4] = 5
    # No zeros and many ties
    x[:, 5] = rng.integers(1, 3, n_cells)
    # No count in one group
    x[:, 9] = 0
    x[groups != 1, 9] = 2
    # No count at all
    x[:, 10] = 0
    # Cells with equal counts, which tie above zero
    x[40:60] = x[40]
    # A cell without counts
    x[7] = 0
    return x.astype(dtype), groups


def normalized(x, divisor, log_transform=False):
    """Library-size normalized values as `norm_lib_size` computes them from a numpy array."""
    values = norm_lib_size(SimpleNamespace(sf=SIZE_FACTOR, scalar=divisor), x)
    return np.log1p(values) if log_transform else values


def reference_statistics(values, groups):
    """Marker statistics of a dense matrix of values (cells x features), from numpy and SciPy."""
    group_set = np.unique(groups)
    out = np.empty((values.shape[1], len(group_set), len(STATISTICS)))
    dense_ranks = rankdata(values, method="dense", axis=0)
    mean_rank = np.array([dense_ranks[groups == g].mean(axis=0) for g in group_set])
    out[:, :, 0] = (mean_rank / mean_rank.sum(axis=0)).T
    # SciPy gives NaN for a feature with one value in all cells. Scarf gives 1:
    # such a feature holds no evidence of a difference.
    constant = (values == values[0]).all(axis=0)
    for n, g in enumerate(group_set):
        inside, rest = values[groups == g], values[groups != g]
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, n, 1] = inside.mean(axis=0)
            out[:, n, 2] = rest.mean(axis=0) if len(rest) else np.nan
            out[:, n, 3] = (inside > 0).mean(axis=0)
            out[:, n, 4] = (rest > 0).mean(axis=0) if len(rest) else np.nan
            fold_change = out[:, n, 1] / out[:, n, 2]
        out[:, n, 5] = np.where(np.isnan(fold_change), 0, fold_change)
        if len(rest):
            p_value = mannwhitneyu(
                inside, rest, alternative="two-sided", method="asymptotic", axis=0
            ).pvalue
        else:
            p_value = np.ones(values.shape[1])
        out[:, n, 6] = np.where(constant, 1.0, p_value)
    return out


def assert_statistics_equal(actual, expected):
    np.testing.assert_allclose(actual[..., :6], expected[..., :6], rtol=1e-12, atol=0)
    np.testing.assert_allclose(actual[..., 6], expected[..., 6], rtol=1e-9, atol=0)


def statistics_of(
    x,
    groups,
    cell_idx=None,
    feat_idx=None,
    chunks=(32, 8),
    counts=None,
    log_transform=False,
    n_threads=2,
):
    """Runs `marker_statistics` on a dense matrix, and returns the SciPy reference with it.

    `counts` is the stored array of `x`. By default, `x` in memory in `chunks`.
    """
    cell_idx = np.arange(x.shape[0]) if cell_idx is None else cell_idx
    feat_idx = np.arange(x.shape[1]) if feat_idx is None else feat_idx
    totals = x.sum(axis=1).astype(np.float64)
    group_set, codes = np.unique(groups[cell_idx], return_inverse=True)
    actual = marker_statistics(
        counts=zarr.array(x, chunks=chunks) if counts is None else counts,
        cell_idx=cell_idx,
        feat_idx=feat_idx,
        cell_groups=codes,
        n_groups=len(group_set),
        cell_divisor=totals[cell_idx],
        size_factor=SIZE_FACTOR,
        log_transform=log_transform,
        n_threads=n_threads,
    )
    # A cell without counts has the value zero for each feature.
    divisor = np.where(totals == 0, 1, totals)[cell_idx]
    values = normalized(x[cell_idx][:, feat_idx], divisor, log_transform)
    return actual, reference_statistics(values, codes)


def cell_subset(n_cells):
    """Two thirds of the cells, without any cell of the second stored row chunk."""
    keep = np.random.default_rng(2).random(n_cells) < 0.66
    keep[32:64] = False
    return np.flatnonzero(keep)


def feature_subset(n_feats):
    """Half of the features, without any feature of the third stored column chunk."""
    keep = np.random.default_rng(3).random(n_feats) < 0.5
    keep[16:24] = False
    keep[[0, 1]] = False
    keep[[3, 4, 5, 9, 10]] = True
    return np.flatnonzero(keep)


@pytest.mark.filterwarnings("ignore:(divide by zero|invalid value):RuntimeWarning")
@pytest.mark.parametrize("log_transform", [False, True])
@pytest.mark.parametrize("subset", ["all", "cells", "features", "cells and features"])
def test_statistics_match_scipy(kernels, subset, log_transform):
    x, groups = example_counts()
    cell_idx = cell_subset(x.shape[0]) if "cells" in subset else None
    feat_idx = feature_subset(x.shape[1]) if "features" in subset else None

    actual, expected = statistics_of(
        x, groups, cell_idx, feat_idx, log_transform=log_transform
    )

    assert_statistics_equal(actual, expected)
    # The example has to hold the edge cases, or the comparison proves little.
    assert np.isinf(expected[..., 5]).any()
    assert (expected[..., 6] == 1).any()
    assert (expected[..., 6] < 1e-6).any()


@pytest.mark.parametrize("dtype", ["int64", "float32", "float64"])
def test_statistics_do_not_depend_on_the_stored_type(dtype):
    x, groups = example_counts()
    stored = zarr.array(x.astype(dtype), chunks=(32, 8))

    actual, expected = statistics_of(x, groups, counts=stored)
    from_uint32, _ = statistics_of(x, groups)

    assert_statistics_equal(actual, expected)
    np.testing.assert_array_equal(actual, from_uint32)


@pytest.mark.parametrize(
    "chunks", [(32, 8), (150, 30), (1, 1), (7, 30), (150, 4), (4096, 512)]
)
def test_statistics_do_not_depend_on_the_stored_chunks(chunks):
    x, groups = example_counts()

    actual, expected = statistics_of(x, groups, chunks=chunks)
    in_small_chunks, _ = statistics_of(x, groups)

    assert_statistics_equal(actual, expected)
    np.testing.assert_array_equal(actual, in_small_chunks)


def test_statistics_do_not_depend_on_the_number_of_threads():
    x, groups = example_counts()

    one_thread, _ = statistics_of(x, groups, n_threads=1)
    five_threads, _ = statistics_of(x, groups, n_threads=5)

    np.testing.assert_array_equal(one_thread, five_threads)


def test_statistics_follow_the_order_of_the_features():
    x, groups = example_counts()
    feat_idx = np.random.default_rng(4).permutation(x.shape[1])

    actual, expected = statistics_of(x, groups, feat_idx=feat_idx)
    in_stored_order, _ = statistics_of(x, groups)

    assert_statistics_equal(actual, expected)
    np.testing.assert_array_equal(actual, in_stored_order[feat_idx])


def test_a_row_chunk_wider_than_16_bits_keeps_its_rows():
    # The row of a value in its chunk needs 32 bits here.
    n_cells = 70_000
    rng = np.random.default_rng(5)
    x = np.zeros((n_cells, 3), dtype=np.uint32)
    x[:, 0] = 1
    late_cells = np.arange(65_536, n_cells)
    x[late_cells, 1] = rng.integers(1, 4, len(late_cells))
    x[rng.choice(n_cells, 500, replace=False), 2] = 2
    groups = (np.arange(n_cells) >= 66_000).astype(int)

    actual, expected = statistics_of(x, groups, chunks=(n_cells, 3))

    assert_statistics_equal(actual, expected)


class CountingStore(dict):
    """A store in memory that counts how often each key is read."""

    def __init__(self):
        super().__init__()
        self.reads = Counter()

    def __getitem__(self, key):
        self.reads[key] += 1
        return super().__getitem__(key)


def test_each_stored_chunk_is_read_once_and_only_when_selected():
    x, groups = example_counts()
    store = CountingStore()
    counts = zarr.create(
        shape=x.shape, chunks=(32, 8), dtype=x.dtype, store=store, fill_value=0
    )
    counts[:] = x
    cell_idx, feat_idx = cell_subset(x.shape[0]), feature_subset(x.shape[1])
    store.reads.clear()

    actual, expected = statistics_of(x, groups, cell_idx, feat_idx, counts=counts)

    assert_statistics_equal(actual, expected)
    chunk_reads = {k: n for k, n in store.reads.items() if not k.startswith(".")}
    # The second row chunk and the third column chunk hold nothing selected.
    assert set(chunk_reads) == {
        f"{row}.{col}" for row in (0, 2, 3, 4) for col in (0, 1, 3)
    }
    assert set(chunk_reads.values()) == {1}


def test_a_count_times_the_size_factor_may_exceed_the_stored_type(kernels):
    # 1000 * 70 does not fit in 16 bits.
    x = np.array([[70, 30], [0, 100], [10, 90], [50, 50]], dtype=np.uint16)
    groups = np.array([0, 0, 1, 1])
    actual = marker_statistics(
        counts=zarr.array(x, chunks=(2, 2)),
        cell_idx=np.arange(4),
        feat_idx=np.arange(2),
        cell_groups=groups,
        n_groups=2,
        cell_divisor=np.full(4, 100.0),
        size_factor=SIZE_FACTOR,
        log_transform=False,
        n_threads=1,
    )

    # Feature 0 is 700, 0, 100 and 500 after normalization.
    np.testing.assert_array_equal(actual[0, :, 1], [350.0, 300.0])
    np.testing.assert_array_equal(actual[0, :, 2], [300.0, 350.0])
    np.testing.assert_array_equal(actual[0, :, 3], [0.5, 1.0])


def test_float_counts_are_multiplied_in_their_own_type(kernels):
    x = np.array([[0.1, 0.7], [0, 2.3], [0.3, 1.9], [0, 0.6]], dtype=np.float32)
    groups = np.array([0, 0, 1, 1])
    totals = x.sum(axis=1).astype(np.float64)
    expected = normalized(x, totals)
    # `norm_lib_size` rounds the product to 32 bits before the division.
    assert (expected != SIZE_FACTOR * x.astype(np.float64) / totals[:, None]).any()

    actual = marker_statistics(
        counts=zarr.array(x, chunks=(2, 2)),
        cell_idx=np.arange(4),
        feat_idx=np.arange(2),
        cell_groups=groups,
        n_groups=2,
        cell_divisor=totals,
        size_factor=SIZE_FACTOR,
        log_transform=False,
        n_threads=1,
    )

    # Each group has one cell with a count of feature 0, so no sum is rounded.
    np.testing.assert_array_equal(
        actual[0, :, 1], [expected[0, 0] / 2, expected[2, 0] / 2]
    )


@pytest.mark.parametrize("bad_value", [-1.0, np.nan])
def test_a_value_below_zero_or_nan_is_refused(bad_value):
    x, groups = example_counts("float32")
    x[100, 20] = bad_value
    with pytest.raises(ValueError, match="features 16 to 23.*zero or above"):
        statistics_of(x, groups)


def test_a_value_below_zero_outside_the_selection_is_passed_over():
    x, groups = example_counts("int64")
    cell_idx, feat_idx = cell_subset(x.shape[0]), feature_subset(x.shape[1])
    clean, _ = statistics_of(x, groups, cell_idx, feat_idx)
    # A cell and two features that are left out, in stored chunks that are read
    left_out_cell = np.setdiff1d(np.arange(64, 96), cell_idx)[0]
    first, second = 0, 1
    x[left_out_cell, feat_idx[0]] = -3
    # The total of the selected cell stays the same.
    x[cell_idx[0], second] += x[cell_idx[0], first] + 3
    x[cell_idx[0], first] = -3

    actual, _ = statistics_of(x, groups, cell_idx, feat_idx)

    np.testing.assert_array_equal(actual, clean)


def test_the_number_of_threads_has_to_be_positive():
    x, groups = example_counts()
    with pytest.raises(ValueError, match="`n_threads` has to be 1 or more, not 0"):
        statistics_of(x, groups, n_threads=0)


@pytest.mark.parametrize("cell_groups", [[0, 0, 2, 2], [0, 1, 2, 3]])
def test_each_group_needs_a_cell(cell_groups):
    with pytest.raises(ValueError, match="each number from 0 to 2 at least once"):
        marker_statistics(
            counts=zarr.array(np.ones((4, 2), dtype=np.uint32)),
            cell_idx=np.arange(4),
            feat_idx=np.arange(2),
            cell_groups=np.array(cell_groups),
            n_groups=3,
            cell_divisor=np.full(4, 2.0),
            size_factor=SIZE_FACTOR,
            log_transform=False,
            n_threads=1,
        )


def test_without_cells_there_are_no_statistics():
    actual = marker_statistics(
        counts=zarr.array(np.ones((4, 2), dtype=np.uint32)),
        cell_idx=np.array([], dtype=int),
        feat_idx=np.arange(2),
        cell_groups=np.array([], dtype=int),
        n_groups=0,
        cell_divisor=np.array([]),
        size_factor=SIZE_FACTOR,
        log_transform=False,
        n_threads=1,
    )
    assert actual.shape == (2, 0, len(STATISTICS))


def test_nonzeros_by_feature_match_a_scipy_csc_matrix(kernels):
    rng = np.random.default_rng(6)
    chunk = rng.poisson(0.3, (40, 12)).astype(np.uint32)
    row_group = rng.integers(-1, 3, 40).astype(np.int32)
    selected = np.array([1, 2, 5, 11])
    col_slot = np.full(12, -1, dtype=np.int32)
    col_slot[selected] = np.arange(4)

    indptr, rows, values, all_positive = kernels.nonzeros_by_feature(
        chunk, row_group, col_slot, 4, np.empty(0, dtype=np.uint16)
    )

    kept_rows = np.flatnonzero(row_group >= 0)
    expected = csc_matrix(chunk[kept_rows][:, selected])
    np.testing.assert_array_equal(indptr, expected.indptr)
    np.testing.assert_array_equal(rows, kept_rows[expected.indices])
    np.testing.assert_array_equal(values, expected.data)
    assert (rows.dtype, values.dtype) == (np.uint16, np.uint32)
    assert all_positive


@pytest.mark.parametrize("bad_value", [-2.0, np.nan])
def test_nonzeros_by_feature_tell_of_a_value_that_is_not_above_zero(kernels, bad_value):
    chunk = np.array([[0, 1.5], [bad_value, 0], [0, -0.0]])
    everything = np.zeros(3, dtype=np.int32), np.arange(2, dtype=np.int32), 2
    like = np.empty(0, dtype=np.uint32)

    indptr, rows, values, all_positive = kernels.nonzeros_by_feature(
        chunk, *everything, like
    )
    np.testing.assert_array_equal(indptr, [0, 1, 2])
    np.testing.assert_array_equal(rows, [1, 0])
    np.testing.assert_array_equal(values, [bad_value, 1.5])
    assert not all_positive

    # Without the row of the value
    without_row = np.array([0, -1, 0], dtype=np.int32)
    assert kernels.nonzeros_by_feature(chunk, without_row, *everything[1:], like)[3]


@pytest.mark.parametrize(
    "values, in_place",
    [
        # One value, and equal values: nothing to move
        ([3.5], True),
        ([2.0, 2.0, 2.0], True),
        # Values that differ in one digit are moved once.
        ([1.5, 1.0, 1.5, 1.0], False),
        # 1 and 2 differ in the two highest digits.
        ([2.0, 1.0, 2.0], True),
        # The smallest and largest floats above zero, and neighbors
        (
            [np.inf, 5e-324, 1.0, 1e300, np.nextafter(1.0, 2.0), 1e-300, 1.0, 0.5],
            None,
        ),
        (np.random.default_rng(7).lognormal(0, 3, 400).round(2) + 0.01, None),
    ],
)
def test_sort_with_groups_matches_a_stable_numpy_sort(kernels, values, in_place):
    values = np.array(values, dtype=np.float64)
    n = len(values)
    keys = values.copy().view(np.uint64)
    # Each value carries its position, which shows where the sort moved it.
    groups = np.arange(n, dtype=np.int32)
    keys_tmp = np.zeros(n, dtype=np.uint64)
    groups_tmp = np.zeros(n, dtype=np.int32)
    histogram = np.empty((N_DIGITS, 1 << DIGIT_BITS), dtype=np.int64)

    result = kernels.sort_with_groups(keys, groups, n, keys_tmp, groups_tmp, histogram)

    order = np.argsort(values, kind="stable")
    sorted_keys, sorted_groups = (keys, groups) if result else (keys_tmp, groups_tmp)
    np.testing.assert_array_equal(sorted_keys.view(np.float64), values[order])
    np.testing.assert_array_equal(sorted_groups, order)
    if in_place is not None:
        assert result == in_place


def feature_statistics_of(kernels, values, groups, group_sizes):
    n = len(values)
    out = np.empty((len(group_sizes), len(STATISTICS)))
    kernels.feature_statistics(
        np.array(values, dtype=np.float64),
        np.array(groups, dtype=np.int32),
        n,
        np.array(group_sizes, dtype=np.float64),
        float(sum(group_sizes)),
        np.empty(n, dtype=np.uint64),
        np.empty(n, dtype=np.int32),
        np.empty((N_DIGITS, 1 << DIGIT_BITS), dtype=np.int64),
        out,
    )
    return out


def test_feature_statistics_of_a_feature_ranked_by_hand(kernels):
    # Group 0 holds 0, 0 and 2. Group 1 holds 0, 1 and 2. The sorted values
    # 0, 0, 0, 1, 2, 2 have the average ranks 2, 2, 2, 4, 5.5, 5.5 and the dense
    # ranks 1, 1, 1, 2, 3, 3.
    out = feature_statistics_of(kernels, [2.0, 1.0, 2.0], [0, 1, 1], [3, 3])

    # U is 9.5 - 6 for group 0 and 11.5 - 6 for group 1, half a unit closer to
    # its mean of 4.5 after the continuity correction. Its variance is
    # 3 * 3 / 12 * (7 - (3**3 - 3 + 2**3 - 2) / (6 * 5)) = 4.5.
    z = 0.5 / math.sqrt(4.5)
    expected = [
        [5 / 11, 2 / 3, 1.0, 1 / 3, 2 / 3, 2 / 3, z],
        [6 / 11, 1.0, 2 / 3, 2 / 3, 1 / 3, 1.5, z],
    ]
    np.testing.assert_allclose(out, expected, rtol=1e-15, atol=0)


def test_feature_statistics_of_a_group_at_the_mean_rank(kernels):
    # Group 0 holds 3 and 0. Group 1 holds 1, 3 and 0. The average ranks of
    # 0, 0, 1, 3, 3 are 1.5, 1.5, 3, 4.5, 4.5, which gives U = 3 for both
    # groups, the mean of U.
    out = feature_statistics_of(kernels, [3.0, 1.0, 3.0], [0, 1, 1], [2, 3])

    expected = [
        [0.5, 1.5, 4 / 3, 0.5, 2 / 3, 1.125, 0.0],
        [0.5, 4 / 3, 1.5, 2 / 3, 0.5, 8 / 9, 0.0],
    ]
    np.testing.assert_allclose(out, expected, rtol=1e-15, atol=0)


@pytest.mark.filterwarnings("ignore:(divide by zero|invalid value):RuntimeWarning")
@pytest.mark.parametrize(
    "values, groups, group_sizes, expected",
    [
        # No cell has a count: no evidence, and a fold change of 0 / 0
        ([], [], [2, 3], [[0.5, 0, 0, 0, 0, 0, 0], [0.5, 0, 0, 0, 0, 0, 0]]),
        # Each cell has the same value: no evidence
        (
            [4.0] * 5,
            [0, 0, 1, 1, 1],
            [2, 3],
            [[0.5, 4, 4, 1, 1, 1, 0], [0.5, 4, 4, 1, 1, 1, 0]],
        ),
        # Counts in one group only: the other cells have a mean of zero
        (
            [1.0, 2.0],
            [0, 0],
            [2, 2],
            [
                [5 / 7, 1.5, 0, 1, 0, np.inf, 1.5 / math.sqrt(4 / 12 * (5 - 0.5))],
                [2 / 7, 0, 1.5, 0, 1, 0, 1.5 / math.sqrt(4 / 12 * (5 - 0.5))],
            ],
        ),
        # A single group has no other cells to compare with.
        ([1.0, 2.0], [0, 0], [3], [[1, 1, np.nan, 2 / 3, np.nan, 0, 0]]),
    ],
)
def test_feature_statistics_without_a_difference_to_test(
    kernels, values, groups, group_sizes, expected
):
    out = feature_statistics_of(kernels, values, groups, group_sizes)
    np.testing.assert_allclose(out, expected, rtol=1e-15, atol=0)


def test_z_score_keeps_its_precision_with_millions_of_zeros(kernels):
    # Seven cells with a count among three million: the cubes of the tie sizes
    # exceed what a 64-bit float holds exactly, and almost cancel.
    group_sizes = [1_000_000, 2_000_001]
    values = [1.0, 1.0, 2.0, 5.0, 5.0, 5.0, 9.0]
    groups = [0, 0, 0, 0, 1, 1, 1]

    out = feature_statistics_of(kernels, values, groups, group_sizes)

    # The same statistic in whole numbers and fractions
    n1, n2 = group_sizes
    n_cells = n1 + n2
    n_zero = n_cells - 7
    ties = [n_zero, 2, 1, 3, 1]
    average_ranks = [n_zero + Fraction(r) for r in (1.5, 1.5, 3, 5, 5, 5, 7)]
    rank_sum = (n1 - 4) * Fraction(n_zero + 1, 2) + sum(average_ranks[:4])
    u = rank_sum - Fraction(n1 * (n1 + 1), 2)
    distance = abs(u - Fraction(n1 * n2, 2)) - Fraction(1, 2)
    variance = Fraction(
        n1 * n2 * (n_cells**3 - sum(t**3 for t in ties)), 12 * n_cells * (n_cells - 1)
    )
    z = float(distance) / math.sqrt(variance)
    np.testing.assert_allclose(out[:, 6], [z, z], rtol=1e-14, atol=0)
    assert z > 1


# The marker search of a DataStore


@pytest.fixture
def clustered(write_store, load_datastore):
    """Returns a function that opens a store of the example counts with a `cluster` column."""

    def _open(dtype="uint32", **kwargs):
        x, groups = example_counts(dtype)
        ids = np.array([f"gene{i}" for i in range(x.shape[1])])
        path = write_store(
            "markers.zarr",
            [f"cell{i}" for i in range(x.shape[0])],
            {"RNA": (x, ids, ids)},
            chunk_size=(32, 8),
        )
        ds = load_datastore(path, **kwargs)
        ds.cells.insert("cluster", np.array([f"group{g}" for g in groups]))
        ds.cells.insert("one_cluster", np.full(len(groups), "all"))
        # The search on normalized values gives NaN for a cell without counts,
        # which `I` leaves out.
        in_subset = np.isin(np.arange(len(groups)), cell_subset(len(groups)))
        ds.cells.insert("subset", in_subset & ds.cells.fetch_all("I"))
        ds.cells.insert("every_cell", np.ones(len(groups), dtype=bool))
        feats = ds.RNA.feats
        feats.insert("subset", np.isin(np.arange(len(ids)), feature_subset(len(ids))))
        feats.insert("every_feature", np.ones(len(ids), dtype=bool))
        return ds, x, groups

    return _open


@pytest.fixture
def statistics_calls(monkeypatch):
    """Collects the arguments of each call of `marker_statistics` by the marker search."""
    calls = []

    def spy(**kwargs):
        calls.append(kwargs)
        return marker_statistics(**kwargs)

    monkeypatch.setattr(markers, "marker_statistics", spy)
    return calls


def by_feature(table):
    return table.set_index("feature_index").sort_index()


def assert_tables_match_reference(tables, expected, feat_idx, group_names):
    assert list(tables) == list(group_names)
    for n, group in enumerate(group_names):
        table = tables[group]
        assert list(table.columns) == ["feature_index", *STATISTICS]
        assert table["score"].is_monotonic_decreasing
        table = by_feature(table)
        np.testing.assert_array_equal(table.index, feat_idx)
        # The table holds each statistic but the p-value rounded to 5 decimals.
        np.testing.assert_allclose(
            table[ROUNDED], expected[:, n, :6], rtol=0, atol=5.01e-6
        )
        np.testing.assert_allclose(table["p_value"], expected[:, n, 6], rtol=1e-9)


@pytest.mark.parametrize(
    "cell_key, feat_key, norm_params",
    [
        ("I", "I", {}),
        ("I", "I", {"log_transform": True}),
        ("subset", "subset", {}),
        ("subset", "I", {"log_transform": True}),
        ("I", "subset", {"renormalize_subset": True}),
        ("every_cell", "every_feature", {}),
    ],
)
def test_marker_search_matches_scipy(
    clustered, statistics_calls, cell_key, feat_key, norm_params
):
    ds, x, groups = clustered()

    tables = ds.run_marker_search(
        group_key="cluster",
        cell_key=cell_key,
        feat_key=feat_key,
        skip_save=True,
        n_threads=3,
        **norm_params,
    )

    cell_idx = ds.cells.active_index(cell_key)
    feat_idx = ds.RNA.feats.active_index(feat_key)
    selected = x[cell_idx][:, feat_idx]
    if norm_params.get("renormalize_subset"):
        divisor = selected.sum(axis=1)
    else:
        divisor = x.sum(axis=1)[cell_idx]
    values = normalized(
        selected, np.where(divisor == 0, 1, divisor), norm_params.get("log_transform")
    )
    group_names, codes = np.unique(
        [f"group{g}" for g in groups[cell_idx]], return_inverse=True
    )
    expected = reference_statistics(values, codes)
    assert_tables_match_reference(tables, expected, feat_idx, group_names)
    assert len(statistics_calls) == 1
    assert statistics_calls[0]["n_threads"] == 3
    if cell_key == "every_cell":
        # The store filters neither of them out by default.
        assert (selected.sum(axis=1) == 0).any()
        assert (selected.sum(axis=0) == 0).any()


@pytest.mark.parametrize(
    "group_key, cell_key, feat_key, norm_params",
    [
        ("cluster", "I", "I", {}),
        ("cluster", "subset", "subset", {"log_transform": True}),
        ("cluster", "I", "subset", {"renormalize_subset": True}),
        ("one_cluster", "I", "I", {}),
    ],
)
def test_marker_search_matches_the_search_on_normalized_values(
    clustered, statistics_calls, monkeypatch, group_key, cell_key, feat_key, norm_params
):
    ds, _, _ = clustered()
    search = {
        "group_key": group_key,
        "cell_key": cell_key,
        "feat_key": feat_key,
        "skip_save": True,
    }
    from_counts = ds.run_marker_search(**search, **norm_params)
    assert len(statistics_calls) == 1

    # A wrapper computes the same values, and has the search rank what
    # `normed` returns.
    monkeypatch.setattr(
        ds.RNA, "normMethod", lambda assay, counts: norm_lib_size(assay, counts)
    )
    from_normed = ds.run_marker_search(**search, **norm_params)
    assert len(statistics_calls) == 1

    assert list(from_counts) == list(from_normed)
    for group in from_normed:
        actual, expected = (
            by_feature(from_counts[group]),
            by_feature(from_normed[group]),
        )
        pd.testing.assert_frame_equal(
            actual[ROUNDED], expected[ROUNDED], check_exact=True
        )
        np.testing.assert_allclose(actual["p_value"], expected["p_value"], rtol=1e-9)


def test_marker_search_saves_the_tables(clustered):
    ds, _, _ = clustered()
    tables = ds.run_marker_search(group_key="cluster", skip_save=True)

    assert ds.run_marker_search(group_key="cluster") is None

    for group, table in tables.items():
        saved = ds.zw[f"RNA/markers/I__cluster/{group}"]
        assert sorted(saved.array_keys()) == sorted(table.columns)
        for column in table.columns:
            np.testing.assert_array_equal(saved[column][:], table[column])


def test_marker_search_of_an_assay_without_normalization_matches_scipy(
    clustered, statistics_calls
):
    ds, x, groups = clustered(assay_types={"RNA": "Assay"})
    assert ds.RNA.normMethod is norm_dummy

    tables = ds.run_marker_search(
        group_key="cluster", skip_save=True, gene_batch_size=7
    )

    cell_idx = ds.cells.active_index("I")
    feat_idx = ds.RNA.feats.active_index("I")
    group_names, codes = np.unique(
        [f"group{g}" for g in groups[cell_idx]], return_inverse=True
    )
    expected = reference_statistics(x[cell_idx][:, feat_idx].astype(float), codes)
    assert_tables_match_reference(tables, expected, feat_idx, group_names)
    assert statistics_calls == []


def test_only_library_size_normalized_stored_counts_are_ranked_from_counts(clustered):
    ds, _, _ = clustered()
    assay = ds.RNA
    assert markers.can_rank_stored_counts(assay)

    assay.normMethod = norm_dummy
    assert not markers.can_rank_stored_counts(assay)
    assay.normMethod = norm_lib_size

    stored = assay.rawData
    assay.rawData = stored + 1
    assert not markers.can_rank_stored_counts(assay)
    assay.rawData = stored
    assert markers.can_rank_stored_counts(assay)


@pytest.mark.parametrize(
    "dtype, assay_type, expected",
    [
        ("float32", "RNA", True),
        ("float64", "RNA", True),
        # numba has no 16-bit floats and reads no foreign byte order.
        ("float16", "RNA", False),
        (">u4", "RNA", False),
        ("uint32", "ADT", False),
        ("uint32", "ATAC", False),
        ("uint32", "Assay", False),
    ],
)
def test_the_assay_and_its_stored_type_decide_how_markers_are_ranked(
    clustered, statistics_calls, dtype, assay_type, expected
):
    ds, _, _ = clustered(dtype, assay_types={"RNA": assay_type})

    assert markers.can_rank_stored_counts(ds.RNA) == expected
    tables = ds.run_marker_search(group_key="cluster", skip_save=True)

    assert len(statistics_calls) == expected
    assert len(tables) == 4
