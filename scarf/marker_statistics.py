"""Marker statistics of library-size normalized counts.

`marker_statistics` compares each group of cells with all other cells, feature
by feature. The counts are read one stored column chunk at a time, and each
stored chunk is decompressed once. Only the values above zero are kept and
sorted: the cells without a count share the lowest rank, so their part of
every statistic follows from their number in each group.

Memory grows with the number of values above zero in the stored column chunk
that has most of them (the bytes of a count plus two for each value), and with
24 bytes for each selected cell and thread.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import zarr
from numba import njit
from numba.typed import List as TypedList
from scipy.stats import norm

from .utils import tqdmbar

# The sort takes the 64 bits of a value in six digits of eleven bits.
DIGIT_BITS = 11
N_DIGITS = 6

# Features differ widely in their number of values, so a thread takes a few of
# them at a time.
FEATURES_PER_TASK = 4

# Statistics of one feature and one group, in the order of the last axis of
# the result of `marker_statistics`.
STATISTICS = (
    "score",
    "mean",
    "mean_rest",
    "frac_exp",
    "frac_exp_rest",
    "fold_change",
    "p_value",
)


@njit(nogil=True, cache=True)
def nonzeros_by_feature(chunk, row_group, col_slot, n_slots, row_offsets_like):
    """Collects the nonzero values of one stored chunk, feature by feature.

    Args:
        chunk: The values of the stored chunk, with cells as rows.
        row_group: For each row of the chunk, the group of the cell. Below
            zero for a cell that is left out.
        col_slot: For each column of the chunk, the position of the feature
            among the selected features of the chunk. Below zero for a feature
            that is left out.
        n_slots: Number of selected features.
        row_offsets_like: An array of the type that holds a row of the chunk.

    Returns:
        The positions that divide the values by feature (`n_slots + 1` of
        them), the row of each value in the chunk, the values, and whether
        each of them is above zero. The rows of a feature are in increasing
        order.
    """
    n_rows, n_cols = chunk.shape
    # A first scan counts the values of each column, which tells where the
    # values of each feature go. Without a branch, the compiler turns the scan
    # into vector instructions.
    n_values = np.zeros(n_cols, dtype=np.int64)
    for i in range(n_rows):
        if row_group[i] < 0:
            continue
        for j in range(n_cols):
            n_values[j] += chunk[i, j] != 0
    indptr = np.zeros(n_slots + 1, dtype=np.int64)
    for j in range(n_cols):
        if col_slot[j] >= 0:
            indptr[col_slot[j] + 1] = n_values[j]
    for slot in range(n_slots):
        indptr[slot + 1] += indptr[slot]
    cursor = indptr[:-1].copy()
    rows = np.empty(indptr[n_slots], dtype=row_offsets_like.dtype)
    values = np.empty(indptr[n_slots], dtype=chunk.dtype)
    all_positive = True
    for i in range(n_rows):
        if row_group[i] < 0:
            continue
        for j in range(n_cols):
            value = chunk[i, j]
            if value != 0 and col_slot[j] >= 0:
                # False for a value below zero and for NaN
                if not value > 0:
                    all_positive = False
                position = cursor[col_slot[j]]
                rows[position] = i
                values[position] = value
                cursor[col_slot[j]] = position + 1
    return indptr, rows, values, all_positive


@njit(nogil=True, cache=True)
def sort_with_groups(keys, groups, n, keys_tmp, groups_tmp, histogram):
    """Sorts the bit patterns of positive values and keeps their groups alongside.

    Positive 64-bit floats order like their bit patterns read as unsigned
    integers. The sort distributes the patterns by one digit of `DIGIT_BITS`
    bits after the other, and skips a digit that is the same for every value.

    Args:
        keys: The bit patterns. The first `n` are sorted.
        groups: The group of each value.
        n: Number of values, at least one.
        keys_tmp: Working space for `n` bit patterns.
        groups_tmp: Working space for `n` groups.
        histogram: Working space of shape (`N_DIGITS`, `2 ** DIGIT_BITS`).

    Returns:
        True when the sorted patterns and their groups are in `keys` and
        `groups`, and False when they are in `keys_tmp` and `groups_tmp`.
    """
    mask = np.uint64((1 << DIGIT_BITS) - 1)
    histogram[:, :] = 0
    for i in range(n):
        key = keys[i]
        for digit in range(N_DIGITS):
            histogram[digit, (key >> np.uint64(digit * DIGIT_BITS)) & mask] += 1
    in_place = True
    for digit in range(N_DIGITS):
        counts = histogram[digit]
        shift = np.uint64(digit * DIGIT_BITS)
        if counts[(keys[0] >> shift) & mask] == n:
            continue
        start = 0
        for bucket in range(counts.shape[0]):
            count = counts[bucket]
            counts[bucket] = start
            start += count
        if in_place:
            src_keys, src_groups, dst_keys, dst_groups = (
                keys,
                groups,
                keys_tmp,
                groups_tmp,
            )
        else:
            src_keys, src_groups, dst_keys, dst_groups = (
                keys_tmp,
                groups_tmp,
                keys,
                groups,
            )
        for i in range(n):
            key = src_keys[i]
            bucket = (key >> shift) & mask
            position = counts[bucket]
            dst_keys[position] = key
            dst_groups[position] = src_groups[i]
            counts[bucket] = position + 1
        in_place = not in_place
    return in_place


@njit(nogil=True, cache=True, error_model="numpy")
def feature_statistics(
    values, groups, n, group_sizes, n_cells, keys_tmp, groups_tmp, histogram, out
):
    """Computes the statistics of one feature from its values above zero.

    Every other cell has the value zero. These cells share the lowest rank,
    so their rank sums follow from their number in each group.

    The standard deviation of the Mann-Whitney U statistic needs
    `n_cells**3` minus the sum of `t**3` over the groups of tied values, with
    `t` values in a group. That difference is taken as the sum of
    `3 * b * t * (b + t)`, where `b` values lie below the tied group. The two
    are equal, and the sum has no terms that cancel, so it keeps its precision
    with millions of tied zeros.

    Args:
        values: The normalized values above zero. The first `n` are used, and
            are reordered.
        groups: The group of the cell of each value. Reordered with `values`.
        n: Number of values above zero.
        group_sizes: Number of cells of each group.
        n_cells: Number of cells.
        keys_tmp: Working space for `n` 64-bit unsigned integers.
        groups_tmp: Working space for `n` groups.
        histogram: Working space of shape (`N_DIGITS`, `2 ** DIGIT_BITS`).
        out: Array of shape (groups, 7) that receives, for each group, the
            statistics in the order of `STATISTICS`. The last one is the z
            score of the Mann-Whitney U test in place of its p-value.
    """
    n_groups = group_sizes.shape[0]
    value_sum = np.zeros(n_groups)
    n_expressing = np.zeros(n_groups)
    rank_sum = np.zeros(n_groups)
    dense_rank_sum = np.zeros(n_groups)
    for k in range(n):
        value_sum[groups[k]] += values[k]
        n_expressing[groups[k]] += 1.0

    n_zero = n_cells - n
    dense_rank = 0.0
    if n_zero > 0:
        dense_rank = 1.0
        zero_rank = (n_zero + 1.0) / 2.0
        for x in range(n_groups):
            zeros = group_sizes[x] - n_expressing[x]
            rank_sum[x] = zeros * zero_rank
            dense_rank_sum[x] = zeros

    keys = values.view(np.uint64)
    if n > 0 and not sort_with_groups(keys, groups, n, keys_tmp, groups_tmp, histogram):
        keys = keys_tmp
        groups = groups_tmp
    tie_term = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and keys[j] == keys[i]:
            j += 1
        tied = float(j - i)
        below = n_zero + i
        dense_rank += 1.0
        average_rank = below + (tied + 1.0) / 2.0
        tie_term += 3.0 * below * tied * (below + tied)
        for k in range(i, j):
            rank_sum[groups[k]] += average_rank
            dense_rank_sum[groups[k]] += dense_rank
        i = j

    total_sum = 0.0
    total_expressing = 0.0
    total_mean_rank = 0.0
    for x in range(n_groups):
        total_sum += value_sum[x]
        total_expressing += n_expressing[x]
        total_mean_rank += dense_rank_sum[x] / group_sizes[x]
    for x in range(n_groups):
        n1 = group_sizes[x]
        n2 = n_cells - n1
        mean = value_sum[x] / n1
        mean_rest = (total_sum - value_sum[x]) / n2
        fold_change = mean / mean_rest
        if np.isnan(fold_change):
            fold_change = 0.0
        # Two-sided Mann-Whitney U test with the normal approximation, the
        # correction for ties and the continuity correction
        u = rank_sum[x] - n1 * (n1 + 1.0) / 2.0
        distance = max(abs(u - n1 * n2 / 2.0) - 0.5, 0.0)
        z = 0.0
        # Without two different values, or without cells outside the group,
        # there is no evidence of a difference.
        if tie_term > 0.0 and n2 > 0.0:
            z = distance / np.sqrt(
                n1 * n2 * tie_term / (12.0 * n_cells * (n_cells - 1.0))
            )
        out[x, 0] = (dense_rank_sum[x] / n1) / total_mean_rank
        out[x, 1] = mean
        out[x, 2] = mean_rest
        out[x, 3] = n_expressing[x] / n1
        out[x, 4] = (total_expressing - n_expressing[x]) / n2
        out[x, 5] = fold_change
        out[x, 6] = z


@njit(nogil=True, cache=True)
def rank_features(
    first,
    last,
    rows_by_chunk,
    values_by_chunk,
    indptr,
    chunk_first_row,
    row_group,
    row_divisor,
    size_factor,
    log_transform,
    group_sizes,
    n_cells,
    out,
):
    """Computes the statistics of the features `first` to `last - 1` of a column block.

    Args:
        first: Position of the first feature among the selected features of
            the block.
        last: Position after the last feature.
        rows_by_chunk: For each stored chunk of the block, the row of each
            value in the chunk, from `nonzeros_by_feature`.
        values_by_chunk: For each stored chunk, the counts above zero.
        indptr: For each stored chunk, the positions that divide its values by
            feature.
        chunk_first_row: The first row of each stored chunk in the matrix.
        row_group: The group of each row of the matrix.
        row_divisor: The value that divides the counts of each row.
        size_factor: The value that multiplies each count. Of the type of the
            counts when they are floats, so that the product is rounded as
            `norm_lib_size` rounds it.
        log_transform: Whether to take `log1p` of the normalized values.
        group_sizes: Number of cells of each group.
        n_cells: Number of cells.
        out: Array of shape (features of the block, groups, 7). See
            `feature_statistics`.
    """
    n_chunks = indptr.shape[0]
    largest = 0
    for j in range(first, last):
        n = 0
        for k in range(n_chunks):
            n += indptr[k, j + 1] - indptr[k, j]
        largest = max(largest, n)
    values = np.empty(largest, dtype=np.float64)
    groups = np.empty(largest, dtype=np.int32)
    keys_tmp = np.empty(largest, dtype=np.uint64)
    groups_tmp = np.empty(largest, dtype=np.int32)
    histogram = np.empty((N_DIGITS, 1 << DIGIT_BITS), dtype=np.int64)
    for j in range(first, last):
        n = 0
        for k in range(n_chunks):
            start, end = indptr[k, j], indptr[k, j + 1]
            if start == end:
                continue
            first_row = chunk_first_row[k]
            rows = rows_by_chunk[k]
            counts = values_by_chunk[k]
            for p in range(start, end):
                row = first_row + rows[p]
                value = np.float64(size_factor * counts[p]) / row_divisor[row]
                if log_transform:
                    value = np.log1p(value)
                values[n] = value
                groups[n] = row_group[row]
                n += 1
        feature_statistics(
            values,
            groups,
            n,
            group_sizes,
            n_cells,
            keys_tmp,
            groups_tmp,
            histogram,
            out[j],
        )


def _column_block_statistics(
    pool: ThreadPoolExecutor,
    counts: zarr.Array,
    first_col: int,
    cols: np.ndarray,
    row_starts: list[int],
    row_group: np.ndarray,
    row_divisor: np.ndarray,
    size_factor: np.generic,
    log_transform: bool,
    group_sizes: np.ndarray,
) -> np.ndarray:
    """Computes the statistics of the selected features of one stored column chunk.

    Args:
        pool: The threads that read and rank.
        counts: The stored counts, with cells as rows.
        first_col: The first column of the stored column chunk.
        cols: The selected columns, counted from `first_col`.
        row_starts: The first row of each stored row chunk with selected cells.
        row_group: See `rank_features`.
        row_divisor: See `rank_features`.
        size_factor: See `rank_features`.
        log_transform: See `rank_features`.
        group_sizes: Number of cells of each group.

    Returns:
        Array of shape (`len(cols)`, groups, 7). See `feature_statistics`.
    """
    n_rows, n_cols = counts.shape
    row_chunk, col_chunk = counts.chunks
    last_col = min(first_col + col_chunk, n_cols)
    n_slots = len(cols)
    col_slot = np.full(last_col - first_col, -1, dtype=np.int32)
    col_slot[cols] = np.arange(n_slots, dtype=np.int32)
    row_offsets_like = np.empty(0, dtype=np.uint16 if row_chunk <= 65536 else np.uint32)

    def read(first_row: int):
        last_row = min(first_row + row_chunk, n_rows)
        return nonzeros_by_feature(
            counts[first_row:last_row, first_col:last_col],
            row_group[first_row:last_row],
            col_slot,
            n_slots,
            row_offsets_like,
        )

    rows_by_chunk, values_by_chunk, indptr = TypedList(), TypedList(), []
    for chunk_indptr, rows, values, all_positive in pool.map(read, row_starts):
        if not all_positive:
            raise ValueError(
                f"'{counts.path}' holds a value below zero or NaN in the features "
                f"{first_col} to {last_col - 1}. The marker search ranks library-size "
                f"normalized counts, so each stored value has to be zero or above."
            )
        indptr.append(chunk_indptr)
        rows_by_chunk.append(rows)
        values_by_chunk.append(values)

    out = np.empty((n_slots, len(group_sizes), len(STATISTICS)))
    chunk_first_row = np.array(row_starts, dtype=np.int64)
    indptr_by_chunk = np.stack(indptr)
    n_cells = group_sizes.sum()

    def rank(first: int) -> None:
        rank_features(
            first,
            min(first + FEATURES_PER_TASK, n_slots),
            rows_by_chunk,
            values_by_chunk,
            indptr_by_chunk,
            chunk_first_row,
            row_group,
            row_divisor,
            size_factor,
            log_transform,
            group_sizes,
            n_cells,
            out,
        )

    list(pool.map(rank, range(0, n_slots, FEATURES_PER_TASK)))
    return out


def marker_statistics(
    counts: zarr.Array,
    cell_idx: np.ndarray,
    feat_idx: np.ndarray,
    cell_groups: np.ndarray,
    n_groups: int,
    cell_divisor: np.ndarray,
    size_factor: float,
    log_transform: bool,
    n_threads: int,
    msg: str = "Finding markers",
) -> np.ndarray:
    """Compares each group of cells with all other cells, for each feature.

    The values compared are `size_factor * count / divisor` of the cell, as
    `norm_lib_size` computes them, or `log1p` of that value.

    Args:
        counts: The stored counts, with cells as rows. Each value has to be
            zero or above.
        cell_idx: Rows of the cells to compare, without repeats.
        feat_idx: Columns of the features to compare, without repeats.
        cell_groups: The group of each cell of `cell_idx`, as a number from 0
            to `n_groups - 1`.
        n_groups: Number of groups. Each one needs at least one cell.
        cell_divisor: The value that divides the counts of each cell of
            `cell_idx`.
        size_factor: The value that multiplies each count.
        log_transform: Whether to take `log1p` of the normalized values.
        n_threads: Number of threads that read and rank.
        msg: Label of the progress bar.

    Returns:
        Array of shape (`len(feat_idx)`, `n_groups`, 7) with the statistics in
        the order of `STATISTICS`, for the features in the order of `feat_idx`.
    """
    if n_threads < 1:
        raise ValueError(f"`n_threads` has to be 1 or more, not {n_threads}.")
    cell_idx = np.asarray(cell_idx)
    feat_idx = np.asarray(feat_idx)
    n_rows = counts.shape[0]
    row_chunk, col_chunk = counts.chunks
    out = np.empty((len(feat_idx), n_groups, len(STATISTICS)))
    group_sizes = np.bincount(cell_groups, minlength=n_groups).astype(np.float64)
    if len(group_sizes) != n_groups or not group_sizes.all():
        raise ValueError(
            f"`cell_groups` has to hold each number from 0 to {n_groups - 1} at least "
            f"once, and no other number."
        )
    if n_groups == 0:
        return out

    # The group of the cell in each stored row, or -1 for a cell left out
    row_group = np.full(n_rows, -1, dtype=np.int32)
    row_group[cell_idx] = cell_groups
    row_divisor = np.ones(n_rows, dtype=np.float64)
    row_divisor[cell_idx] = cell_divisor
    row_starts = [
        first_row
        for first_row in range(0, n_rows, row_chunk)
        if (row_group[first_row : first_row + row_chunk] >= 0).any()
    ]
    # `norm_lib_size` multiplies float counts in their own type and integer
    # counts as integers. A 64-bit float gives the integer product exactly.
    factor_type = counts.dtype.type if counts.dtype.kind == "f" else np.float64
    feat_block = feat_idx // col_chunk
    with ThreadPoolExecutor(n_threads) as pool:
        for block in tqdmbar(np.unique(feat_block), desc=msg):
            positions = np.flatnonzero(feat_block == block)
            first_col = int(block) * col_chunk
            out[positions] = _column_block_statistics(
                pool,
                counts,
                first_col,
                feat_idx[positions] - first_col,
                row_starts,
                row_group,
                row_divisor,
                factor_type(size_factor),
                log_transform,
                group_sizes,
            )
    out[:, :, 6] = 2 * norm.sf(out[:, :, 6])
    return out
