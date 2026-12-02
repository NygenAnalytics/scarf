from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import pandas as pd


def has_duplicates(values: Any) -> bool:
    """Return whether a one-dimensional array repeats a value.

    Sorting and comparing neighbors stays fast where ``np.unique`` is slow on
    many distinct integers; increasing values skip the sort.
    """
    array = np.asarray(values)
    if array.size < 2:
        return False
    ordered = array if np.all(array[1:] > array[:-1]) else np.sort(array)
    return bool(np.any(ordered[1:] == ordered[:-1]))


def checked_sparse_cast(values: np.ndarray, dtype: Any) -> np.ndarray:
    destination_dtype = np.dtype(dtype)
    if destination_dtype.kind in "biu" and values.size:
        if values.dtype.kind == "c":
            raise OverflowError(
                "Complex sparse values cannot use an integer destination dtype"
            )
        if values.dtype.kind == "f":
            if (
                not np.isfinite(values).all()
                or not np.equal(values, np.trunc(values)).all()
            ):
                raise OverflowError(
                    "Sparse values cannot be represented by the destination dtype"
                )
        if destination_dtype.kind == "b":
            lower, upper = 0, 1
        else:
            limits = np.iinfo(destination_dtype)
            lower, upper = limits.min, limits.max
        if values.min() < lower or values.max() > upper:
            raise OverflowError("Sparse values exceed the destination dtype")
    return values.astype(destination_dtype, copy=False)


def _canonical_64bit_integer_sparse(coo: Any) -> Any:
    from scipy.sparse import coo_matrix

    row = np.asarray(coo.row)
    column = np.asarray(coo.col)
    data = np.asarray(coo.data)
    if data.size == 0:
        canonical = coo_matrix(coo.shape, dtype=data.dtype)
        canonical.has_canonical_format = True
        return canonical
    order = np.lexsort((column, row))
    row = row[order]
    column = column[order]
    data = data[order]
    starts = np.flatnonzero(
        np.concatenate(
            (
                np.array([True]),
                (row[1:] != row[:-1]) | (column[1:] != column[:-1]),
            )
        )
    )
    ends = np.append(starts[1:], data.size)
    if starts.size == data.size:
        summed = data
    else:
        limits = np.iinfo(data.dtype)
        summed = np.empty(starts.size, dtype=data.dtype)
        for index, (start, end) in enumerate(zip(starts, ends, strict=True)):
            total = sum(int(value) for value in data[start:end])
            if total < limits.min or total > limits.max:
                raise OverflowError(
                    "Duplicate sparse values exceed supported integer dtypes"
                )
            summed[index] = total
    canonical = coo_matrix(
        (summed, (row[starts], column[starts])),
        shape=coo.shape,
    )
    canonical.has_canonical_format = True
    return canonical


def canonicalize_sparse(coo: Any, dtype: Any | None = None) -> Any:
    from scipy.sparse import coo_matrix, csr_matrix

    if bool(getattr(coo, "has_canonical_format", False)):
        if dtype is not None:
            coo.data = checked_sparse_cast(np.asarray(coo.data), dtype)
        return coo
    data = np.asarray(coo.data)
    if data.dtype.kind in "biu" and data.dtype.itemsize >= 8:
        canonical = _canonical_64bit_integer_sparse(coo)
    else:
        if data.dtype.kind in "biu":
            data = data.astype(np.uint64 if data.dtype.kind in "bu" else np.int64)
        # The CSR conversion sorts and sums in C++, far faster than the COO
        # lexsort. Integer sums do not depend on the order, and neither does a
        # matrix without duplicates. Other duplicates keep the COO sum, which
        # adds them in source order.
        canonical = csr_matrix((data, (coo.row, coo.col)), shape=coo.shape)
        if data.dtype.kind not in "biu" and canonical.nnz != data.size:
            canonical = coo_matrix((data, (coo.row, coo.col)), shape=coo.shape)
            canonical.sum_duplicates()
        else:
            # A canonical CSR converts to a COO in canonical order, but SciPy
            # marks that COO canonical only from 1.17.
            canonical = canonical.tocoo()
            canonical.has_canonical_format = True
    if dtype is not None:
        canonical.data = checked_sparse_cast(canonical.data, dtype)
    return canonical


def cumulative_nnz(row_nnz: np.ndarray) -> np.ndarray:
    """Return row-count prefix sums with a leading zero."""
    counts = np.asarray(row_nnz)
    cumulative = np.empty(counts.size + 1, dtype=np.int64)
    cumulative[0] = 0
    np.cumsum(counts, dtype=np.int64, out=cumulative[1:])
    return cumulative


def max_window_nnz(cumulative: np.ndarray, window_rows: int) -> int:
    """Return the largest stored-value count of any contiguous row window.

    Args:
        cumulative: Row-count prefix sums, such as a CSR ``indptr`` or the
            result of :func:`cumulative_nnz`.
        window_rows: Rows per window; windows are clipped to the row count.
    """
    if window_rows <= 0:
        raise ValueError("window_rows must be positive")
    width = min(int(window_rows), cumulative.size - 1)
    if width <= 0:
        return 0
    return int(np.max(cumulative[width:] - cumulative[:-width]))


def assay_feature_ranges(
    assay_feats: "pd.DataFrame",
) -> dict[str, tuple[tuple[int, int], ...]]:
    """Return the source feature ranges of each assay in first-seen order.

    Args:
        assay_feats: Assay table with one column per contiguous feature-type
            span and ``start`` and ``end`` rows, as readers expose it in
            ``assayFeats``. Spans that share an assay name belong to the same
            assay.

    Returns:
        Half-open ``(start, end)`` feature index ranges keyed by assay name.
    """
    ranges: dict[str, list[tuple[int, int]]] = {}
    for name, start, end in zip(
        assay_feats.columns,
        assay_feats.loc["start"],
        assay_feats.loc["end"],
        strict=True,
    ):
        ranges.setdefault(str(name), []).append((int(start), int(end)))
    return {name: tuple(spans) for name, spans in ranges.items()}


def _ragged_bounds(offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the start, the end and the missing flag of every ragged value."""
    offsets = np.asarray(offsets, dtype=np.int64)
    missing = offsets[1:] < 0
    ends = np.where(missing, 0, offsets[1:])
    # A missing value's end is -1, so each start is the last end before it.
    filled = np.maximum.accumulate(np.concatenate(([0], ends)))
    return filled[:-1], np.where(missing, filled[:-1], ends), missing


def take_ragged(
    data: np.ndarray, offsets: np.ndarray, order: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Reorder or choose ragged values: value ``i`` of the result is ``order[i]``.

    Value ``i`` occupies ``data[offsets[i]:offsets[i + 1]]``, and a missing
    value has an offset of -1 in its slot of ``offsets[1:]`` and no bytes.
    Only the chosen values' bytes are copied, so choosing a few values of a
    long field reads little.

    Returns:
        The bytes and offsets of the chosen values, missing where they are.
    """
    starts, ends, missing = _ragged_bounds(offsets)
    order = np.asarray(order, dtype=np.int64)
    starts, ends, missing = starts[order], ends[order], missing[order]
    new_offsets = np.zeros(len(order) + 1, dtype=np.int64)
    np.cumsum(ends - starts, out=new_offsets[1:])
    source = np.asarray(data, dtype=np.uint8)
    new_data = np.empty(int(new_offsets[-1]), dtype=np.uint8)
    if len(order):
        # Chosen values that follow one another in ``data`` are copied as one
        # slice, so the copy holds no index for each byte.
        firsts = np.concatenate(([0], np.flatnonzero(starts[1:] != ends[:-1]) + 1))
        lasts = np.append(firsts[1:], len(order)) - 1
        for first, last in zip(firsts.tolist(), lasts.tolist(), strict=True):
            new_data[new_offsets[first] : new_offsets[last + 1]] = source[
                starts[first] : ends[last]
            ]
    marked = new_offsets[1:].copy()
    marked[missing] = -1
    new_offsets[1:] = marked
    return new_data, new_offsets
