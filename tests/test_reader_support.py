"""The helpers that the ported readers take from ``scarf/_readers/_support``.

``has_duplicates`` is checked against ``np.unique``, the admission of a step
whose need grows with its budget against budgets worked out by hand, and the
largest window of rows against a sum of each window.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from scarf._readers._support import arrays
from scarf._readers._support.arguments import bool_argument
from scarf._readers._support.memory_budget import (
    MemoryBudgetError,
    admitted_need,
    refusal_words,
    suggested_budget,
)

_MIB = 1024**2


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("high", [1, 50, 2**40])
def test_has_duplicates_tells_whether_np_unique_drops_a_value(
    seed: int, high: int
) -> None:
    rng = np.random.default_rng(seed)
    drawn = rng.integers(-high, high + 1, size=int(rng.integers(0, 60)))
    # Drawn values, the same made distinct, ascending and descending, and as
    # finite floats, which is what the readers pass.
    distinct = np.unique(drawn)
    for values in (drawn, distinct, distinct[::-1], drawn / 4, distinct / 4):
        expected = len(np.unique(values)) != len(values)
        assert arrays.has_duplicates(values) is expected


def test_has_duplicates_at_the_ends_and_of_signed_zeros() -> None:
    assert arrays.has_duplicates(np.asarray([], dtype=np.int64)) is False
    assert arrays.has_duplicates(np.asarray([3])) is False
    assert arrays.has_duplicates(np.asarray([3, 3])) is True
    assert arrays.has_duplicates(np.asarray([3, 4])) is False
    assert arrays.has_duplicates(np.asarray([4, 3])) is False
    # A repeat among ascending values ends the shortcut for ascending arrays.
    assert arrays.has_duplicates(np.asarray([1, 2, 3, 3])) is True
    assert arrays.has_duplicates(np.asarray([4, 1, 2, 4])) is True
    assert arrays.has_duplicates(np.asarray([2**64 - 1, 0, 2**64 - 1], np.uint64))
    # np.unique counts -0.0 and 0.0 as one value.
    assert arrays.has_duplicates(np.asarray([0.0, 1.5, -0.0])) is True
    # Text IDs compare as text.
    assert arrays.has_duplicates(["c1", "c2", "c10"]) is False
    assert arrays.has_duplicates(["c1", "c2", "c1"]) is True


def test_a_larger_step_keeps_the_words_of_a_refusal_without_its_bytes() -> None:
    inner = MemoryBudgetError(
        "A row does not fit. It needs at least 3000000 bytes.",
        needed_bytes=3_000_000,
        budget_bytes=10,
        item="a row",
        remedy="pass fewer rows",
    )
    assert refusal_words(inner) == "A row does not fit."
    outer = MemoryBudgetError(
        f"{refusal_words(inner)} Beside 1000000 bytes, the import needs at least "
        "4000000 bytes.",
        needed_bytes=4_000_000,
        budget_bytes=10,
        item="a row",
    )
    # 4,000,000 and a quarter are 5,000,000 bytes, 4.77 MiB: five MiB.
    assert str(outer).count("Raise mem_budget") == 1
    assert str(outer).endswith("Raise mem_budget to at least 5 MiB.")
    # Words that close with the bytes of another need, or with none, stay whole.
    other = MemoryBudgetError(
        "A row does not fit. It needs at least 7 bytes.",
        needed_bytes=8,
        budget_bytes=1,
        item="a row",
    )
    assert refusal_words(other) == "A row does not fit. It needs at least 7 bytes."
    plain = MemoryBudgetError(
        "A row does not fit.", needed_bytes=8, budget_bytes=1, item="a row"
    )
    assert refusal_words(plain) == "A row does not fit."


def _growing_step(base: int, share: int) -> Callable[[int], None]:
    """Return a step that needs ``base`` bytes and a ``share``-th of its budget beside them."""

    def admit(budget: int) -> None:
        needed = base + budget // share
        if needed > budget:
            raise MemoryBudgetError(
                "The step does not fit.",
                needed_bytes=needed,
                budget_bytes=budget,
                item="the step",
            )

    return admit


def test_an_admitted_need_climbs_past_needs_that_grow_beyond_the_headroom() -> None:
    # A step that needs 10 MiB and half of its budget refuses 1 MiB needing
    # 11,010,048 bytes, and a quarter more, 13,762,560, needing 17,367,040;
    # at a quarter more than that, 21,708,800, it needs 21,340,160 and
    # passes, and its suggested budget, 21 MiB, rounds that up. It passes
    # from a byte below 20 MiB, whose half rounds down.
    admit = _growing_step(10 * _MIB, 2)
    with pytest.raises(MemoryBudgetError) as first:
        admit(_MIB)
    assert first.value.needed_bytes == 11_010_048
    with pytest.raises(MemoryBudgetError) as second:
        admit(13_762_560)
    assert second.value.needed_bytes == 17_367_040
    needed = admitted_need(admit, first.value)
    assert needed == 17_367_040
    assert suggested_budget(needed) == 21 * _MIB
    admit(21_708_800)
    admit(21 * _MIB)
    admit(20 * _MIB - 1)
    with pytest.raises(MemoryBudgetError):
        admit(20 * _MIB - 2)


def test_an_admitted_need_is_the_first_when_the_headroom_passes_its_step() -> None:
    # A step that needs 30 MB less a tenth of its budget names 29.9 MB at
    # 1 MB, and passes from 27,272,728 bytes, below it, so the suggested
    # budget of the first need passes.
    def admit(budget: int) -> None:
        needed = 30_000_000 - budget // 10
        if needed > budget:
            raise MemoryBudgetError(
                "The step does not fit.",
                needed_bytes=needed,
                budget_bytes=budget,
                item="the step",
            )

    with pytest.raises(MemoryBudgetError) as first:
        admit(1_000_000)
    assert first.value.needed_bytes == 29_900_000
    assert admitted_need(admit, first.value) == 29_900_000
    admit(29_900_000 + 29_900_000 // 4)
    admit(suggested_budget(29_900_000))


def test_an_admitted_need_of_a_step_that_never_passes_is_its_first_need() -> None:
    # A step that needs its budget and a byte more refuses each budget, so
    # it keeps the need that it named first, after 16 checks.
    checked: list[int] = []
    step = _growing_step(1, 1)

    def admit(budget: int) -> None:
        checked.append(budget)
        step(budget)

    with pytest.raises(MemoryBudgetError) as first:
        step(10)
    assert admitted_need(admit, first.value) == first.value.needed_bytes == 11
    assert len(checked) == 16
    # Each check is a quarter more than the need before it, unrounded: 11
    # and 2, then 14 and 3, 18 and 4.
    assert checked[:3] == [13, 17, 22]
    assert all(later > earlier for earlier, later in zip(checked, checked[1:]))


def test_max_window_nnz_is_the_most_values_of_any_run_of_rows() -> None:
    # Rows of 2, 0, 5 and 1 values.
    cumulative = np.asarray([0, 2, 2, 7, 8], dtype=np.int64)
    assert arrays.max_window_nnz(cumulative, 1) == 5
    assert arrays.max_window_nnz(cumulative, 2) == 6
    assert arrays.max_window_nnz(cumulative, 3) == 7
    assert arrays.max_window_nnz(cumulative, 4) == 8
    # A window of more rows than there are is all the rows.
    assert arrays.max_window_nnz(cumulative, 99) == 8
    assert type(arrays.max_window_nnz(cumulative, 2)) is int
    # No rows hold no values, whatever the window.
    assert arrays.max_window_nnz(np.asarray([0]), 3) == 0
    # The pointers of a CSR matrix are such sums, in the dtype SciPy gave them.
    assert arrays.max_window_nnz(np.asarray([0, 3, 3, 4], dtype=np.int32), 2) == 3
    for window_rows in (0, -1):
        with pytest.raises(ValueError, match="window_rows must be positive"):
            arrays.max_window_nnz(cumulative, window_rows)


@pytest.mark.parametrize("seed", range(4))
def test_max_window_nnz_equals_the_largest_sum_of_each_window(seed: int) -> None:
    rng = np.random.default_rng(seed)
    counts = rng.integers(0, 40, size=int(rng.integers(1, 30)))
    cumulative = arrays.cumulative_nnz(counts)
    for window_rows in (1, 2, 5, len(counts), len(counts) + 3):
        expected = max(
            int(counts[start : start + window_rows].sum())
            for start in range(max(1, len(counts) - window_rows + 1))
        )
        assert arrays.max_window_nnz(cumulative, window_rows) == expected


def test_assay_feature_ranges_groups_the_spans_of_each_assay() -> None:
    # The table that readers expose in `assayFeats`: one column for each span,
    # whose bounds can be NumPy integers.
    assay_feats = pd.DataFrame(
        [
            ["Gene Expression", "Antibody Capture", "Gene Expression", "Custom"],
            [np.int64(start) for start in (0, 3, 5, 6)],
            [np.int64(end) for end in (3, 5, 6, 8)],
            [3, 2, 1, 2],
        ],
        index=["type", "start", "end", "nFeatures"],
        columns=["RNA", "ADT", "RNA", "ASSAY4"],
    )

    ranges = arrays.assay_feature_ranges(assay_feats)

    assert ranges == {"RNA": ((0, 3), (5, 6)), "ADT": ((3, 5),), "ASSAY4": ((6, 8),)}
    # Assays come in the order of their first span.
    assert list(ranges) == ["RNA", "ADT", "ASSAY4"]
    assert all(
        type(bound) is int
        for spans in ranges.values()
        for span in spans
        for bound in span
    )


@pytest.mark.parametrize("value", [True, False, np.True_, np.bool_(False)])
def test_bool_argument_gives_a_python_boolean(value: object) -> None:
    found = bool_argument(value, "is_filtered")
    assert type(found) is bool
    assert found == bool(value)


@pytest.mark.parametrize("value", [1, 0, 1.0, "true", None, np.int64(1), [True]])
def test_bool_argument_refuses_what_is_not_a_boolean(value: object) -> None:
    with pytest.raises(TypeError) as refused:
        bool_argument(value, "is_filtered")
    assert str(refused.value) == "is_filtered must be a boolean"
