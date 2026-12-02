"""The helpers that the Seurat matrix sources take from ``scarf/_readers/_support``.

``has_duplicates`` is checked against ``np.unique``, and the admission of a
step whose need grows with its budget against budgets worked out by hand.
"""

from collections.abc import Callable

import numpy as np
import pytest

from scarf._readers._support import arrays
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
