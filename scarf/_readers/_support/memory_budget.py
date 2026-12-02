"""Refuse a step that would hold more memory than its budget before it allocates.

A step that sizes its work raises a :class:`MemoryBudgetError` that names the
step, the bytes that it needs and the budget, so a call is refused before it
reads or writes what would not fit. A refusal closes naming the budget of
:func:`suggested_budget`, a quarter more than the bytes it needs rounded up to
a whole MiB, at which a rerun of the call passes the refused step; a refusal
within a part of the budget names none, and its caller restates it in terms of
the whole.
"""

from collections.abc import Callable
from typing import Any

__all__ = [
    "MemoryBudgetError",
    "admitted_need",
    "refusal_words",
    "suggested_budget",
]


#: A refusal names a budget of a whole number of these bytes, a mebibyte, so
#: that it reads as a budget that a user would type, such as ``"3M"``.
_NAMED_BUDGET_UNIT = 1024**2


def _with_headroom(needed_bytes: int) -> int:
    """Return ``needed_bytes`` and a quarter more, the budget that a refusal guarantees before it is rounded."""
    needed = max(1, int(needed_bytes))
    return needed + needed // 4


def suggested_budget(needed_bytes: int) -> int:
    """Return the memory budget that the refusal of a step that needs ``needed_bytes`` names.

    The budget is a quarter more than the bytes that the step needs, rounded
    up to a whole MiB. The quarter leaves room for a step whose blocks take a
    share of the budget, and so grow with it, and for the steps after it,
    which can need a little more than it, such as a read beside the
    allowance of its read; at least 1 MiB.
    """
    return -(-_with_headroom(needed_bytes) // _NAMED_BUDGET_UNIT) * _NAMED_BUDGET_UNIT


class MemoryBudgetError(MemoryError):
    """A step of a call would hold more memory than the call's budget, by the estimate that the step charges.

    The estimate counts the arrays that grow with the data and leaves out the
    memory of the interpreter and its libraries, so the budget plans the work
    rather than capping the process. ``str(error)`` is the step's words,
    ``error.args[0]``, closed with "Raise {setting} to at least {suggested}
    MiB.", with ", or {remedy}" before the period when the step can also be
    made smaller. It differs from ``args[0]`` whenever a setting is named, and
    words that already close with advice of their own, as code written for
    1.4.0 may give, are followed by this closing too.

    Attributes:
        needed_bytes: The estimated bytes that the call holds at the step
            that was refused: what it held before and the step's own charge.
            A step whose blocks take a share of the budget can need more at
            a larger budget; one that checks its plan at the budget that it
            names gives what it needs at the largest budget that the check
            refused. A count write whose producer hands it a batch beyond the
            producer's reservation names instead what the write would
            reserve with the batch.
        budget_bytes: The memory budget that the step would pass.
        item: What the step's charge was for, such as ``"the cells' IDs"``.
        suggested_budget_bytes: The budget that the refusal names: a
            quarter more than ``needed_bytes``, rounded up to a whole MiB. A
            rerun of the call with this budget passes the refused step, and
            a later step can need more.
        remedy: Another way to fit the budget that the message names, such
            as ``"pass a smaller cell_selection"``, or None.
        setting: The setting that the closing says to raise:
            ``"mem_budget"``, or another limit that ``budget_bytes`` is, such
            as a Seurat source's ``"maxBlockBytes"``; None for a part of the
            budget whose caller restates the refusal in terms of the whole,
            which then names no setting and closes with its own words.
    """

    def __init__(
        self,
        message: str,
        *,
        needed_bytes: int,
        budget_bytes: int,
        item: str,
        remedy: str | None = None,
        setting: str | None = "mem_budget",
    ) -> None:
        super().__init__(message)
        self.needed_bytes = int(needed_bytes)
        self.budget_bytes = int(budget_bytes)
        self.item = str(item)
        self.remedy = remedy or None
        self.setting = setting
        self.suggested_budget_bytes = suggested_budget(self.needed_bytes)

    def __str__(self) -> str:
        words = str(self.args[0]) if self.args else ""
        if self.setting is None:
            return words
        if words and not words.endswith("."):
            words += "."
        closing = (
            f"Raise {self.setting} to at least "
            f"{self.suggested_budget_bytes // _NAMED_BUDGET_UNIT} MiB"
        )
        if self.remedy:
            closing += f", or {self.remedy}"
        return f"{words} {closing}.".lstrip()

    def __reduce__(self) -> tuple[Any, tuple[Any, ...], dict[str, Any]]:
        # The arguments are those that 1.4.0 pickled, so its pickles load;
        # the remedy and setting come back with the rest of the state.
        return (
            _restore_memory_budget_error,
            (
                type(self),
                str(self.args[0]),
                self.needed_bytes,
                self.budget_bytes,
                self.item,
            ),
            self.__dict__,
        )


def _restore_memory_budget_error(
    error_type: type[MemoryBudgetError],
    message: str,
    needed_bytes: int,
    budget_bytes: int,
    item: str,
) -> MemoryBudgetError:
    """Rebuild a pickled MemoryBudgetError, whose fields are keywords; its pickled state restores the others."""
    error = MemoryBudgetError.__new__(error_type)
    MemoryBudgetError.__init__(
        error,
        message,
        needed_bytes=needed_bytes,
        budget_bytes=budget_bytes,
        item=item,
    )
    return error


def refusal_words(error: MemoryBudgetError) -> str:
    """Return the message of ``error`` without the sentences that close it with its bytes and its budget.

    A step that refuses inside a larger one, such as a conversion beside the
    data it converts, can close its own words with "It needs at least
    {needed_bytes} bytes." The larger step keeps the words before it and
    states the bytes of its whole budget after them, and its own refusal
    names the budget that they need.
    """
    return str(error.args[0]).removesuffix(
        f" It needs at least {error.needed_bytes} bytes."
    )


# The most budgets at which a step whose need grows with its budget is checked
# before its refusal is passed on: each is at least a quarter larger than the
# one before, so sixteen span a need 35 times the first.
_ADMISSION_CHECKS = 16


def admitted_need(admit: Callable[[int], object], refused: MemoryBudgetError) -> int:
    """Return a need of the step that ``admit`` refused, whose suggested budget it passes.

    ``admit(budget)`` checks the step at ``budget``, planning it but running
    nothing, and raises :class:`MemoryBudgetError` for a budget that it
    refuses. A step whose blocks take a share of the budget needs more at a
    larger budget, which can pass even the headroom of
    :func:`suggested_budget`: the step is checked at a quarter more than the
    need that ``refused`` names, the budget that its suggested budget rounds
    up, then at a quarter more than each need that a check names in turn,
    and the need at which the step passes is returned, for the step's
    refusal to name.

    A step that refuses 16 such budgets in a row keeps the need that
    ``refused`` named, as one that passes at no budget would.
    """
    needed = int(refused.needed_bytes)
    for _ in range(_ADMISSION_CHECKS):
        try:
            admit(_with_headroom(needed))
        except MemoryBudgetError as error:
            needed = int(error.needed_bytes)
        else:
            return needed
    return int(refused.needed_bytes)
