"""The rule that renames feature ids which repeat.

The first occurrence of an id keeps it, and each later occurrence takes `-1`,
`-2`, ..., skipping a name that is taken. The expected ids are written down,
and anndata's `make_index_unique`, which the rule follows, gives the same.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from anndata.utils import make_index_unique

from scarf._readers._support.arguments import QUOTED_LIMIT, quoted_value
from scarf._readers._support.arrays import has_duplicates
from scarf._readers._text import as_text, unique_feature_identifiers, utf8_texts

RULE_CASES = {
    "one id twice": (["A", "B", "A", "C"], ["A", "B", "A-1", "C"]),
    "one id four times": (["A", "A", "A", "A"], ["A", "A-1", "A-2", "A-3"]),
    "two ids": (["A", "B", "B", "A", "B"], ["A", "B", "B-1", "A-1", "B-2"]),
    "suffixed name exists": (["A", "A-1", "A"], ["A", "A-1", "A-2"]),
    "suffixed name comes later": (
        ["A", "B", "A", "C", "A", "A-1"],
        ["A", "B", "A-2", "C", "A-3", "A-1"],
    ),
    "suffixed name repeats too": (
        ["A", "A", "A-1", "A-1"],
        ["A", "A-2", "A-1", "A-1-1"],
    ),
    "ids differ in case": (["a", "A", "a"], ["a", "A", "a-1"]),
    "text beside bytes": (["A", b"A", "B"], ["A", "A-1", "B"]),
    "non-ASCII bytes": (["γ".encode(), "γ", "δ"], ["γ", "γ-1", "δ"]),
    "numbers": ([5, 6, 5], ["5", "6", "5-1"]),
}


def renamed(messages):
    return [m for m in messages if "renamed with a numbered suffix" in m]


@pytest.mark.parametrize(("ids", "expected"), RULE_CASES.values(), ids=RULE_CASES)
def test_later_occurrences_take_a_numbered_suffix(scarf_warnings, ids, expected):
    values = np.array(ids, dtype=object)

    unique = unique_feature_identifiers(values, "Feature ids", "make_unique")

    assert unique.tolist() == expected
    assert len(set(expected)) == len(expected)
    assert all(type(i) is str for i in unique)
    assert len(renamed(scarf_warnings)) == 1
    # Applying the rule to its own result changes nothing.
    assert unique_feature_identifiers(unique, "Feature ids", "make_unique") is unique
    assert len(renamed(scarf_warnings)) == 1


TEXT_RULE_CASES = [
    name for name, (ids, _) in RULE_CASES.items() if all(type(i) is str for i in ids)
]


@pytest.mark.parametrize("case", TEXT_RULE_CASES)
def test_rule_gives_the_ids_that_anndata_gives(case):
    ids, _ = RULE_CASES[case]
    with warnings.catch_warnings():
        # anndata warns when a suffixed name already exists.
        warnings.simplefilter("ignore")
        by_anndata = make_index_unique(pd.Index(ids)).tolist()

    unique = unique_feature_identifiers(
        np.array(ids, dtype=object), "Feature ids", "make_unique"
    )

    assert unique.tolist() == by_anndata


def test_many_repeated_ids_match_anndata():
    rng = np.random.default_rng(3)
    ids = [f"g{i}" for i in rng.integers(0, 400, size=2000)]
    ids += [f"g{i}-{j}" for i, j in rng.integers(1, 4, size=(200, 2))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        by_anndata = make_index_unique(pd.Index(ids)).tolist()

    unique = unique_feature_identifiers(np.array(ids), "Feature ids", "make_unique")

    assert unique.tolist() == by_anndata
    assert len(set(unique.tolist())) == len(ids)


def test_warning_counts_the_renamed_ids(scarf_warnings):
    ids = np.array(["A", "B", "A", "B", "A", "C"])

    unique_feature_identifiers(ids, "Feature ids of the RNA assay", "make_unique")

    message = (
        "Feature ids of the RNA assay repeat 2 values: 3 later occurrences were "
        "renamed with a numbered suffix, for example 'A' to 'A-1', 'B' to 'B-1', "
        "'A' to 'A-2'. Feature names are unchanged."
    )
    assert renamed(scarf_warnings) == [message]


@pytest.mark.parametrize(
    "ids",
    [
        ["A", "B", "C"],
        np.array(["A", "B", "C"]),
        np.array([b"A", b"B", b"C"], dtype=object),
        np.array(["B", "A-1", "A"], dtype=object),
        [],
    ],
    ids=["list", "text array", "byte objects", "suffixed ids", "no ids"],
)
def test_unique_ids_are_returned_as_they_are(scarf_warnings, ids):
    assert unique_feature_identifiers(ids, "Feature ids", "make_unique") is ids
    assert not scarf_warnings


def test_repeated_ids_are_refused_when_asked():
    with pytest.raises(ValueError, match="Feature ids must contain unique values"):
        unique_feature_identifiers(np.array(["A", "A"]), "Feature ids", "error")


@pytest.mark.parametrize(
    ("ids", "refusal"),
    [
        (np.array(["A", "", "A"], dtype=object), "row 2 is missing or blank"),
        (np.array(["A", " ", None], dtype=object), "rows 2 and 3 are missing or blank"),
        (np.array([1.5, float("nan")]), "row 2 is missing or blank"),
        (np.array([b"A", b"\xff"], dtype=object), r"row 2 holds b'\\xff'"),
        (np.array([["A"], ["B"]]), "must be one-dimensional"),
    ],
    ids=[
        "empty",
        "blank and None",
        "NaN",
        "bytes that are not UTF-8",
        "two dimensions",
    ],
)
def test_ids_without_a_text_are_refused(ids, refusal):
    with pytest.raises(ValueError, match=f"Feature ids.*{refusal}"):
        unique_feature_identifiers(ids, "Feature ids", "make_unique")


def test_refusal_names_the_first_rows_and_counts_the_rest():
    ids = np.array(["A"] + [""] * 7, dtype=object)

    with pytest.raises(ValueError, match="rows 2, 3, 4, 5, 6 and 2 more are missing"):
        unique_feature_identifiers(ids, "Feature ids", "make_unique")


def test_text_of_values_names_the_first_row_that_is_not_utf8():
    assert utf8_texts(np.array([b"a", "b", 3], dtype=object), "Ids", None) == [
        "a",
        "b",
        "3",
    ]
    values = np.array([b"ok", b"\xff", b"\xfe"], dtype=object)
    with pytest.raises(
        ValueError, match=r"Ids must be UTF-8 text; row 2 of the file holds b'\\xff'"
    ):
        utf8_texts(values, "Ids must be UTF-8 text", "the file")


def test_quoted_value_cuts_a_long_value():
    assert quoted_value("abc") == "'abc'"
    quoted = quoted_value("a" * 60 + "b" * 60)
    assert quoted == "'" + "a" * 37 + "..." + "b" * 38 + "'"
    assert len(quoted) == QUOTED_LIMIT


def test_has_duplicates():
    assert has_duplicates(["b", "a", "b"])
    assert has_duplicates(np.array([3, 1, 2, 1]))
    assert not has_duplicates(np.array(["a", "b", "c"]))
    assert not has_duplicates(np.array(["c", "a", "b"]))
    assert not has_duplicates([])
    assert not has_duplicates(["a"])


def test_as_text_decodes_bytes():
    assert as_text("γδ".encode()) == "γδ"
    assert as_text(np.bytes_(b"abc")) == "abc"
    assert as_text("abc") == "abc"
    assert as_text(7) == "7"
