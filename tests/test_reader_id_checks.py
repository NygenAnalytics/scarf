"""The checks of IDs and names that the readers share.

A cell ID, feature ID or name that is not UTF-8 text, and a missing or blank
ID, are refused with a ValueError that names the place and the rows. Repeated
IDs are refused, or renamed on request. IDs that only look odd, such as the
text NA, are kept as the file holds them.
"""

import io
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

import scarf._readers._text as text_module
from scarf._readers._text import (
    FieldText,
    _identifier_texts,
    check_utf8,
    dataset_place,
    duplicate_cell_ids_option,
    duplicate_feature_ids_option,
    field_texts,
    require_unique_identifiers,
    unique_cell_identifiers,
    unique_feature_identifiers,
    utf8_texts,
)

# "Ünïcödé" and "細胞" (cells), whose characters take several bytes each.
_ACCENTED = "Ünïcödé"
_CELLS_WORD = "細胞"

_PLACE = "column 1 of 'barcodes.tsv'"
_CHECKS: dict[str, Callable[..., object]] = {
    "require_unique": lambda values, **place: require_unique_identifiers(
        values, "Cell IDs", **place
    ),
    "unique_cells": lambda values, **place: unique_cell_identifiers(
        np.asarray(values, dtype=object), "Cell IDs", "make_unique", **place
    ),
    "unique_features": lambda values, **place: unique_feature_identifiers(
        np.asarray(values, dtype=object), "Cell IDs", "error", **place
    ),
}


@pytest.mark.parametrize("check", list(_CHECKS.values()), ids=list(_CHECKS))
@pytest.mark.parametrize(
    ("values", "refusal"),
    [
        pytest.param(
            ["c0", float("nan"), "c2"],
            "must contain non-empty values; row 2 of column 1 of 'barcodes.tsv' is "
            "missing or blank",
            id="nan",
        ),
        pytest.param(
            np.array([0.5, np.nan, 2.5, np.nan], dtype=np.float32),
            "must contain non-empty values; rows 2 and 4 of column 1 of "
            "'barcodes.tsv' are missing or blank",
            id="float32-nan",
        ),
        pytest.param(
            # A space, and an ideographic space, which is blank too.
            ["c0", None, " ", "　"],
            "must contain non-empty values; rows 2, 3 and 4 of column 1 of "
            "'barcodes.tsv' are missing or blank",
            id="none-and-blanks",
        ),
        pytest.param(
            ["", "", "", "c3", " ", " ", " ", " "],
            "must contain non-empty values; rows 1, 2, 3, 5, 6 and 2 more of "
            "column 1 of 'barcodes.tsv' are missing or blank",
            id="the-first-rows-and-how-many-more",
        ),
        pytest.param(
            [b"c0", b"caf\xe9"],
            "must be UTF-8 text; row 2 of column 1 of 'barcodes.tsv' holds b'caf\\xe9'",
            id="latin-1",
        ),
        pytest.param(
            # A UTF-16 surrogate, which UTF-8 never encodes, after a blank ID.
            [b"c0", " ", b"\xed\xa0\x80"],
            "must be UTF-8 text; row 3 of column 1 of 'barcodes.tsv' holds "
            "b'\\xed\\xa0\\x80'",
            id="surrogate",
        ),
    ],
)
def test_the_shared_check_names_the_rows_of_the_ids_that_it_refuses(
    check, values, refusal
) -> None:
    with pytest.raises(ValueError) as refused:
        check(values, place=_PLACE)

    # A ValueError of its own, not the UnicodeDecodeError of a decode.
    assert type(refused.value) is ValueError
    assert str(refused.value) == f"Cell IDs {refusal}"


def test_the_shared_check_names_the_rows_alone_without_a_place() -> None:
    with pytest.raises(ValueError) as blank:
        require_unique_identifiers(np.array(["c0", ""]), "CSV cell IDs")
    with pytest.raises(ValueError) as not_text:
        require_unique_identifiers([b"\xff"], "CSV cell IDs")

    assert str(blank.value) == (
        "CSV cell IDs must contain non-empty values; row 2 is missing or blank"
    )
    assert (
        str(not_text.value) == "CSV cell IDs must be UTF-8 text; row 1 holds b'\\xff'"
    )


def test_the_shared_check_keeps_ids_that_merely_look_odd() -> None:
    values = ["NA", "nan", "None", "N/A", _ACCENTED, _CELLS_WORD]
    mixed = [*values, "café".encode(), 7, np.str_("seven")]

    texts = _identifier_texts(mixed, "Cell IDs", _PLACE)

    assert texts.tolist() == [*values, "café", "7", "seven"]
    # Text alone takes the check that skips the conversion, and gives the same.
    assert _identifier_texts(values, "Cell IDs", _PLACE).tolist() == values
    require_unique_identifiers(mixed, "Cell IDs", place=_PLACE)
    # Bytes and the str of one ID repeat it, as an import would store both.
    with pytest.raises(ValueError, match=r"^Cell IDs must contain unique values$"):
        require_unique_identifiers(["café".encode(), "café"], "Cell IDs")
    renamed = unique_cell_identifiers(
        np.array(["NA", "NA", "nan"], dtype=object), "Cell IDs", "make_unique"
    )
    assert renamed.tolist() == ["NA", "NA-1", "nan"]


def test_ids_of_more_than_one_dimension_are_refused() -> None:
    with pytest.raises(ValueError, match=r"^Cell IDs must be one-dimensional$"):
        require_unique_identifiers(np.array([["c0", "c1"], ["c2", "c3"]]), "Cell IDs")


def test_utf8_texts_decodes_bytes_and_names_the_first_that_are_not_text() -> None:
    assert utf8_texts(
        np.array([b"a", "b", 3, "é".encode()], dtype=object),
        "IDs must be UTF-8 text",
        "x",
    ) == ["a", "b", "3", "é"]
    with pytest.raises(ValueError) as refused:
        utf8_texts(np.array([b"ok", b"\xff", b"\xfe"]), "IDs must be UTF-8 text", "x")
    assert str(refused.value) == "IDs must be UTF-8 text; row 2 of x holds b'\\xff'"


def test_check_utf8_passes_text_and_names_the_first_bytes_that_are_not() -> None:
    # Text, numbers, missing values and bytes that are UTF-8 text all pass.
    held = np.array(["γδ", "δ".encode(), b"", None, 3, float("nan")], dtype=object)
    assert check_utf8(held, "IDs must be UTF-8 text", "x") is None
    assert check_utf8(np.array([b"a", b"bc"]), "IDs must be UTF-8 text", None) is None
    assert check_utf8(np.array([], dtype=object), "IDs must be UTF-8 text", "x") is None
    with pytest.raises(ValueError) as refused:
        check_utf8(
            np.array(["ok", b"caf\xe9", b"\xff"], dtype=object),
            "H5AD tables must hold UTF-8 text",
            "the obs column 'donor' of 'pbmc.h5ad'",
        )
    assert type(refused.value) is ValueError
    assert str(refused.value) == (
        "H5AD tables must hold UTF-8 text; row 2 of the obs column 'donor' of "
        "'pbmc.h5ad' holds b'caf\\xe9'"
    )


def test_utf8_texts_decodes_in_blocks_and_counts_rows_across_them(
    monkeypatch,
) -> None:
    # Blocks of two values, so the third block holds row 5.
    monkeypatch.setattr(text_module, "_DECODE_ROWS", 2)
    values = np.array([b"a", b"b", "é".encode(), b"d", b"e\xff", b"f"])

    with pytest.raises(ValueError) as refused:
        utf8_texts(values, "IDs must be UTF-8 text", "x")

    assert str(refused.value) == "IDs must be UTF-8 text; row 5 of x holds b'e\\xff'"
    assert utf8_texts(values[:4], "IDs must be UTF-8 text", "x") == ["a", "b", "é", "d"]


def test_utf8_texts_never_passes_a_decode_that_failed(monkeypatch) -> None:
    # Were the search for the bytes to find none, the decode's own error
    # would still stop the read.
    monkeypatch.setattr(text_module, "check_utf8", lambda *_args: None)
    with pytest.raises(UnicodeDecodeError):
        utf8_texts(np.array([b"\xff"]), "IDs must be UTF-8 text", "x")


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["A", "B", "A", "A", "C", "B"], ["A", "B", "A-1", "A-2", "C", "B-1"]),
        # A suffix that names another ID is skipped, wherever that ID is.
        (["A", "A", "A-1"], ["A", "A-2", "A-1"]),
        (["A-1", "A", "A"], ["A-1", "A", "A-2"]),
        (["A", "A", "A-1", "A-1"], ["A", "A-2", "A-1", "A-1-1"]),
        ([b"g", b"g"], ["g", "g-1"]),
    ],
)
def test_make_unique_renames_later_occurrences_in_file_order(
    scarf_warnings, values: list[object], expected: list[str]
) -> None:
    array = np.asarray(values, dtype=object)

    resolved = unique_feature_identifiers(array, "Feature IDs", "make_unique")

    assert list(resolved) == expected
    renamed = sum(
        str(before) != after
        for before, after in zip(
            [value.decode() if isinstance(value, bytes) else value for value in values],
            expected,
            strict=True,
        )
    )
    assert len(scarf_warnings) == 1
    assert f"{renamed} later occurrences were renamed" in scarf_warnings[0]
    assert "Feature names are unchanged" in scarf_warnings[0]


def test_identifiers_without_repeats_are_returned_unchanged(scarf_warnings) -> None:
    values = np.asarray([b"a", "b", 3], dtype=object)
    for mode in ("error", "make_unique"):
        assert unique_feature_identifiers(values, "Feature IDs", mode) is values
        assert unique_cell_identifiers(values, "Cell IDs", mode) is values
    assert scarf_warnings == []


def test_repeated_or_blank_identifiers_raise() -> None:
    repeated = np.asarray(["A", "A"], dtype=object)
    with pytest.raises(
        ValueError,
        match=(
            "Feature IDs must contain unique values; pass "
            "duplicate_feature_ids='make_unique'"
        ),
    ):
        unique_feature_identifiers(repeated, "Feature IDs", "error")
    # Renaming never fills in missing or blank IDs.
    for blank in (["A", "A", " "], ["A", None, "A"]):
        with pytest.raises(ValueError, match="must contain non-empty values"):
            unique_feature_identifiers(
                np.asarray(blank, dtype=object), "Feature IDs", "make_unique"
            )


def test_repeated_cell_ids_are_refused_or_renamed_by_their_own_option(
    scarf_warnings,
) -> None:
    repeated = np.asarray(["c1", "c2", "c1", "c1"], dtype=object)

    with pytest.raises(ValueError) as refused:
        unique_cell_identifiers(repeated, "H5AD cell IDs", "error")
    renamed = unique_cell_identifiers(repeated, "H5AD cell IDs", "make_unique")

    assert str(refused.value) == (
        "H5AD cell IDs must contain unique values; pass "
        "duplicate_cell_ids='make_unique' to rename repeated IDs"
    )
    assert renamed.tolist() == ["c1", "c2", "c1-1", "c1-2"]
    # The warning of renamed cell IDs says nothing of feature names.
    message = (
        "H5AD cell IDs repeat 1 values: 2 later occurrences were renamed with a "
        "numbered suffix, for example 'c1' to 'c1-1', 'c1' to 'c1-2'."
    )
    assert scarf_warnings == [message]


@pytest.mark.parametrize(
    ("validate", "option"),
    [
        (duplicate_feature_ids_option, "duplicate_feature_ids"),
        (duplicate_cell_ids_option, "duplicate_cell_ids"),
    ],
)
def test_the_options_for_repeated_ids_take_two_values(validate, option) -> None:
    assert validate("error") == "error"
    assert validate("make_unique") == "make_unique"
    # A subclass of str, such as a NumPy text scalar, gives plain text.
    assert type(validate(np.str_("make_unique"))) is str
    for value in ("unique", "Error", None, True, b"error"):
        with pytest.raises(ValueError) as refused:
            validate(value)
        assert str(refused.value) == (
            f"{option} must be 'error' or 'make_unique', not {value!r}"
        )


def test_dataset_place_names_a_dataset_and_its_file() -> None:
    assert dataset_place("pbmc.h5", "matrix/barcodes") == (
        "the dataset 'matrix/barcodes' of 'pbmc.h5'"
    )
    # A long path is cut to 80 characters and keeps the name of its file.
    place = dataset_place("/data/" + "run_" * 30 + "/pbmc.h5", "matrix/features/id")
    assert place.startswith("the dataset 'matrix/features/id' of '/data/run_run_")
    assert place.endswith("run_/pbmc.h5'")
    assert len(place) == len("the dataset 'matrix/features/id' of ") + 80


# The text that read_csv reads as missing by default, pandas' STR_NA_VALUES
# from pandas 2.2 to 3.1, but the empty field.
_MISSING_VALUE_TEXT = (
    "#N/A",
    "#N/A N/A",
    "#NA",
    "-1.#IND",
    "-1.#QNAN",
    "-NaN",
    "-nan",
    "1.#IND",
    "1.#QNAN",
    "<NA>",
    "N/A",
    "NA",
    "NULL",
    "NaN",
    "None",
    "n/a",
    "nan",
    "null",
)


@pytest.mark.parametrize("engine", ["c", "python"])
def test_field_text_keeps_every_text_that_pandas_reads_as_missing(engine) -> None:
    table = "id\tname\n" + "".join(f"{text}\t{text}\n" for text in _MISSING_VALUE_TEXT)

    frame = pd.read_csv(
        io.StringIO(table), sep="\t", converters={"id": FieldText}, engine=engine
    )
    ids = field_texts(frame["id"])

    assert ids.dtype == object
    assert ids.tolist() == list(_MISSING_VALUE_TEXT)
    assert all(type(text) is str for text in ids)
    # The column read without the converter holds a missing value in each row.
    assert frame["name"].isna().all()
    # A check of IDs then keeps them all.
    require_unique_identifiers(ids, "Cell IDs", place=_PLACE)


def test_field_texts_of_no_fields_and_of_blank_fields() -> None:
    assert field_texts([]).tolist() == []
    assert field_texts([]).dtype == object
    fields = [FieldText(""), FieldText(" x "), FieldText("007")]
    assert field_texts(fields).tolist() == ["", " x ", "007"]
    assert fields[1].text == " x "
