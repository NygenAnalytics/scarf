"""The table of assays that a reader builds from the type of each feature.

Each run of features of one type is a span of the table, and a span takes the
name of the assay that its type is known by. The expected tables are written
down, and the table of a file whose spans all hold two features or more is
compared with the one that the 10x readers build.
"""

from types import SimpleNamespace

import pandas as pd
import pytest

from scarf._readers._assay_names import (
    AUTO_ASSAY_NAMES,
    auto_name_feat_table,
    make_feat_table_from_types,
)
from scarf.readers import CrReader

TYPES = (
    ["Gene Expression"] * 3
    + ["Antibody Capture"] * 2
    + ["Gene Expression"]
    + ["Sample Tag"] * 2
)


def test_each_run_of_one_feature_type_is_a_span():
    table = make_feat_table_from_types(TYPES)

    assert table.index.tolist() == ["type", "start", "end", "nFeatures"]
    assert table.columns.tolist() == ["ASSAY1", "ASSAY2", "ASSAY3", "ASSAY4"]
    assert table.loc["type"].tolist() == [
        "Gene Expression",
        "Antibody Capture",
        "Gene Expression",
        "Sample Tag",
    ]
    assert table.loc["start"].tolist() == [0, 3, 5, 6]
    assert table.loc["end"].tolist() == [3, 5, 6, 8]
    assert table.loc["nFeatures"].tolist() == [3, 2, 1, 2]


@pytest.mark.parametrize(
    "types",
    [
        ["Gene Expression"] * 4,
        ["Gene Expression"] * 4 + ["Antibody Capture"] * 3,
        ["Peaks"] * 2 + ["Gene Expression"] * 5 + ["Peaks"] * 2,
        ["Custom"] + ["Gene Expression"] * 2,
    ],
    ids=["one assay", "two assays", "an assay in two spans", "a first span of one"],
)
def test_table_equals_the_one_that_the_10x_readers_build(types):
    by_reader = CrReader._make_feat_table(SimpleNamespace(feature_types=lambda: types))

    pd.testing.assert_frame_equal(make_feat_table_from_types(types), by_reader)


@pytest.mark.parametrize(
    ("types", "spans", "sizes"),
    [
        (["Gene Expression"], [("Gene Expression", 0, 1)], [1]),
        (
            ["Gene Expression", "Gene Expression", "Antibody Capture"],
            [("Gene Expression", 0, 2), ("Antibody Capture", 2, 3)],
            [2, 1],
        ),
        (["a", "b", "a"], [("a", 0, 1), ("b", 1, 2), ("a", 2, 3)], [1, 1, 1]),
    ],
    ids=["one feature", "a last span of one", "spans of one"],
)
def test_a_span_of_one_feature_is_kept_wherever_it_is(types, spans, sizes):
    table = make_feat_table_from_types(types)

    found = list(zip(table.loc["type"], table.loc["start"], table.loc["end"]))
    assert found == spans
    assert table.loc["nFeatures"].tolist() == sizes
    assert table.columns.tolist() == [f"ASSAY{n}" for n in range(1, len(spans) + 1)]


def test_a_table_needs_at_least_one_feature():
    with pytest.raises(ValueError, match="Cannot build an assay table without"):
        make_feat_table_from_types([])


def test_spans_take_the_assay_names_of_their_feature_types():
    table = make_feat_table_from_types(TYPES)

    named = auto_name_feat_table(table)

    # A type without a known name keeps the key of its span.
    assert named.columns.tolist() == ["RNA", "ADT", "RNA", "ASSAY4"]
    assert named.loc["start"].tolist() == [0, 3, 5, 6]
    # The table given is not renamed.
    assert table.columns.tolist() == ["ASSAY1", "ASSAY2", "ASSAY3", "ASSAY4"]


def test_a_name_map_names_a_type_or_the_key_of_a_span():
    table = make_feat_table_from_types(TYPES)

    named = auto_name_feat_table(
        table, {"Antibody Capture": "PROTEIN", "ASSAY4": "TAGS", "ASSAY1": "unused"}
    )

    # The name of a type wins over the name of the key of its span.
    assert named.columns.tolist() == ["RNA", "PROTEIN", "RNA", "TAGS"]


def test_the_names_that_the_10x_readers_give_are_kept():
    # The names in `CrReader.autoNames`, which files that import today rely on.
    for feature_type, name in {
        "Gene Expression": "RNA",
        "Peaks": "ATAC",
        "Antibody Capture": "ADT",
        "RNA": "RNA",
        "ADT": "ADT",
        "HTO": "HTO",
    }.items():
        assert AUTO_ASSAY_NAMES[feature_type] == name
    assert AUTO_ASSAY_NAMES["CRISPR Guide Capture"] == "CRISPR"
    assert AUTO_ASSAY_NAMES["Multiplexing Capture"] == "HTO"
