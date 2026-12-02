"""The helpers that the Seurat HDF5 sources share with the H5AD reader.

A Seurat object can keep a matrix in an AnnData-style HDF5 file. Its sources
read the name of a table's index and the layout of a sparse matrix group as
the H5AD reader does, and quote values in their refusals through one function.
"""

import h5py
import numpy as np
import pytest

from scarf._readers._h5ad_columns import index_key, sparse_encoding
from scarf._readers._support.arguments import QUOTED_LIMIT, quoted_value
from scarf._readers._text import as_text

# The characters that a cut value keeps before its "...".
HEAD = (QUOTED_LIMIT - 3) // 2


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("gène", "gène"),
        ("gène".encode(), "gène"),
        (np.bytes_(b"csr_matrix"), "csr_matrix"),
        (np.str_("obs_names"), "obs_names"),
        (3, "3"),
    ],
)
def test_as_text_decodes_bytes_as_utf8_and_keeps_text(value, expected) -> None:
    found = as_text(value)
    assert found == expected
    assert type(found) is str


def test_as_text_raises_for_bytes_that_are_not_utf8() -> None:
    with pytest.raises(UnicodeDecodeError):
        as_text(b"g\xe8ne")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("CASS", "'CASS'"),
        (310, "310"),
        (None, "None"),
        (b"k\xe9", "b'k\\xe9'"),
        ("A" * (QUOTED_LIMIT - 2), "'" + "A" * (QUOTED_LIMIT - 2) + "'"),
        (
            "A" * (QUOTED_LIMIT - 1),
            "'" + "A" * (HEAD - 1) + "..." + "A" * (QUOTED_LIMIT - HEAD - 4) + "'",
        ),
    ],
)
def test_quoted_value_keeps_short_values_and_cuts_long_ones(value, expected) -> None:
    found = quoted_value(value)
    assert found == expected
    assert len(found) <= QUOTED_LIMIT == 80


def test_a_long_path_keeps_its_file_name() -> None:
    folder = "/data/" + "experiment_2026_lineage_" * 6
    first = quoted_value(f"{folder}/sample_1/counts.h5ad")
    second = quoted_value(f"{folder}/sample_2/counts.h5ad")
    assert len(first) == len(second) == QUOTED_LIMIT
    assert first.endswith("sample_1/counts.h5ad'") and first != second
    assert first.startswith("'/data/experiment_2026_lineage_")


def test_index_key_reads_the_name_that_anndata_records(tmp_path) -> None:
    with h5py.File(tmp_path / "tables.h5ad", "w") as h5:
        named = h5.create_group("obs")
        named.attrs["_index"] = "cell_id"
        fixed = h5.create_group("var")
        fixed.attrs["_index"] = np.bytes_(b"gene_ids")
        accented = h5.create_group("accented")
        accented.attrs["_index"] = "gène"
        unnamed = h5.create_group("unnamed")
        dataset = h5.create_dataset("X", data=np.zeros(2))
        dataset.attrs["_index"] = "not a table"

        assert index_key(named) == "cell_id"
        assert index_key(fixed) == "gene_ids"
        assert type(index_key(fixed)) is str
        assert index_key(accented) == "gène"
        assert index_key(unnamed) is None
        # Only a group is a table: a dataset, or a member that is missing, has
        # no index name.
        assert index_key(dataset) is None
        assert index_key(h5.get("missing")) is None


@pytest.mark.parametrize("variable_length", [False, True])
def test_index_key_refuses_a_name_that_is_not_utf8(
    tmp_path, monkeypatch, variable_length
) -> None:
    monkeypatch.chdir(tmp_path)
    with h5py.File("refused.h5ad", "w") as h5:
        table = h5.create_group("var")
        if variable_length:
            # h5py reads such text as lone surrogates, one for each byte.
            table.attrs.create("_index", b"_ind\xe9", dtype=h5py.string_dtype())
        else:
            table.attrs["_index"] = np.bytes_(b"_ind\xe9")
        with pytest.raises(ValueError) as refused:
            index_key(table)
    assert type(refused.value) is ValueError
    assert str(refused.value) == (
        "H5AD column names must be UTF-8 text; the _index attribute of the var "
        "table of 'refused.h5ad' holds b'_ind\\xe9'"
    )


@pytest.mark.parametrize(
    ("attributes", "expected"),
    [
        ({"encoding-type": "csr_matrix"}, "csr"),
        ({"encoding-type": "csc_matrix"}, "csc"),
        ({"encoding-type": "CSC_Matrix"}, "csc"),
        ({"encoding-type": np.bytes_(b"csc_matrix")}, "csc"),
        ({"h5sparse_format": "csr"}, "csr"),
        ({"h5sparse_format": "csc"}, "csc"),
        ({"h5sparse_format": np.bytes_(b"CSC")}, "csc"),
        # AnnData's attribute decides where a group carries both.
        ({"encoding-type": "csr_matrix", "h5sparse_format": "csc"}, "csr"),
        ({"encoding-type": "array", "h5sparse_format": "csc"}, None),
        ({"encoding-type": "dataframe"}, None),
        ({"h5sparse_format": "coo"}, None),
        ({}, None),
    ],
)
def test_sparse_encoding_names_the_layout_of_a_matrix_group(
    tmp_path, attributes, expected
) -> None:
    with h5py.File(tmp_path / "matrix.h5ad", "w") as h5:
        group = h5.create_group("X")
        for name, value in attributes.items():
            group.attrs[name] = value
        assert sparse_encoding(group) == expected
