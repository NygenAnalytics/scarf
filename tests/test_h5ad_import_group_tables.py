"""H5AD import: obs and var tables whose text columns are HDF5 groups.

AnnData writes text of the pandas string dtype as a group of `values` and
`mask` (`nullable-string-array`), the index included, and a categorical as a
group of `codes` and `categories`. A table can then hold no plain dataset at
all. Most files here are built with h5py in the layout that AnnData documents,
and anndata reads them back to check that layout.
"""

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import scarf

N_CELLS = 12
N_FEATURES = 6
CELL_IDS = [f"bc{i}" for i in range(N_CELLS)]
GENE_IDS = [f"ENSG{i}" for i in range(N_FEATURES)]
SAMPLES = ["s1", None, "s2", "s1"] * 3
# "T cell" is the last category, which a code of -1 used as an index returns.
CELL_TYPE_CATEGORIES = ["B cell", "NK", "T cell"]
CELL_TYPE_CODES = [0, 2, -1, 1] * 3
SYMBOLS = ["Actb", None, "Lyz2", "Gapdh", None, "Cd3e"]
SYMBOLS_OR_IDS = ["Actb", "ENSG1", "Lyz2", "Gapdh", "ENSG4", "Cd3e"]


def make_counts():
    rng = np.random.default_rng(11)
    x = rng.poisson(1.0, size=(N_CELLS, N_FEATURES)).astype(np.float32)
    x[:, 0] += 1
    return x


def set_encoding(node, encoding_type, version):
    node.attrs["encoding-type"] = encoding_type
    node.attrs["encoding-version"] = version


def write_nullable_strings(parent, name, values):
    """Writes text as a `nullable-string-array`, with None as a masked row."""
    group = parent.create_group(name)
    set_encoding(group, "nullable-string-array", "0.1.0")
    text = group.create_dataset(
        "values",
        data=np.array(["" if v is None else v for v in values], dtype=object),
        dtype=h5py.string_dtype(),
    )
    set_encoding(text, "string-array", "0.2.0")
    mask = group.create_dataset("mask", data=np.array([v is None for v in values]))
    set_encoding(mask, "array", "0.2.0")


def write_categorical(parent, name, codes, categories):
    """Writes a categorical whose categories are a `nullable-string-array`."""
    group = parent.create_group(name)
    set_encoding(group, "categorical", "0.2.0")
    group.attrs["ordered"] = False
    stored_codes = group.create_dataset("codes", data=np.array(codes, dtype="int8"))
    set_encoding(stored_codes, "array", "0.2.0")
    write_nullable_strings(group, "categories", categories)


def write_table(h5, name, index, columns):
    """Writes a dataframe whose index is a `nullable-string-array`."""
    table = h5.create_group(name)
    set_encoding(table, "dataframe", "0.2.0")
    table.attrs["_index"] = "_index"
    table.attrs["column-order"] = np.array(columns, dtype=h5py.string_dtype())
    write_nullable_strings(table, "_index", index)
    return table


def write_csr(h5, x):
    matrix = sp.csr_matrix(x)
    group = h5.create_group("X")
    set_encoding(group, "csr_matrix", "0.1.0")
    group.attrs["shape"] = np.array(x.shape)
    group.create_dataset("data", data=matrix.data)
    group.create_dataset("indices", data=matrix.indices)
    group.create_dataset("indptr", data=matrix.indptr)


def write_group_only_file(path, x):
    """Writes a file in which no child of `obs` or `var` is a dataset."""
    with h5py.File(path, "w") as h5:
        write_csr(h5, x)
        obs = write_table(h5, "obs", CELL_IDS, ["sample", "cell_type"])
        write_nullable_strings(obs, "sample", SAMPLES)
        write_categorical(obs, "cell_type", CELL_TYPE_CODES, CELL_TYPE_CATEGORIES)
        var = write_table(h5, "var", GENE_IDS, ["gene_short_name"])
        write_nullable_strings(var, "gene_short_name", SYMBOLS)
        assert not [k for k in obs if isinstance(obs[k], h5py.Dataset)]
        assert not [k for k in var if isinstance(var[k], h5py.Dataset)]


def assert_store_matches_what_was_written(store, x):
    cells, features = store["cellData"], store["RNA/featureData"]
    assert cells["ids"][:].tolist() == CELL_IDS
    assert cells["names"][:].tolist() == CELL_IDS
    assert cells["I"][:].tolist() == [True] * N_CELLS
    assert cells["sample"][:].tolist() == ["s1", "nan", "s2", "s1"] * 3
    assert cells["cell_type"][:].tolist() == ["B cell", "T cell", "nan", "NK"] * 3
    assert sorted(cells.keys()) == ["I", "cell_type", "ids", "names", "sample"]
    assert features["ids"][:].tolist() == GENE_IDS
    assert features["names"][:].tolist() == SYMBOLS_OR_IDS
    assert sorted(features.keys()) == ["I", "ids", "names"]
    for column in [cells["ids"], cells["sample"], features["ids"], features["names"]]:
        assert column.dtype.kind == "U"
    np.testing.assert_array_equal(store["RNA/counts"][:], x)


def test_tables_stored_entirely_as_groups_import(tmp_path, import_h5ad):
    x = make_counts()
    path = tmp_path / "groups_only.h5ad"
    write_group_only_file(path, x)

    # anndata reads the layout that the test wrote.
    adata = ad.read_h5ad(path)
    assert adata.obs_names.tolist() == CELL_IDS
    assert adata.var_names.tolist() == GENE_IDS
    assert [None if pd.isna(v) else v for v in adata.obs["sample"]] == SAMPLES
    assert [None if pd.isna(v) else v for v in adata.var["gene_short_name"]] == SYMBOLS

    assert_store_matches_what_was_written(import_h5ad(path), x)


@pytest.mark.parametrize("strings_to_categoricals", [False, True])
def test_tables_that_anndata_writes_for_the_pandas_string_dtype_import(
    write_h5ad, import_h5ad, strings_to_categoricals
):
    x = make_counts()
    obs = pd.DataFrame(index=pd.Index(CELL_IDS, dtype="string"))
    obs["sample"] = pd.array(SAMPLES, dtype="string")
    obs["cell_type"] = pd.Categorical.from_codes(
        CELL_TYPE_CODES, pd.array(CELL_TYPE_CATEGORIES, dtype="string")
    )
    var = pd.DataFrame(index=pd.Index(GENE_IDS, dtype="string"))
    var["gene_short_name"] = pd.array(SYMBOLS, dtype="string")
    with ad.settings.override(allow_write_nullable_strings=True):
        path = write_h5ad(
            sp.csr_matrix(x),
            obs=obs,
            var=var,
            convert_strings_to_categoricals=strings_to_categoricals,
        )
    with h5py.File(path, "r") as h5:
        for table in ["obs", "var"]:
            assert not [
                k for k in h5[table] if isinstance(h5[table][k], h5py.Dataset)
            ], table
        names = h5["var/gene_short_name"]
        expected_keys = ["categories", "codes"] if strings_to_categoricals else None
        assert sorted(names.keys()) == (expected_keys or ["mask", "values"])

    assert_store_matches_what_was_written(import_h5ad(path), x)


def test_feature_names_from_a_nullable_string_group(write_h5ad, import_h5ad):
    path = write_h5ad(sp.csr_matrix(make_counts()), var=pd.DataFrame(index=GENE_IDS))
    with h5py.File(path, "a") as h5:
        assert isinstance(h5["var/_index"], h5py.Dataset)
        write_nullable_strings(h5["var"], "gene_short_name", SYMBOLS)

    features = import_h5ad(path)["RNA/featureData"]

    assert features["ids"][:].tolist() == GENE_IDS
    assert features["names"][:].tolist() == SYMBOLS_OR_IDS
    assert sorted(features.keys()) == ["I", "ids", "names"]


def test_feature_names_from_a_categorical_whose_categories_are_a_group(
    write_h5ad, import_h5ad
):
    path = write_h5ad(sp.csr_matrix(make_counts()), var=pd.DataFrame(index=GENE_IDS))
    with h5py.File(path, "a") as h5:
        # "Lyz2" is the last category, which a code of -1 would return.
        write_categorical(
            h5["var"], "symbol", [0, 1, -1, 0, 2, 2], ["Actb", "Gapdh", "Lyz2"]
        )

    features = import_h5ad(path, feature_name_key="symbol")["RNA/featureData"]

    assert features["names"][:].tolist() == [
        "Actb",
        "Gapdh",
        "ENSG2",
        "Actb",
        "Lyz2",
        "Lyz2",
    ]
    assert sorted(features.keys()) == ["I", "ids", "names"]


def test_names_key_can_point_at_categories_that_are_a_group(write_h5ad, import_h5ad):
    """A caller may pass `<column>/categories` when each feature has its own."""
    symbols = ["Actb", "Cd3e", "Gapdh", "Lyz2", "Ms4a1", "Nkg7"]
    path = write_h5ad(sp.csr_matrix(make_counts()), var=pd.DataFrame(index=GENE_IDS))
    with h5py.File(path, "a") as h5:
        write_categorical(h5["var"], "symbol", list(range(N_FEATURES)), symbols)

    features = import_h5ad(path, feature_name_key="symbol/categories")[
        "RNA/featureData"
    ]

    assert features["ids"][:].tolist() == GENE_IDS
    assert features["names"][:].tolist() == symbols


def test_feature_names_without_a_missing_value_keep_their_text(write_h5ad, import_h5ad):
    symbols = ["Actb", "γ-actin", "Lyz2", "Gapdh", "", "Cd3e"]
    path = write_h5ad(sp.csr_matrix(make_counts()), var=pd.DataFrame(index=GENE_IDS))
    with h5py.File(path, "a") as h5:
        write_nullable_strings(h5["var"], "gene_short_name", symbols)

    features = import_h5ad(path)["RNA/featureData"]

    # An empty name is a name: only a masked row falls back to the id.
    assert features["names"][:].tolist() == symbols
    assert features["names"].dtype == np.dtype("<U7")


def test_feature_names_group_of_another_layout_is_refused(write_h5ad, open_h5ad):
    path = write_h5ad(sp.csr_matrix(make_counts()), var=pd.DataFrame(index=GENE_IDS))
    with h5py.File(path, "a") as h5:
        group = h5["var"].create_group("gene_short_name")
        group.create_dataset("labels", data=np.array(GENE_IDS, dtype="S"))

    refusal = pytest.raises(ValueError, match="feature names.*gene_short_name.*labels")
    with open_h5ad(path) as reader, refusal:
        reader.feat_names()


def test_row_count_comes_from_a_dataset_when_the_table_has_one(write_h5ad, open_h5ad):
    """Pins the count for files that 0.32.5 imports: the first dataset gives it."""
    path = write_h5ad(sp.csr_matrix(make_counts()))
    with h5py.File(path, "a") as h5:
        # `Batch` sorts before `_index` and holds a different number of rows.
        write_categorical(h5["obs"], "Batch", [0, 1, 0], ["a", "b"])
        assert next(iter(h5["obs"])) == "Batch"

    with open_h5ad(path) as reader:
        assert reader.nCells == N_CELLS
        assert reader.nFeatures == N_FEATURES


def test_row_count_comes_from_the_first_group_column(tmp_path, open_h5ad):
    path = tmp_path / "groups_only.h5ad"
    write_group_only_file(path, make_counts())
    with h5py.File(path, "a") as h5:
        # `Batch` sorts before `_index`, and `Annotation` before `Batch`.
        write_categorical(h5["obs"], "Batch", [0, 1] * (N_CELLS // 2), ["a", "b"])
        h5["obs"].create_group("Annotation").create_dataset("labels", data=[1, 2, 3])
        assert list(h5["obs"])[:2] == ["Annotation", "Batch"]

    with open_h5ad(path) as reader:
        assert reader.nCells == N_CELLS
        assert reader.nFeatures == N_FEATURES


def test_column_length_of_each_column_layout(tmp_path):
    from scarf._readers._h5ad_columns import column_length

    with h5py.File(tmp_path / "columns.h5", "w") as h5:
        h5.create_dataset("plain", data=np.arange(7))
        h5.create_dataset("scalar", data=3)
        write_nullable_strings(h5, "text", ["a", None, "c"])
        write_categorical(h5, "category", [0, 1, 0, -1], ["x", "y"])
        h5.create_group("other").create_dataset("values", data=np.arange(2))

        assert column_length(h5["plain"]) == 7
        assert column_length(h5["scalar"]) is None
        assert column_length(h5["text"]) == 3
        assert column_length(h5["category"]) == 4
        assert column_length(h5["other"]) is None


def test_table_without_a_readable_column_is_refused(tmp_path):
    path = tmp_path / "no_columns.h5ad"
    with h5py.File(path, "w") as h5:
        write_csr(h5, make_counts())
        h5.create_group("obs").create_group("nested").create_dataset(
            "labels", data=np.arange(N_CELLS)
        )
        write_table(h5, "var", GENE_IDS, [])

    with pytest.raises(KeyError, match="`obs` holds no column"):
        scarf.H5adReader(str(path))
