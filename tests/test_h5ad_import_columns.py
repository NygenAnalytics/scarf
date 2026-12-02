"""H5AD import: obs and var columns in every layout that AnnData writes.

AnnData stores categorical columns and pandas nullable columns as HDF5 groups.
The expected values are written down in each test or come from anndata reading
the same file.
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
NAN = float("nan")


def make_counts(n_cells=N_CELLS, n_features=N_FEATURES):
    rng = np.random.default_rng(7)
    x = rng.poisson(1.0, size=(n_cells, n_features)).astype(np.float32)
    x[:, 0] += 1
    return sp.csr_matrix(x)


def add_group_column(path, table, name, **members):
    """Adds a column stored as a group, with one dataset per keyword."""
    with h5py.File(path, "a") as h5:
        group = h5[table].create_group(name)
        for key, data in members.items():
            group.create_dataset(key, data=data)


def assert_column(column, dtype, values):
    assert column.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(column[:], np.array(values, dtype=dtype))
    # A plain array: no object codec and no attributes that 0.32.1 lacks.
    assert column.dtype.kind in "Ubiuf"
    assert column.filters is None
    assert dict(column.attrs) == {}


# Written values and what the store must hold: (written, stored dtype, stored).
GROUP_COLUMNS = {
    "cell_type": (
        pd.Categorical(["B cell", "T cell", "NK", "γδ T cell"] * 3),
        "<U9",
        ["B cell", "T cell", "NK", "γδ T cell"] * 3,
    ),
    # "T cell" sorts last, so a code of -1 used as an index would return it.
    "cell_type_missing": (
        pd.Categorical(["B cell", None, "NK", "T cell", None, "NK"] * 2),
        "<U6",
        ["B cell", "nan", "NK", "T cell", "nan", "NK"] * 2,
    ),
    "stage": (
        pd.Categorical(
            ["early", "mid", "late", "mid"] * 3,
            categories=["late", "early", "mid"],
            ordered=True,
        ),
        "<U5",
        ["early", "mid", "late", "mid"] * 3,
    ),
    "donor_age": (pd.Categorical([34, 51, 67, 34] * 3), "int64", [34, 51, 67, 34] * 3),
    "donor_age_missing": (
        pd.Categorical([34, None, 67, 34] * 3),
        "float64",
        [34.0, NAN, 67.0, 34.0] * 3,
    ),
    "dose": (pd.Categorical([0.5, 1.5, 0.5] * 4), "float64", [0.5, 1.5, 0.5] * 4),
    "treated": (
        pd.Categorical([True, False, False] * 4),
        "bool",
        [True, False, False] * 4,
    ),
    "treated_missing": (
        pd.Categorical([True, None, False] * 4),
        "float64",
        [1.0, NAN, 0.0] * 4,
    ),
    "n_umi": (
        pd.array([100, 2500, 7, 0] * 3, dtype="Int64"),
        "int64",
        [100, 2500, 7, 0] * 3,
    ),
    "n_umi_missing": (
        pd.array([100, None, 7, 0] * 3, dtype="Int64"),
        "float64",
        [100.0, NAN, 7.0, 0.0] * 3,
    ),
    "plate": (pd.array([1, 2, 255] * 4, dtype="UInt8"), "uint8", [1, 2, 255] * 4),
    "plate_missing": (
        pd.array([1, None, 255] * 4, dtype="UInt8"),
        "float64",
        [1.0, NAN, 255.0] * 4,
    ),
    "lane": (pd.array([-3, 4] * 6, dtype="Int32"), "int32", [-3, 4] * 6),
    "doublet": (
        pd.array([True, False, False] * 4, dtype="boolean"),
        "bool",
        [True, False, False] * 4,
    ),
    "doublet_missing": (
        pd.array([True, None, False] * 4, dtype="boolean"),
        "float64",
        [1.0, NAN, 0.0] * 4,
    ),
}


def test_categorical_and_nullable_obs_columns_import_as_plain_arrays(
    write_h5ad, import_h5ad, scarf_warnings
):
    obs = pd.DataFrame(index=[f"cell{i}" for i in range(N_CELLS)])
    for name, (written, _, _) in GROUP_COLUMNS.items():
        obs[name] = written
    path = write_h5ad(make_counts(), obs=obs)
    with h5py.File(path, "r") as h5:
        assert all(isinstance(h5["obs"][name], h5py.Group) for name in GROUP_COLUMNS)

    store = import_h5ad(path)

    cells = store["cellData"]
    assert sorted(cells.keys()) == sorted(["I", "ids", "names", *GROUP_COLUMNS])
    for name, (_, dtype, stored) in GROUP_COLUMNS.items():
        assert_column(cells[name], dtype, stored)
    assert not [message for message in scarf_warnings if "Skipping" in message]

    ds = scarf.DataStore(
        store.store.path, nthreads=1, min_features_per_cell=0, min_cells_per_feature=0
    )
    assert ds.cells.fetch_all("I").all()
    for name, (_, dtype, stored) in GROUP_COLUMNS.items():
        np.testing.assert_array_equal(
            ds.cells.fetch_all(name), np.array(stored, dtype=dtype)
        )


def test_categorical_and_nullable_var_columns_import_as_plain_arrays(
    write_h5ad, import_h5ad
):
    var = pd.DataFrame(index=[f"gene{i}" for i in range(N_FEATURES)])
    var["biotype"] = pd.Categorical(["coding", "lncRNA", None] * 2)
    var["chromosome"] = pd.Categorical([1, 2, 1, 2, 7, 7])
    var["n_cells_by_counts"] = pd.array([5, None, 3, 0, 12, 9], dtype="Int64")
    var["highly_variable"] = pd.array(
        [True, False, True, True, False, False], dtype="boolean"
    )
    path = write_h5ad(make_counts(), var=var)

    features = import_h5ad(path)["RNA/featureData"]

    assert sorted(features.keys()) == sorted(
        [
            "I",
            "ids",
            "names",
            "biotype",
            "chromosome",
            "n_cells_by_counts",
            "highly_variable",
        ]
    )
    assert_column(features["biotype"], "<U6", ["coding", "lncRNA", "nan"] * 2)
    assert_column(features["chromosome"], "int64", [1, 2, 1, 2, 7, 7])
    assert_column(
        features["n_cells_by_counts"], "float64", [5.0, NAN, 3.0, 0.0, 12.0, 9.0]
    )
    assert_column(
        features["highly_variable"], "bool", [True, False, True, True, False, False]
    )


def test_default_anndata_write_keeps_its_group_columns(write_h5ad, import_h5ad):
    """The file of the bug report: 60 cells written with anndata's defaults."""
    rng = np.random.default_rng(1)
    n_cells = 60
    obs = pd.DataFrame(index=[f"bc{i}" for i in range(n_cells)])
    obs["cat"] = pd.Categorical(rng.choice(["a", "b", "c"], n_cells))
    obs["int_nullable"] = pd.array(rng.integers(0, 5, n_cells), dtype="Int64")
    obs["bool_nullable"] = pd.array(
        rng.integers(0, 2, n_cells).astype(bool), dtype="boolean"
    )
    obs["empty_str"] = [""] * n_cells
    obs["float_col"] = rng.random(n_cells)
    path = write_h5ad(make_counts(n_cells, 12), obs=obs)
    read_back = ad.read_h5ad(path).obs

    cells = import_h5ad(path, batch_size=25)["cellData"]

    assert sorted(cells.keys()) == sorted(["I", "ids", "names", *obs.columns])
    assert cells["cat"][:].tolist() == read_back["cat"].astype(str).tolist()
    assert cells["cat"].dtype == np.dtype("<U1")
    np.testing.assert_array_equal(
        cells["int_nullable"][:], read_back["int_nullable"].to_numpy(dtype="int64")
    )
    assert cells["int_nullable"].dtype == np.int64
    np.testing.assert_array_equal(
        cells["bool_nullable"][:], read_back["bool_nullable"].to_numpy(dtype="bool")
    )
    assert cells["bool_nullable"].dtype == np.bool_
    assert cells["empty_str"][:].tolist() == [""] * n_cells
    assert cells["empty_str"].dtype.kind == "U"
    np.testing.assert_array_equal(
        cells["float_col"][:], read_back["float_col"].to_numpy()
    )


@pytest.mark.parametrize("strings_to_categoricals", [False, True])
def test_nullable_string_columns_import_as_text(
    write_h5ad, import_h5ad, strings_to_categoricals
):
    """With `True`, anndata writes a categorical whose categories are a group."""
    note = ["fresh", None, "frozen", "γδ T cell", None, "fresh"] * 2
    obs = pd.DataFrame(index=[f"cell{i}" for i in range(N_CELLS)])
    obs["note"] = pd.array(note, dtype="string")
    with ad.settings.override(allow_write_nullable_strings=True):
        path = write_h5ad(
            make_counts(),
            obs=obs,
            convert_strings_to_categoricals=strings_to_categoricals,
        )
    with h5py.File(path, "r") as h5:
        expected_keys = (
            ["categories", "codes"] if strings_to_categoricals else ["mask", "values"]
        )
        assert sorted(h5["obs/note"].keys()) == expected_keys

    cells = import_h5ad(path)["cellData"]

    assert_column(
        cells["note"],
        "<U9",
        ["fresh", "nan", "frozen", "γδ T cell", "nan", "fresh"] * 2,
    )


def test_group_columns_written_without_anndata_are_decoded(write_h5ad, import_h5ad):
    path = write_h5ad(make_counts())
    add_group_column(
        path,
        "obs",
        "fixed_width_categories",
        codes=np.array([0, -1, 1, -1] * 3, dtype="int16"),
        categories=np.array([b"first", b"last"], dtype="S5"),
    )
    add_group_column(
        path,
        "obs",
        "utf8_categories",
        codes=np.array([1, 0] * 6, dtype="int8"),
        categories=np.array(["γδ".encode(), "αβ".encode()], dtype="S4"),
    )
    add_group_column(
        path,
        "obs",
        "unsigned_codes",
        codes=np.array([2, 0, 1] * 4, dtype="uint8"),
        categories=np.array([10, 20, 30], dtype="int16"),
    )
    add_group_column(
        path,
        "obs",
        "all_missing",
        codes=np.full(N_CELLS, -1, dtype="int8"),
        categories=np.array([], dtype="S1"),
    )
    add_group_column(
        path,
        "obs",
        "code_past_the_categories",
        codes=np.array([0, 2, 1] * 4, dtype="int8"),
        categories=np.array([b"a", b"b"]),
    )
    add_group_column(
        path,
        "obs",
        "float_masked",
        values=np.array([0.25, 9.0, -1.5] * 4, dtype="float32"),
        mask=np.array([False, True, False] * 4),
    )
    add_group_column(
        path,
        "obs",
        "float_unmasked",
        values=np.array([0.25, 9.0, -1.5] * 4, dtype="float32"),
        mask=np.zeros(N_CELLS, dtype=bool),
    )

    cells = import_h5ad(path)["cellData"]

    assert_column(
        cells["fixed_width_categories"], "<U5", ["first", "nan", "last", "nan"] * 3
    )
    assert_column(cells["utf8_categories"], "<U2", ["αβ", "γδ"] * 6)
    assert_column(cells["unsigned_codes"], "int16", [30, 10, 20] * 4)
    assert_column(cells["all_missing"], "<U3", ["nan"] * N_CELLS)
    assert_column(cells["code_past_the_categories"], "<U3", ["a", "nan", "b"] * 4)
    assert_column(cells["float_masked"], "float64", [0.25, NAN, -1.5] * 4)
    assert_column(cells["float_unmasked"], "float32", [0.25, 9.0, -1.5] * 4)


def test_group_columns_that_cannot_be_decoded_are_skipped_with_a_warning(
    write_h5ad, import_h5ad, scarf_warnings
):
    obs = pd.DataFrame(index=[f"cell{i}" for i in range(N_CELLS)])
    obs["kept"] = pd.Categorical(["a", "b"] * 6)
    path = write_h5ad(make_counts(), obs=obs)
    codes = np.array([0, 1] * 6, dtype="int8")
    add_group_column(path, "obs", "unknown_layout", left=codes, right=codes)
    add_group_column(path, "obs", "codes_only", codes=codes)
    add_group_column(
        path,
        "obs",
        "too_few_codes",
        codes=codes[:-1],
        categories=np.array([b"a", b"b"]),
    )
    add_group_column(
        path,
        "obs",
        "mask_too_short",
        values=np.arange(N_CELLS),
        mask=np.zeros(N_CELLS - 1, dtype=bool),
    )
    add_group_column(
        path,
        "obs",
        "two_dim_values",
        values=np.zeros((N_CELLS, 2)),
        mask=np.zeros((N_CELLS, 2), dtype=bool),
    )

    cells = import_h5ad(path)["cellData"]

    assert sorted(cells.keys()) == ["I", "ids", "kept", "names"]
    assert cells["kept"][:].tolist() == ["a", "b"] * 6
    expected_reasons = {
        "unknown_layout": "['left', 'right']",
        "codes_only": "['codes']",
        "too_few_codes": f"{N_CELLS - 1} values, expected {N_CELLS}",
        "mask_too_short": "mask",
        "two_dim_values": f"shape ({N_CELLS}, 2)",
    }
    for name, reason in expected_reasons.items():
        messages = [message for message in scarf_warnings if f"'{name}'" in message]
        assert len(messages) == 1, name
        assert reason in messages[0], name
    assert not [message for message in scarf_warnings if "'kept'" in message]


def test_dataset_column_of_the_wrong_length_is_skipped_with_a_warning(
    write_h5ad, import_h5ad, scarf_warnings
):
    path = write_h5ad(make_counts())
    with h5py.File(path, "a") as h5:
        h5["obs"].create_dataset("score", data=np.arange(N_CELLS, dtype=np.float64))
        h5["obs"].create_dataset("too_short", data=np.arange(N_CELLS - 2))
        h5["var"].create_dataset("too_long", data=np.arange(N_FEATURES + 1))

    store = import_h5ad(path)

    assert sorted(store["cellData"].keys()) == ["I", "ids", "names", "score"]
    assert sorted(store["RNA/featureData"].keys()) == ["I", "ids", "names"]
    for name in ["too_short", "too_long"]:
        assert len([m for m in scarf_warnings if f"'{name}'" in m]) == 1, name
    # Every stored column has one row per cell, so the store opens.
    ds = scarf.DataStore(
        store.store.path, nthreads=1, min_features_per_cell=0, min_cells_per_feature=0
    )
    assert ds.cells.N == N_CELLS


def write_legacy_category_file(write_h5ad, cluster_codes):
    """Writes the layouts of anndata before 0.8: codes beside their categories."""
    path = write_h5ad(make_counts())
    vlen_bytes = h5py.special_dtype(vlen=bytes)
    with h5py.File(path, "a") as h5:
        obs, var = h5["obs"], h5["var"]
        obs.create_dataset("cluster", data=np.array(cluster_codes, dtype="int8"))
        obs.create_group("__categories").create_dataset(
            "cluster", data=np.array([b"alpha", b"beta", b"gamma"], dtype=vlen_bytes)
        )
        obs.create_dataset("louvain", data=np.array([2, 1, 0] * 4, dtype="int8"))
        h5.require_group("uns").create_dataset(
            "louvain_categories", data=np.array([b"k0", b"k1", b"k2"], dtype="S2")
        )
        var.create_dataset(
            "gene_short_name", data=np.array([0, 1, 0, 1, 2, 2], dtype="int8")
        )
        var.create_dataset("biotype", data=np.array([0, 1, 0, 1, 1, 0], dtype="int8"))
        categories = var.create_group("__categories")
        categories.create_dataset(
            "gene_short_name", data=np.array([b"N0", b"N1", b"N2"], dtype="S2")
        )
        categories.create_dataset(
            "biotype", data=np.array([b"coding", b"pseudogene"], dtype=vlen_bytes)
        )
    return path


def test_legacy_category_lookups_import_to_the_same_columns(
    write_h5ad, import_h5ad, scarf_warnings
):
    """Pins the values and dtypes that 0.32.5 stores for these layouts."""
    path = write_legacy_category_file(write_h5ad, cluster_codes=[0, 1, 2] * 4)

    store = import_h5ad(path)

    cells, features = store["cellData"], store["RNA/featureData"]
    assert sorted(cells.keys()) == ["I", "cluster", "ids", "louvain", "names"]
    assert cells["cluster"].dtype == np.dtype("<U5")
    assert cells["cluster"][:].tolist() == ["alpha", "beta", "gamma"] * 4
    assert cells["louvain"].dtype == np.dtype("<U2")
    assert cells["louvain"][:].tolist() == ["k2", "k1", "k0"] * 4
    assert sorted(features.keys()) == ["I", "biotype", "ids", "names"]
    # Names read as bytes are stored three characters wider than the text.
    assert features["names"].dtype == np.dtype("<U5")
    assert features["names"][:].tolist() == ["N0", "N1", "N0", "N1", "N2", "N2"]
    assert features["biotype"].dtype == np.dtype("<U10")
    assert features["biotype"][:].tolist() == [
        "coding",
        "pseudogene",
        "coding",
        "pseudogene",
        "pseudogene",
        "coding",
    ]
    assert not [message for message in scarf_warnings if "Skipping" in message]


def test_legacy_category_code_below_zero_is_a_missing_value(write_h5ad, import_h5ad):
    path = write_legacy_category_file(write_h5ad, cluster_codes=[0, -1, 1] * 4)

    cells = import_h5ad(path)["cellData"]

    assert cells["cluster"][:].tolist() == ["alpha", "nan", "beta"] * 4
    assert cells["cluster"].dtype.kind == "U"


def test_feature_names_from_a_categorical_column_keep_their_dtype(
    write_h5ad, import_h5ad
):
    """Feature names from a categorical import since 0.32.3; this pins them."""
    var = pd.DataFrame(index=[f"gene{i}" for i in range(N_FEATURES)])
    var["gene_short_name"] = pd.Categorical(["A", "B", "A", "C", "B", "A"])
    path = write_h5ad(make_counts(), var=var)

    features = import_h5ad(path)["RNA/featureData"]

    assert sorted(features.keys()) == ["I", "ids", "names"]
    assert features["names"][:].tolist() == ["A", "B", "A", "C", "B", "A"]
    assert features["names"].dtype == np.dtype("<U4")


def test_missing_feature_name_falls_back_to_the_feature_id(write_h5ad, import_h5ad):
    var = pd.DataFrame(index=[f"gene{i}" for i in range(N_FEATURES)])
    var["symbol"] = pd.Categorical(["Actb", None, "Actb", "Lyz2", None, "Gapdh"])
    path = write_h5ad(make_counts(), var=var)

    features = import_h5ad(path, feature_name_key="symbol")["RNA/featureData"]

    assert features["names"][:].tolist() == [
        "Actb",
        "gene1",
        "Actb",
        "Lyz2",
        "gene4",
        "Gapdh",
    ]
    assert sorted(features.keys()) == ["I", "ids", "names"]


def test_text_with_non_ascii_characters_imports_as_utf8(write_h5ad, import_h5ad):
    cell_ids = [f"célula{i}" for i in range(N_CELLS)]
    gene_ids = [f"gène{i}" for i in range(N_FEATURES)]
    gene_names = ["α", "β", "γ", "δ", "ε", "ζ"]
    labels = ["γδ T cell", "T cell", "naïve B"] * 4
    obs = pd.DataFrame({"label": labels}, index=cell_ids)
    var = pd.DataFrame(
        {"gene_short_name": gene_names, "family": ["интерферон", "kinase"] * 3},
        index=gene_ids,
    )
    path = write_h5ad(
        make_counts(), obs=obs, var=var, convert_strings_to_categoricals=False
    )
    with h5py.File(path, "a") as h5:
        assert isinstance(h5["obs/label"], h5py.Dataset)
        h5["obs"].create_dataset(
            "fixed_width", data=np.array(["γδ".encode(), b"ab"] * 6, dtype="S4")
        )

    store = import_h5ad(path)

    cells, features = store["cellData"], store["RNA/featureData"]
    assert cells["ids"][:].tolist() == cell_ids
    assert cells["names"][:].tolist() == cell_ids
    assert cells["label"][:].tolist() == labels
    assert cells["fixed_width"][:].tolist() == ["γδ", "ab"] * 6
    assert features["ids"][:].tolist() == gene_ids
    assert features["names"][:].tolist() == gene_names
    assert features["family"][:].tolist() == ["интерферон", "kinase"] * 3
    for column in [cells["ids"], cells["label"], features["names"], features["family"]]:
        assert column.dtype.kind == "U"
        assert column.filters is None


def test_reader_yields_group_columns_as_numpy_arrays(write_h5ad, open_h5ad):
    obs = pd.DataFrame(index=[f"cell{i}" for i in range(N_CELLS)])
    for name, (written, _, _) in GROUP_COLUMNS.items():
        obs[name] = written
    path = write_h5ad(make_counts(), obs=obs)

    with open_h5ad(path) as reader:
        columns = dict(reader.get_cell_columns())

    assert sorted(columns) == sorted(GROUP_COLUMNS)
    for name, (_, dtype, stored) in GROUP_COLUMNS.items():
        assert isinstance(columns[name], np.ndarray), name
        assert columns[name].dtype == np.dtype(dtype), name
        np.testing.assert_array_equal(columns[name], np.array(stored, dtype=dtype))
