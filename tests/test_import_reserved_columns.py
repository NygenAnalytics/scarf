"""Imported columns that carry the name of a column Scarf writes itself.

Scarf writes `I`, `ids`, `names` and per-assay statistics into the cell table
and `I`, `ids`, `names`, `nCells`, `dropOuts` into the feature table. A file
with columns of these names, such as an H5AD file exported from Scarf, must
not replace them.
"""

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
import zarr

import scarf

N_CELLS = 60
# 60 cells are not a multiple of the batch size, so 0.32.5 imports the matrix.
BATCH_SIZE = 25
GENES = [
    "MT-CO1",
    "MT-ND1",
    "RPL3",
    "GAPDH",
    "ACTB",
    "CD3E",
    "MS4A1",
    "LYZ",
    "NKG7",
    "CD19",
    "IL7R",
    "CCR7",
]
N_FEATURES = len(GENES)
CELL_IDS = [f"bc{i}" for i in range(N_CELLS)]


def make_counts():
    """Returns dense float32 counts in which every cell and gene has counts."""
    rng = np.random.default_rng(1)
    x = rng.poisson(2, size=(N_CELLS, N_FEATURES)).astype(np.float32)
    x[:, 3] += 1
    x[0, :] += 1
    return x


def open_datastore(store):
    return scarf.DataStore(
        str(store.store.root),
        nthreads=1,
        min_features_per_cell=0,
        min_cells_per_feature=0,
    )


def rename_warnings(messages, name, new_name):
    return [m for m in messages if f"'{name}'" in m and f"'{new_name}'" in m]


def test_obs_columns_with_reserved_names_are_renamed(
    write_h5ad, import_h5ad, scarf_warnings
):
    x = make_counts()
    imported = {
        "I": [False] * N_CELLS,
        "names": [f"nm{i}" for i in range(N_CELLS)],
        "ids": [f"id{i}" for i in range(N_CELLS)],
        "RNA_nCounts": [7.0] * N_CELLS,
        "RNA_nFeatures": [1.0] * N_CELLS,
        "RNA_percentMito": [50.0] * N_CELLS,
        "RNA_percentRibo": [25.0] * N_CELLS,
    }
    obs = pd.DataFrame({**imported, "nCells": [3.0] * N_CELLS}, index=CELL_IDS)
    var = pd.DataFrame(index=GENES)
    path = write_h5ad(sp.csr_matrix(x), obs=obs, var=var)

    store = import_h5ad(path, batch_size=BATCH_SIZE)

    cells = store["cellData"]
    assert cells["I"][:].tolist() == [True] * N_CELLS
    assert cells["ids"][:].tolist() == CELL_IDS
    assert cells["names"][:].tolist() == CELL_IDS
    for name, values in imported.items():
        assert cells[f"{name}_imported"][:].tolist() == values, name
        assert len(rename_warnings(scarf_warnings, name, f"{name}_imported")) == 1
    # `nCells` is a feature statistic, so the cell table keeps the name.
    assert cells["nCells"][:].tolist() == [3.0] * N_CELLS
    assert sorted(cells.keys()) == sorted(
        ["I", "ids", "names", "nCells", *[f"{name}_imported" for name in imported]]
    )

    ds = open_datastore(store)
    assert ds.cells.N == N_CELLS
    assert ds.cells.fetch_all("I").sum() == N_CELLS
    np.testing.assert_array_equal(ds.cells.fetch_all("RNA_nCounts"), x.sum(axis=1))
    np.testing.assert_array_equal(
        ds.cells.fetch_all("RNA_nFeatures"), (x > 0).sum(axis=1)
    )
    # MT-CO1 and MT-ND1 are the first two genes.
    np.testing.assert_allclose(
        ds.cells.fetch_all("RNA_percentMito"),
        100 * x[:, :2].sum(axis=1) / x.sum(axis=1),
    )
    for name, values in imported.items():
        assert ds.cells.fetch_all(f"{name}_imported").tolist() == values, name


def test_var_columns_with_reserved_names_are_renamed(
    write_h5ad, import_h5ad, scarf_warnings
):
    x = make_counts()
    x[:5, 7] = 0
    symbols = [f"Sym{i}" for i in range(N_FEATURES)]
    imported = {
        "I": [False] * N_FEATURES,
        "names": [f"VN{i}" for i in range(N_FEATURES)],
        "ids": [f"VI{i}" for i in range(N_FEATURES)],
        "nCells": [99.0] * N_FEATURES,
        "dropOuts": [5.0] * N_FEATURES,
    }
    var = pd.DataFrame({**imported, "gene_short_name": symbols}, index=GENES)
    path = write_h5ad(sp.csr_matrix(x), var=var)

    store = import_h5ad(path, batch_size=BATCH_SIZE)

    features = store["RNA/featureData"]
    assert features["I"][:].tolist() == [True] * N_FEATURES
    assert features["ids"][:].tolist() == GENES
    assert features["names"][:].tolist() == symbols
    for name, values in imported.items():
        assert features[f"{name}_imported"][:].tolist() == values, name
        assert len(rename_warnings(scarf_warnings, name, f"{name}_imported")) == 1
    assert sorted(features.keys()) == sorted(
        ["I", "ids", "names", *[f"{name}_imported" for name in imported]]
    )

    ds = open_datastore(store)
    n_cells_per_gene = (x > 0).sum(axis=0)
    np.testing.assert_array_equal(ds.RNA.feats.fetch_all("nCells"), n_cells_per_gene)
    np.testing.assert_array_equal(
        ds.RNA.feats.fetch_all("dropOuts"), N_CELLS - n_cells_per_gene
    )
    assert ds.RNA.feats.fetch_all("I").sum() == N_FEATURES
    assert ds.RNA.feats.fetch_all("nCells_imported").tolist() == [99.0] * N_FEATURES


def test_columns_without_reserved_names_keep_their_names(
    write_h5ad, import_h5ad, scarf_warnings
):
    x = make_counts()
    obs = pd.DataFrame(
        {
            "n_counts": x.sum(axis=1),
            "RNA_nCounts_raw": [7.0] * N_CELLS,
            "Id": [False] * N_CELLS,
            "names_short": np.arange(N_CELLS),
        },
        index=CELL_IDS,
    )
    var = pd.DataFrame(
        {"n_cells": np.arange(N_FEATURES), "nCounts": np.arange(N_FEATURES) * 2.0},
        index=GENES,
    )
    path = write_h5ad(sp.csr_matrix(x), obs=obs, var=var)

    store = import_h5ad(path, batch_size=BATCH_SIZE)

    assert sorted(store["cellData"].keys()) == sorted(
        ["I", "ids", "names", *obs.columns]
    )
    assert sorted(store["RNA/featureData"].keys()) == sorted(
        ["I", "ids", "names", *var.columns]
    )
    assert store["cellData/Id"][:].tolist() == [False] * N_CELLS
    assert store["cellData/I"][:].tolist() == [True] * N_CELLS
    assert not [message for message in scarf_warnings if "_imported" in message]


def test_reserved_names_in_another_case_are_renamed(
    write_h5ad, import_h5ad, scarf_warnings
):
    """`i` and `I` share one folder of a store on Windows and macOS file systems."""
    x = make_counts()
    imported_cells = {
        "i": [False] * N_CELLS,
        "Names": [f"nm{i}" for i in range(N_CELLS)],
        "rna_ncounts": [7.0] * N_CELLS,
        "i_imported": np.arange(N_CELLS).tolist(),
    }
    obs = pd.DataFrame(imported_cells, index=CELL_IDS)
    var = pd.DataFrame(
        {"NCELLS": [99.0] * N_FEATURES, "Ids": [f"v{i}" for i in range(N_FEATURES)]},
        index=GENES,
    )
    path = write_h5ad(sp.csr_matrix(x), obs=obs, var=var)

    store = import_h5ad(path, batch_size=BATCH_SIZE)

    cells = store["cellData"]
    assert sorted(cells.keys()) == sorted(
        [
            "I",
            "ids",
            "names",
            "i_imported",
            "i_imported_2",
            "Names_imported",
            "rna_ncounts_imported",
        ]
    )
    assert cells["I"][:].tolist() == [True] * N_CELLS
    assert cells["names"][:].tolist() == CELL_IDS
    assert cells["i_imported"][:].tolist() == list(range(N_CELLS))
    assert cells["i_imported_2"][:].tolist() == [False] * N_CELLS
    assert cells["Names_imported"][:].tolist() == imported_cells["Names"]
    assert cells["rna_ncounts_imported"][:].tolist() == [7.0] * N_CELLS
    features = store["RNA/featureData"]
    assert sorted(features.keys()) == sorted(
        ["I", "ids", "names", "NCELLS_imported", "Ids_imported"]
    )
    assert features["ids"][:].tolist() == GENES
    assert features["NCELLS_imported"][:].tolist() == [99.0] * N_FEATURES
    for name, new_name, own_name in [
        ("i", "i_imported_2", "I"),
        ("Names", "Names_imported", "names"),
        ("rna_ncounts", "rna_ncounts_imported", "RNA_nCounts"),
        ("NCELLS", "NCELLS_imported", "nCells"),
        ("Ids", "Ids_imported", "ids"),
    ]:
        messages = rename_warnings(scarf_warnings, name, new_name)
        assert len(messages) == 1, name
        assert f"its own '{own_name}' column" in messages[0], name
        assert "ignore case" in messages[0], name

    ds = open_datastore(store)
    assert ds.cells.fetch_all("I").sum() == N_CELLS
    np.testing.assert_array_equal(ds.cells.fetch_all("RNA_nCounts"), x.sum(axis=1))
    np.testing.assert_array_equal(ds.RNA.feats.fetch_all("nCells"), (x > 0).sum(axis=0))


def test_reserved_column_takes_the_next_free_name(
    write_h5ad, import_h5ad, scarf_warnings
):
    """A file exported from a store that already holds renamed columns."""
    x = make_counts()
    obs = pd.DataFrame(
        {
            "I": [False] * N_CELLS,
            "I_imported": np.arange(N_CELLS),
            "I_imported_2": np.arange(N_CELLS) * 2.0,
            "RNA_nCounts": [7.0] * N_CELLS,
            "RNA_nCounts_imported": [8.0] * N_CELLS,
        },
        index=CELL_IDS,
    )
    path = write_h5ad(sp.csr_matrix(x), obs=obs)

    cells = import_h5ad(path, batch_size=BATCH_SIZE)["cellData"]

    assert cells["I"][:].tolist() == [True] * N_CELLS
    assert cells["I_imported"][:].tolist() == list(range(N_CELLS))
    assert cells["I_imported_2"][:].tolist() == [i * 2.0 for i in range(N_CELLS)]
    assert cells["I_imported_3"][:].tolist() == [False] * N_CELLS
    assert cells["RNA_nCounts_imported"][:].tolist() == [8.0] * N_CELLS
    assert cells["RNA_nCounts_imported_2"][:].tolist() == [7.0] * N_CELLS
    assert "RNA_nCounts" not in cells
    assert len(rename_warnings(scarf_warnings, "I", "I_imported_3")) == 1
    assert (
        len(rename_warnings(scarf_warnings, "RNA_nCounts", "RNA_nCounts_imported_2"))
        == 1
    )


def test_reserved_statistics_follow_the_assay_name(write_h5ad, import_h5ad):
    x = make_counts()
    obs = pd.DataFrame(
        {"ADT_nCounts": [7.0] * N_CELLS, "RNA_nCounts": [8.0] * N_CELLS},
        index=CELL_IDS,
    )
    path = write_h5ad(sp.csr_matrix(x), obs=obs)

    cells = import_h5ad(path, batch_size=BATCH_SIZE, assay_name="ADT")["cellData"]

    assert sorted(cells.keys()) == sorted(
        ["I", "ids", "names", "ADT_nCounts_imported", "RNA_nCounts"]
    )
    assert cells["ADT_nCounts_imported"][:].tolist() == [7.0] * N_CELLS
    assert cells["RNA_nCounts"][:].tolist() == [8.0] * N_CELLS


def test_h5ad_exported_from_a_store_imports_back(tmp_path, write_h5ad, import_h5ad):
    """`to_h5ad` writes Scarf's own columns into obs and var."""
    x = make_counts()
    x[:, 9] = 0
    path = write_h5ad(
        sp.csr_matrix(x),
        obs=pd.DataFrame(index=CELL_IDS),
        var=pd.DataFrame(index=GENES),
    )
    ds = open_datastore(import_h5ad(path, batch_size=BATCH_SIZE))
    kept_cells = np.arange(N_CELLS) % 4 != 0
    ds.cells.update_key(kept_cells, "I")
    exported_path = tmp_path / "exported.h5ad"
    scarf.to_h5ad(ds.RNA, str(exported_path))
    with h5py.File(exported_path, "r") as h5:
        assert {"I", "names", "RNA_nCounts", "RNA_nFeatures"} <= set(h5["obs"].keys())
        assert {"I", "nCells", "dropOuts"} <= set(h5["var"].keys())

    reimported = open_datastore(import_h5ad(exported_path, batch_size=BATCH_SIZE))

    assert reimported.cells.fetch_all("ids").tolist() == CELL_IDS
    assert reimported.cells.fetch_all("I").sum() == N_CELLS
    assert reimported.cells.fetch_all("I_imported").tolist() == kept_cells.tolist()
    np.testing.assert_array_equal(
        reimported.cells.fetch_all("RNA_nCounts"), x.sum(axis=1)
    )
    np.testing.assert_array_equal(reimported.RNA.rawData.compute(), x)
    features = reimported.RNA.feats
    assert features.fetch_all("ids").tolist() == GENES
    np.testing.assert_array_equal(features.fetch_all("nCells"), (x > 0).sum(axis=0))
    # Gene 9 has no counts. The store flags it only when it counts cells itself.
    assert features.fetch_all("I").tolist() == [i != 9 for i in range(N_FEATURES)]
    assert features.fetch_all("I_imported").tolist() == [
        i != 9 for i in range(N_FEATURES)
    ]


def test_file_of_the_bug_report_imports_with_all_columns(write_h5ad, import_h5ad):
    """A named index, group-encoded columns and reserved names in one file."""
    rng = np.random.default_rng(1)
    genes = [
        "MTOR",
        "MTHFR",
        "MT1A",
        "MT2A",
        "MT-CO1",
        "MT-ND1",
        "RPL3",
        "GAPDH",
        "ACTB",
        "CD3E",
        "MS4A1",
        "LYZ",
    ]
    x = rng.poisson(2, size=(N_CELLS, len(genes))).astype(np.float32)
    x[:, 7] += 1
    cat = rng.choice(["a", "b", "c"], N_CELLS)
    obs = pd.DataFrame(index=pd.Index(CELL_IDS, name="barcode"))
    obs["cat"] = pd.Categorical(cat)
    obs["int_nullable"] = pd.array(np.arange(N_CELLS) % 5, dtype="Int64")
    obs["bool_nullable"] = pd.array(np.arange(N_CELLS) % 2 == 0, dtype="boolean")
    obs["empty_str"] = [""] * N_CELLS
    obs["float_col"] = np.arange(N_CELLS) / 8
    obs["I"] = False
    obs["names"] = [f"nm{i}" for i in range(N_CELLS)]
    obs["ids"] = [f"id{i}" for i in range(N_CELLS)]
    obs["nCells"] = 3.0
    obs["RNA_nCounts"] = 7.0
    obs["RNA_nFeatures"] = 1.0
    var = pd.DataFrame(index=genes)
    var["I"] = False
    var["names"] = [f"VN{i}" for i in range(len(genes))]
    var["ids"] = [f"VI{i}" for i in range(len(genes))]
    var["nCells"] = 99.0
    var["gene_short_name"] = genes
    path = write_h5ad(sp.csr_matrix(x), obs=obs, var=var)

    store = import_h5ad(path, batch_size=BATCH_SIZE)
    ds = open_datastore(store)

    assert sorted(ds.cells.columns) == sorted(
        [
            "I",
            "ids",
            "names",
            "cat",
            "int_nullable",
            "bool_nullable",
            "empty_str",
            "float_col",
            "nCells",
            "I_imported",
            "names_imported",
            "ids_imported",
            "RNA_nCounts_imported",
            "RNA_nFeatures_imported",
            "RNA_nCounts",
            "RNA_nFeatures",
            "RNA_percentMito",
            "RNA_percentRibo",
        ]
    )
    assert ds.cells.fetch_all("ids").tolist() == CELL_IDS
    assert ds.cells.fetch_all("I").sum() == N_CELLS
    assert ds.cells.fetch_all("cat").tolist() == cat.tolist()
    assert ds.cells.fetch_all("int_nullable").tolist() == [
        i % 5 for i in range(N_CELLS)
    ]
    np.testing.assert_array_equal(ds.cells.fetch_all("RNA_nCounts"), x.sum(axis=1))
    np.testing.assert_array_equal(
        ds.cells.fetch_all("RNA_nFeatures"), (x > 0).sum(axis=1)
    )
    assert ds.cells.fetch_all("RNA_percentMito").max() <= 100
    assert ds.RNA.feats.fetch_all("names").tolist() == genes
    assert ds.RNA.feats.fetch_all("ids").tolist() == genes
    np.testing.assert_array_equal(ds.RNA.feats.fetch_all("nCells"), (x > 0).sum(axis=0))
    assert ds.RNA.feats.fetch_all("nCells_imported").tolist() == [99.0] * len(genes)


def import_csv(tmp_path, table, cell_data_cols):
    """Writes `table` as a CSV file, imports it and returns the store."""
    csv_path = tmp_path / "counts.csv"
    table.to_csv(csv_path, index=False, encoding="utf-8")
    zarr_path = tmp_path / "csv.zarr"
    reader = scarf.CSVReader(
        str(csv_path), cell_data_cols=cell_data_cols, batch_size=BATCH_SIZE
    )
    scarf.CSVtoZarr(
        reader, zarr_loc=str(zarr_path), assay_name="RNA", chunk_size=(8, 8)
    ).dump()
    return zarr.open(str(zarr_path), mode="r")


def test_csv_cell_columns_with_reserved_names_are_renamed(tmp_path, scarf_warnings):
    x = make_counts().astype(np.int64)
    table = pd.DataFrame(x, columns=GENES)
    # `I` comes before `batch` in the file, and is stored after it.
    table.insert(2, "I", np.arange(N_CELLS) % 2)
    table.insert(5, "batch", np.arange(N_CELLS) % 3)
    table["RNA_nCounts"] = 7
    table["I_imported"] = np.arange(N_CELLS)

    store = import_csv(
        tmp_path, table, cell_data_cols=["I", "batch", "RNA_nCounts", "I_imported"]
    )

    cells = store["cellData"]
    assert cells["I"][:].tolist() == [True] * N_CELLS
    assert cells["I"].dtype == np.dtype("bool")
    assert cells["I_imported_2"][:].tolist() == [i % 2 for i in range(N_CELLS)]
    assert cells["I_imported"][:].tolist() == list(range(N_CELLS))
    assert cells["batch"][:].tolist() == [i % 3 for i in range(N_CELLS)]
    assert cells["RNA_nCounts_imported"][:].tolist() == [7] * N_CELLS
    assert sorted(cells.keys()) == sorted(
        [
            "I",
            "ids",
            "names",
            "batch",
            "I_imported",
            "I_imported_2",
            "RNA_nCounts_imported",
        ]
    )
    assert len(rename_warnings(scarf_warnings, "I", "I_imported_2")) == 1
    assert len(rename_warnings(scarf_warnings, "RNA_nCounts", "RNA_nCounts_imported"))
    assert store["RNA/featureData/ids"][:].tolist() == GENES
    np.testing.assert_array_equal(store["RNA/counts"][:], x)

    ds = open_datastore(store)
    assert ds.cells.fetch_all("I").sum() == N_CELLS
    np.testing.assert_array_equal(ds.cells.fetch_all("RNA_nCounts"), x.sum(axis=1))


def test_csv_cell_columns_without_reserved_names_keep_their_names(
    tmp_path, scarf_warnings
):
    x = make_counts().astype(np.int64)
    table = pd.DataFrame(x, columns=GENES)
    table.insert(0, "batch", np.arange(N_CELLS) % 3)
    table["group"] = np.arange(N_CELLS) % 2
    table["score"] = np.arange(N_CELLS) / 4

    store = import_csv(tmp_path, table, cell_data_cols=["batch", "group", "score"])

    cells = store["cellData"]
    assert sorted(cells.keys()) == ["I", "batch", "group", "ids", "names", "score"]
    assert cells["I"][:].tolist() == [True] * N_CELLS
    assert cells["batch"][:].tolist() == [i % 3 for i in range(N_CELLS)]
    assert cells["batch"].dtype == np.dtype("int64")
    assert cells["group"][:].tolist() == [i % 2 for i in range(N_CELLS)]
    assert cells["score"][:].tolist() == [i / 4 for i in range(N_CELLS)]
    assert cells["score"].dtype == np.dtype("float64")
    assert not [message for message in scarf_warnings if "_imported" in message]
    np.testing.assert_array_equal(store["RNA/counts"][:], x)


def test_csv_without_cell_columns_imports(tmp_path):
    x = make_counts().astype(np.int64)

    store = import_csv(tmp_path, pd.DataFrame(x, columns=GENES), cell_data_cols=None)

    assert sorted(store["cellData"].keys()) == ["I", "ids", "names"]
    assert store["cellData/ids"][:].tolist() == [f"cell_{i}" for i in range(N_CELLS)]
    assert store["RNA/featureData/ids"][:].tolist() == GENES
    assert store["RNA/counts"].dtype == np.dtype("int64")
    np.testing.assert_array_equal(store["RNA/counts"][:], x)


def test_loom_attributes_with_reserved_names_are_renamed(tmp_path, scarf_warnings):
    x = make_counts()
    loom_path = tmp_path / "reserved.loom"
    with h5py.File(loom_path, "w") as h5:
        h5.create_dataset("matrix", data=x.T)
        cell_attrs = h5.create_group("col_attrs")
        cell_attrs.create_dataset("obs_names", data=np.array(CELL_IDS, dtype="S"))
        cell_attrs.create_dataset("I", data=np.zeros(N_CELLS, dtype=bool))
        cell_attrs.create_dataset(
            "ids", data=np.array([f"x{i}" for i in range(N_CELLS)], dtype="S")
        )
        cell_attrs.create_dataset("RNA_nCounts", data=np.full(N_CELLS, 7.0))
        cell_attrs.create_dataset("batch", data=np.arange(N_CELLS) % 3)
        feature_attrs = h5.create_group("row_attrs")
        feature_attrs.create_dataset("var_names", data=np.array(GENES, dtype="S"))
        feature_attrs.create_dataset(
            "ids", data=np.array([f"y{i}" for i in range(N_FEATURES)], dtype="S")
        )
        feature_attrs.create_dataset("I", data=np.zeros(N_FEATURES, dtype=bool))
        feature_attrs.create_dataset("nCells", data=np.full(N_FEATURES, 99.0))
    zarr_path = tmp_path / "reserved_loom.zarr"

    reader = scarf.LoomReader(str(loom_path))
    try:
        scarf.LoomToZarr(reader, zarr_loc=str(zarr_path), chunk_size=(8, 8)).dump(
            batch_size=BATCH_SIZE
        )
    finally:
        reader.h5.close()

    store = zarr.open(str(zarr_path), mode="r")
    cells, features = store["cellData"], store["RNA/featureData"]
    assert cells["I"][:].tolist() == [True] * N_CELLS
    assert cells["ids"][:].tolist() == CELL_IDS
    assert cells["I_imported"][:].tolist() == [False] * N_CELLS
    assert cells["ids_imported"][:].tolist() == [f"x{i}" for i in range(N_CELLS)]
    assert cells["RNA_nCounts_imported"][:].tolist() == [7.0] * N_CELLS
    assert cells["batch"][:].tolist() == [i % 3 for i in range(N_CELLS)]
    assert "RNA_nCounts" not in cells
    assert features["I"][:].tolist() == [True] * N_FEATURES
    assert features["ids"][:].tolist() == [f"feature_{i}" for i in range(N_FEATURES)]
    assert features["names"][:].tolist() == GENES
    assert features["ids_imported"][:].tolist() == [f"y{i}" for i in range(N_FEATURES)]
    assert features["I_imported"][:].tolist() == [False] * N_FEATURES
    assert features["nCells_imported"][:].tolist() == [99.0] * N_FEATURES
    assert "nCells" not in features
    np.testing.assert_array_equal(store["RNA/counts"][:], x)
    for name in ["I", "ids", "RNA_nCounts", "nCells"]:
        assert rename_warnings(scarf_warnings, name, f"{name}_imported"), name
