"""H5AD export of an assay with `to_h5ad`.

The exported file is read with anndata and compared with the store, written
back with anndata, and inspected with h5py for the layout that Scarf writes.
"""

import anndata as ad
import h5py
import numpy as np
import pytest

import scarf

# The exported columns carry no encoding attributes, which anndata reads as
# the layout of its older versions and warns about.
pytestmark = pytest.mark.filterwarnings(
    "ignore:Element .* was written without encoding metadata"
)

N_CELLS = 12
CELL_IDS = [f"cell{i}" for i in range(N_CELLS)]
GENE_IDS = ["ENSG1", "ENSG2", "ENSG3", "ENSG4", "ENSG5"]
GENE_NAMES = ["Actb", "Gapdh", "Lyz2", "Cd3e", "Ms4a1"]
LABELS = ["B cell", "T cell", "γδ T cell"] * 4
SCORES = [i / 4 for i in range(N_CELLS)]
FLAGS = [i % 3 == 0 for i in range(N_CELLS)]
BIOTYPES = ["coding", "coding", "coding", "coding", "lncRNA"]
UMAP = np.arange(2 * N_CELLS, dtype=np.float64).reshape(N_CELLS, 2) / 10
# The cell and feature columns of the store in the order of the tables,
# without the ids and the embedding.
CELL_COLUMNS = [
    "I",
    "names",
    "RNA_nCounts",
    "RNA_nFeatures",
    "flag",
    "label",
    "score",
]
FEATURE_COLUMNS = ["I", "gene_short_name", "biotype", "dropOuts", "nCells"]


def make_counts():
    rng = np.random.default_rng(21)
    x = rng.poisson(1.0, size=(N_CELLS, len(GENE_IDS))).astype(np.uint32)
    x[:, 0] += 1
    return x


@pytest.fixture
def datastore(write_store, load_datastore):
    """A store with text, number and boolean columns and a UMAP embedding."""
    path = write_store(
        "exported.zarr", CELL_IDS, {"RNA": (make_counts(), GENE_IDS, GENE_NAMES)}
    )
    ds = load_datastore(path)
    ds.cells.insert("label", np.array(LABELS))
    ds.cells.insert("score", np.array(SCORES))
    ds.cells.insert("flag", np.array(FLAGS))
    ds.cells.insert("RNA_UMAP1", UMAP[:, 0])
    ds.cells.insert("RNA_UMAP2", UMAP[:, 1])
    ds.RNA.feats.insert("biotype", np.array(BIOTYPES))
    return ds


def column_order(table):
    return [str(name) for name in table.attrs["column-order"]]


def assert_matches_the_store(adata, ds):
    x = make_counts()
    np.testing.assert_array_equal(adata.X.toarray(), x)
    assert adata.obs_names.tolist() == CELL_IDS
    assert adata.var_names.tolist() == GENE_IDS
    assert adata.obs.columns.tolist() == CELL_COLUMNS
    assert adata.var.columns.tolist() == FEATURE_COLUMNS
    assert adata.obs["label"].tolist() == LABELS
    assert adata.obs["score"].tolist() == SCORES
    assert adata.obs["flag"].tolist() == FLAGS
    assert adata.obs["names"].tolist() == CELL_IDS
    assert adata.obs["I"].tolist() == [True] * N_CELLS
    assert adata.obs["RNA_nCounts"].tolist() == x.sum(axis=1).tolist()
    assert adata.obs["RNA_nFeatures"].tolist() == (x > 0).sum(axis=1).tolist()
    assert adata.var["gene_short_name"].tolist() == GENE_NAMES
    assert adata.var["biotype"].tolist() == BIOTYPES
    assert adata.var["nCells"].tolist() == (x > 0).sum(axis=0).tolist()
    for column in CELL_COLUMNS:
        assert adata.obs[column].tolist() == ds.cells.fetch_all(column).tolist()
    np.testing.assert_array_equal(adata.obsm["X_umap"], UMAP)


def test_anndata_reads_the_exported_file_and_writes_it_back(tmp_path, datastore):
    path = tmp_path / "exported.h5ad"

    scarf.to_h5ad(datastore.RNA, str(path))

    adata = ad.read_h5ad(path)
    written_back = tmp_path / "written_back.h5ad"
    adata.write_h5ad(written_back)
    assert_matches_the_store(adata, datastore)
    assert_matches_the_store(ad.read_h5ad(written_back), datastore)


def test_column_order_lists_the_columns_and_not_the_index(tmp_path, datastore):
    path = tmp_path / "exported.h5ad"

    scarf.to_h5ad(datastore.RNA, str(path))

    with h5py.File(path, "r") as h5:
        for table, columns in [("obs", CELL_COLUMNS), ("var", FEATURE_COLUMNS)]:
            assert column_order(h5[table]) == columns
            assert h5[table].attrs["_index"] == "_index"
            assert sorted(h5[table].keys()) == sorted(["_index", *columns])


def test_exported_file_keeps_its_layout(tmp_path, datastore):
    """Pins what 0.32.5 writes, apart from the `column-order` attributes."""
    x = make_counts()
    matrix_dtype = np.dtype("uint32")
    path = tmp_path / "exported.h5ad"

    scarf.to_h5ad(datastore.RNA, str(path))

    with h5py.File(path, "r") as h5:
        assert sorted(h5.keys()) == ["X", "obs", "obsm", "var"]
        matrix = h5["X"]
        assert sorted(matrix.keys()) == ["data", "indices", "indptr"]
        assert matrix.attrs["encoding-type"] == "csr_matrix"
        assert matrix.attrs["encoding-version"] == "0.1.0"
        assert matrix.attrs["shape"].tolist() == [N_CELLS, len(GENE_IDS)]
        assert matrix["data"].dtype == matrix_dtype
        # to_h5ad writes the indexes with numpy's default integer, which is
        # 32 bits on Windows with numpy 1.x.
        assert matrix["indices"].dtype == np.dtype(int)
        assert matrix["indptr"].dtype == np.dtype(int)
        for name in ["data", "indices", "indptr"]:
            assert matrix[name].compression == "gzip"
        assert matrix["indptr"][:].tolist() == [0, *np.cumsum((x > 0).sum(axis=1))]
        assert matrix["data"][:].tolist() == x[x > 0].tolist()
        assert matrix["indices"][:].tolist() == np.nonzero(x)[1].tolist()
        for table in ["obs", "var"]:
            assert h5[table].attrs["_index"] == "_index"
            assert h5[table].attrs["encoding-type"] == "dataframe"
            assert h5[table].attrs["encoding-version"] == "0.1.0"
            assert sorted(h5[table].attrs.keys()) == [
                "_index",
                "column-order",
                "encoding-type",
                "encoding-version",
            ]
        obs, var = h5["obs"], h5["var"]
        assert sorted(obs.keys()) == sorted(["_index", *CELL_COLUMNS])
        assert sorted(var.keys()) == sorted(["_index", *FEATURE_COLUMNS])
        assert [v.decode() for v in obs["_index"][:]] == CELL_IDS
        assert [v.decode() for v in var["_index"][:]] == GENE_IDS
        assert [v.decode() for v in obs["label"][:]] == LABELS
        assert h5py.check_string_dtype(obs["label"].dtype) is not None
        assert h5py.check_string_dtype(obs["_index"].dtype) is not None
        assert obs["score"].dtype == np.dtype("float64")
        assert obs["flag"].dtype == np.dtype("bool")
        assert obs["I"].dtype == np.dtype("bool")
        assert [v.decode() for v in var["gene_short_name"][:]] == GENE_NAMES
        assert sorted(h5["obsm"].keys()) == ["X_umap"]
        np.testing.assert_array_equal(h5["obsm/X_umap"][:], UMAP)
        for node in [obs["label"], obs["score"], h5["obsm/X_umap"]]:
            assert dict(node.attrs) == {}


@pytest.mark.parametrize("table", ["obs", "var"])
def test_column_that_cannot_be_written_is_left_out_with_a_warning(
    tmp_path, datastore, scarf_warnings, table
):
    """h5py cannot store dates, neither as numbers nor as text."""
    metadata = datastore.cells if table == "obs" else datastore.RNA.feats
    dates = np.arange(metadata.N).astype("datetime64[D]")
    metadata.insert("sampled_on", dates)
    assert metadata.fetch_all("sampled_on").dtype == np.dtype("datetime64[D]")
    path = tmp_path / "exported.h5ad"

    scarf.to_h5ad(datastore.RNA, str(path))

    left_out = [m for m in scarf_warnings if "'sampled_on'" in m]
    assert len(left_out) == 1
    assert f"`{table}`" in left_out[0]
    assert "datetime64[D]" in left_out[0]
    with h5py.File(path, "r") as h5:
        assert "sampled_on" not in h5[table]
        assert column_order(h5["obs"]) == CELL_COLUMNS
        assert column_order(h5["var"]) == FEATURE_COLUMNS
    adata = ad.read_h5ad(path)
    adata.write_h5ad(tmp_path / "written_back.h5ad")
    assert_matches_the_store(adata, datastore)
