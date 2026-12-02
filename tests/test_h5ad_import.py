"""H5AD import: reading the count matrix in batches and the layout of the store.

The inputs are written with anndata and h5py, and the results are compared
with the arrays that went into each file or with scipy reading the same file.
"""

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

N_FEATURES = 7
BATCH_SIZE = 10


def make_counts(n_cells, empty_rows=(), seed=0):
    """Returns dense float32 counts in which only `empty_rows` have no counts."""
    rng = np.random.default_rng(seed)
    x = rng.poisson(0.6, size=(n_cells, N_FEATURES)).astype(np.float32)
    x[:, seed % N_FEATURES] += 1
    x[list(empty_rows)] = 0
    return x


def write_h5ad(path, x, obs=None, var=None, obsm=None, **write_kwargs):
    n_cells, n_features = x.shape[0], x.shape[1]
    if obs is None:
        obs = pd.DataFrame(index=[f"cell{i}" for i in range(n_cells)])
    if var is None:
        var = pd.DataFrame(index=[f"gene{i}" for i in range(n_features)])
    adata = ad.AnnData(X=x, obs=obs, var=var)
    for key, value in (obsm or {}).items():
        adata.obsm[key] = value
    adata.write_h5ad(path, **write_kwargs)
    return path


def read_csr_with_scipy(path):
    with h5py.File(path, "r") as h5:
        group = h5["X"]
        matrix = sp.csr_matrix(
            (group["data"][:], group["indices"][:], group["indptr"][:]),
            shape=tuple(group.attrs["shape"]),
        )
    return matrix.toarray()


SPARSE_CASES = {
    # Cell counts around one, two, three and six batches of ten cells.
    "5 cells": (5, ()),
    "9 cells": (9, ()),
    "10 cells": (10, ()),
    "11 cells": (11, ()),
    "19 cells": (19, ()),
    "20 cells": (20, ()),
    "21 cells": (21, ()),
    "29 cells": (29, ()),
    "30 cells": (30, ()),
    "31 cells": (31, ()),
    "60 cells": (60, ()),
    # Empty cells at the start: one fewer than a batch, a whole batch, more.
    "first 9 cells empty": (31, range(9)),
    "first 10 cells empty": (31, range(10)),
    "first 10 of 30 cells empty": (30, range(10)),
    "first 15 cells empty": (31, range(15)),
    "first 25 cells empty": (40, range(25)),
    # Empty cells elsewhere.
    "second batch empty": (35, range(10, 20)),
    "last 12 cells empty": (31, range(19, 31)),
    "last batch of 30 cells empty": (30, range(20, 30)),
    "every other cell empty": (30, range(0, 30, 2)),
    "all 25 cells empty": (25, range(25)),
    "all 30 cells empty": (30, range(30)),
}


@pytest.mark.parametrize(
    "n_cells, empty_rows", SPARSE_CASES.values(), ids=SPARSE_CASES.keys()
)
def test_sparse_batches_reproduce_the_matrix(tmp_path, open_h5ad, n_cells, empty_rows):
    x = make_counts(n_cells, empty_rows)
    path = write_h5ad(tmp_path / "counts.h5ad", sp.csr_matrix(x))

    with open_h5ad(path) as reader:
        assert reader.nCells == n_cells
        batches = list(reader.consume(BATCH_SIZE))

    assert all(isinstance(batch, sp.coo_matrix) for batch in batches)
    assert all(batch.shape[1] == N_FEATURES for batch in batches)
    assert all(batch.dtype == np.float32 for batch in batches)
    assert sum(batch.shape[0] for batch in batches) == n_cells
    streamed = np.vstack([batch.toarray() for batch in batches])
    np.testing.assert_array_equal(streamed, x)
    np.testing.assert_array_equal(streamed, read_csr_with_scipy(path))
    assert streamed.sum() == x.sum()


@pytest.mark.parametrize(
    "n_cells, batch_size, expected_rows",
    [
        (5, 10, [5]),
        (10, 10, [10]),
        (21, 10, [10, 10, 1]),
        (30, 10, [10, 10, 10]),
        (7, 1, [1, 1, 1, 1, 1, 1, 1]),
        (7, 3, [3, 3, 1]),
    ],
)
def test_sparse_batches_hold_batch_size_cells(
    tmp_path, open_h5ad, n_cells, batch_size, expected_rows
):
    x = make_counts(n_cells)
    path = write_h5ad(tmp_path / "counts.h5ad", sp.csr_matrix(x))

    with open_h5ad(path) as reader:
        batches = list(reader.consume(batch_size))

    assert [batch.shape[0] for batch in batches] == expected_rows
    np.testing.assert_array_equal(np.vstack([b.toarray() for b in batches]), x)


@pytest.mark.parametrize(
    "n_cells, empty_rows",
    [(20, ()), (21, ()), (30, range(10)), (25, range(25))],
    ids=["20 cells", "21 cells", "first 10 cells empty", "all cells empty"],
)
def test_dense_batches_reproduce_the_matrix(tmp_path, open_h5ad, n_cells, empty_rows):
    x = make_counts(n_cells, empty_rows)
    path = write_h5ad(tmp_path / "counts.h5ad", x)

    with open_h5ad(path) as reader:
        batches = list(reader.consume(BATCH_SIZE))

    assert all(isinstance(batch, sp.coo_matrix) for batch in batches)
    expected_rows = [BATCH_SIZE] * (n_cells // BATCH_SIZE)
    if n_cells % BATCH_SIZE:
        expected_rows.append(n_cells % BATCH_SIZE)
    assert [batch.shape[0] for batch in batches] == expected_rows
    np.testing.assert_array_equal(np.vstack([b.toarray() for b in batches]), x)


@pytest.mark.parametrize(
    "n_cells, empty_rows",
    [(30, ()), (31, range(9)), (40, range(25)), (20, range(20))],
    ids=["30 cells", "first 9 cells empty", "first 25 cells empty", "all cells empty"],
)
def test_import_stores_every_cell_of_a_sparse_matrix(
    tmp_path, import_h5ad, n_cells, empty_rows
):
    x = make_counts(n_cells, empty_rows)
    path = write_h5ad(tmp_path / "counts.h5ad", sp.csr_matrix(x))

    store = import_h5ad(path, batch_size=BATCH_SIZE, chunk_size=(8, 4))

    counts = store["RNA/counts"]
    assert counts.shape == (n_cells, N_FEATURES)
    assert counts.dtype == np.float32
    np.testing.assert_array_equal(counts[:], x)
    assert list(store["cellData/ids"][:]) == [f"cell{i}" for i in range(n_cells)]


def test_ordinary_file_imports_to_the_same_store(tmp_path, import_h5ad):
    """Pins what 0.32.5 stores for a file without any of the layouts fixed later.

    0.32.5 sizes a text column that h5py reads as bytes from the `repr` of the
    longest value, so the stored width is three characters more than the text.
    """
    n_cells, n_features = 21, 6
    x = make_counts(n_cells, seed=3)[:, :n_features]
    cell_ids = [f"AAAC-{i:02d}" for i in range(n_cells)]
    gene_ids = [f"ENSG{i:02d}" for i in range(n_features)]
    gene_names = ["Actb", "Gapdh", "Cd3e", "Cd19", "Lyz2", "Ms4a1"]
    score = [i * 0.5 for i in range(n_cells)]
    n_genes = [i * 3 for i in range(n_cells)]
    sample = ["s1" if i % 3 else "sample2" for i in range(n_cells)]
    passed_qc = [i % 4 != 0 for i in range(n_cells)]
    umap = np.arange(n_cells * 2, dtype=np.float32).reshape(n_cells, 2) / 4
    obs = pd.DataFrame(
        {"score": score, "n_genes": n_genes, "sample": sample, "passed_qc": passed_qc},
        index=cell_ids,
    )
    var = pd.DataFrame(
        {
            "gene_short_name": gene_names,
            "mean_counts": x.mean(axis=0).astype(np.float64),
        },
        index=gene_ids,
    )
    path = write_h5ad(
        tmp_path / "ordinary.h5ad",
        sp.csr_matrix(x),
        obs=obs,
        var=var,
        obsm={"X_umap": umap},
        convert_strings_to_categoricals=False,
    )

    store = import_h5ad(path, batch_size=BATCH_SIZE, chunk_size=(8, 4))

    assert sorted(store.keys()) == ["RNA", "cellData"]
    cells = store["cellData"]
    expected_cell_columns = {
        "I": ("bool", [True] * n_cells),
        "ids": ("<U10", cell_ids),
        "names": ("<U10", cell_ids),
        "score": ("float64", score),
        "n_genes": ("int64", n_genes),
        "sample": ("<U10", sample),
        "passed_qc": ("bool", passed_qc),
        "X_umap1": ("float32", umap[:, 0].tolist()),
        "X_umap2": ("float32", umap[:, 1].tolist()),
    }
    assert sorted(cells.keys()) == sorted(expected_cell_columns)
    for name, (dtype, values) in expected_cell_columns.items():
        assert cells[name].dtype == np.dtype(dtype), name
        assert cells[name][:].tolist() == values, name
        assert dict(cells[name].attrs) == {}, name

    features = store["RNA/featureData"]
    expected_feature_columns = {
        "I": ("bool", [True] * n_features),
        "ids": ("<U9", gene_ids),
        "names": ("<U8", gene_names),
        "mean_counts": ("float64", x.mean(axis=0).astype(np.float64).tolist()),
    }
    assert sorted(features.keys()) == sorted(expected_feature_columns)
    for name, (dtype, values) in expected_feature_columns.items():
        assert features[name].dtype == np.dtype(dtype), name
        assert features[name][:].tolist() == values, name
        assert dict(features[name].attrs) == {}, name

    counts = store["RNA/counts"]
    assert sorted(store["RNA"].keys()) == ["counts", "featureData"]
    assert counts.shape == (n_cells, n_features)
    assert counts.chunks == (8, 4)
    assert counts.dtype == np.float32
    np.testing.assert_array_equal(counts[:], x)
    assert dict(store["RNA"].attrs) == {"is_assay": True, "misc": {}}


def test_dense_obsm_entries_import_one_column_per_component(
    tmp_path, import_h5ad, scarf_warnings
):
    n_cells = 13
    x = make_counts(n_cells)
    pca = np.arange(n_cells * 3, dtype=np.float64).reshape(n_cells, 3) - 7.5
    umap = np.arange(n_cells * 2, dtype=np.float32).reshape(n_cells, 2) / 8
    path = write_h5ad(
        tmp_path / "dense_obsm.h5ad",
        sp.csr_matrix(x),
        obsm={"X_pca": pca, "X_umap": umap},
    )

    cells = import_h5ad(path)["cellData"]

    assert sorted(cells.keys()) == sorted(
        ["I", "ids", "names", "X_pca1", "X_pca2", "X_pca3", "X_umap1", "X_umap2"]
    )
    for component in range(3):
        column = cells[f"X_pca{component + 1}"]
        assert column.dtype == np.float64
        np.testing.assert_array_equal(column[:], pca[:, component])
    for component in range(2):
        column = cells[f"X_umap{component + 1}"]
        assert column.dtype == np.float32
        np.testing.assert_array_equal(column[:], umap[:, component])
    assert not [message for message in scarf_warnings if "Skipping" in message]


@pytest.mark.parametrize("kind", ["sparse matrix", "dataframe"])
def test_obsm_entry_stored_as_a_group_is_skipped_with_a_warning(
    tmp_path, open_h5ad, import_h5ad, scarf_warnings, kind
):
    n_cells = 13
    x = make_counts(n_cells)
    cell_ids = [f"cell{i}" for i in range(n_cells)]
    umap = np.arange(n_cells * 2, dtype=np.float32).reshape(n_cells, 2) / 8
    values = np.arange(n_cells * 3, dtype=np.float64).reshape(n_cells, 3)
    if kind == "sparse matrix":
        entry = sp.csr_matrix(values)
    else:
        entry = pd.DataFrame(values, index=cell_ids, columns=["u", "v", "w"])
    # HDF5 lists `A_grouped` before `X_umap`, so the dense entry is read after
    # the skipped one.
    path = write_h5ad(
        tmp_path / "group_obsm.h5ad",
        sp.csr_matrix(x),
        obsm={"A_grouped": entry, "X_umap": umap},
    )
    with h5py.File(path, "r") as h5:
        assert isinstance(h5["obsm/A_grouped"], h5py.Group)

    with open_h5ad(path) as reader:
        column_names = [name for name, _ in reader.get_cell_columns()]
    assert column_names == ["X_umap1", "X_umap2"]

    cells = import_h5ad(path)["cellData"]
    assert sorted(cells.keys()) == sorted(["I", "ids", "names", "X_umap1", "X_umap2"])
    np.testing.assert_array_equal(cells["X_umap1"][:], umap[:, 0])
    np.testing.assert_array_equal(cells["X_umap2"][:], umap[:, 1])
    skipped = [message for message in scarf_warnings if "A_grouped" in message]
    # The reader was read twice above: once directly and once by the import.
    assert len(skipped) == 2
    assert "group" in skipped[0]
    assert not [message for message in scarf_warnings if "X_umap" in message]


def test_obsm_datasets_of_the_wrong_shape_are_skipped_with_a_warning(
    tmp_path, import_h5ad, scarf_warnings
):
    n_cells = 13
    x = make_counts(n_cells)
    umap = np.arange(n_cells * 2, dtype=np.float32).reshape(n_cells, 2) / 8
    path = write_h5ad(
        tmp_path / "odd_obsm.h5ad", sp.csr_matrix(x), obsm={"X_umap": umap}
    )
    with h5py.File(path, "a") as h5:
        h5["obsm"].create_dataset("one_dim", data=np.arange(n_cells, dtype=np.float64))
        h5["obsm"].create_dataset("three_dim", data=np.zeros((n_cells, 2, 2)))
        h5["obsm"].create_dataset("too_short", data=np.zeros((n_cells - 1, 2)))

    cells = import_h5ad(path)["cellData"]

    assert sorted(cells.keys()) == sorted(["I", "ids", "names", "X_umap1", "X_umap2"])
    np.testing.assert_array_equal(cells["X_umap2"][:], umap[:, 1])
    for entry, reason in [
        ("one_dim", f"shape ({n_cells},)"),
        ("three_dim", f"shape ({n_cells}, 2, 2)"),
        ("too_short", f"{n_cells - 1} rows for {n_cells} cells"),
    ]:
        messages = [message for message in scarf_warnings if f"'{entry}'" in message]
        assert len(messages) == 1, entry
        assert reason in messages[0], entry
