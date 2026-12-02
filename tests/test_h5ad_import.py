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
import zarr

import scarf

N_FEATURES = 7
BATCH_SIZE = 10


def make_counts(n_cells, empty_rows=(), seed=0):
    """Returns dense float32 counts in which only `empty_rows` have no counts."""
    rng = np.random.default_rng(seed)
    x = rng.poisson(0.6, size=(n_cells, N_FEATURES)).astype(np.float32)
    x[:, seed % N_FEATURES] += 1
    x[list(empty_rows)] = 0
    return x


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
def test_sparse_batches_reproduce_the_matrix(
    write_h5ad, open_h5ad, n_cells, empty_rows
):
    x = make_counts(n_cells, empty_rows)
    path = write_h5ad(sp.csr_matrix(x))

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
    write_h5ad, open_h5ad, n_cells, batch_size, expected_rows
):
    x = make_counts(n_cells)
    path = write_h5ad(sp.csr_matrix(x))

    with open_h5ad(path) as reader:
        batches = list(reader.consume(batch_size))

    assert [batch.shape[0] for batch in batches] == expected_rows
    np.testing.assert_array_equal(np.vstack([b.toarray() for b in batches]), x)


@pytest.mark.parametrize(
    "n_cells, empty_rows",
    [(20, ()), (21, ()), (30, range(10)), (25, range(25))],
    ids=["20 cells", "21 cells", "first 10 cells empty", "all cells empty"],
)
def test_dense_batches_reproduce_the_matrix(write_h5ad, open_h5ad, n_cells, empty_rows):
    x = make_counts(n_cells, empty_rows)
    path = write_h5ad(x)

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
    write_h5ad, import_h5ad, n_cells, empty_rows
):
    x = make_counts(n_cells, empty_rows)
    path = write_h5ad(sp.csr_matrix(x))

    store = import_h5ad(path, batch_size=BATCH_SIZE, chunk_size=(8, 4))

    counts = store["RNA/counts"]
    assert counts.shape == (n_cells, N_FEATURES)
    assert counts.dtype == np.float32
    np.testing.assert_array_equal(counts[:], x)
    assert list(store["cellData/ids"][:]) == [f"cell{i}" for i in range(n_cells)]


def test_ordinary_file_imports_to_the_same_store(write_h5ad, import_h5ad):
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
    write_h5ad, import_h5ad, scarf_warnings
):
    n_cells = 13
    x = make_counts(n_cells)
    pca = np.arange(n_cells * 3, dtype=np.float64).reshape(n_cells, 3) - 7.5
    umap = np.arange(n_cells * 2, dtype=np.float32).reshape(n_cells, 2) / 8
    path = write_h5ad(sp.csr_matrix(x), obsm={"X_pca": pca, "X_umap": umap})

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
    write_h5ad, open_h5ad, import_h5ad, scarf_warnings, kind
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
    path = write_h5ad(sp.csr_matrix(x), obsm={"A_grouped": entry, "X_umap": umap})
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
    write_h5ad, import_h5ad, scarf_warnings
):
    n_cells = 13
    x = make_counts(n_cells)
    umap = np.arange(n_cells * 2, dtype=np.float32).reshape(n_cells, 2) / 8
    path = write_h5ad(sp.csr_matrix(x), obsm={"X_umap": umap})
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


N_INDEXED_CELLS = 11
BARCODES = [f"ACGT-{i}" for i in range(N_INDEXED_CELLS)]
GENE_IDS = [f"ENSG{i}" for i in range(N_FEATURES)]


def named_index_tables(index_dtype=object):
    """Returns obs and var whose indexes are named `barcode` and `gene_id`."""
    obs = pd.DataFrame(
        {"score": np.arange(N_INDEXED_CELLS) / 2},
        index=pd.Index(BARCODES, name="barcode", dtype=index_dtype),
    )
    var = pd.DataFrame(
        {"length": np.arange(N_FEATURES) * 100},
        index=pd.Index(GENE_IDS, name="gene_id", dtype=index_dtype),
    )
    return obs, var


def test_named_index_gives_the_cell_and_feature_ids(write_h5ad, import_h5ad):
    obs, var = named_index_tables()
    path = write_h5ad(sp.csr_matrix(make_counts(N_INDEXED_CELLS)), obs=obs, var=var)
    with h5py.File(path, "r") as h5:
        assert h5["obs"].attrs["_index"] == "barcode"
        assert h5["var"].attrs["_index"] == "gene_id"
        assert "_index" not in h5["obs"] and "_index" not in h5["var"]

    store = import_h5ad(path)

    cells, features = store["cellData"], store["RNA/featureData"]
    assert cells["ids"][:].tolist() == BARCODES
    assert cells["names"][:].tolist() == BARCODES
    assert features["ids"][:].tolist() == GENE_IDS
    assert features["names"][:].tolist() == GENE_IDS
    # The index is not imported a second time as a column.
    assert sorted(cells.keys()) == ["I", "ids", "names", "score"]
    assert sorted(features.keys()) == ["I", "ids", "length", "names"]


def test_named_index_stored_as_a_group_gives_the_ids(write_h5ad, import_h5ad):
    """AnnData writes an index of the pandas string dtype as `values` and `mask`."""
    obs, var = named_index_tables(index_dtype="string")
    with ad.settings.override(allow_write_nullable_strings=True):
        path = write_h5ad(sp.csr_matrix(make_counts(N_INDEXED_CELLS)), obs=obs, var=var)
    with h5py.File(path, "r") as h5:
        assert sorted(h5["obs/barcode"].keys()) == ["mask", "values"]
        assert sorted(h5["var/gene_id"].keys()) == ["mask", "values"]

    store = import_h5ad(path)

    assert store["cellData/ids"][:].tolist() == BARCODES
    assert store["RNA/featureData/ids"][:].tolist() == GENE_IDS
    assert sorted(store["cellData"].keys()) == ["I", "ids", "names", "score"]


def test_index_name_recorded_as_a_byte_string_gives_the_ids(write_h5ad, import_h5ad):
    """Writers other than anndata may store the attribute as fixed-length text."""
    obs, var = named_index_tables()
    path = write_h5ad(sp.csr_matrix(make_counts(N_INDEXED_CELLS)), obs=obs, var=var)
    with h5py.File(path, "a") as h5:
        for table, name in [("obs", b"barcode"), ("var", b"gene_id")]:
            del h5[table].attrs["_index"]
            h5[table].attrs["_index"] = np.bytes_(name)
            assert isinstance(h5[table].attrs["_index"], bytes)

    store = import_h5ad(path)

    assert store["cellData/ids"][:].tolist() == BARCODES
    assert store["RNA/featureData/ids"][:].tolist() == GENE_IDS


def test_explicit_ids_key_wins_over_the_named_index(write_h5ad, import_h5ad):
    obs, var = named_index_tables()
    sample_ids = [f"sample-{i}" for i in range(N_INDEXED_CELLS)]
    symbols = [f"SYM{i}" for i in range(N_FEATURES)]
    obs["sample_id"] = sample_ids
    var["symbol"] = symbols
    path = write_h5ad(
        sp.csr_matrix(make_counts(N_INDEXED_CELLS)),
        obs=obs,
        var=var,
        convert_strings_to_categoricals=False,
    )

    store = import_h5ad(path, cell_ids_key="sample_id", feature_ids_key="symbol")

    cells, features = store["cellData"], store["RNA/featureData"]
    assert cells["ids"][:].tolist() == sample_ids
    assert features["ids"][:].tolist() == symbols
    # The named index is an ordinary column when another key gives the ids.
    assert cells["barcode"][:].tolist() == BARCODES
    assert features["gene_id"][:].tolist() == GENE_IDS


def rewrite_index(path, table, dataset_name, attribute):
    """Moves the index of `table` to `dataset_name` and sets its `_index` attribute.

    `attribute=None` removes the attribute, as in files not written by anndata.
    """
    with h5py.File(path, "a") as h5:
        group = h5[table]
        current = group.attrs["_index"]
        if dataset_name != current:
            group.move(current, dataset_name)
        if attribute is None:
            del group.attrs["_index"]
        else:
            group.attrs["_index"] = attribute


@pytest.mark.parametrize(
    "dataset_name, attribute",
    [
        ("_index", "_index"),
        ("_index", None),
        ("index", None),
        ("index", "index"),
        # The attribute names a column that does not exist.
        ("_index", "barcode"),
        ("index", "barcode"),
    ],
)
def test_index_found_by_0_32_5_gives_the_same_ids(
    write_h5ad, import_h5ad, dataset_name, attribute
):
    path = write_h5ad(sp.csr_matrix(make_counts(N_INDEXED_CELLS)))
    for table in ["obs", "var"]:
        rewrite_index(path, table, dataset_name, attribute)

    store = import_h5ad(path)

    cell_ids = [f"cell{i}" for i in range(N_INDEXED_CELLS)]
    assert store["cellData/ids"][:].tolist() == cell_ids
    assert store["RNA/featureData/ids"][:].tolist() == [
        f"gene{i}" for i in range(N_FEATURES)
    ]
    assert sorted(store["cellData"].keys()) == ["I", "ids", "names"]


def test_index_dataset_wins_over_an_attribute_that_names_a_column(
    write_h5ad, import_h5ad
):
    """A file with an `_index` dataset keeps the ids that 0.32.5 reads from it."""
    obs = pd.DataFrame(
        {"plate": np.arange(N_INDEXED_CELLS)},
        index=[f"cell{i}" for i in range(N_INDEXED_CELLS)],
    )
    path = write_h5ad(sp.csr_matrix(make_counts(N_INDEXED_CELLS)), obs=obs)
    rewrite_index(path, "obs", "_index", "plate")

    cells = import_h5ad(path)["cellData"]

    assert cells["ids"][:].tolist() == [f"cell{i}" for i in range(N_INDEXED_CELLS)]
    assert cells["plate"][:].tolist() == list(range(N_INDEXED_CELLS))


def test_named_index_wins_over_a_column_called_index(write_h5ad, import_h5ad):
    """AnnData reads the ids from the column that the `_index` attribute names."""
    obs, _ = named_index_tables()
    obs["index"] = np.arange(N_INDEXED_CELLS)
    path = write_h5ad(sp.csr_matrix(make_counts(N_INDEXED_CELLS)), obs=obs)
    assert ad.read_h5ad(path).obs_names.tolist() == BARCODES

    cells = import_h5ad(path)["cellData"]

    assert cells["ids"][:].tolist() == BARCODES
    assert cells["index"][:].tolist() == list(range(N_INDEXED_CELLS))
    assert sorted(cells.keys()) == ["I", "ids", "index", "names", "score"]


def test_missing_index_falls_back_to_numbered_ids_with_a_warning(
    write_h5ad, import_h5ad, scarf_warnings
):
    obs = pd.DataFrame(
        {"score": np.arange(N_INDEXED_CELLS) / 2},
        index=[f"cell{i}" for i in range(N_INDEXED_CELLS)],
    )
    path = write_h5ad(sp.csr_matrix(make_counts(N_INDEXED_CELLS)), obs=obs)
    with h5py.File(path, "a") as h5:
        del h5["obs/_index"]
        h5["obs"].attrs["_index"] = "barcode"

    cells = import_h5ad(path)["cellData"]

    assert cells["ids"][:].tolist() == [f"cell_{i}" for i in range(N_INDEXED_CELLS)]
    assert [message for message in scarf_warnings if "cells ids key" in message]


@pytest.mark.parametrize("text", [False, True], ids=["fixed-width", "variable-length"])
@pytest.mark.parametrize(
    "dataset_name, expected",
    [("index", ["c1", "c2", "c3"]), ("barcode", ["cell_0", "cell_1", "cell_2"])],
)
def test_index_name_that_is_not_utf8_is_ignored_with_a_warning(
    tmp_path, open_h5ad, scarf_warnings, text, dataset_name, expected
):
    """Pins 0.32.5: an `_index` attribute that cannot be read as text names nothing.

    0.32.5 never read the attribute, so such a file gets its ids from `index`,
    or numbered ids when there is no such column.
    """
    path = tmp_path / "unreadable_name.h5ad"
    with h5py.File(path, "w") as h5:
        h5.create_dataset("X", data=np.arange(12, dtype=np.float32).reshape(3, 4))
        obs = h5.create_group("obs")
        obs.create_dataset(dataset_name, data=np.array([b"c1", b"c2", b"c3"]))
        if text:
            # h5py reads text of variable length that is not UTF-8 as lone
            # surrogates, one for each byte.
            obs.attrs.create("_index", b"barc\xf6de", dtype=h5py.string_dtype())
        else:
            obs.attrs["_index"] = np.bytes_(b"barc\xf6de")
        var = h5.create_group("var")
        var.attrs["_index"] = "_index"
        var.create_dataset("_index", data=np.array([b"g1", b"g2", b"g3", b"g4"]))

    with open_h5ad(path) as reader:
        ids = [
            x.decode() if isinstance(x, bytes) else str(x) for x in reader.cell_ids()
        ]

    assert ids == expected
    assert any("`_index` attribute of `obs` is not UTF-8" in m for m in scarf_warnings)


def test_reader_subclass_that_supplies_its_own_feature_ids_and_names(
    write_h5ad, tmp_path
):
    """Pins how the platform uses the reader: it subclasses it.

    The subclass overrides `feat_ids` and `feat_names`, reads `h5`,
    `featureAttrsKey`, `featIdsKey` and `featNamesKey`, passes `dtype`, and
    imports with a batch size that does not divide the cell count.
    """

    class OwnFeatures(scarf.H5adReader):
        def _column(self, key):
            return self.h5[self.featureAttrsKey][key][:]

        def feat_ids(self):
            return np.array(
                [f"own_{x.decode()}" for x in self._column(self.featIdsKey)]
            )

        def feat_names(self):
            return np.array(
                [x.decode().upper() for x in self._column(self.featNamesKey)]
            )

    rng = np.random.default_rng(7)
    x = rng.poisson(1.0, size=(23, 6)).astype(np.float32)
    var = pd.DataFrame(
        {"symbol": [f"gene{i}" for i in range(6)]}, index=[f"g{i}" for i in range(6)]
    )
    path = write_h5ad(sp.csr_matrix(x), var=var)
    zarr_path = tmp_path / "subclass.zarr"

    reader = OwnFeatures(str(path), feature_name_key="symbol", dtype="uint32")
    try:
        assert (reader.featureAttrsKey, reader.featIdsKey, reader.featNamesKey) == (
            "var",
            "_index",
            "symbol",
        )
        scarf.H5adToZarr(reader, zarr_loc=str(zarr_path), chunk_size=(8, 4)).dump(
            batch_size=7
        )
    finally:
        reader.h5.close()

    store = zarr.open(str(zarr_path), mode="r")
    features = store["RNA/featureData"]
    assert features["ids"][:].tolist() == [f"own_g{i}" for i in range(6)]
    assert features["names"][:].tolist() == [f"GENE{i}" for i in range(6)]
    assert store["RNA/counts"].dtype == np.dtype("uint32")
    np.testing.assert_array_equal(store["RNA/counts"][:], x.astype(np.uint32))


def write_obs_with_index_attribute(path, attribute, extra=None):
    """Writes a file whose obs has no `_index` dataset and `attribute` as `_index`.

    `extra(obs)` adds members to obs. The ids 0.32.5 reads are `cell_0`, ...
    """
    with h5py.File(path, "w") as h5:
        h5.create_dataset("X", data=np.arange(12, dtype=np.float32).reshape(3, 4))
        obs = h5.create_group("obs")
        obs.create_dataset("depth", data=np.array([1.0, 2.0, 3.0]))
        obs.attrs["_index"] = attribute
        if extra is not None:
            extra(obs)
        var = h5.create_group("var")
        var.attrs["_index"] = "_index"
        var.create_dataset("_index", data=np.array([b"g1", b"g2", b"g3", b"g4"]))


def nested_levels(obs):
    obs.create_group("a").create_dataset("b", data=np.arange(3))


def short_column(obs):
    # Named after `depth`, which gives the number of cells.
    obs.create_dataset("zz_barcode", data=np.array([b"c1", b"c2"]))


def table_column(obs):
    obs.create_dataset("pairs", data=np.arange(6).reshape(3, 2))


@pytest.mark.parametrize(
    "attribute, extra",
    [
        ("/", None),
        (".", None),
        ("/X", None),
        ("a", nested_levels),
        ("zz_barcode", short_column),
        ("pairs", table_column),
    ],
    ids=[
        "root",
        "dot",
        "a path to X",
        "nested levels",
        "a column of another length",
        "a table",
    ],
)
def test_index_attribute_that_names_no_column_of_ids_is_ignored(
    tmp_path, import_h5ad, scarf_warnings, attribute, extra
):
    """Pins 0.32.5: such a file imports with numbered cell ids."""
    path = tmp_path / "attribute.h5ad"
    write_obs_with_index_attribute(path, attribute, extra)

    store = import_h5ad(path)

    assert store["cellData/ids"][:].tolist() == ["cell_0", "cell_1", "cell_2"]
    np.testing.assert_array_equal(store["cellData/depth"][:], [1.0, 2.0, 3.0])
    if extra in (short_column, table_column):
        assert any(
            f"names '{attribute}', which is not a column of 3 values" in m
            for m in scarf_warnings
        )


def test_obs_member_that_is_a_committed_datatype_is_not_a_column(tmp_path, import_h5ad):
    """Pins 0.32.5: a named HDF5 datatype in obs is skipped."""
    path = tmp_path / "datatype.h5ad"
    write_obs_with_index_attribute(
        path, "_index", lambda obs: obs.__setitem__("kind", np.dtype("f8"))
    )
    with h5py.File(path, "a") as h5:
        h5["obs"].create_dataset("_index", data=np.array([b"c1", b"c2", b"c3"]))

    store = import_h5ad(path)

    assert store["cellData/ids"][:].tolist() == ["c1", "c2", "c3"]
    assert "kind" not in store["cellData"]


def test_group_column_that_fails_to_decode_is_skipped_with_a_warning(
    tmp_path, import_h5ad, scarf_warnings, monkeypatch
):
    """Releases up to 0.32.5 skipped every group column, so no failure stops the import."""
    obs = pd.DataFrame(
        {"kind": pd.Categorical(["a", "b", "a"]), "depth": [1.0, 2.0, 3.0]},
        index=["c1", "c2", "c3"],
    )
    path = tmp_path / "undecodable.h5ad"
    ad.AnnData(X=np.ones((3, 2), dtype=np.float32), obs=obs).write_h5ad(path)

    def failing_decode(node):
        raise TypeError("an unexpected layout")

    monkeypatch.setattr(scarf.readers, "decode_column", failing_decode)
    store = import_h5ad(path)

    assert "kind" not in store["cellData"]
    np.testing.assert_array_equal(store["cellData/depth"][:], [1.0, 2.0, 3.0])
    assert any(
        "Skipping column 'kind' of `obs`: TypeError: an unexpected layout" in m
        for m in scarf_warnings
    )
