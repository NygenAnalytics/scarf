"""H5AD import of the matrix that inspection chose, and the feature table of a raw matrix.

Each import is compared with anndata reading the same file, or with the
values that went into the file.
"""

from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import zarr
from scipy import sparse
from tests.test_h5ad_inspection import _h5ad_with, _text, _write_sparse_group
from tests.test_h5ad_matrix_choice import (
    CELLS,
    GENE_IDS,
    GENES,
    LEGACY_CLUSTERS,
    N_CELLS,
    N_GENES,
    log_normalise,
    make_counts,
    scale,
    velocity_layers,
    write_h5ad,
    write_legacy_h5ad,
)

import scarf
from scarf._readers._h5ad_inspect import raw_feature_table
from scarf.readers import H5adReader, inspect_h5ad
from scarf.utils import logger


@pytest.fixture
def scarf_messages():
    """Collects the text of every message that Scarf logs at INFO during the test."""
    messages = []
    sink = logger.add(
        lambda message: messages.append(message.record["message"]),
        level="INFO",
        filter=lambda record: record["level"].name == "INFO",
    )
    yield messages
    logger.remove(sink)


def import_reader(reader: H5adReader, zarr_path: Path) -> zarr.Group:
    """Import what ``reader`` reads, close its file and open the store."""
    try:
        scarf.H5adToZarr(reader, zarr_loc=str(zarr_path), chunk_size=(8, 8)).dump(
            batch_size=7
        )
    finally:
        reader.h5.close()
    return zarr.open(str(zarr_path), mode="r")


def import_inspected(path: str, zarr_path: Path, **overrides) -> zarr.Group:
    return import_reader(
        H5adReader.from_inspect(inspect_h5ad(path), **overrides), zarr_path
    )


def subset_of_raw(tmp_path, x_of, raw_of) -> str:
    """Write a file whose raw keeps all 20 genes and whose X keeps the last 12."""
    counts = make_counts()
    adata = ad.AnnData(
        X=sparse.csr_matrix(raw_of(counts)),
        obs=pd.DataFrame(
            {"batch": ["b1", "b2"] * (N_CELLS // 2), "depth": counts.sum(axis=1)},
            index=CELLS,
        ),
        var=pd.DataFrame({"gene_ids": GENE_IDS}, index=GENES),
    )
    adata.raw = adata
    adata = adata[:, 8:].copy()
    adata.X = sparse.csr_matrix(x_of(counts[:, 8:]))
    path = str(tmp_path / "subset_of_raw.h5ad")
    adata.write_h5ad(path, convert_strings_to_categoricals=False)
    return path


# H5adReader.from_inspect.


def test_counts_in_raw_import_with_the_features_of_raw(tmp_path) -> None:
    path = subset_of_raw(tmp_path, x_of=log_normalise, raw_of=lambda counts: counts)

    inspection = inspect_h5ad(path)
    reader = H5adReader.from_inspect(inspection)
    assert (reader.matrixKey, reader.featureAttrsKey) == ("raw/X", "raw/var")
    assert (reader.cellIdsKey, reader.featIdsKey) == ("_index", "gene_ids")
    assert reader.featNamesKey == "_index"
    assert (reader.nCells, reader.nFeatures) == (N_CELLS, N_GENES)
    store = import_reader(reader, tmp_path / "raw.zarr")

    adata = ad.read_h5ad(path)
    assert adata.raw.X.shape == (N_CELLS, N_GENES)
    np.testing.assert_array_equal(store["RNA/counts"][:], adata.raw.X.toarray())
    np.testing.assert_array_equal(store["RNA/counts"][:], make_counts())
    assert store["cellData/ids"][:].tolist() == list(adata.obs_names)
    features = store["RNA/featureData"]
    assert features["ids"][:].tolist() == list(adata.raw.var["gene_ids"])
    assert features["names"][:].tolist() == list(adata.raw.var_names)
    assert store["cellData/batch"][:].tolist() == list(adata.obs["batch"])
    np.testing.assert_array_equal(store["cellData/depth"][:], adata.obs["depth"])


def test_counts_in_a_layer_import_with_the_features_of_var(tmp_path) -> None:
    counts = make_counts()
    path = write_h5ad(
        tmp_path / "layer.h5ad",
        sparse.csr_matrix(log_normalise(counts)),
        layers={
            "counts": sparse.csr_matrix(counts),
            "scaled": sparse.csr_matrix(scale(counts)),
        },
    )

    store = import_inspected(path, tmp_path / "layer.zarr")

    adata = ad.read_h5ad(path)
    stored = store["RNA/counts"][:]
    np.testing.assert_array_equal(stored, adata.layers["counts"].toarray())
    assert not np.array_equal(stored, adata.X.toarray())
    assert store["cellData/ids"][:].tolist() == list(adata.obs_names)
    assert store["RNA/featureData/ids"][:].tolist() == list(adata.var["gene_ids"])
    assert store["RNA/featureData/names"][:].tolist() == list(adata.var_names)


def test_counts_stored_by_columns_in_a_layer_import_like_their_csr_copy(
    tmp_path,
) -> None:
    """Inspection names a CSC matrix, and the reader it opens reads it by columns."""
    counts = make_counts()
    normalized = sparse.csr_matrix(log_normalise(counts))
    csc_path = write_h5ad(
        tmp_path / "csc.h5ad", normalized, layers={"counts": sparse.csc_matrix(counts)}
    )
    csr_path = write_h5ad(
        tmp_path / "csr.h5ad", normalized, layers={"counts": sparse.csr_matrix(counts)}
    )

    inspection = inspect_h5ad(csc_path)
    assert (inspection.matrixKey, inspection.matrixEncoding) == ("layers/counts", "csc")
    reader = H5adReader.from_inspect(inspection)
    assert reader.matrixOrientation == "csc"
    from_csc = import_reader(reader, tmp_path / "csc.zarr")
    from_csr = import_inspected(csr_path, tmp_path / "csr.zarr")

    # make_counts gives every cell and gene a count, so an import of the
    # transposed matrix or of the normalized values would not pass.
    np.testing.assert_array_equal(from_csc["RNA/counts"][:], counts)
    np.testing.assert_array_equal(from_csr["RNA/counts"][:], counts)
    assert from_csc["RNA/counts"].dtype == from_csr["RNA/counts"].dtype
    assert from_csc["cellData/ids"][:].tolist() == list(CELLS)
    assert from_csc["RNA/featureData/names"][:].tolist() == list(GENES)


def test_a_file_of_normalized_values_imports_what_the_caller_asks_for(
    tmp_path,
) -> None:
    counts = make_counts()
    path = write_h5ad(
        tmp_path / "normalized.h5ad",
        sparse.csr_matrix(log_normalise(counts)),
        layers={"scaled": scale(counts)},
    )

    # Inspection says that the file holds no counts and names X anyway.
    inspection = inspect_h5ad(path)
    assert inspection.integerLike is False
    assert inspection.matrixKey == "X"
    adata = ad.read_h5ad(path)
    store = import_reader(H5adReader.from_inspect(inspection), tmp_path / "x.zarr")
    np.testing.assert_array_equal(store["RNA/counts"][:], adata.X.toarray())
    assert store["RNA/counts"].dtype == np.float32

    # The reader reads any matrix that its caller names, counts or not.
    scaled = import_reader(
        H5adReader(path, matrix_key="layers/scaled", feature_name_key="_index"),
        tmp_path / "scaled.zarr",
    )
    np.testing.assert_array_equal(scaled["RNA/counts"][:], adata.layers["scaled"])
    assert scaled["RNA/featureData/names"][:].tolist() == GENES


def test_overrides_win_over_the_inspected_keys(tmp_path) -> None:
    path = subset_of_raw(tmp_path, x_of=log_normalise, raw_of=lambda counts: counts)
    inspection = inspect_h5ad(path)
    assert inspection.matrixKey == "raw/X"

    reader = H5adReader.from_inspect(
        inspection,
        matrix_key="X",
        feature_attrs_key="var",
        feature_ids_key="_index",
        dtype="float64",
    )
    assert (reader.matrixKey, reader.featureAttrsKey) == ("X", "var")
    assert reader.matrixDtype == "float64"
    # The keys that no override names stay as inspected.
    assert (reader.cellIdsKey, reader.featNamesKey) == ("_index", "_index")
    store = import_reader(reader, tmp_path / "x.zarr")

    adata = ad.read_h5ad(path)
    np.testing.assert_array_equal(store["RNA/counts"][:], adata.X.toarray())
    assert store["RNA/counts"].dtype == np.float64
    assert store["RNA/featureData/ids"][:].tolist() == GENES[8:]

    with pytest.raises(TypeError, match="unexpected keyword argument 'layer'"):
        H5adReader.from_inspect(inspection, layer="counts")


def test_inspecting_another_matrix_finds_its_own_feature_table(tmp_path) -> None:
    path = subset_of_raw(tmp_path, x_of=log_normalise, raw_of=lambda counts: counts)

    store = import_reader(
        H5adReader.from_inspect(inspect_h5ad(path, matrix_key="X")),
        tmp_path / "x.zarr",
    )

    assert store["RNA/counts"].shape == (N_CELLS, 12)
    assert store["RNA/featureData/ids"][:].tolist() == GENE_IDS[8:]
    assert store["RNA/featureData/names"][:].tolist() == GENES[8:]


@pytest.mark.parametrize("fixed_width", [False, True], ids=["text", "bytes"])
def test_raw_counts_of_the_layout_before_anndata_0_7_import(
    tmp_path, fixed_width
) -> None:
    counts = make_counts()
    path = write_legacy_h5ad(
        tmp_path / "legacy_raw.h5ad",
        scale(counts)[:, 8:],
        raw=sparse.csr_matrix(counts),
        fixed_width=fixed_width,
    )

    reader = H5adReader.from_inspect(inspect_h5ad(path))
    assert (reader.matrixKey, reader.featureAttrsKey) == ("raw.X", "raw.var")
    store = import_reader(reader, tmp_path / "legacy.zarr")

    with pytest.warns(Warning, match="very old version of AnnData"):
        adata = ad.read_h5ad(path)
    np.testing.assert_array_equal(store["RNA/counts"][:], adata.raw.X.toarray())
    np.testing.assert_array_equal(store["RNA/counts"][:], counts)
    assert store["cellData/ids"][:].tolist() == list(adata.obs_names) == CELLS
    assert store["RNA/featureData/ids"][:].tolist() == GENE_IDS
    assert store["RNA/featureData/names"][:].tolist() == list(adata.raw.var_names)
    # The categories of the codes are in uns, as AnnData 0.6 kept them.
    clusters = [LEGACY_CLUSTERS[i % 3] for i in range(N_CELLS)]
    assert store["cellData/louvain"][:].tolist() == list(adata.obs["louvain"])
    assert store["cellData/louvain"][:].tolist() == clusters
    np.testing.assert_array_equal(store["cellData/n_counts"][:], adata.obs["n_counts"])


def test_spliced_counts_of_the_layout_before_anndata_0_7_import(tmp_path) -> None:
    path = write_legacy_h5ad(
        tmp_path / "legacy_velocity.h5ad",
        sparse.csr_matrix(log_normalise(make_counts())),
        layers=velocity_layers(),
    )

    store = import_inspected(path, tmp_path / "velocity.zarr")

    np.testing.assert_array_equal(store["RNA/counts"][:], make_counts(0))
    assert store["cellData/ids"][:].tolist() == CELLS
    assert store["RNA/featureData/ids"][:].tolist() == GENE_IDS
    assert store["RNA/featureData/names"][:].tolist() == GENES
    assert sorted(store["RNA/featureData"].keys()) == [
        "I",
        "feature_types",
        "ids",
        "n_cells",
        "names",
    ]


def test_the_inspected_keys_read_ids_names_and_categories(tmp_path) -> None:
    path = tmp_path / "discovery.h5ad"
    with h5py.File(path, mode="w") as h5:
        _write_sparse_group(
            h5, "X", np.array([[0.1, 0.0], [0.0, 1.5]], dtype=np.float32)
        )
        _write_sparse_group(
            h5, "raw/X", np.array([[1, 0, 3], [0, 2, 0]], dtype=np.uint16)
        )
        obs = h5.create_group("obs")
        obs.create_dataset("barcode", data=np.array([b"cell-a", b"cell-b"]))
        obs.create_dataset("batch", data=np.array([0, 1], dtype=np.int8))
        # AnnData 0.7 development versions kept the categories of integer
        # codes in a group named categories.
        obs.create_group("categories").create_dataset(
            "batch", data=np.array([b"A", b"B"])
        )
        h5.create_group("var").create_dataset("gene_ids", data=np.array([b"v1", b"v2"]))
        raw_var = h5.create_group("raw/var")
        raw_var.create_dataset(
            "gene_ids",
            data=np.array([b"ENSG00000000001", b"ENSG00000000002", b"AB-1"]),
        )
        raw_var.create_dataset(
            "gene_symbol", data=np.array([b"GENE1", b"GENE2", b"CD3"])
        )

    reader = H5adReader.from_inspect(inspect_h5ad(str(path)))
    try:
        assert reader.catNamesKey == "categories"
        np.testing.assert_array_equal(
            reader.feat_ids().astype(str),
            ["ENSG00000000001", "ENSG00000000002", "AB-1"],
        )
        np.testing.assert_array_equal(
            reader.feat_names().astype(str), ["GENE1", "GENE2", "CD3"]
        )
        np.testing.assert_array_equal(
            reader.cell_ids().astype(str), ["cell-a", "cell-b"]
        )
        np.testing.assert_array_equal(
            np.vstack([chunk.toarray() for chunk in reader.consume(1)]),
            [[1, 0, 3], [0, 2, 0]],
        )
        columns = dict(reader.get_cell_columns())
        np.testing.assert_array_equal(columns["batch"].astype(str), ["A", "B"])
    finally:
        reader.h5.close()


def test_a_cell_id_column_that_hdf5_nests_is_read_by_its_source_name(tmp_path) -> None:
    path = tmp_path / "nested.h5ad"
    with h5py.File(path, "w") as h5:
        _write_sparse_group(
            h5, "X", np.asarray([[1, 0], [2, 3], [0, 4]], dtype=np.int32)
        )
        obs = h5.create_group("obs")
        obs.attrs["_index"] = "_index"
        obs.create_dataset("_index", data=np.asarray([b"dup", b"dup", b"other"]))
        obs.create_dataset(
            "cell/id", data=np.asarray([b"cell-a", b"cell-b", b"cell-c"])
        )
        obs.attrs.create("column-order", ["cell/id"], dtype=h5py.string_dtype())
        h5.create_group("var").create_dataset(
            "_index", data=np.asarray([b"ENSG01", b"ENSG02"])
        )

    inspection = inspect_h5ad(str(path))
    assert inspection.cellIdsKey == "cell/id"
    store = import_reader(H5adReader.from_inspect(inspection), tmp_path / "nested.zarr")

    assert store["cellData/ids"][:].tolist() == ["cell-a", "cell-b", "cell-c"]


def test_a_column_named_categories_imports_as_a_column(tmp_path) -> None:
    path = tmp_path / "categories.h5ad"
    with h5py.File(path, "w") as h5:
        h5.create_dataset("X", data=np.ones((3, 2), dtype=np.float32))
        obs = h5.create_group("obs")
        obs.attrs["_index"] = "_index"
        obs.create_dataset("_index", data=_text(b"c0", b"c1", b"c2"))
        obs.create_dataset("categories", data=_text(b"a", b"b", b"a"))
        obs.create_dataset("batch", data=np.array([0, 1, 0], dtype=np.int8))
        obs.create_group("__categories").create_dataset("batch", data=_text(b"x", b"y"))
        var = h5.create_group("var")
        var.attrs["_index"] = "_index"
        var.create_dataset("_index", data=_text(b"g0", b"g1"))

    reader = H5adReader.from_inspect(inspect_h5ad(str(path)))
    try:
        columns = {
            name: values.astype(str).tolist()
            for name, values in reader.get_cell_columns()
        }
    finally:
        reader.h5.close()

    assert columns == {"batch": ["x", "y", "x"], "categories": ["a", "b", "a"]}


def test_a_categorical_column_named_categories_imports_as_a_column(
    tmp_path,
) -> None:
    # AnnData 0.8 and later write a categorical column as a group that holds
    # 'codes' and 'categories', so a column named 'categories' is a group.
    cell_types = pd.Categorical(["T", "B", "T", "NK", "B"])
    gene_kinds = pd.Categorical(["coding", "coding", "lncRNA"])
    adata = ad.AnnData(
        X=sparse.csr_matrix(np.arange(15, dtype=np.float32).reshape(5, 3)),
        obs=pd.DataFrame(
            {"categories": cell_types, "batch": pd.Categorical(["x"] * 5)},
            index=[f"c{i}" for i in range(5)],
        ),
        var=pd.DataFrame(
            {"gene_name": ["A", "B", "C"], "categories": gene_kinds},
            index=[f"g{i}" for i in range(3)],
        ),
    )
    path = str(tmp_path / "categories.h5ad")
    adata.write_h5ad(path)

    inspection = inspect_h5ad(path)
    assert inspection.categoryNamesKey == "__categories"
    assert inspection.featureNameKey == "gene_name"
    root = import_reader(H5adReader.from_inspect(inspection), tmp_path / "c.zarr")
    assert root["cellData/categories"][:].tolist() == ["T", "B", "T", "NK", "B"]
    assert root["cellData/batch"][:].tolist() == ["x"] * 5
    assert root["RNA/featureData/names"][:].tolist() == ["A", "B", "C"]
    assert root["RNA/featureData/categories"][:].tolist() == [
        "coding",
        "coding",
        "lncRNA",
    ]


def _bad_index_attribute(h5: h5py.File) -> None:
    h5["obs"].attrs["_index"] = np.bytes_(b"_ind\xe9")


def _bad_column_order(h5: h5py.File) -> None:
    h5["var"].attrs["column-order"] = np.array([b"k\xe9"])


def _bad_title(h5: h5py.File) -> None:
    h5.require_group("uns").create_dataset("title", data=np.bytes_(b"Caf\xe9 atlas"))


@pytest.mark.parametrize("edit", [_bad_index_attribute, _bad_column_order, _bad_title])
def test_a_file_that_inspection_warns_of_still_imports(
    tmp_path, scarf_warnings, edit
) -> None:
    path = _h5ad_with(tmp_path / "warned.h5ad", {})
    with h5py.File(path, "r+") as h5:
        edit(h5)

    inspection = inspect_h5ad(path)
    (warning,) = scarf_warnings
    assert "UTF-8 text" in warning
    store = import_reader(H5adReader.from_inspect(inspection), tmp_path / "warned.zarr")

    assert store["cellData/ids"][:].tolist() == ["c0", "c1", "c2", "c3"]
    assert store["RNA/featureData/ids"][:].tolist() == ["g0", "g1", "g2"]
    np.testing.assert_array_equal(store["RNA/counts"][:], np.ones((4, 3)))


# What the warnings of inspection say an import stores.


def _stored(path: str, zarr_path: Path) -> dict[str, np.ndarray]:
    store = import_inspected(path, zarr_path)
    return {
        "cells": store["cellData/ids"][:],
        "features": store["RNA/featureData/ids"][:],
        "names": store["RNA/featureData/names"][:],
    }


# The writer casts the names of features, here numbers with a NaN, to text.
@pytest.mark.filterwarnings("ignore:invalid value encountered in cast:RuntimeWarning")
def test_a_blank_id_is_stored_as_it_is_and_a_missing_one_as_nan(
    tmp_path, scarf_warnings
) -> None:
    path = _h5ad_with(
        tmp_path / "missing.h5ad",
        {
            "obs/_index": {
                "values": _text(b"c0", b"", b"c2", b" "),
                "mask": np.array([False, True, False, False]),
            },
            "var/_index": np.array([np.nan, 1.5, 2.5]),
        },
    )

    stored = _stored(path, tmp_path / "missing.zarr")

    assert (
        sum(
            "An import stores a blank ID as it is and a missing ID as nan" in w
            for w in scarf_warnings
        )
        == 2
    )
    assert stored["cells"].tolist() == ["c0", "nan", "c2", " "]
    assert stored["features"].tolist() == ["nan", "1.5", "2.5"]
    assert stored["names"].tolist() == ["nan", "1.5", "2.5"]


def test_cell_ids_that_are_numbers_are_stored_as_they_are(
    tmp_path, scarf_warnings
) -> None:
    path = _h5ad_with(
        tmp_path / "numbers.h5ad", {"obs/_index": np.array([0.5, np.nan, 2.5, 0.5])}
    )

    stored = _stored(path, tmp_path / "numbers.zarr")

    assert any("the first in row 2" in w for w in scarf_warnings)
    assert stored["cells"].dtype == np.float64
    np.testing.assert_array_equal(stored["cells"], [0.5, np.nan, 2.5, 0.5])

    whole = _h5ad_with(
        tmp_path / "floats.h5ad", {"obs/_index": np.array([0.5, 1.5, 2.5, 3.5])}
    )
    scarf_warnings.clear()
    stored = _stored(whole, tmp_path / "floats.zarr")
    assert any(
        "An import stores the values as they are, not as text" in w
        for w in scarf_warnings
    )
    assert stored["cells"].dtype == np.float64
    assert stored["cells"].tolist() == [0.5, 1.5, 2.5, 3.5]


@pytest.mark.parametrize(
    ("members", "said"),
    [
        (
            {
                "obs/_index": np.array([b"dup"] * 4),
                "obs/barcode": np.array([1000, 1001, 1002, 1003], dtype=np.int64),
            },
            "The cell IDs in the obs column 'barcode' are integers",
        ),
        (
            {"obs/_index": np.array([1000, 1001, 1002, 1003], dtype=np.uint32)},
            "The cell IDs in the obs index '_index' are integers",
        ),
    ],
    ids=["column", "index"],
)
def test_integer_cell_ids_are_stored_as_numbers_with_a_warning(
    tmp_path, scarf_warnings, members, said
) -> None:
    path = _h5ad_with(tmp_path / "integers.h5ad", members)

    inspection = inspect_h5ad(path)
    assert [w for w in scarf_warnings if "are integers" in w] == [
        f"{said}. An import stores them as numbers, not as text"
    ]
    stored = import_reader(H5adReader.from_inspect(inspection), tmp_path / "i.zarr")
    ids = stored["cellData/ids"][:]
    # The IDs are stored as the file holds them, as before the warning.
    assert ids.dtype.kind in "iu"
    assert ids.tolist() == [1000, 1001, 1002, 1003]
    assert stored["RNA/featureData/ids"][:].tolist() == ["g0", "g1", "g2"]


def test_repeated_cell_ids_are_stored_as_they_are_and_feature_ids_renamed(
    tmp_path, scarf_warnings
) -> None:
    path = _h5ad_with(
        tmp_path / "repeated.h5ad",
        {
            "obs/_index": _text(b"c0", b"c0", b"c2", b"c3"),
            "var/_index": np.array([7, 7, 9]),
        },
    )

    stored = _stored(path, tmp_path / "repeated.zarr")

    assert any(
        "An import stores repeated cell IDs as they are" in w for w in scarf_warnings
    )
    assert any(
        "An import renames each repeated feature ID" in w for w in scarf_warnings
    )
    assert stored["cells"].tolist() == ["c0", "c0", "c2", "c3"]
    # The IDs are the text of the integers, and the second 7 is renamed.
    assert stored["features"].tolist() == ["7", "7-1", "9"]
    assert stored["names"].tolist() == ["7", "7", "9"]


def test_integer_feature_ids_are_stored_as_their_text(tmp_path, scarf_warnings) -> None:
    path = _h5ad_with(tmp_path / "integers.h5ad", {"var/_index": np.array([7, 8, 9])})

    stored = _stored(path, tmp_path / "integers.zarr")

    assert any(
        "An import stores the text of each as the feature's ID and name" in w
        for w in scarf_warnings
    )
    assert stored["features"].tolist() == ["7", "8", "9"]
    assert stored["names"].tolist() == ["7", "8", "9"]


def test_tables_without_ids_import_with_generated_ids(tmp_path, scarf_warnings) -> None:
    path = _h5ad_with(
        tmp_path / "generated.h5ad",
        {
            "obs/_index": None,
            "obs/batch": _text(b"a", b"a", b"b", b"b"),
            "var/_index": None,
            "var/score": np.array([1.0, 2.0, 3.0]),
        },
    )

    stored = _stored(path, tmp_path / "generated.zarr")

    assert "No cell ID column found; generated IDs will be used" in scarf_warnings
    assert (
        "No feature ID or name column found; generated IDs will be used"
        in scarf_warnings
    )
    assert stored["cells"].tolist() == ["cell_0", "cell_1", "cell_2", "cell_3"]
    assert stored["features"].tolist() == ["feature_0", "feature_1", "feature_2"]
    assert stored["names"].tolist() == ["feature_0", "feature_1", "feature_2"]


def test_an_index_that_cannot_be_read_fails_the_import(
    tmp_path, scarf_warnings
) -> None:
    path = _h5ad_with(
        tmp_path / "unreadable.h5ad",
        {
            "obs/_index": {
                "values": _text(b"c0", b"c1", b"c2", b"c3"),
                "mask": np.zeros(3, dtype=bool),
            }
        },
    )

    inspection = inspect_h5ad(path)
    assert any("An import of the file fails" in w for w in scarf_warnings)
    reader = H5adReader.from_inspect(inspection)
    try:
        with pytest.raises(ValueError, match="expected one boolean for each of the 4"):
            scarf.H5adToZarr(reader, zarr_loc=str(tmp_path / "unreadable.zarr"))
    finally:
        reader.h5.close()


# The feature table of a matrix under raw.


def test_a_raw_matrix_reads_raw_var_when_var_does_not_fit(
    tmp_path, scarf_messages
) -> None:
    path = subset_of_raw(tmp_path, x_of=log_normalise, raw_of=lambda counts: counts)

    reader = H5adReader(path, matrix_key="raw/X", feature_ids_key="gene_ids")
    assert reader.featureAttrsKey == "raw/var"
    assert reader.nFeatures == N_GENES
    (message,) = [m for m in scarf_messages if "raw/var" in m]
    assert message == (
        "`var` does not hold one row for each column of the matrix `raw/X`, and "
        "`raw/var` does. The feature attributes are read from `raw/var`."
    )
    store = import_reader(reader, tmp_path / "raw.zarr")

    adata = ad.read_h5ad(path)
    np.testing.assert_array_equal(store["RNA/counts"][:], adata.raw.X.toarray())
    assert store["RNA/featureData/ids"][:].tolist() == list(adata.raw.var["gene_ids"])


def test_a_raw_matrix_keeps_var_when_var_fits(tmp_path, scarf_messages) -> None:
    counts = make_counts()
    path = write_h5ad(
        tmp_path / "raw.h5ad",
        sparse.csr_matrix(log_normalise(counts)),
        raw=sparse.csr_matrix(counts),
    )
    # The two tables hold one row for each column and other names.
    with h5py.File(path, "r+") as h5:
        del h5["raw/var/_index"]
        h5["raw/var"].create_dataset(
            "_index", data=_text(*(f"RAW{i}".encode() for i in range(N_GENES)))
        )

    reader = H5adReader(path, matrix_key="raw/X")
    assert reader.featureAttrsKey == "var"
    assert not any("raw/var" in message for message in scarf_messages)
    store = import_reader(reader, tmp_path / "raw.zarr")

    np.testing.assert_array_equal(store["RNA/counts"][:], counts)
    assert store["RNA/featureData/ids"][:].tolist() == GENES

    named = H5adReader(path, matrix_key="raw/X", feature_attrs_key="raw/var")
    try:
        assert named.featureAttrsKey == "raw/var"
        assert named.feat_ids().astype(str).tolist() == [
            f"RAW{i}" for i in range(N_GENES)
        ]
    finally:
        named.h5.close()


def test_a_named_feature_table_and_other_matrices_are_left_alone(tmp_path) -> None:
    path = subset_of_raw(tmp_path, x_of=log_normalise, raw_of=lambda counts: counts)
    with h5py.File(path, "r+") as h5:
        h5.copy("var", "other")

    cases = {
        # X fits var, and a table that the caller names is never replaced.
        ("X", "var"): ("var", 12),
        ("X", "raw/var"): ("raw/var", N_GENES),
        ("raw/X", "other"): ("other", 12),
        ("raw/X", "raw/var"): ("raw/var", N_GENES),
    }
    for (matrix_key, feature_attrs_key), expected in cases.items():
        reader = H5adReader(
            path, matrix_key=matrix_key, feature_attrs_key=feature_attrs_key
        )
        try:
            assert (reader.featureAttrsKey, reader.nFeatures) == expected
        finally:
            reader.h5.close()


def test_the_raw_table_of_the_layout_before_anndata_0_7_is_read(tmp_path) -> None:
    counts = make_counts()
    path = write_legacy_h5ad(
        tmp_path / "legacy_raw.h5ad",
        scale(counts)[:, 8:],
        raw=sparse.csr_matrix(counts),
    )

    reader = H5adReader(
        path,
        matrix_key="raw.X",
        cell_ids_key="index",
        feature_ids_key="gene_ids",
        feature_name_key="index",
    )
    assert reader.featureAttrsKey == "raw.var"
    store = import_reader(reader, tmp_path / "legacy.zarr")

    np.testing.assert_array_equal(store["RNA/counts"][:], counts)
    assert store["RNA/featureData/ids"][:].tolist() == GENE_IDS
    assert store["RNA/featureData/names"][:].tolist() == GENES


def _file_with_tables(tmp_path, write_matrix, var_rows, raw_rows, matrix_key="raw/X"):
    path = tmp_path / f"tables_{var_rows}_{raw_rows}.h5"
    with h5py.File(path, "w") as h5:
        write_matrix(h5)
        if var_rows is not None:
            h5.create_group("var").create_dataset(
                "_index", data=np.arange(var_rows).astype("S")
            )
        if raw_rows is not None:
            table = "raw.var" if matrix_key == "raw.X" else "raw/var"
            h5.create_group(table).create_dataset(
                "_index", data=np.arange(raw_rows).astype("S")
            )
    return path


def _sparse_raw(h5):
    _write_sparse_group(h5, "raw/X", np.ones((2, 5), dtype=np.uint8))


def _dense_raw(h5):
    h5.create_dataset("raw/X", data=np.ones((2, 5), dtype=np.uint8))


def _older_raw(h5):
    _write_sparse_group(h5, "raw.X", np.ones((2, 5), dtype=np.uint8))


def _raw_without_a_shape(h5):
    _write_sparse_group(h5, "raw/X", np.ones((2, 5), dtype=np.uint8))
    del h5["raw/X"].attrs["shape"]


def _flat_raw(h5):
    h5.create_dataset("raw/X", data=np.ones(5, dtype=np.uint8))


def _null_raw(h5):
    h5.create_dataset("raw/X", data=h5py.Empty("f4"))


def _raw_that_is_a_type(h5):
    h5["raw/X"] = np.dtype("int32")


@pytest.mark.parametrize(
    ("write_matrix", "matrix_key", "var_rows", "raw_rows", "expected"),
    [
        # var has too few rows or too many, or is absent, and the raw table fits.
        (_sparse_raw, "raw/X", 3, 5, "raw/var"),
        (_sparse_raw, "raw/X", 7, 5, "raw/var"),
        (_sparse_raw, "raw/X", None, 5, "raw/var"),
        (_dense_raw, "raw/X", 3, 5, "raw/var"),
        (_older_raw, "raw.X", 3, 5, "raw.var"),
        # var fits, so the raw table is not looked at.
        (_sparse_raw, "raw/X", 5, 5, None),
        (_sparse_raw, "raw/X", 5, 3, None),
        (_sparse_raw, "raw/X", 5, None, None),
        # Neither table fits.
        (_sparse_raw, "raw/X", 3, 4, None),
        (_sparse_raw, "raw/X", 3, None, None),
        # A matrix that records no shape, or that is no matrix.
        (_raw_without_a_shape, "raw/X", 3, 5, None),
        (_flat_raw, "raw/X", 3, 5, None),
        (_null_raw, "raw/X", 3, 5, None),
        (_raw_that_is_a_type, "raw/X", 3, 5, None),
        (lambda h5: None, "raw/X", 3, 5, None),
        # A matrix outside raw reads var.
        (_sparse_raw, "X", 3, 5, None),
        (_sparse_raw, "layers/counts", 3, 5, None),
    ],
)
def test_the_raw_table_is_named_only_when_it_fits_and_var_does_not(
    tmp_path, write_matrix, matrix_key, var_rows, raw_rows, expected
) -> None:
    path = _file_with_tables(tmp_path, write_matrix, var_rows, raw_rows, matrix_key)

    with h5py.File(path, "r") as h5:
        assert raw_feature_table(h5, matrix_key) == expected


def test_a_feature_table_that_is_no_table_is_not_read(tmp_path) -> None:
    path = tmp_path / "types.h5"
    with h5py.File(path, "w") as h5:
        _sparse_raw(h5)
        # A named datatype holds no rows.
        h5["var"] = np.dtype("int32")
        h5["raw/var"] = np.dtype("int32")
    with h5py.File(path, "r") as h5:
        assert raw_feature_table(h5, "raw/X") is None
