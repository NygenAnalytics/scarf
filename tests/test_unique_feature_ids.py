"""Import of feature ids that repeat within an assay.

Every writer renames each later occurrence of an id with `-1`, `-2`, ..., as
AnnData's `var_names_make_unique` does, and leaves the feature names alone.
The expected ids are written down in each test.
"""

import warnings

import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import zarr

from scarf.utils import load_zarr

import scarf
from scarf.writers import create_zarr_count_assay

N_CELLS = 12
CELL_IDS = [f"cell{i}" for i in range(N_CELLS)]
CHUNKS = (5, 4)


def make_counts(n_features, seed, n_cells=N_CELLS):
    rng = np.random.default_rng(seed)
    return rng.poisson(2.0, size=(n_cells, n_features)).astype(np.uint32) + 1


def renamed(messages):
    return [m for m in messages if "renamed with a numbered suffix" in m]


def feature_table(path, assay="RNA"):
    features = zarr.open(str(path), mode="r")[f"{assay}/featureData"]
    return features["ids"][:].tolist(), features["names"][:].tolist()


def store_duplicate_ids(path, ids, assay="RNA"):
    """Writes ids that repeat into a store, as 0.32.5 stored them at import."""
    features = zarr.open(str(path), mode="r+")[f"{assay}/featureData"]
    features.create_array("ids", data=np.array(ids), overwrite=True)
    assert features["ids"][:].tolist() == ids


STORED_AS_BEFORE = {
    # The ids as a writer passes them, and the dtype that 0.32.5 stores.
    "list of text": (["ENSG1", "ENSG22", "ENSG333"], "<U7"),
    "text array": (np.array(["ENSG1", "ENSG22", "ENSG333"]), "<U7"),
    "text objects": (np.array(["ENSG1", "ENSG22", "ENSG333"], dtype=object), "<U7"),
    # h5py gives the ids of an H5AD file as bytes, which are stored three wider.
    "byte objects": (np.array([b"ENSG1", b"ENSG22", b"ENSG333"], dtype=object), "<U10"),
    "fixed-width bytes": (np.array([b"ENSG1", b"ENSG22", b"ENSG333"]), "<U10"),
    "suffixed ids": (["A", "A-1", "A-2"], "<U3"),
}


@pytest.mark.parametrize(
    ("ids", "dtype"), STORED_AS_BEFORE.values(), ids=STORED_AS_BEFORE
)
def test_unique_ids_are_stored_as_before(tmp_path, scarf_warnings, ids, dtype):
    root = load_zarr(str(tmp_path / "assay.zarr"), "w")

    create_zarr_count_assay(root, "RNA", None, CHUNKS, N_CELLS, ids, ["a", "b", "c"])

    stored = root["RNA/featureData/ids"]
    assert stored.dtype == np.dtype(dtype)
    assert stored[:].tolist() == [
        i.decode() if isinstance(i, bytes) else i for i in ids
    ]
    assert root["RNA/featureData/names"][:].tolist() == ["a", "b", "c"]
    assert not scarf_warnings


def test_repeated_ids_are_stored_unique_and_names_are_kept(tmp_path, scarf_warnings):
    root = load_zarr(str(tmp_path / "assay.zarr"), "w")
    ids = ["ENSG1", "ENSG2", "ENSG1", "ENSG3", "ENSG1"]
    names = ["Actb", "Gapdh", "Actb", "Lyz2", "Actb"]

    counts = create_zarr_count_assay(root, "RNA", None, CHUNKS, N_CELLS, ids, names)

    features = root["RNA/featureData"]
    assert features["ids"][:].tolist() == [
        "ENSG1",
        "ENSG2",
        "ENSG1-1",
        "ENSG3",
        "ENSG1-2",
    ]
    assert features["ids"].dtype == np.dtype("<U7")
    assert features["names"][:].tolist() == names
    assert features["I"][:].tolist() == [True] * 5
    assert counts.shape == (N_CELLS, 5)
    assert len(renamed(scarf_warnings)) == 1
    assert "Feature ids of the RNA assay" in renamed(scarf_warnings)[0]
    assert "2 later occurrences" in renamed(scarf_warnings)[0]


def test_h5ad_import_makes_repeated_ids_unique(
    write_h5ad, import_h5ad, load_datastore, scarf_warnings
):
    x = make_counts(4, seed=1).astype(np.float32)
    var = pd.DataFrame(
        {"gene_short_name": ["Actb", "Gapdh", "Actb2", "Lyz2"]},
        index=["ENSG1", "ENSG2", "ENSG1", "ENSG3"],
    )
    with warnings.catch_warnings():
        # anndata warns that the variable names are not unique.
        warnings.simplefilter("ignore")
        path = write_h5ad(sp.csr_matrix(x), var=var)

    store = import_h5ad(path)

    features = store["RNA/featureData"]
    assert features["ids"][:].tolist() == ["ENSG1", "ENSG2", "ENSG1-1", "ENSG3"]
    assert features["names"][:].tolist() == ["Actb", "Gapdh", "Actb2", "Lyz2"]
    np.testing.assert_array_equal(store["RNA/counts"][:], x)
    assert len(renamed(scarf_warnings)) == 1
    ds = load_datastore(str(store.store.root))
    assert ds.RNA.feats.fetch_all("ids").tolist() == [
        "ENSG1",
        "ENSG2",
        "ENSG1-1",
        "ENSG3",
    ]
    np.testing.assert_array_equal(ds.RNA.feats.fetch_all("nCells"), [N_CELLS] * 4)


def test_ids_used_as_names_keep_the_repeated_name(write_h5ad, import_h5ad):
    """Without a names column the ids are the names, which are not renamed."""
    x = make_counts(4, seed=2).astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        path = write_h5ad(
            sp.csr_matrix(x), var=pd.DataFrame(index=["Actb", "Gapdh", "Actb", "Lyz2"])
        )

    features = import_h5ad(path)["RNA/featureData"]

    assert features["ids"][:].tolist() == ["Actb", "Gapdh", "Actb-1", "Lyz2"]
    assert features["names"][:].tolist() == ["Actb", "Gapdh", "Actb", "Lyz2"]


def write_10x_h5(path, x, ids, names, types):
    """Writes counts as a Cell Ranger feature-barcode matrix file."""
    matrix = sp.csc_matrix(x.T)
    with h5py.File(path, "w") as h5:
        group = h5.create_group("matrix")
        group.create_dataset("barcodes", data=np.array(CELL_IDS, dtype="S"))
        group.create_dataset("data", data=matrix.data)
        group.create_dataset("indices", data=matrix.indices)
        group.create_dataset("indptr", data=matrix.indptr)
        group.create_dataset("shape", data=np.array(matrix.shape))
        features = group.create_group("features")
        features.create_dataset("id", data=np.array(ids, dtype="S"))
        features.create_dataset("name", data=np.array(names, dtype="S"))
        features.create_dataset("feature_type", data=np.array(types, dtype="S"))


def test_10x_import_makes_ids_unique_within_each_assay(tmp_path, scarf_warnings):
    x = make_counts(7, seed=3)
    ids = ["ENSG1", "ENSG2", "ENSG1", "ENSG3", "CD3", "ENSG1", "CD3"]
    names = ["Actb", "Gapdh", "Actb", "Lyz2", "CD3", "Actb-ab", "CD3"]
    types = ["Gene Expression"] * 4 + ["Antibody Capture"] * 3
    h5_path = tmp_path / "filtered_feature_bc_matrix.h5"
    write_10x_h5(h5_path, x, ids, names, types)
    zarr_path = tmp_path / "tenx.zarr"

    reader = scarf.CrH5Reader(str(h5_path))
    try:
        scarf.CrToZarr(reader, str(zarr_path), chunk_size=CHUNKS).dump(batch_size=5)
    finally:
        reader.close()

    # `ENSG1` of the antibody assay does not repeat within that assay.
    assert feature_table(zarr_path, "RNA") == (
        ["ENSG1", "ENSG2", "ENSG1-1", "ENSG3"],
        names[:4],
    )
    assert feature_table(zarr_path, "ADT") == (["CD3", "ENSG1", "CD3-1"], names[4:])
    store = zarr.open(str(zarr_path), mode="r")
    np.testing.assert_array_equal(store["RNA/counts"][:], x[:, :4])
    np.testing.assert_array_equal(store["ADT/counts"][:], x[:, 4:])
    assert len(renamed(scarf_warnings)) == 2


def test_sparse_matrix_import_makes_repeated_ids_unique(tmp_path, scarf_warnings):
    x = make_counts(3, seed=4)
    path = tmp_path / "sparse.zarr"

    scarf.SparseToZarr(
        sp.csr_matrix(x),
        zarr_loc=str(path),
        cell_ids=CELL_IDS,
        feature_ids=["g1", "g1", "g2"],
        chunk_size=CHUNKS,
    ).dump()

    assert feature_table(path) == (["g1", "g1-1", "g2"], ["g1", "g1", "g2"])
    np.testing.assert_array_equal(zarr.open(str(path), mode="r")["RNA/counts"][:], x)
    assert len(renamed(scarf_warnings)) == 1


def test_subset_of_an_older_store_gets_unique_ids(
    tmp_path, write_store, load_datastore, scarf_warnings
):
    x = make_counts(4, seed=5)
    names = ["Actb", "Gapdh", "Actb2", "Lyz2"]
    path = write_store(
        "older.zarr", CELL_IDS, {"RNA": (x, ["a", "b", "c", "d"], names)}
    )
    store_duplicate_ids(path, ["E1", "E2", "E1", "E3"])
    ds = load_datastore(path)
    subset_path = tmp_path / "subset.zarr"

    scarf.SubsetZarr(
        zarr_loc=str(subset_path), assays=[ds.RNA], cell_idx=np.array([1, 4, 9])
    ).dump()

    assert feature_table(subset_path) == (["E1", "E2", "E1-1", "E3"], names)
    subset = zarr.open(str(subset_path), mode="r")
    np.testing.assert_array_equal(subset["RNA/counts"][:], x[[1, 4, 9]])
    assert len(renamed(scarf_warnings)) == 1


def test_empty_id_beside_repeated_ids_imports_as_before(tmp_path, scarf_warnings):
    """The rule cannot name an empty id, so such ids are stored as 0.32.5 did."""
    x = make_counts(4, seed=6)
    path = tmp_path / "blank.zarr"

    scarf.SparseToZarr(
        sp.csr_matrix(x),
        zarr_loc=str(path),
        cell_ids=CELL_IDS,
        feature_ids=["g1", "", "g1", "g2"],
        feature_names=["a", "b", "c", "d"],
        chunk_size=CHUNKS,
    ).dump()

    assert feature_table(path) == (["g1", "", "g1", "g2"], ["a", "b", "c", "d"])
    np.testing.assert_array_equal(zarr.open(str(path), mode="r")["RNA/counts"][:], x)
    kept = [m for m in scarf_warnings if "kept as they are" in m]
    assert len(kept) == 1
    assert "Feature ids of the RNA assay" in kept[0]
    assert "row 2 is missing or blank" in kept[0]
    assert not renamed(scarf_warnings)


def test_one_empty_id_among_unique_ids_is_stored_as_before(tmp_path):
    x = make_counts(3, seed=7)
    path = tmp_path / "blank.zarr"

    scarf.SparseToZarr(
        sp.csr_matrix(x),
        zarr_loc=str(path),
        cell_ids=CELL_IDS,
        feature_ids=["g1", "", "g2"],
        chunk_size=CHUNKS,
    ).dump()

    assert feature_table(path) == (["g1", "", "g2"], ["g1", "", "g2"])
    assert zarr.open(str(path), mode="r")["RNA/featureData/ids"].dtype == "<U2"
