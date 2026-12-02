"""H5AD import: the layouts that anndata wrote before version 0.8.

These files import on 0.32.5. The tests pin the values and dtypes that it
stores for them, written down from a 0.32.5 import of the same files.
"""

import h5py
import numpy as np
import pytest
import scipy.sparse as sp

N_CELLS = 12
N_FEATURES = 6


def make_counts():
    rng = np.random.default_rng(7)
    x = rng.poisson(1.0, size=(N_CELLS, N_FEATURES)).astype(np.float32)
    x[:, 0] += 1
    return x


def write_category_lookup_file(write_h5ad, cluster_codes):
    """Writes integer codes whose categories are kept beside the columns.

    anndata 0.7 kept them in a `__categories` group of the table and anndata
    0.6 in `uns/<column>_categories`.
    """
    path = write_h5ad(sp.csr_matrix(make_counts()))
    vlen_bytes = h5py.special_dtype(vlen=bytes)
    with h5py.File(path, "a") as h5:
        obs, var = h5["obs"], h5["var"]
        obs.create_dataset("cluster", data=np.array(cluster_codes, dtype="int8"))
        obs_categories = obs.create_group("__categories")
        obs_categories.create_dataset(
            "cluster", data=np.array([b"alpha", b"beta", b"gamma"], dtype=vlen_bytes)
        )
        # Code 5 has no category, so the column keeps its codes.
        obs.create_dataset("phase", data=np.array([0, 5, 1] * 4, dtype="int8"))
        obs_categories.create_dataset("phase", data=np.array([b"G1", b"S"]))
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


def test_category_lookups_import_to_the_same_columns(
    write_h5ad, import_h5ad, scarf_warnings
):
    path = write_category_lookup_file(write_h5ad, cluster_codes=[0, 1, 2] * 4)

    store = import_h5ad(path)

    cells, features = store["cellData"], store["RNA/featureData"]
    assert sorted(cells.keys()) == ["I", "cluster", "ids", "louvain", "names", "phase"]
    assert cells["cluster"].dtype == np.dtype("<U5")
    assert cells["cluster"][:].tolist() == ["alpha", "beta", "gamma"] * 4
    assert cells["phase"].dtype == np.dtype("int8")
    assert cells["phase"][:].tolist() == [0, 5, 1] * 4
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
    # The `__categories` group is not a column and needs no warning.
    assert not [message for message in scarf_warnings if "Skipping" in message]


def test_category_lookup_code_below_zero_is_a_missing_value(write_h5ad, import_h5ad):
    path = write_category_lookup_file(write_h5ad, cluster_codes=[0, -1, 1] * 4)

    cells = import_h5ad(path)["cellData"]

    assert cells["cluster"][:].tolist() == ["alpha", "nan", "beta"] * 4
    assert cells["cluster"].dtype.kind == "U"


def write_feature_name_lookup(path, lookup, codes, categories):
    """Writes feature names as codes with their categories in `lookup`."""
    with h5py.File(path, "a") as h5:
        h5["var"].create_dataset("gene_short_name", data=np.array(codes, dtype="int8"))
        if lookup == "__categories":
            parent, key = h5["var"].create_group("__categories"), "gene_short_name"
        else:
            parent, key = h5.require_group("uns"), "gene_short_name_categories"
        parent.create_dataset(key, data=categories)


@pytest.mark.parametrize("lookup", ["__categories", "uns"])
def test_feature_name_code_below_zero_in_a_category_lookup_gives_the_feature_id(
    write_h5ad, import_h5ad, lookup
):
    path = write_h5ad(sp.csr_matrix(make_counts()))
    # "Lyz2" is the last category, which a code of -1 used as an index returns.
    write_feature_name_lookup(
        path,
        lookup,
        codes=[0, -1, 2, 1, -1, 0],
        categories=np.array([b"Actb", b"Gapdh", b"Lyz2"]),
    )

    features = import_h5ad(path)["RNA/featureData"]

    assert features["ids"][:].tolist() == [f"gene{i}" for i in range(N_FEATURES)]
    assert features["names"][:].tolist() == [
        "Actb",
        "gene1",
        "Lyz2",
        "Gapdh",
        "gene4",
        "Actb",
    ]
    assert features["names"].dtype.kind == "U"
    assert sorted(features.keys()) == ["I", "ids", "names"]


@pytest.mark.parametrize("lookup", ["__categories", "uns"])
def test_feature_names_in_a_category_lookup_without_missing_codes_are_unchanged(
    write_h5ad, import_h5ad, lookup
):
    path = write_h5ad(sp.csr_matrix(make_counts()))
    write_feature_name_lookup(
        path,
        lookup,
        codes=[0, 1, 2, 1, 2, 0],
        categories=np.array([b"Actb", b"Gapdh", b"Lyz2"]),
    )

    features = import_h5ad(path)["RNA/featureData"]

    assert features["names"][:].tolist() == [
        "Actb",
        "Gapdh",
        "Lyz2",
        "Gapdh",
        "Lyz2",
        "Actb",
    ]
    # The dtype that 0.32.5 stores for these names.
    assert features["names"].dtype == np.dtype("<U8")


def test_missing_feature_name_code_beside_non_ascii_names_gives_the_feature_id(
    write_h5ad, import_h5ad
):
    path = write_h5ad(sp.csr_matrix(make_counts()))
    write_feature_name_lookup(
        path,
        "__categories",
        codes=[0, -1, 1, 1, -1, 0],
        categories=np.array(
            ["Actβ".encode(), b"Lyz2"], dtype=h5py.special_dtype(vlen=bytes)
        ),
    )

    features = import_h5ad(path)["RNA/featureData"]

    assert features["names"][:].tolist() == [
        "Actβ",
        "gene1",
        "Lyz2",
        "Lyz2",
        "gene4",
        "Actβ",
    ]


def test_compound_obs_and_var_import_to_the_same_store(tmp_path, import_h5ad):
    """anndata 0.6 stored obs and var as one compound dataset each."""
    x = make_counts()
    matrix = sp.csr_matrix(x)
    cell_ids = [f"cell{i}" for i in range(N_CELLS)]
    gene_ids = [f"ENS{i}" for i in range(N_FEATURES)]
    gene_names = [f"Gene{i}" for i in range(N_FEATURES)]
    obs = np.zeros(
        N_CELLS,
        dtype=[
            ("index", "S8"),
            ("n_genes", "<i8"),
            ("louvain", "i1"),
            ("score", "<f4"),
        ],
    )
    obs["index"] = [name.encode() for name in cell_ids]
    obs["n_genes"] = np.arange(N_CELLS) * 3
    obs["louvain"] = np.arange(N_CELLS) % 3
    obs["score"] = np.arange(N_CELLS) / 4
    var = np.zeros(
        N_FEATURES,
        dtype=[("index", "S8"), ("gene_short_name", "S6"), ("n_cells", "<i8")],
    )
    var["index"] = [name.encode() for name in gene_ids]
    var["gene_short_name"] = [name.encode() for name in gene_names]
    var["n_cells"] = np.arange(N_FEATURES)
    path = tmp_path / "compound.h5ad"
    with h5py.File(path, "w") as h5:
        group = h5.create_group("X")
        group.create_dataset("data", data=matrix.data)
        group.create_dataset("indices", data=matrix.indices)
        group.create_dataset("indptr", data=matrix.indptr)
        h5.create_dataset("obs", data=obs)
        h5.create_dataset("var", data=var)
        h5.create_group("uns").create_dataset(
            "louvain_categories", data=np.array([b"c0", b"c1", b"c2"], dtype="S2")
        )

    store = import_h5ad(path)

    cells, features = store["cellData"], store["RNA/featureData"]
    expected_cell_columns = {
        "I": ("bool", [True] * N_CELLS),
        "ids": ("<U8", cell_ids),
        "names": ("<U8", cell_ids),
        "n_genes": ("int64", [i * 3 for i in range(N_CELLS)]),
        "louvain": ("<U2", [f"c{i % 3}" for i in range(N_CELLS)]),
        "score": ("float32", [i / 4 for i in range(N_CELLS)]),
    }
    assert sorted(cells.keys()) == sorted(expected_cell_columns)
    for name, (dtype, values) in expected_cell_columns.items():
        assert cells[name].dtype == np.dtype(dtype), name
        assert cells[name][:].tolist() == values, name
    expected_feature_columns = {
        "I": ("bool", [True] * N_FEATURES),
        "ids": ("<U7", gene_ids),
        "names": ("<U8", gene_names),
        "n_cells": ("int64", list(range(N_FEATURES))),
    }
    assert sorted(features.keys()) == sorted(expected_feature_columns)
    for name, (dtype, values) in expected_feature_columns.items():
        assert features[name].dtype == np.dtype(dtype), name
        assert features[name][:].tolist() == values, name
    np.testing.assert_array_equal(store["RNA/counts"][:], x)
