"""Column names with a slash, which Zarr stores as an array in a group."""

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import zarr

import scarf
from scarf.utils import load_zarr

N_CELLS = 20
GENES = [f"g{i}" for i in range(6)]
COUNTS = np.random.default_rng(0).poisson(4.0, (N_CELLS, 6)).astype(np.uint32) + 1
VALUES = np.arange(N_CELLS) / 2


@pytest.fixture
def path(write_store):
    cells = [f"c{i}" for i in range(N_CELLS)]
    return write_store("s.zarr", cells, {"RNA": (COUNTS, GENES, GENES)})


@pytest.fixture
def ds(path, load_datastore):
    return load_datastore(path, default_assay="RNA")


def files(path):
    return {p: p.stat().st_mtime_ns for p in path.rglob("*")}


@pytest.mark.parametrize("name", ["fate_NK/T", "a/b/c", "CD4\\CD8"])
@pytest.mark.parametrize("table", ["cells", "features"])
def test_a_name_with_a_slash_is_refused_before_anything_is_written(
    ds, path, name, table
):
    metadata = ds.cells if table == "cells" else ds.RNA.feats
    before, columns = files(path), metadata.columns

    for overwrite in (False, True):
        with pytest.raises(ValueError, match="`column_name` must not hold a slash"):
            metadata.insert(name, np.ones(metadata.N), overwrite=overwrite)

    assert files(path) == before and metadata.columns == columns
    assert metadata.head().shape[1] == len(columns)


def test_a_slash_at_the_end_is_no_part_of_the_name(ds):
    ds.cells.insert("fate/", VALUES)

    assert "fate" in ds.cells.columns
    np.testing.assert_array_equal(ds.cells.fetch_all("fate"), VALUES)


def test_labels_that_name_columns_are_refused_before_the_work(ds, path):
    ds.RNA.feats.insert("module", np.arange(6) % 2)
    ds.RNA.feats.insert("I__all", np.ones(6, dtype=bool))
    ds.make_graph(feat_key="all", k=3, dims=2, n_centroids=2)
    before = files(path)

    with pytest.raises(ValueError, match="`assay_label` must not hold a slash"):
        ds.add_grouped_assay(group_key="module", assay_label="T/NK")
    with pytest.raises(ValueError, match="`assay_label` must not hold a slash"):
        ds.add_melded_assay(external_bed_fn="none.bed", assay_label="T/NK")
    with pytest.raises(ValueError, match="`label` must not hold a slash"):
        ds.integrate_assays(["RNA", "RNA"], label="T/NK")

    assert files(path) == before


@pytest.fixture
def broken(ds, path):
    """A store to which an older release added columns with a slash."""
    root = load_zarr(path, "r+")
    for table, n in (("cellData", N_CELLS), ("RNA/featureData", 6)):
        root[table].create_array("fate_NK/T", data=np.arange(n) / 2)
    return path


def test_the_other_columns_of_a_store_with_such_a_name_are_shown(
    broken, load_datastore, scarf_warnings
):
    ds = load_datastore(broken)

    named = [x for x in scarf_warnings if "fate_NK" in x]
    assert len(named) == 2
    assert "cellData holds groups" in named[0] and "`drop('fate_NK')`" in named[0]
    for metadata in (ds.cells, ds.RNA.feats):
        assert not [x for x in metadata.columns if "fate" in x]
        table = metadata.to_pandas_dataframe(metadata.columns)
        assert table.shape == (metadata.N, len(metadata.columns))
        assert metadata.head().shape[1] == len(metadata.columns)
    # One warning when the store is opened is enough
    assert len([x for x in scarf_warnings if "fate_NK" in x]) == 2


def test_the_advice_of_the_warning_saves_the_values(broken, load_datastore):
    ds = load_datastore(broken)

    ds.cells.insert("fate_NK_T", ds.cells.fetch_all("fate_NK/T"))
    ds.cells.drop("fate_NK")

    np.testing.assert_array_equal(ds.cells.fetch_all("fate_NK_T"), VALUES)
    assert "fate_NK" not in load_zarr(broken, "r")["cellData"]


def test_a_store_with_such_a_name_is_subset_and_merged(
    broken, load_datastore, tmp_path
):
    rna = load_datastore(broken).RNA

    scarf.SubsetZarr(
        str(tmp_path / "subset.zarr"), assays=[rna], cell_idx=np.arange(8)
    ).dump()
    scarf.AssayMerge(
        zarr_path=str(tmp_path / "merged.zarr"),
        assays=[rna, rna],
        names=["a", "b"],
        merge_assay_name="RNA",
    ).dump()

    for name, n in (("subset", 8), ("merged", 2 * N_CELLS)):
        cells = load_datastore(tmp_path / f"{name}.zarr", default_assay="RNA").cells
        assert cells.N == n and cells.head().shape[1] == len(cells.columns)


# Imports

# The second name becomes that of another column, and the third one of Scarf's
IMPORTED = {"CD4/CD8": "CD4_CD8_imported", "CD4_CD8": "CD4_CD8", "a/b": "a_b"}
IMPORTED |= {"RNA/nCounts": "RNA_nCounts_imported"}


def assert_imported(path, warnings):
    cells = zarr.open_group(str(path), mode="r")["cellData"]
    assert not list(cells.group_keys())
    for n, (name, stored) in enumerate(IMPORTED.items()):
        assert cells[stored][:].tolist() == (np.arange(N_CELLS) + 100 * n).tolist()
        renamed = [x for x in warnings if f"column '{name}' is stored as" in x]
        assert len(renamed) == (name != stored)
        assert all(f"'{stored}'" in x for x in renamed)


def columns():
    return {name: np.arange(N_CELLS) + 100 * n for n, name in enumerate(IMPORTED)}


def test_a_csv_file_with_such_names_is_imported(tmp_path, scarf_warnings):
    table = pd.DataFrame(columns() | dict(zip(GENES, COUNTS.T)))
    table.to_csv(tmp_path / "c.csv", index=False)

    reader = scarf.CSVReader(
        str(tmp_path / "c.csv"), cell_data_cols=list(IMPORTED), batch_size=7
    )
    scarf.CSVtoZarr(reader, str(tmp_path / "c.zarr"), "RNA").dump()

    assert_imported(tmp_path / "c.zarr", scarf_warnings)


def test_a_loom_file_with_such_names_is_imported(tmp_path, scarf_warnings):
    with h5py.File(tmp_path / "l.loom", "w") as file:
        file["matrix"] = COUNTS.T
        file["row_attrs/var_names"] = np.array(GENES, dtype="S")
        file["col_attrs/obs_names"] = np.array(
            [f"c{i}" for i in range(N_CELLS)], dtype="S"
        )
        for name, values in columns().items():
            # HDF5 cannot hold a slash in a name, but a backslash
            file["col_attrs"][name.replace("/", "\\")] = values

    reader = scarf.LoomReader(str(tmp_path / "l.loom"))
    scarf.LoomToZarr(reader, str(tmp_path / "l.zarr"), assay_name="RNA").dump()

    assert_imported(tmp_path / "l.zarr", [x.replace("\\", "/") for x in scarf_warnings])


def test_an_h5ad_file_with_such_names_is_imported(tmp_path, scarf_warnings):
    obs = pd.DataFrame(index=[f"c{i}" for i in range(N_CELLS)])
    for name, values in columns().items():
        obs[name.replace("/", "\\")] = values
    ad.AnnData(
        X=COUNTS.astype(np.float32), obs=obs, var=pd.DataFrame(index=GENES)
    ).write_h5ad(tmp_path / "a.h5ad")

    reader = scarf.H5adReader(str(tmp_path / "a.h5ad"))
    scarf.H5adToZarr(reader, str(tmp_path / "a.zarr"), assay_name="RNA").dump()

    assert_imported(tmp_path / "a.zarr", [x.replace("\\", "/") for x in scarf_warnings])
