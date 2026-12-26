"""`DataStore.run_clonotypes`, against clonotypes derived by hand and those of scirpy on real cells."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import scarf
from tests import receptor_files as files
from tests.test_interrupted_runs import Stops

DATA = Path(__file__).parent / "data" / "receptors"


@pytest.fixture
def open_store(write_store, load_datastore):
    """Returns a function that writes a store of these cells, adds the hand-written receptors and opens it."""
    n_stores = 0

    def _open(ids=None, paths=None, **kwargs):
        nonlocal n_stores
        n_stores += 1
        ids = files.cell_ids() if ids is None else list(ids)
        counts = (np.arange(3 * len(ids)).reshape(-1, 3) % 5 + 1).astype(np.uint32)
        path = write_store(
            f"s{n_stores}.zarr",
            ids,
            {"RNA": (counts, ["g0", "g1", "g2"], ["G0", "G1", "G2"])},
        )
        ds = load_datastore(path, default_assay="RNA")
        if paths is None:
            paths = [
                files.write_cellranger(
                    path.parent / f"contigs{n_stores}.csv", files.contig_rows()
                )
            ]
        ds.add_receptors(paths, **kwargs)
        return ds

    return _open


def clonotypes_by_name(ds, column="clonotype"):
    """Each cell's clonotype and size, by the name of the cell."""
    table = ds.cells.to_pandas_dataframe(["ids", column, f"{column}_size"])
    table.index = [files.name_of(x) for x in table.pop("ids")]
    return table


def groups_of(table, column="clonotype"):
    """The sets of cells that share a clonotype."""
    named = table[table[column] != ""]
    return sorted((set(x) for x in named.groupby(column).groups.values()), key=sorted)


@pytest.mark.parametrize("setting", list(files.SETTINGS))
def test_clonotypes_follow_the_rules(open_store, setting):
    ds = open_store()

    ds.run_clonotypes(**files.SETTINGS[setting])

    table = clonotypes_by_name(ds)
    shared = files.CLONOTYPES[setting]
    alone = [{x} for x in files.WITH_CHAIN if not any(x in group for group in shared)]
    assert groups_of(table) == sorted([*shared, *alone], key=sorted)
    # Sizes count the cells of each clonotype, and the largest is the first
    for group in [*shared, *alone]:
        assert (table.loc[sorted(group), "clonotype_size"] == len(group)).all()
    largest = max(len(x) for x in shared)
    assert set(table.index[table["clonotype"] == "clonotype_1"]) in [
        x for x in shared if len(x) == largest
    ]
    # Cells without a chain have no clonotype
    without = table.loc[["unproductive", "without_contigs"]]
    assert (without["clonotype"] == "").all() and without["clonotype_size"].isna().all()


def test_real_cells_share_clonotypes_as_scirpy_says(open_store):
    expected = pd.read_csv(DATA / "pbmc10k_scirpy.csv", index_col="barcode")
    ds = open_store(
        ids=expected.index,
        paths=[DATA / "pbmc10k_tcr_contigs.csv", DATA / "pbmc10k_bcr_contigs.csv"],
    )

    ds.run_clonotypes()

    found = (
        ds.cells.to_pandas_dataframe(["ids", "clonotype", "clonotype_size"])
        .set_index("ids")
        .loc[expected.index]
    )
    assert (
        found["clonotype_size"].tolist()
        == expected["clone_id_size"].astype(float).tolist()
    )
    # The same partition: each clonotype of one is exactly one clonotype of the other
    pairs = pd.crosstab(found["clonotype"], expected["clone_id"])
    assert ((pairs > 0).sum(axis=1) == 1).all() and ((pairs > 0).sum(axis=0) == 1).all()
    assert (expected["clone_id_size"] >= 2).sum() >= 30


def test_within_keeps_cells_with_other_labels_apart(open_store):
    ds = open_store()
    donors = np.where(
        ds.cells.fetch_all("ids") == files.BARCODES["same_pair"], "d2", "d1"
    )
    ds.cells.insert("donor", donors, overwrite=True)

    ds.run_clonotypes(within="donor")

    table = clonotypes_by_name(ds)
    assert groups_of(table) == sorted(
        [
            {"two_alphas", "two_betas"},
            *[{x} for x in files.WITH_CHAIN if x not in ("two_alphas", "two_betas")],
        ],
        key=sorted,
    )


def test_merged_samples_are_kept_apart_by_within(open_store, tmp_path, load_datastore):
    contigs = files.write_cellranger(tmp_path / "sample.csv", files.contig_rows())
    samples = [open_store(paths=[contigs]) for _ in range(2)]
    for sample in samples:
        sample.run_clonotypes()
    alone = clonotypes_by_name(samples[0])
    merged_path = tmp_path / "merged.zarr"
    scarf.DatasetMerge(
        datasets=samples, zarr_path=str(merged_path), names=["s1", "s2"], overwrite=True
    ).dump(nthreads=1)
    merged = load_datastore(merged_path, default_assay="RNA")
    ids = merged.cells.fetch_all("ids")
    merged.cells.insert(
        "sample_id", np.array([x.split("__")[0] for x in ids]), overwrite=True
    )

    merged.add_receptors([contigs, contigs], barcode_prefix=["s1__", "s2__"])
    merged.run_clonotypes(within="sample_id")
    merged.run_clonotypes(label="across")

    table = merged.cells.to_pandas_dataframe(["ids", "clonotype_size", "across_size"])
    names = [files.name_of(x) for x in table["ids"]]
    expected = alone.loc[names, "clonotype_size"].to_numpy()
    np.testing.assert_array_equal(table["clonotype_size"].to_numpy(), expected)
    # Without `within`, the samples' identical receptors are one clone of twice the cells
    np.testing.assert_array_equal(table["across_size"].to_numpy(), 2 * expected)
    # Each sample numbers its clonotypes from 1, so the merged labels of the samples collide
    copied = merged.cells.fetch_all("orig_clonotype")
    assert {x.split("__")[0] for x, y in zip(ids, copied) if y == "clonotype_1"} == {
        "s1",
        "s2",
    }


def test_only_the_cells_of_the_key_get_clonotypes(open_store):
    ds = open_store()
    kept = ds.cells.fetch_all("ids") != files.BARCODES["same_pair"]
    ds.cells.insert("kept", kept, overwrite=True)

    ds.run_clonotypes(cell_key="kept")

    assert "clonotype" not in ds.cells.columns
    table = clonotypes_by_name(ds, "kept_clonotype")
    assert table.loc["same_pair", "kept_clonotype"] == "" and np.isnan(
        table.loc["same_pair", "kept_clonotype_size"]
    )
    assert table.loc["pair", "kept_clonotype_size"] == 1
    assert table.loc["two_alphas", "kept_clonotype_size"] == 2


def test_a_new_definition_replaces_its_own_columns_only(open_store):
    ds = open_store()
    ds.run_clonotypes(sequence="aa", label="by_aa")
    ds.run_clonotypes()
    first = ds.cells.to_pandas_dataframe(["by_aa", "by_aa_size"])

    ds.run_clonotypes(dual_ir="primary_only")

    assert ds.cells.to_pandas_dataframe(["by_aa", "by_aa_size"]).equals(first)
    assert groups_of(clonotypes_by_name(ds)) == groups_of(
        pd.DataFrame(
            {
                "clonotype": ["a", "a"]
                + [f"x{i}" for i in range(len(files.WITH_CHAIN) - 2)]
            },
            index=["pair", "same_pair"]
            + [x for x in files.WITH_CHAIN if x not in ("pair", "same_pair")],
        )
    )
    assert ds.zw["receptors"].attrs["clonotype_columns"] == [
        "by_aa",
        "by_aa_size",
        "clonotype",
        "clonotype_size",
    ]


def test_a_stopped_definition_leaves_no_half_of_a_former_one(
    open_store, tmp_path, monkeypatch
):
    ds = open_store()
    ds.run_clonotypes()
    former = ds.cells.to_pandas_dataframe(["clonotype", "clonotype_size"])
    path = Path(ds.z.store.root)

    with Stops(path, tmp_path / "stops", monkeypatch) as copies:
        ds.run_clonotypes(sequence="aa")
    new = ds.cells.to_pandas_dataframe(["clonotype", "clonotype_size"])
    assert not former.equals(new) and len(copies) > 5

    for copy in copies:
        stopped = scarf.DataStore(str(copy), nthreads=1)
        found = stopped.cells.to_pandas_dataframe(["clonotype", "clonotype_size"])
        whole = {
            "former"
            if found[x].equals(former[x])
            else "new"
            if found[x].equals(new[x])
            else "neither"
            for x in found
        }
        # Never a whole column of one definition beside a whole column of the other
        assert not {"former", "new"} <= whole
        # A new import knows to drop both from the start
        assert set(stopped.zw["receptors"].attrs["clonotype_columns"]) == {
            "clonotype",
            "clonotype_size",
        }
        stopped.run_clonotypes(sequence="aa")
        assert stopped.cells.to_pandas_dataframe(
            ["clonotype", "clonotype_size"]
        ).equals(new)

    # Columns of a new label are recorded before they are written, so that a new import drops them
    with Stops(path, tmp_path / "stops_of_a_new_label", monkeypatch) as copies:
        ds.run_clonotypes(dual_ir="primary_only", label="primary")
    assert len(copies) > 5
    for copy in copies:
        group = scarf.utils.load_zarr(str(copy), "r")
        written = {x for x in ("primary", "primary_size") if x in group["cellData"]}
        assert written <= set(group["receptors"].attrs["clonotype_columns"])
    assert written == {"primary", "primary_size"}


def test_wrong_settings_are_refused_and_change_nothing(open_store, subtests):
    ds = open_store()
    ds.run_clonotypes()
    before = ds.cells.to_pandas_dataframe(["clonotype", "clonotype_size"])
    cases = {
        "a distance without max_distance": (
            {"metric": "hamming"},
            ValueError,
            "max_distance",
        ),
        "a within column that does not exist": ({"within": "donor"}, KeyError, "donor"),
        "a label with a slash": ({"label": "a/b"}, ValueError, "slash"),
    }
    for case, (settings, error, message) in cases.items():
        with subtests.test(case):
            with pytest.raises(error, match=message):
                ds.run_clonotypes(**settings)
            assert ds.cells.to_pandas_dataframe(["clonotype", "clonotype_size"]).equals(
                before
            )


def test_existing_methods_take_the_columns(open_store):
    ds = open_store()
    ds.run_clonotypes()
    ds.cells.insert("L1", np.arange(ds.cells.N, dtype=float), overwrite=True)
    ds.cells.insert("L2", np.arange(ds.cells.N) % 3.0, overwrite=True)
    ds.cells.insert(
        "t_cells", ds.cells.fetch_all("receptor_type") == "TCR", overwrite=True
    )

    axes = ds.plot_layout(
        layout_key="L", color_by="clonotype_size", clip_fraction=0, show_fig=False
    )
    bulk = ds.make_bulk(
        group_key="receptor_type", aggr_type="sum", feature_label="name"
    )
    adata = ds.to_anndata(cell_key="t_cells")

    # Cells without a clonotype are light grey, the others coloured by their size
    colours = axes[0, 0].collections[0].get_facecolors()
    grey = np.isnan(ds.cells.fetch_all("clonotype_size"))
    assert grey.any() and (colours[grey][:, :3] == colours[grey][0, :3]).all()
    counts = ds.RNA.rawData.compute()
    types = ds.cells.fetch_all("receptor_type")
    np.testing.assert_array_equal(
        bulk["TCR"].to_numpy(), counts[types == "TCR"].sum(axis=0)
    )
    assert (adata.obs["receptor_type"] == "TCR").all() and len(adata) == (
        types == "TCR"
    ).sum()
