"""`DataStore.add_grouped_assay` and what it leaves as it was."""

from pathlib import Path

import numpy as np
import pytest

from scarf.assay import norm_dummy

N_CELLS = 30
GENES = [f"g{i}" for i in range(8)]
COUNTS = np.random.default_rng(0).poisson(4.0, (N_CELLS, 8)).astype(np.uint32) + 1


@pytest.fixture
def store(write_store):
    cells = [f"c{i}" for i in range(N_CELLS)]
    assays = {
        "RNA": (COUNTS, GENES, GENES),
        "ADT": (COUNTS[:, :3], GENES[:3], GENES[:3]),
    }
    return write_store("s.zarr", cells, assays)


@pytest.fixture
def ds(store, load_datastore):
    ds = load_datastore(store, default_assay="RNA", assay_types={"ADT": "ADT"})
    ds.RNA.feats.insert("module", np.arange(8) // 4)
    return ds


def stored_files(store):
    return {p: p.read_bytes() for p in Path(store).rglob("*") if p.is_file()}


def test_the_settings_of_the_other_assays_stay(ds):
    rna, adt = ds.RNA, ds.ADT
    rna.sf = 500
    adt.normMethod = norm_dummy

    ds.add_grouped_assay(group_key="module", assay_label="MODULES")

    assert ds.RNA is rna and ds.ADT is adt
    assert rna.sf == 500 and adt.normMethod is norm_dummy
    # The groups are the means of the values as those settings normalize them.
    normed = 500 * COUNTS / COUNTS.sum(axis=1, keepdims=True)
    expected = np.stack(
        [normed[:, :4].mean(axis=1), normed[:, 4:].mean(axis=1)], axis=1
    )
    np.testing.assert_allclose(ds.MODULES.rawData.compute(), expected, rtol=1e-6)
    assert ds.MODULES.feats.fetch_all("ids").tolist() == ["group_0", "group_1"]
    assert "MODULES_nCounts" in ds.cells.columns


@pytest.mark.parametrize("label", ["RNA", "ADT", "cellData"])
def test_the_name_of_something_else_is_refused(store, ds, label):
    before = stored_files(store)

    with pytest.raises(ValueError, match=f"`{label}` already exists"):
        ds.add_grouped_assay(group_key="module", assay_label=label)

    assert stored_files(store) == before
    np.testing.assert_array_equal(ds.RNA.rawData.compute(), COUNTS)


def test_a_grouped_assay_is_replaced_under_its_own_name(ds, store, load_datastore):
    ds.add_grouped_assay(group_key="module", assay_label="MODULES")
    ds.RNA.feats.insert("module", np.arange(8) % 3, overwrite=True)

    # Also in a later session, which knows the assay from the store only
    ds = load_datastore(store)
    ds.add_grouped_assay(group_key="module", assay_label="MODULES")

    assert ds.MODULES.rawData.shape == (N_CELLS, 3)


def test_a_grouped_assay_is_not_made_from_itself(ds):
    ds.add_grouped_assay(group_key="module", assay_label="MODULES")
    before = ds.MODULES.rawData.compute()
    ds.MODULES.feats.insert("again", np.array([0, 0]))

    with pytest.raises(ValueError, match="`MODULES` already exists"):
        ds.add_grouped_assay(
            from_assay="MODULES", group_key="again", assay_label="MODULES"
        )

    np.testing.assert_array_equal(ds.MODULES.rawData.compute(), before)


def assert_totals_of(ds, label):
    counts = getattr(ds, label).rawData.compute()
    np.testing.assert_allclose(
        ds.cells.fetch_all(f"{label}_nCounts"), counts.sum(axis=1)
    )
    np.testing.assert_array_equal(
        ds.cells.fetch_all(f"{label}_nFeatures"), (counts > 0).sum(axis=1)
    )


def test_a_replaced_assay_gets_the_totals_of_its_own_counts(ds):
    ds.add_grouped_assay(group_key="module", assay_label="MODULES")
    before = ds.cells.fetch_all("MODULES_nCounts")
    assert_totals_of(ds, "MODULES")
    ds.RNA.feats.insert("module", np.arange(8) % 3, overwrite=True)

    ds.add_grouped_assay(group_key="module", assay_label="MODULES")

    assert_totals_of(ds, "MODULES")
    assert not np.allclose(ds.cells.fetch_all("MODULES_nCounts"), before)


def test_an_assay_that_another_session_added_is_replaced(ds, store, load_datastore):
    other = load_datastore(store)
    ds.add_grouped_assay(group_key="module", assay_label="MODULES")
    other.RNA.feats.insert("parts", np.arange(8) % 3)

    other.add_grouped_assay(group_key="parts", assay_label="MODULES")

    assert other.MODULES.feats.fetch_all("ids").tolist() == [
        "group_0",
        "group_1",
        "group_2",
    ]
    assert_totals_of(other, "MODULES")
