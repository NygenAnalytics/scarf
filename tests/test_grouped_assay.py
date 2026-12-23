"""`DataStore.add_grouped_assay` and what it leaves as it was."""

from pathlib import Path

import numpy as np
import pytest

from scarf.assay import norm_dummy
from scarf.datastore import datastore
from tests.test_interrupted_runs import Stops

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


def grouped(sf, groups):
    """The mean normalized values of each group of genes."""
    normed = sf * COUNTS / COUNTS.sum(axis=1, keepdims=True)
    return np.stack(
        [normed[:, groups == x].mean(axis=1) for x in np.unique(groups)], axis=1
    )


def test_the_store_is_sound_after_each_step_of_a_replacement(
    ds, store, tmp_path, monkeypatch, load_datastore
):
    """A killed process leaves the store as it is after one of its writes or deletions."""
    ds.add_grouped_assay(group_key="module", assay_label="MODULES")
    ds.RNA.feats.insert("parts", np.arange(8) % 4)
    runs = [grouped(ds.RNA.sf, np.arange(8) // 4), grouped(ds.RNA.sf, np.arange(8) % 4)]

    with Stops(Path(store), tmp_path, monkeypatch) as copies:
        ds.add_grouped_assay(group_key="parts", assay_label="MODULES")

    states, checked = [], []
    marks = [
        x.read_bytes() if x.exists() else b""
        for x in (copy / "MODULES" / ".zattrs" for copy in copies)
    ]
    for i, copy in enumerate(copies):
        # Where the mark of the assay changes, and some of the states between
        if i % 6 and marks[i] == marks[i - 1]:
            continue
        if [x.name for x in (copy / "MODULES").glob("*")] == [".zgroup"]:
            # Zarr writes the two files of a new group at the same time
            continue
        later = load_datastore(copy, default_assay="RNA")
        checked.append(copy)
        if "MODULES" not in later.assay_names:
            states.append(None)
            continue
        values = later.MODULES.rawData.compute()
        found = [
            n
            for n, run in enumerate(runs)
            if run.shape == values.shape and np.allclose(run, values, rtol=1e-6)
        ]
        assert found, f"{copy.name} lists values of neither run"
        states.append(found[0])
    # The former values, then none, then the new ones
    assert states[0] == 0 and states[-1] == 1 and states.count(None) > 2
    assert states == sorted(states, key=[0, None, 1].index)

    # A run that was stopped is replaced
    unlisted = [copy for copy, state in zip(checked, states) if state is None]
    for copy in (unlisted[0], unlisted[-1]):
        later = load_datastore(copy, default_assay="RNA")
        later.add_grouped_assay(group_key="parts", assay_label="MODULES")
        np.testing.assert_allclose(later.MODULES.rawData.compute(), runs[1], rtol=1e-6)


def test_a_store_open_only_for_reading_gets_no_grouped_assay(ds, store, load_datastore):
    before = stored_files(store)
    reader = load_datastore(store, default_assay="RNA", zarr_mode="r")

    with pytest.raises(ValueError, match="open only for reading.*'r\\+'"):
        reader.add_grouped_assay(group_key="module", assay_label="MODULES")

    assert stored_files(store) == before


def test_a_stopped_replacement_leaves_no_assay_to_read(
    ds, store, monkeypatch, load_datastore
):
    """Stops after the first of four groups is written, as Ctrl-C would."""
    ds.add_grouped_assay(group_key="module", assay_label="MODULES")
    ds.RNA.feats.insert("parts", np.arange(8) % 4)
    real = datastore.tqdmbar

    def first_only(items, *args, **kwargs):
        for n, item in enumerate(real(items, *args, **kwargs)):
            if n:
                raise KeyboardInterrupt
            yield item

    with monkeypatch.context() as patch:
        patch.setattr(datastore, "tqdmbar", first_only)
        with pytest.raises(KeyboardInterrupt):
            ds.add_grouped_assay(group_key="parts", assay_label="MODULES")

    for session in (ds, load_datastore(store, default_assay="RNA")):
        assert session.assay_names == ["ADT", "RNA"]
        with pytest.raises(AttributeError, match="MODULES"):
            session.MODULES
    ds.add_grouped_assay(group_key="parts", assay_label="MODULES")
    np.testing.assert_allclose(
        ds.MODULES.rawData.compute(), grouped(ds.RNA.sf, np.arange(8) % 4), rtol=1e-6
    )
