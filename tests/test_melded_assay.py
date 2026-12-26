"""`DataStore.add_melded_assay` and the assays that it must not replace."""

from pathlib import Path

import numpy as np
import pytest

from scarf import meld_assay
from scarf.utils import load_zarr
from scarf.writers import create_cell_data, create_zarr_count_assay
from tests.test_interrupted_runs import Stops

N_CELLS = 30
PEAKS = [f"chr1:{i * 100}-{i * 100 + 50}" for i in range(6)]
GENES = [f"gene{i}" for i in range(3)]
COUNTS = np.random.default_rng(0).poisson(4.0, (N_CELLS, 6)).astype(np.uint32) + 1


@pytest.fixture(params=[None, "w"], ids=["no workspace", "workspace"])
def workspace(request):
    return request.param


@pytest.fixture
def path(tmp_path, workspace):
    """A store of ATAC, and of RNA with the genes of the BED file and fractions as counts."""
    root = load_zarr(tmp_path / "s.zarr", "w")
    cells = np.array([f"c{i}" for i in range(N_CELLS)])
    create_cell_data(root, workspace, cells, cells)
    for name, ids, counts in (
        ("ATAC", PEAKS, COUNTS),
        ("RNA", GENES, COUNTS[:, :3] / 2),
    ):
        stored = create_zarr_count_assay(
            root, name, workspace, (20, 4), N_CELLS, ids, ids, dtype=str(counts.dtype)
        )
        stored[:] = counts
    return tmp_path / "s.zarr"


@pytest.fixture
def reopen(path, workspace, load_datastore):
    types = {"ATAC": "ATAC", "RNA": "RNA"}
    return lambda: load_datastore(
        path, default_assay="ATAC", assay_types=types, workspace=workspace
    )


@pytest.fixture
def bed(tmp_path):
    """The first gene spans one peak, and each other one two."""

    def _bed(genes=GENES):
        lines = [
            f"chr1\t{i * 200}\t{i * 200 + (160 if i else 60)}\t{gene}\t{gene}"
            for i, gene in enumerate(genes)
        ]
        (tmp_path / "genes.bed").write_text("\n".join(lines) + "\n")
        return str(tmp_path / "genes.bed")

    return _bed


def stored_files(path):
    return {p: p.read_bytes() for p in Path(path).rglob("*") if p.is_file()}


def test_an_assay_that_melding_did_not_make_is_refused(path, reopen, bed):
    ds = reopen()
    before = stored_files(path)

    for label in ("RNA", "ATAC", "cellData"):
        with pytest.raises(ValueError, match=f"`{label}` already exists"):
            ds.add_melded_assay(external_bed_fn=bed(), assay_label=label)

    assert stored_files(path) == before
    np.testing.assert_array_equal(ds.RNA.rawData.compute(), COUNTS[:, :3] / 2)


def test_a_melded_assay_is_replaced_under_its_own_name(reopen, bed):
    reopen().add_melded_assay(external_bed_fn=bed(), assay_label="Scores")

    # In a later session, which knows the assay from the store only
    ds = reopen()
    assert ds.Scores.feats.fetch_all("ids").tolist() == GENES
    ds.add_melded_assay(external_bed_fn=bed(GENES[:2]), assay_label="Scores")

    assert ds.Scores.feats.fetch_all("ids").tolist() == GENES[:2]
    assert ds.Scores.rawData.shape == (N_CELLS, 2)
    # Each cell is scaled to the same sum
    np.testing.assert_allclose(ds.Scores.rawData.compute().sum(axis=1), 1e5)


def test_a_melded_assay_is_not_made_from_itself(reopen, bed):
    ds = reopen()
    ds.add_melded_assay(external_bed_fn=bed(), assay_label="Scores")
    before = ds.Scores.rawData.compute()

    with pytest.raises(ValueError, match="`Scores` already exists"):
        ds.add_melded_assay(
            from_assay="Scores", external_bed_fn=bed(), assay_label="Scores"
        )

    np.testing.assert_array_equal(ds.Scores.rawData.compute(), before)


def test_an_assay_without_the_record_is_kept(reopen, bed):
    """Scarf 0.36.0 stored no record, so its assay cannot be told from imported counts."""
    ds = reopen()
    ds.add_melded_assay(external_bed_fn=bed(), assay_label="Scores")
    attrs = dict(ds.zw["Scores"].attrs)
    assert attrs.pop("melded_from") == "ATAC"
    ds.zw["Scores"].attrs.put(attrs)

    with pytest.raises(ValueError, match="choose another `assay_label`"):
        reopen().add_melded_assay(external_bed_fn=bed(), assay_label="Scores")


def test_a_replaced_assay_is_normalized_by_its_own_totals(reopen, bed):
    ds = reopen()
    settings = dict(assay_label="Scores", assay_type="RNA", renormalization=False)
    # `MT-` marks a mitochondrial gene, whose share of the counts is stored too
    ds.add_melded_assay(external_bed_fn=bed(["MT-1", "RPS1", "gene"]), **settings)
    assert {"Scores_percentMito", "Scores_percentRibo"} < set(ds.cells.columns)

    ds.add_melded_assay(external_bed_fn=bed(["MT-1", "gene"]), **settings)

    counts = ds.Scores.rawData.compute()
    total = counts.sum(axis=1)
    np.testing.assert_allclose(ds.cells.fetch_all("Scores_nCounts"), total)
    np.testing.assert_array_equal(
        ds.cells.fetch_all("Scores_nFeatures"), (counts > 0).sum(axis=1)
    )
    np.testing.assert_allclose(
        ds.cells.fetch_all("Scores_percentMito"), 100 * counts[:, 0] / total
    )
    # No feature of the new assay is ribosomal
    assert "Scores_percentRibo" not in ds.cells.columns
    normed = ds.Scores.normed(np.arange(N_CELLS), np.arange(2)).compute()
    np.testing.assert_allclose(normed, ds.Scores.sf * counts / total[:, None])


def test_an_assay_that_another_session_added_is_replaced(reopen, bed):
    ds, other = reopen(), reopen()
    ds.add_melded_assay(external_bed_fn=bed(), assay_label="Scores")

    other.add_melded_assay(external_bed_fn=bed(GENES[:2]), assay_label="Scores")

    assert other.Scores.feats.fetch_all("ids").tolist() == GENES[:2]
    counts = other.Scores.rawData.compute()
    np.testing.assert_allclose(
        other.cells.fetch_all("Scores_nCounts"), counts.sum(axis=1)
    )


@pytest.mark.parametrize(
    "spans",
    [[[2]], [[0], [1], [5]], [[0, 1], [2, 3], [4, 5]], [[1, 2, 3]], [[0, 1], [5]]],
    ids=["one of one", "three of one", "three of two", "one of three", "unequal"],
)
def test_the_counts_of_a_feature_are_those_of_its_peaks(reopen, tmp_path, spans):
    """Each span lists the peaks that a feature overlaps."""
    lines = [
        f"chr1\t{span[0] * 100}\t{span[-1] * 100 + 50}\tf{i}\tf{i}"
        for i, span in enumerate(spans)
    ]
    (tmp_path / "spans.bed").write_text("\n".join(lines) + "\n")
    ds = reopen()

    ds.add_melded_assay(
        external_bed_fn=str(tmp_path / "spans.bed"),
        assay_label="Scores",
        renormalization=False,
    )

    # Every cell has counts of all six peaks, so each TF-IDF value is the count
    # times the same number.
    expected = np.stack([COUNTS[:, span].sum(axis=1) for span in spans], axis=1)
    expected = expected / 6 * np.log2(1 + N_CELLS / (N_CELLS + 1))
    np.testing.assert_allclose(ds.Scores.rawData.compute(), expected)


def test_a_cell_without_melded_values_gets_zeros(tmp_path, workspace, load_datastore):
    counts = COUNTS.copy()
    # One cell has no counts in the peaks of the genes, and another one none at all
    counts[3, :4] = 0
    counts[5] = 0
    root = load_zarr(tmp_path / "zeros.zarr", "w")
    cells = np.array([f"c{i}" for i in range(N_CELLS)])
    create_cell_data(root, workspace, cells, cells)
    create_zarr_count_assay(root, "ATAC", workspace, (20, 4), N_CELLS, PEAKS, PEAKS)[
        :
    ] = counts
    (tmp_path / "two.bed").write_text("chr1\t0\t60\ta\ta\nchr1\t200\t360\tb\tb\n")
    ds = load_datastore(
        tmp_path / "zeros.zarr", default_assay="ATAC", workspace=workspace
    )

    ds.add_melded_assay(external_bed_fn=str(tmp_path / "two.bed"), assay_label="Scores")

    melded = ds.Scores.rawData.compute()
    np.testing.assert_array_equal(melded[[3, 5]], 0)
    others = np.delete(melded, [3, 5], axis=0)
    np.testing.assert_allclose(others.sum(axis=1), 1e5)


def test_the_store_is_sound_after_each_step_of_a_replacement(
    path, workspace, reopen, bed, tmp_path, monkeypatch
):
    """A killed process leaves the store as it is after one of its writes or deletions."""
    ds = reopen()
    ds.add_melded_assay(external_bed_fn=bed(), assay_label="Scores")
    runs = [ds.Scores.rawData.compute()]

    with Stops(Path(path), tmp_path, monkeypatch) as copies:
        ds.add_melded_assay(external_bed_fn=bed(GENES[:2]), assay_label="Scores")
    runs.append(ds.Scores.rawData.compute())

    states, checked = [], []
    group = Path(workspace or "") / "Scores"
    marks = [
        x.read_bytes() if x.exists() else b""
        for x in (copy / group / ".zattrs" for copy in copies)
    ]
    for i, copy in enumerate(copies):
        # Where the mark of the assay changes, and some of the states between
        if i % 6 and marks[i] == marks[i - 1]:
            continue
        if [x.name for x in (copy / group).glob("*")] == [".zgroup"]:
            # Zarr writes the two files of a new group at the same time
            continue
        later = load_datastore_copy(copy, workspace)
        checked.append(copy)
        if "Scores" not in later.assay_names:
            states.append(None)
            continue
        values = later.Scores.rawData.compute()
        found = [
            n
            for n, run in enumerate(runs)
            if run.shape == values.shape and np.array_equal(run, values)
        ]
        assert found, f"{copy.name} lists values of neither run"
        states.append(found[0])
    # The former values, then none, then the new ones
    assert states[0] == 0 and states[-1] == 1 and states.count(None) > 2
    assert states == sorted(states, key=[0, None, 1].index)

    # A run that was stopped is replaced
    unlisted = [copy for copy, state in zip(checked, states) if state is None]
    for copy in (unlisted[0], unlisted[-1]):
        later = load_datastore_copy(copy, workspace)
        later.add_melded_assay(external_bed_fn=bed(GENES[:2]), assay_label="Scores")
        np.testing.assert_array_equal(later.Scores.rawData.compute(), runs[1])


def load_datastore_copy(copy, workspace):
    import scarf

    return scarf.DataStore(
        str(copy),
        nthreads=1,
        default_assay="ATAC",
        assay_types={"ATAC": "ATAC", "RNA": "RNA"},
        workspace=workspace,
        min_features_per_cell=0,
        min_cells_per_feature=0,
    )


def test_a_store_open_only_for_reading_gets_no_melded_assay(
    path, workspace, reopen, bed, load_datastore
):
    reopen()
    before = stored_files(path)
    reader = load_datastore(
        path, default_assay="ATAC", workspace=workspace, zarr_mode="r"
    )

    with pytest.raises(ValueError, match="open only for reading.*'r\\+'"):
        reader.add_melded_assay(external_bed_fn=bed(), assay_label="Scores")

    assert stored_files(path) == before


def test_a_stopped_replacement_leaves_no_assay_to_read(
    workspace, reopen, bed, monkeypatch
):
    """Stops after the first of two blocks of cells is written, as Ctrl-C would."""
    ds = reopen()
    ds.add_melded_assay(external_bed_fn=bed(), assay_label="Scores")
    real = meld_assay.tqdmbar

    def first_only(items, *args, **kwargs):
        for n, item in enumerate(real(items, *args, **kwargs)):
            if n:
                raise KeyboardInterrupt
            yield item

    with monkeypatch.context() as patch:
        patch.setattr(meld_assay, "tqdmbar", first_only)
        with pytest.raises(KeyboardInterrupt):
            ds.add_melded_assay(external_bed_fn=bed(GENES[:2]), assay_label="Scores")

    for session in (ds, reopen()):
        assert session.assay_names == ["ATAC", "RNA"]
        with pytest.raises(AttributeError, match="Scores"):
            session.Scores
    later = reopen()
    later.add_melded_assay(external_bed_fn=bed(GENES[:2]), assay_label="Scores")
    assert later.Scores.rawData.shape == (N_CELLS, 2)
    # Each cell is scaled to the same sum
    np.testing.assert_allclose(later.Scores.rawData.compute().sum(axis=1), 1e5)
