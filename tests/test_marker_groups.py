"""The group labels that a marker search can save results under."""

import numpy as np
import pytest

from scarf.utils import member_names

N_CELLS = 12
GENES = [f"g{i}" for i in range(4)]


@pytest.fixture
def ds(write_store, load_datastore):
    counts = np.random.default_rng(0).poisson(4.0, (N_CELLS, 4)).astype(np.uint32) + 1
    path = write_store(
        "s.zarr", [f"c{i}" for i in range(N_CELLS)], {"RNA": (counts, GENES, GENES)}
    )
    ds = load_datastore(path, default_assay="RNA")
    ds.cells.insert("group", np.array(["a", "b", "c"])[np.arange(N_CELLS) % 3])
    ds.run_marker_search(group_key="group")
    return ds


@pytest.mark.parametrize("label", ["", "/", "//"])
def test_an_empty_label_is_refused_before_the_search(ds, monkeypatch, label):
    labels = np.array([label, "b", "c"])[np.arange(N_CELLS) % 3]
    labels[0] = "a"
    ds.cells.insert("group", labels, overwrite=True)
    before = ds.get_markers(group_key="group", group_id="b", min_score=0)

    def search(**_):
        raise AssertionError("the search was started")

    monkeypatch.setattr("scarf.markers.find_markers_by_rank", search)
    with pytest.raises(
        ValueError,
        match="3 of the 12 cells of cell key 'I' have an empty label.*'group'",
    ):
        ds.run_marker_search(group_key="group")

    # The markers of the search before are still there
    assert member_names(ds.z["RNA/markers/I__group"]) == ["a", "b", "c"]
    after = ds.get_markers(group_key="group", group_id="b", min_score=0)
    assert len(before) > 0 and before.equals(after)


def test_cells_with_an_empty_label_can_be_left_out(ds):
    labels = np.array(["", "b", "c"])[np.arange(N_CELLS) % 3]
    ds.cells.insert("group", labels, overwrite=True)
    ds.cells.insert("labelled", labels != "")

    ds.run_marker_search(group_key="group", cell_key="labelled")

    assert member_names(ds.z["RNA/markers/labelled__group"]) == ["b", "c"]


def test_results_that_are_not_saved_can_have_an_empty_label(ds):
    labels = np.array(["", "b", "c"])[np.arange(N_CELLS) % 3]
    ds.cells.insert("other", labels)

    found = ds.run_marker_search(group_key="other", skip_save=True)

    assert sorted(found) == ["", "b", "c"]


@pytest.mark.parametrize("labels", [[0, 1, 2], [True, False, False], [0.0, 1.5, 2.0]])
def test_labels_that_are_not_text_are_no_empty_labels(ds, labels):
    ds.cells.insert("other", np.array(labels)[np.arange(N_CELLS) % 3])

    ds.run_marker_search(group_key="other")

    found = member_names(ds.z["RNA/markers/I__other"])
    assert found == sorted({str(x) for x in labels})
