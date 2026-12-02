"""Merging assays whose features overlap fully, partly or not at all.

The merged assay holds the union of the feature ids in the order in which the
inputs list them. Each test writes down that order and builds the expected
counts of every merged cell by hand from the matrices that went in.
"""

import numpy as np
import pytest
import zarr

import scarf

CHUNKS = (5, 4)


def make_counts(n_cells, n_features, seed):
    rng = np.random.default_rng(seed)
    return rng.poisson(2.0, size=(n_cells, n_features)).astype(np.uint32) + 1


def make_dataset(name, n_cells, seed, **assays):
    """Returns the cell ids and, for each assay, counts, feature ids and names.

    `assays` maps an assay name to feature ids, or to a pair of ids and names.
    Without names, each feature is named `<id> name`.
    """
    cell_ids = [f"{name}_cell{i}" for i in range(n_cells)]
    tables = {}
    for offset, (assay, features) in enumerate(assays.items()):
        ids, names = features if isinstance(features, tuple) else (features, None)
        names = [f"{i} name" for i in ids] if names is None else names
        counts = make_counts(n_cells, len(ids), seed + offset)
        tables[assay] = (counts, list(ids), list(names))
    return name, cell_ids, tables


def expected_rows(datasets, assay, merged_ids):
    """Returns the hand-built counts of each merged cell, by merged cell id."""
    rows = {}
    for name, cell_ids, tables in datasets:
        if assay in tables:
            counts, ids, _ = tables[assay]
        else:
            counts, ids = np.zeros((len(cell_ids), 0), dtype=np.uint32), []
        columns = [merged_ids.index(i) for i in ids]
        for cell_id, values in zip(cell_ids, counts.tolist()):
            row = [0] * len(merged_ids)
            for column, value in zip(columns, values):
                row[column] = value
            rows[f"{name}__{cell_id}"] = row
    return rows


def assert_merged_assay(path, datasets, assay, merged_ids, merged_names):
    merged = zarr.open(str(path), mode="r")
    features = merged[f"{assay}/featureData"]
    assert features["ids"][:].tolist() == merged_ids
    assert features["names"][:].tolist() == merged_names
    assert features["I"][:].tolist() == [True] * len(merged_ids)
    cell_ids = merged["cellData/ids"][:].tolist()
    expected = expected_rows(datasets, assay, merged_ids)
    assert sorted(cell_ids) == sorted(expected)
    counts = merged[f"{assay}/counts"]
    assert counts.shape == (len(expected), len(merged_ids))
    for cell_id, row in zip(cell_ids, counts[:].tolist()):
        assert row == expected[cell_id], cell_id


@pytest.fixture
def open_datasets(write_store, load_datastore):
    """Returns a function that writes each dataset to a store and opens it."""

    def _open(datasets, **kwargs):
        return [
            load_datastore(write_store(f"{name}.zarr", cell_ids, tables), **kwargs)
            for name, cell_ids, tables in datasets
        ]

    return _open


def merge_assays(path, stores, datasets, assay):
    scarf.AssayMerge(
        zarr_path=str(path),
        assays=[getattr(ds, assay) for ds in stores],
        names=[name for name, _, _ in datasets],
        merge_assay_name=assay,
        chunk_size=CHUNKS,
    ).dump(nthreads=1)


def shared_none(messages):
    return [m for m in messages if "share no feature ids" in m]


DISJOINT_PANELS = {
    "ids differ from names": (
        (["h1", "h2", "h3"], ["Hashtag1", "Hashtag2", "Hashtag3"]),
        (["h4", "h5"], ["Hashtag4", "Hashtag5"]),
    ),
    # 10x files often give an antibody or hashtag the same id and name.
    "ids equal names": (
        (["Hashtag1", "Hashtag2", "Hashtag3"], ["Hashtag1", "Hashtag2", "Hashtag3"]),
        (["Hashtag4", "Hashtag5"], ["Hashtag4", "Hashtag5"]),
    ),
}


@pytest.mark.parametrize("panels", DISJOINT_PANELS.values(), ids=DISJOINT_PANELS)
def test_assays_without_shared_features_merge_to_their_union(
    tmp_path, open_datasets, scarf_warnings, panels
):
    panel_a, panel_b = panels
    datasets = [
        make_dataset("a", 12, seed=1, HTO=panel_a),
        make_dataset("b", 7, seed=2, HTO=panel_b),
    ]
    stores = open_datasets(datasets)
    path = tmp_path / "merged.zarr"

    merge_assays(path, stores, datasets, "HTO")

    assert_merged_assay(
        path,
        datasets,
        "HTO",
        merged_ids=panel_a[0] + panel_b[0],
        merged_names=panel_a[1] + panel_b[1],
    )
    warnings = shared_none(scarf_warnings)
    assert len(warnings) == 1
    assert "HTO" in warnings[0]
    merged = scarf.DataStore(str(path), nthreads=1)
    assert merged.cells.N == 19
    assert merged.HTO.feats.N == 5


def test_datasets_with_different_hashtag_panels_merge(
    tmp_path, open_datasets, scarf_warnings
):
    genes = ["ENSG1", "ENSG2", "ENSG3", "ENSG4"]
    datasets = [
        make_dataset("a", 12, seed=1, RNA=genes, HTO=["h1", "h2", "h3"]),
        make_dataset("b", 7, seed=5, RNA=genes, HTO=["h4", "h5"]),
    ]
    stores = open_datasets(datasets, default_assay="RNA")
    path = tmp_path / "merged.zarr"

    scarf.merge.DatasetMerge(
        datasets=stores,
        zarr_path=str(path),
        names=["a", "b"],
        chunk_size=CHUNKS,
    ).dump(nthreads=1)

    assert_merged_assay(
        path,
        datasets,
        "RNA",
        merged_ids=genes,
        merged_names=[f"{g} name" for g in genes],
    )
    hashtags = ["h1", "h2", "h3", "h4", "h5"]
    assert_merged_assay(
        path,
        datasets,
        "HTO",
        merged_ids=hashtags,
        merged_names=[f"{h} name" for h in hashtags],
    )
    warnings = shared_none(scarf_warnings)
    assert len(warnings) == 1
    assert "HTO" in warnings[0]


def test_dataset_without_the_assay_gets_zeros_for_every_panel(tmp_path, open_datasets):
    genes = ["ENSG1", "ENSG2", "ENSG3", "ENSG4"]
    datasets = [
        make_dataset("a", 12, seed=1, RNA=genes, HTO=["h1", "h2", "h3"]),
        make_dataset("b", 7, seed=5, RNA=genes, HTO=["h4", "h5"]),
        make_dataset("c", 9, seed=8, RNA=genes),
    ]
    stores = open_datasets(datasets, default_assay="RNA")
    path = tmp_path / "merged.zarr"

    scarf.merge.DatasetMerge(
        datasets=stores,
        zarr_path=str(path),
        names=["a", "b", "c"],
        chunk_size=CHUNKS,
    ).dump(nthreads=1)

    hashtags = ["h1", "h2", "h3", "h4", "h5"]
    assert_merged_assay(
        path,
        datasets,
        "HTO",
        merged_ids=hashtags,
        merged_names=[f"{h} name" for h in hashtags],
    )
    assert_merged_assay(
        path,
        datasets,
        "RNA",
        merged_ids=genes,
        merged_names=[f"{g} name" for g in genes],
    )


def test_three_assays_of_which_one_shares_no_feature_merge(
    tmp_path, open_datasets, scarf_warnings
):
    datasets = [
        make_dataset("a", 6, seed=1, ADT=["CD3", "CD4", "CD8"]),
        make_dataset("b", 11, seed=2, ADT=["CD19", "CD20"]),
        make_dataset("c", 5, seed=3, ADT=["CD8", "CD3", "CD56"]),
    ]
    stores = open_datasets(datasets)
    path = tmp_path / "merged.zarr"

    merge_assays(path, stores, datasets, "ADT")

    ids = ["CD3", "CD4", "CD8", "CD19", "CD20", "CD56"]
    assert_merged_assay(
        path, datasets, "ADT", merged_ids=ids, merged_names=[f"{i} name" for i in ids]
    )
    assert not shared_none(scarf_warnings)


def test_partly_overlapping_assays_merge_as_before(
    tmp_path, open_datasets, scarf_warnings
):
    """Pins the merged store of 0.32.5: feature order, ids, names and counts."""
    datasets = [
        make_dataset("a", 12, seed=1, RNA=["g1", "g2", "g3", "g4"]),
        make_dataset(
            "b", 7, seed=2, RNA=(["g3", "g5", "g1"], ["third", "fifth", "first"])
        ),
    ]
    stores = open_datasets(datasets)
    path = tmp_path / "merged.zarr"

    merge_assays(path, stores, datasets, "RNA")

    # A feature keeps the name that the first assay with it gives.
    assert_merged_assay(
        path,
        datasets,
        "RNA",
        merged_ids=["g1", "g2", "g3", "g4", "g5"],
        merged_names=["g1 name", "g2 name", "g3 name", "g4 name", "fifth"],
    )
    assert not shared_none(scarf_warnings)
    assert not [m for m in scarf_warnings if "very low" in m]


def test_fully_overlapping_assays_merge_as_before(
    tmp_path, open_datasets, scarf_warnings
):
    """Pins the merged store of 0.32.5: feature order, ids, names and counts."""
    genes = ["g1", "g2", "g3", "g4", "g5", "g6"]
    datasets = [
        make_dataset("a", 12, seed=1, RNA=genes),
        make_dataset("b", 10, seed=2, RNA=genes[::-1]),
        make_dataset("c", 3, seed=3, RNA=genes),
    ]
    stores = open_datasets(datasets)
    path = tmp_path / "merged.zarr"

    merge_assays(path, stores, datasets, "RNA")

    assert_merged_assay(
        path,
        datasets,
        "RNA",
        merged_ids=genes,
        merged_names=[f"{g} name" for g in genes],
    )
    merged = zarr.open(str(path), mode="r")
    assert merged["RNA/counts"].dtype == np.dtype("uint32")
    assert merged["RNA/counts"].chunks == CHUNKS
    assert merged["cellData/I"][:].tolist() == [True] * 25
    assert not shared_none(scarf_warnings)
    assert not [m for m in scarf_warnings if "very low" in m]


def test_few_shared_features_still_warn(tmp_path, open_datasets, scarf_warnings):
    shared = ["g0"]
    datasets = [
        make_dataset("a", 6, seed=1, RNA=shared + [f"a{i}" for i in range(10)]),
        make_dataset("b", 6, seed=2, RNA=shared + [f"b{i}" for i in range(10)]),
    ]
    stores = open_datasets(datasets)
    path = tmp_path / "merged.zarr"

    merge_assays(path, stores, datasets, "RNA")

    ids = shared + [f"a{i}" for i in range(10)] + [f"b{i}" for i in range(10)]
    assert_merged_assay(
        path, datasets, "RNA", merged_ids=ids, merged_names=[f"{i} name" for i in ids]
    )
    assert [m for m in scarf_warnings if "very low" in m]
    assert not shared_none(scarf_warnings)


def test_one_assay_merges_without_a_warning(tmp_path, open_datasets, scarf_warnings):
    datasets = [make_dataset("a", 12, seed=1, RNA=["g1", "g2", "g3"])]
    stores = open_datasets(datasets)
    path = tmp_path / "merged.zarr"

    merge_assays(path, stores, datasets, "RNA")

    ids = ["g1", "g2", "g3"]
    assert_merged_assay(
        path, datasets, "RNA", merged_ids=ids, merged_names=[f"{i} name" for i in ids]
    )
    assert not shared_none(scarf_warnings)
