"""Merging assays whose features overlap fully, partly or not at all.

The merged assay holds the union of the feature ids in the order in which the
inputs list them. Each test writes down that order and builds the expected
counts of every merged cell by hand from the matrices that went in. The last
part covers inputs in which a feature id repeats.
"""

import numpy as np
import pytest
import scipy.sparse as sp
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
    """Returns the hand-built counts of each merged cell, by merged cell id.

    The ids of a dataset say which merged feature each of its columns goes to.
    Columns that go to the same merged feature add up.
    """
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
                row[column] += value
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


# Feature ids as a file holds them, and after each later occurrence of an id
# is renamed with a numbered suffix.
REPEATED_IDS = ["E1", "E2", "E1", "E3", "E1"]
RENAMED_IDS = ["E1", "E2", "E1-1", "E3", "E1-2"]
GENE_NAMES = ["Actb", "Gapdh", "Actb2", "Lyz2", "Actb3"]


def renamed(messages):
    return [m for m in messages if "renamed with a numbered suffix" in m]


def stored_ids(path, assay="RNA"):
    return zarr.open(str(path), mode="r")[f"{assay}/featureData/ids"][:].tolist()


@pytest.fixture
def open_older_store(write_store, load_datastore):
    """Returns a function that writes a store as 0.32.5 imported it and opens it.

    0.32.5 stored the feature ids of a file as they were. The ids of the
    dataset say where each column is expected in the merged assay, and
    `ids_in_store` are written into `featureData/ids` with zarr.
    """

    def _open(dataset, ids_in_store, assay="RNA", **kwargs):
        name, cell_ids, tables = dataset
        path = write_store(f"{name}.zarr", cell_ids, tables)
        features = zarr.open(str(path), mode="r+")[f"{assay}/featureData"]
        features.create_array("ids", data=np.array(ids_in_store), overwrite=True)
        assert stored_ids(path, assay) == ids_in_store
        return load_datastore(path, **kwargs)

    return _open


@pytest.fixture
def import_dataset(tmp_path, load_datastore):
    """Returns a function that imports a dataset from a sparse matrix."""

    def _import(dataset, feature_ids, feature_names=None, assay="RNA"):
        name, cell_ids, tables = dataset
        path = tmp_path / f"{name}.zarr"
        scarf.SparseToZarr(
            sp.csr_matrix(tables[assay][0]),
            zarr_loc=str(path),
            cell_ids=cell_ids,
            feature_ids=feature_ids,
            feature_names=feature_names,
            assay_name=assay,
            chunk_size=CHUNKS,
        ).dump()
        return load_datastore(path)

    return _import


@pytest.mark.parametrize("first", ["older", "newer"])
def test_store_with_repeated_ids_lines_up_with_a_new_import_of_the_same_ids(
    tmp_path, open_older_store, import_dataset, scarf_warnings, first
):
    older = make_dataset("older", 12, seed=1, RNA=(RENAMED_IDS, GENE_NAMES))
    newer = make_dataset("newer", 7, seed=2, RNA=(RENAMED_IDS, GENE_NAMES))
    stores = {
        "older": open_older_store(older, REPEATED_IDS),
        "newer": import_dataset(newer, REPEATED_IDS, GENE_NAMES),
    }
    datasets = [older, newer] if first == "older" else [newer, older]
    path = tmp_path / "merged.zarr"

    merge_assays(path, [stores[name] for name, _, _ in datasets], datasets, "RNA")

    assert_merged_assay(
        path, datasets, "RNA", merged_ids=RENAMED_IDS, merged_names=GENE_NAMES
    )
    # The two inputs hold different ids for the same features.
    assert stored_ids(tmp_path / "older.zarr") == REPEATED_IDS
    assert stored_ids(tmp_path / "newer.zarr") == RENAMED_IDS
    at_merge = [m for m in renamed(scarf_warnings) if "RNA assay of older" in m]
    assert len(at_merge) == 1
    assert not [m for m in renamed(scarf_warnings) if "RNA assay of newer" in m]


def test_repeated_ids_that_are_also_the_names_line_up(
    tmp_path, open_older_store, import_dataset
):
    """Without a names column the ids are the names, and only ids are renamed."""
    symbols = ["Actb", "Gapdh", "Actb", "Lyz2"]
    unique = ["Actb", "Gapdh", "Actb-1", "Lyz2"]
    older = make_dataset("older", 12, seed=1, RNA=(unique, symbols))
    newer = make_dataset("newer", 7, seed=2, RNA=(unique, symbols))
    stores = [open_older_store(older, symbols), import_dataset(newer, symbols)]
    path = tmp_path / "merged.zarr"

    merge_assays(path, stores, [older, newer], "RNA")

    assert_merged_assay(
        path, [older, newer], "RNA", merged_ids=unique, merged_names=symbols
    )


def test_repeated_ids_merge_with_other_feature_sets(
    tmp_path, open_older_store, open_datasets
):
    older = make_dataset("older", 12, seed=1, RNA=(RENAMED_IDS, GENE_NAMES))
    other = make_dataset("other", 7, seed=2, RNA=["E3", "E9", "E1", "E1-1"])
    stores = [open_older_store(older, REPEATED_IDS), *open_datasets([other])]
    path = tmp_path / "merged.zarr"

    merge_assays(path, stores, [older, other], "RNA")

    assert_merged_assay(
        path,
        [older, other],
        "RNA",
        merged_ids=[*RENAMED_IDS, "E9"],
        merged_names=[*GENE_NAMES, "E9 name"],
    )


def test_two_stores_with_repeated_ids_merge(tmp_path, open_older_store):
    first = make_dataset("first", 12, seed=1, RNA=(RENAMED_IDS, GENE_NAMES))
    second = make_dataset("second", 7, seed=2, RNA=["E2", "E1", "E2-1", "E1-1", "E2-2"])
    stores = [
        open_older_store(first, REPEATED_IDS),
        open_older_store(second, ["E2", "E1", "E2", "E1", "E2"]),
    ]
    path = tmp_path / "merged.zarr"

    merge_assays(path, stores, [first, second], "RNA")

    assert_merged_assay(
        path,
        [first, second],
        "RNA",
        merged_ids=[*RENAMED_IDS, "E2-1", "E2-2"],
        merged_names=[*GENE_NAMES, "E2-1 name", "E2-2 name"],
    )


def test_dataset_without_the_assay_merges_with_repeated_ids(
    tmp_path, open_older_store, open_datasets
):
    """The zeros that stand in for a missing assay take its feature table."""
    genes = ["ENSG1", "ENSG2", "ENSG3", "ENSG4"]
    antibodies = (["CD3", "CD4", "CD3-1"], ["CD3", "CD4", "CD3 clone 2"])
    with_adt = make_dataset("a", 12, seed=1, RNA=genes, ADT=antibodies)
    without_adt = make_dataset("b", 7, seed=4, RNA=genes)
    stores = [
        open_older_store(
            with_adt, ["CD3", "CD4", "CD3"], assay="ADT", default_assay="RNA"
        ),
        *open_datasets([without_adt]),
    ]
    path = tmp_path / "merged.zarr"

    scarf.merge.DatasetMerge(
        datasets=stores, zarr_path=str(path), names=["a", "b"], chunk_size=CHUNKS
    ).dump(nthreads=1)

    datasets = [with_adt, without_adt]
    assert_merged_assay(
        path, datasets, "ADT", merged_ids=antibodies[0], merged_names=antibodies[1]
    )
    assert_merged_assay(
        path,
        datasets,
        "RNA",
        merged_ids=genes,
        merged_names=[f"{g} name" for g in genes],
    )


def test_merge_by_name_adds_up_features_with_the_same_name(tmp_path, open_datasets):
    """Pins 0.32.5: when an input has ids equal to names, features merge by name.

    The second input has ids that are its names. The merge then matches every
    feature by name, and the two `Actb` features of the first input add up.
    """
    by_id = make_dataset(
        "by_id", 12, seed=1, RNA=(["E1", "E2", "E3"], ["Actb", "Gapdh", "Actb"])
    )
    by_name = make_dataset(
        "by_name", 7, seed=2, RNA=(["Actb", "Gapdh", "Lyz2"], ["Actb", "Gapdh", "Lyz2"])
    )
    stores = open_datasets([by_id, by_name])
    path = tmp_path / "merged.zarr"

    merge_assays(path, stores, [by_id, by_name], "RNA")

    # Each column of the first input goes to the merged feature of its name.
    by_id[2]["RNA"] = (by_id[2]["RNA"][0], ["Actb", "Gapdh", "Actb"], None)
    names = ["Actb", "Gapdh", "Lyz2"]
    assert_merged_assay(
        path, [by_id, by_name], "RNA", merged_ids=names, merged_names=names
    )


def test_merge_by_name_when_the_only_shared_name_repeats(
    tmp_path, open_datasets, scarf_warnings
):
    """0.32.5 found no overlap here, because it compared the numbered names."""
    by_id = make_dataset("by_id", 12, seed=1, RNA=(["E1", "E2"], ["Actb", "Actb"]))
    by_name = make_dataset(
        "by_name", 7, seed=2, RNA=(["Actb", "Lyz2"], ["Actb", "Lyz2"])
    )
    stores = open_datasets([by_id, by_name])
    path = tmp_path / "merged.zarr"

    merge_assays(path, stores, [by_id, by_name], "RNA")

    by_id[2]["RNA"] = (by_id[2]["RNA"][0], ["Actb", "Actb"], None)
    names = ["Actb", "Lyz2"]
    assert_merged_assay(
        path, [by_id, by_name], "RNA", merged_ids=names, merged_names=names
    )
    assert not shared_none(scarf_warnings)


def test_merge_by_name_adds_up_features_whose_id_repeats(
    tmp_path, open_older_store, open_datasets
):
    symbols = ["Actb", "Gapdh", "Actb", "Lyz2"]
    older = make_dataset("older", 12, seed=1, RNA=(symbols, symbols))
    by_name = make_dataset(
        "by_name", 7, seed=2, RNA=(["Actb", "Gapdh", "Cd3e"], ["Actb", "Gapdh", "Cd3e"])
    )
    older_for_store = (
        older[0],
        older[1],
        {"RNA": (older[2]["RNA"][0], ["f0", "f1", "f2", "f3"], symbols)},
    )
    stores = [open_older_store(older_for_store, symbols), *open_datasets([by_name])]
    path = tmp_path / "merged.zarr"

    merge_assays(path, stores, [older, by_name], "RNA")

    names = ["Actb", "Gapdh", "Lyz2", "Cd3e"]
    assert_merged_assay(
        path, [older, by_name], "RNA", merged_ids=names, merged_names=names
    )


def test_repeated_ids_beside_an_empty_id_are_refused_at_merge(
    tmp_path, open_older_store, open_datasets, scarf_warnings
):
    older = make_dataset("older", 12, seed=1, RNA=["f0", "f1", "f2", "f3"])
    other = make_dataset("other", 7, seed=2, RNA=["E1", "E2"])
    stores = [open_older_store(older, ["E1", "", "E1", "E2"]), *open_datasets([other])]

    with pytest.raises(
        ValueError, match="Feature ids of the RNA assay of older repeat and could not"
    ):
        scarf.AssayMerge(
            zarr_path=str(tmp_path / "merged.zarr"),
            assays=[ds.RNA for ds in stores],
            names=["older", "other"],
            merge_assay_name="RNA",
        )

    assert [m for m in scarf_warnings if "row 2 is missing or blank" in m]
    assert not (tmp_path / "merged.zarr").exists()


def test_empty_id_among_unique_ids_merges_as_before(
    tmp_path, open_older_store, open_datasets
):
    older = make_dataset("older", 12, seed=1, RNA=["E1", "", "E2"])
    other = make_dataset("other", 7, seed=2, RNA=["E2", "E1"])
    stores = [open_older_store(older, ["E1", "", "E2"]), *open_datasets([other])]
    path = tmp_path / "merged.zarr"

    merge_assays(path, stores, [older, other], "RNA")

    assert_merged_assay(
        path,
        [older, other],
        "RNA",
        merged_ids=["E1", "", "E2"],
        merged_names=["E1 name", " name", "E2 name"],
    )


NUMBERED_PANELS = {
    "same panel": (
        ["Hashtag_1", "Hashtag_2", "Hashtag_3"],
        ["Hashtag_1", "Hashtag_2", "Hashtag_3"],
    ),
    "panels that share no hashtag": (
        ["Hashtag_1", "Hashtag_2", "Hashtag_3"],
        ["Hashtag_4", "Hashtag_5"],
    ),
    # 0.32.5 refused numbering that does not start at 0 or 1.
    "numbering from 2": (["Hashtag_2", "Hashtag_3"], ["Hashtag_3", "Hashtag_4"]),
    "numbering from 0 and from 1": (["Tag_0", "Tag_1"], ["Tag_1", "Tag_2"]),
    "a name with and without a number": (["CD3", "CD3_1"], ["CD3_1", "CD4"]),
}


@pytest.mark.parametrize("panels", NUMBERED_PANELS.values(), ids=NUMBERED_PANELS)
def test_merge_by_name_keeps_numbered_names_apart(tmp_path, open_datasets, panels):
    """Names that differ only in a number at their end are different features.

    Both inputs give their features the same id and name, so the merge matches
    features by name. 0.32.5 read a name that ends in `_<number>` as a
    numbered copy of the name before it and added the counts of `Hashtag_1`,
    `Hashtag_2` and `Hashtag_3` up into one feature, `Hashtag`.
    """
    first_panel, second_panel = panels
    first = make_dataset("first", 9, seed=1, HTO=(first_panel, first_panel))
    second = make_dataset("second", 6, seed=2, HTO=(second_panel, second_panel))
    stores = open_datasets([first, second], default_assay="HTO")
    path = tmp_path / "merged.zarr"

    merge_assays(path, stores, [first, second], "HTO")

    merged = list(dict.fromkeys(first_panel + second_panel))
    assert_merged_assay(
        path, [first, second], "HTO", merged_ids=merged, merged_names=merged
    )


def test_merge_by_name_adds_up_a_repeated_name_beside_its_numbered_names(
    tmp_path, open_datasets
):
    """Features with one name add up, and a numbered name of it stays apart.

    The first input has two features named `Tag` and one named `Tag_1`. The
    two `Tag` features add up into the merged `Tag`, as on 0.32.5, and `Tag_1`
    is a feature of its own.
    """
    by_id = make_dataset(
        "by_id", 8, seed=3, HTO=(["t1", "t2", "t3"], ["Tag", "Tag", "Tag_1"])
    )
    by_name = make_dataset(
        "by_name", 5, seed=4, HTO=(["Tag", "Tag_1"], ["Tag", "Tag_1"])
    )
    stores = open_datasets([by_id, by_name], default_assay="HTO")
    path = tmp_path / "merged.zarr"

    merge_assays(path, stores, [by_id, by_name], "HTO")

    # Each column of the first input goes to the merged feature of its name.
    by_id[2]["HTO"] = (by_id[2]["HTO"][0], ["Tag", "Tag", "Tag_1"], None)
    names = ["Tag", "Tag_1"]
    assert_merged_assay(
        path, [by_id, by_name], "HTO", merged_ids=names, merged_names=names
    )


def test_keys_of_repeated_names_skip_names_the_assay_uses():
    """The second and later features of a name get the next free `_<n>` key."""
    from types import SimpleNamespace

    merge = SimpleNamespace(featNames=[["A", "A", "A_1", "A", "B", "A"]])

    (keys,) = scarf.AssayMerge.update_feat_ids(merge)

    assert list(keys) == ["A", "A_2", "A_1", "A_3", "B", "A_4"]


def test_keys_of_a_name_repeated_many_times_take_linear_time():
    """20,000 features with one name took 34 s when each search started at `_1`."""
    import time
    from types import SimpleNamespace

    merge = SimpleNamespace(featNames=[["NA"] * 20_000])

    start = time.perf_counter()
    (keys,) = scarf.AssayMerge.update_feat_ids(merge)
    seconds = time.perf_counter() - start

    assert len(keys) == 20_000
    assert list(keys)[:3] == ["NA", "NA_1", "NA_2"]
    assert seconds < 5


@pytest.mark.parametrize(
    "second", [("a", "b"), ("a", "b", "x"), ("b", "a", "c")], ids=lambda x: "-".join(x)
)
def test_other_cells_are_not_merged_into_an_existing_file(
    tmp_path, open_datasets, second
):
    panels = {"RNA": ["g1", "g2"], "ADT": ["p1", "p2"]}
    datasets = {
        name: make_dataset(name, 6, seed, **panels) for seed, name in enumerate("abcx")
    }
    stores = dict(zip(datasets, open_datasets(datasets.values(), default_assay="RNA")))
    path = tmp_path / "merged.zarr"

    def merge(names, assay):
        merge_assays(
            path, [stores[n] for n in names], [datasets[n] for n in names], assay
        )

    merge("abc", "RNA")
    before = {p: p.read_bytes() for p in path.rglob("*") if p.is_file()}

    # Two datasets have another number of cells, the others have other cells or
    # the same ones in another order.
    with pytest.raises(
        ValueError, match=r"merged\.zarr` exists and holds other cells, .* another name"
    ):
        merge(second, "ADT")

    assert {p: p.read_bytes() for p in path.rglob("*") if p.is_file()} == before
    merge("abc", "ADT")
    assert zarr.open(str(path), mode="r")["ADT/counts"].shape == (18, 2)


@pytest.mark.parametrize("workspace", [None, "ws"])
def test_an_existing_assay_is_replaced_only_when_asked(
    tmp_path, open_datasets, workspace
):
    datasets = [make_dataset(name, 6, 1, RNA=["g1", "g2"]) for name in "ab"]
    stores = open_datasets(datasets)
    path = tmp_path / "merged.zarr"

    def merge(**kwargs):
        scarf.AssayMerge(
            zarr_path=str(path),
            assays=[ds.RNA for ds in stores],
            names=["a", "b"],
            merge_assay_name="RNA",
            chunk_size=CHUNKS,
            out_workspace=workspace,
            **kwargs,
        ).dump(nthreads=1)

    def counts():
        location = "RNA/counts" if workspace is None else "matrices/RNA/counts"
        return zarr.open(str(path), mode="r")[location][:]

    merge()
    first = counts()
    assert first.sum() > 0
    # Other counts in the same cells
    for ds in stores:
        ds.RNA._counts[:] = ds.RNA._counts[:] * 10

    with pytest.raises(ValueError, match="already contains RNA assay"):
        merge()
    np.testing.assert_array_equal(counts(), first)

    merge(overwrite=True)
    np.testing.assert_array_equal(counts(), first * 10)


def test_the_order_of_a_join_of_polars_does_not_matter(
    tmp_path, open_datasets, monkeypatch
):
    """Polars does not promise the order of the rows that a join returns."""
    import polars as pl

    join = pl.DataFrame.join
    monkeypatch.setattr(
        pl.DataFrame, "join", lambda *args, **kwargs: join(*args, **kwargs).reverse()
    )
    datasets = [
        make_dataset("a", 12, seed=1, RNA=["g3", "g1", "g2"]),
        make_dataset("b", 7, seed=2, RNA=["g2", "g4", "g3"]),
    ]
    stores = open_datasets(datasets, assay_types={"RNA": "RNA"})
    path = tmp_path / "merged.zarr"

    merge_assays(path, stores, datasets, "RNA")

    ids = ["g3", "g1", "g2", "g4"]
    assert_merged_assay(path, datasets, "RNA", ids, [f"{x} name" for x in ids])
