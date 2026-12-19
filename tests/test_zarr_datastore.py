"""A DataStore on Zarr 3: members named by ids, the hierarchy it prints, the
root group of its assays, the file of its ANN index, its metadata columns, the
names that callers give and stores that are open twice."""

import shutil
from pathlib import Path

import numpy as np
import pytest
import zarr

import scarf
from scarf.assay import ADTassay, Assay, ATACassay, RNAassay
from scarf.metadata import MetaData
from scarf.stored_results import digest
from scarf.utils import load_zarr, logger, member_names
from scarf.writers import create_zarr_obj_array

N_CELLS = 40
GENES = [f"G{i}" for i in range(12)]


def make_counts(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.poisson(3.0, size=(N_CELLS, len(GENES))).astype(np.uint32)
    # Three groups of cells, each with genes of its own
    for group in range(3):
        x[group::3, group * 4 : group * 4 + 4] += 20
    return x


@pytest.fixture
def store(write_store):
    return write_store(
        "s.zarr",
        [f"cell{i}" for i in range(N_CELLS)],
        {"RNA": (make_counts(), GENES, GENES)},
    )


@pytest.fixture
def messages():
    """Collects the text of every record that Scarf logs at INFO or above."""
    found = []
    sink = logger.add(lambda m: found.append(m.record["message"]), level="INFO")
    yield found
    logger.remove(sink)


def test_markers_of_a_group_are_found_by_any_kind_of_id(store, load_datastore):
    ds = load_datastore(store)
    ds.cells.insert("group", np.arange(N_CELLS) % 3)

    ds.run_marker_search(group_key="group", cell_key="I", gene_batch_size=4)

    stored = load_zarr(str(store), "r")["RNA/markers/I__group"]
    assert member_names(stored) == ["0", "1", "2"]
    by_int = ds.get_markers(
        group_key="group", group_id=1, min_score=-1, min_frac_exp=-1
    )
    by_numpy = ds.get_markers(
        group_key="group", group_id=np.int64(1), min_score=-1, min_frac_exp=-1
    )
    by_text = ds.get_markers(
        group_key="group", group_id="1", min_score=-1, min_frac_exp=-1
    )
    assert len(by_int) == len(GENES)
    # The genes that group 1 holds more of rank first
    assert set(by_int["feature_name"][:4]) == {"G4", "G5", "G6", "G7"}
    for other in (by_numpy, by_text):
        np.testing.assert_array_equal(other["feature_name"], by_int["feature_name"])
        np.testing.assert_array_equal(other["score"], by_int["score"])
    assert set(
        ds.get_markers(group_key="group", min_score=-1, min_frac_exp=-1)["group_id"]
    ) == {0, 1, 2}


def test_zarr_tree_lists_groups_and_arrays_by_name(store, load_datastore, capsys):
    ds = load_datastore(store)
    capsys.readouterr()

    ds.show_zarr_tree(depth=2)

    assert capsys.readouterr().out.splitlines() == [
        "/",
        "  RNA",
        "    counts (40, 12) uint32",
        "    featureData",
        "  cellData",
        "    I (40,) bool",
        # Counts per cell are stored as floats.
        "    RNA_nCounts (40,) float64",
        "    RNA_nFeatures (40,) float64",
        # The longest id, cell39, has 6 characters.
        "    ids (40,) <U6",
        "    names (40,) <U6",
    ]


def test_zarr_tree_starts_where_asked_and_prints_nothing_below_depth_zero(
    store, load_datastore, capsys
):
    ds = load_datastore(store)
    capsys.readouterr()

    ds.show_zarr_tree(start="RNA/featureData", depth=1)
    ds.show_zarr_tree(depth=0)

    assert capsys.readouterr().out.splitlines() == [
        "RNA/featureData",
        "  I (12,) bool",
        "  dropOuts (12,) int64",
        "  ids (12,) <U3",
        "  nCells (12,) int64",
        "  names (12,) <U3",
        "/",
    ]


def test_assays_reach_the_root_group_of_their_store(store, load_datastore):
    ds = load_datastore(store)

    assert ds.RNA.root.path == ""
    assert member_names(ds.RNA.root) == member_names(ds.z)
    assert ds.RNA.z.path == "RNA"


def test_ann_index_is_saved_in_the_store_and_used_again(
    store, load_datastore, messages
):
    ds = load_datastore(store)
    ds.make_graph(feat_key="I", k=5, dims=4, n_centroids=6)
    ann_loc = ds.z["RNA/normed__I__I/reduction__pca__4__I"].attrs["latest_ann"]
    index_file = store / ann_loc / "ann_idx"
    assert index_file.is_file()
    messages.clear()

    load_datastore(store).make_graph(feat_key="I", k=5, dims=4, n_centroids=6)

    assert "Using existing ANN index" in messages
    assert not any("could not be found" in m for m in messages)


def test_the_arrays_of_a_graph_have_the_chunks_that_0_36_0_gave_them(
    store, load_datastore
):
    ds = load_datastore(store)

    ds.make_graph(feat_key="I", k=5, dims=4, n_centroids=6)

    normed = "RNA/normed__I__I"
    reduction = f"{normed}/reduction__pca__4__I"
    knn = f"{reduction}/ann__l2__50__50__48__4466/knn__5"
    # Read from the store that 0.36.0 makes of the same counts. More features
    # than cells in a chunk tell a size for each axis from one for the first.
    assert {
        name: (ds.z[name].shape, ds.z[name].chunks)
        for name in (
            f"{normed}/data",
            f"{normed}/mu",
            f"{reduction}/reduction",
            f"{reduction}/kmeans__6__4466/cluster_centers",
            f"{reduction}/kmeans__6__4466/cluster_labels",
            f"{knn}/indices",
            f"{knn}/graph__1.0__1.5/edges",
            f"{knn}/graph__1.0__1.5/weights",
        )
    } == {
        f"{normed}/data": ((40, 12), (5, 5)),
        f"{normed}/mu": ((12,), (100000,)),
        f"{reduction}/reduction": ((12, 4), (5, 5)),
        f"{reduction}/kmeans__6__4466/cluster_centers": ((5, 4), (1000, 1000)),
        f"{reduction}/kmeans__6__4466/cluster_labels": ((40,), (100000,)),
        f"{knn}/indices": ((40, 5), (5, 5)),
        f"{knn}/graph__1.0__1.5/edges": ((200, 2), (25, 2)),
        f"{knn}/graph__1.0__1.5/weights": ((200,), (25,)),
    }


def test_ann_index_of_a_store_in_memory_is_not_saved(load_datastore, messages):
    root = load_zarr(zarr.storage.MemoryStore(), "w")
    ids = np.array([f"cell{i}" for i in range(N_CELLS)])
    scarf.writers.create_cell_data(root, None, ids, ids)
    counts = scarf.writers.create_zarr_count_assay(
        root, "RNA", None, (5, 4), N_CELLS, GENES, GENES
    )
    counts[:] = make_counts()
    ds = scarf.DataStore(
        root.store, nthreads=1, min_features_per_cell=0, min_cells_per_feature=0
    )

    ds.make_graph(feat_key="I", k=5, dims=4, n_centroids=6)

    assert any("No custom `ann_index_saver` provided" in m for m in messages)


# Metadata columns


def test_a_column_of_a_later_location_takes_the_place_of_one_before(store):
    root = load_zarr(str(store), "r+")
    cells = MetaData(root["cellData"])
    first = root.create_group("first")
    second = root.create_group("second")
    create_zarr_obj_array(first, "score", np.ones(N_CELLS), np.float64)
    create_zarr_obj_array(first, "kept", np.full(N_CELLS, 2.0), np.float64)
    create_zarr_obj_array(second, "score", np.full(N_CELLS, 3.0), np.float64)
    cells.mount_location(first, "first")
    # A primary column of the name that the mounted column has
    cells.insert("first_score", np.zeros(N_CELLS), overwrite=True)

    # The mounted column hides it.
    assert cells.fetch_all("first_score").tolist() == [1.0] * N_CELLS
    cells.mount_location(second, "second")
    assert cells.fetch_all("second_score").tolist() == [3.0] * N_CELLS
    assert cells.fetch_all("first_kept").tolist() == [2.0] * N_CELLS
    assert set(cells.columns) >= {"first_score", "first_kept", "second_score"}
    for column in cells.columns:
        assert cells._get_loc(column) == cells._column_map()[column], column
    cells.unmount_location("first")
    assert cells.fetch_all("first_score").tolist() == [0.0] * N_CELLS
    with pytest.raises(KeyError, match="first_kept does not exist"):
        cells.fetch_all("first_kept")


def test_a_column_written_through_another_table_is_seen_at_once(store):
    root = load_zarr(str(store), "r+")
    cells = MetaData(root["cellData"])
    other = MetaData(load_zarr(str(store), "r+")["cellData"])
    assert "label" not in cells.columns

    other.insert("label", np.array(["a"] * N_CELLS))

    assert "label" in cells.columns
    assert cells.fetch_all("label").tolist() == ["a"] * N_CELLS
    with pytest.raises(ValueError, match="label already exists"):
        cells.insert("label", np.array(["b"] * N_CELLS))
    other.drop("label")
    with pytest.raises(KeyError):
        cells.fetch_all("label")


# Paths that write or read the store in other ways


def test_markers_from_prenormed_values_equal_those_from_the_counts(
    store, load_datastore
):
    ds = load_datastore(store)
    ds.cells.insert("group", np.arange(N_CELLS) % 3)
    ds.run_marker_search(group_key="group", cell_key="I", gene_batch_size=4)
    from_counts = ds.get_markers(group_key="group", min_score=-1, min_frac_exp=-1)

    ds.RNA.save_normed_for_query(feat_key=None, batch_size=5)
    ds.run_marker_search(
        group_key="group", cell_key="I", gene_batch_size=4, use_prenormed=True
    )
    from_prenormed = ds.get_markers(group_key="group", min_score=-1, min_frac_exp=-1)

    # One array of values per feature, named by its index
    assert member_names(ds.RNA.z["prenormed"]) == sorted(str(i) for i in range(12))
    for column in ("group_id", "feature_name"):
        np.testing.assert_array_equal(from_prenormed[column], from_counts[column])
    np.testing.assert_allclose(
        from_prenormed["score"].astype(float), from_counts["score"].astype(float)
    )


def test_the_default_assay_is_kept_for_the_next_opening(write_store, load_datastore):
    x = make_counts()
    path = write_store(
        "two.zarr",
        [f"cell{i}" for i in range(N_CELLS)],
        {"RNA": (x, GENES, GENES), "ADT": (x[:, :4], GENES[:4], GENES[:4])},
    )
    ds = load_datastore(path, default_assay="RNA", assay_types={"ADT": "ADT"})

    ds.set_default_assay("ADT")

    assert load_zarr(str(path), "r").attrs["defaultAssay"] == "ADT"
    assert load_datastore(path)._defaultAssay == "ADT"


@pytest.fixture
def rna_store_with_adt(write_store, load_datastore):
    """Returns a prepared store whose default assay is RNA.

    Five cells have 4 of the 12 proteins, and the others have all.
    """
    rna = make_counts() + 1
    adt = make_counts(1) + 1
    adt[:5, 4:] = 0
    proteins = [f"P{i}" for i in range(len(GENES))]
    path = write_store(
        "two.zarr",
        [f"cell{i}" for i in range(N_CELLS)],
        {"RNA": (rna, GENES, GENES), "ADT": (adt, proteins, proteins)},
    )
    load_datastore(path, default_assay="RNA")
    return path


@pytest.mark.parametrize("assay", ["RNA", "ADT"])
def test_a_read_only_store_takes_a_default_assay_for_the_session(
    rna_store_with_adt, load_datastore, messages, assay
):
    files = stored_files(rna_store_with_adt)

    ds = load_datastore(rna_store_with_adt, zarr_mode="r", default_assay=assay)

    assert ds._get_assay(None) is getattr(ds, assay)
    assert stored_files(rna_store_with_adt) == files
    assert not any("changed" in m for m in messages)
    # The next session has the stored default again
    assert load_datastore(rna_store_with_adt, zarr_mode="r")._defaultAssay == "RNA"


def test_a_read_only_store_refuses_an_unknown_default_assay(
    rna_store_with_adt, load_datastore
):
    files = stored_files(rna_store_with_adt)

    with pytest.raises(ValueError, match="default assay name: HTO was not found"):
        load_datastore(rna_store_with_adt, zarr_mode="r", default_assay="HTO")

    assert stored_files(rna_store_with_adt) == files


def test_a_default_assay_is_stored_when_the_store_can_be_written(
    rna_store_with_adt, load_datastore, messages
):
    ds = load_datastore(rna_store_with_adt, default_assay="ADT")

    assert ds._defaultAssay == "ADT"
    assert "Default assay changed from RNA to ADT" in messages
    assert load_zarr(str(rna_store_with_adt), "r").attrs["defaultAssay"] == "ADT"


def test_a_read_only_store_keeps_cells_with_few_features_of_the_default_assay(
    rna_store_with_adt, messages
):
    files = stored_files(rna_store_with_adt)

    ds = scarf.DataStore(
        str(rna_store_with_adt), zarr_mode="r", default_assay="ADT", nthreads=1
    )

    assert ds.cells.fetch_all("I").all()
    assert stored_files(rna_store_with_adt) == files
    (message,) = [m for m in messages if "stay selected" in m]
    assert message.startswith("5 of the selected cells have at most 10 features of ADT")

    # A session that can write takes them out of the selection
    messages.clear()
    ds = scarf.DataStore(str(rna_store_with_adt), default_assay="ADT", nthreads=1)
    assert ds.cells.fetch_all("I").tolist() == [False] * 5 + [True] * (N_CELLS - 5)
    assert not any("stay selected" in m for m in messages)


def test_the_default_assay_of_a_read_only_store_is_set_for_the_session(
    rna_store_with_adt, load_datastore
):
    files = stored_files(rna_store_with_adt)
    ds = load_datastore(rna_store_with_adt, zarr_mode="r")

    ds.set_default_assay("ADT")

    assert ds._get_assay(None) is ds.ADT
    assert stored_files(rna_store_with_adt) == files


def test_the_graph_of_the_session_s_default_assay_is_used(
    rna_store_with_adt, load_datastore
):
    ds = load_datastore(rna_store_with_adt)
    for assay in ("RNA", "ADT"):
        ds.make_graph(from_assay=assay, feat_key="I", k=5, dims=4, n_centroids=6)
    # Only ADT has the clusters, so the graph of RNA cannot be scored with them
    ds.cells.insert("ADT_group", np.arange(N_CELLS) % 3)
    files = stored_files(rna_store_with_adt)

    ds = load_datastore(rna_store_with_adt, zarr_mode="r", default_assay="ADT")

    assert ds._get_latest_knn_loc().startswith("ADT/")
    # The scores come from cells that NumPy's global generator draws
    np.random.seed(0)
    scores = ds.metric_silhouette(res_label="group")
    np.random.seed(0)
    expected = ds.metric_silhouette(res_label="group", from_assay="ADT")
    np.testing.assert_array_equal(scores, expected)
    assert stored_files(rna_store_with_adt) == files


@pytest.mark.parametrize(
    "assay, given, expected",
    [
        ("ADT", "RNA", RNAassay),
        ("ADT", "ATAC", ATACassay),
        ("RNA", "ADT", ADTassay),
        ("RNA", "Assay", Assay),
    ],
)
def test_a_read_only_store_takes_assay_types_for_the_session(
    rna_store_with_adt, load_datastore, tmp_path, assay, given, expected
):
    written = Path(shutil.copytree(rna_store_with_adt, tmp_path / "written.zarr"))
    files = stored_files(rna_store_with_adt)

    ds = load_datastore(rna_store_with_adt, zarr_mode="r", assay_types={assay: given})

    # The values are those of a store that keeps the type
    assert type(getattr(ds, assay)) is expected
    writer = load_datastore(written, assay_types={assay: given})
    assert load_zarr(str(written), "r").attrs["assayTypes"][assay] == given
    np.testing.assert_array_equal(
        getattr(ds, assay).normed().compute(), getattr(writer, assay).normed().compute()
    )
    assert stored_files(rna_store_with_adt) == files
    # The next session has the stored type again
    again = getattr(load_datastore(rna_store_with_adt, zarr_mode="r"), assay)
    assert type(again) is {"RNA": RNAassay, "ADT": ADTassay}[assay]


@pytest.mark.parametrize("default_assay", [None, "RNA"])
def test_a_store_that_was_never_opened_is_opened_for_writing_first(
    store, load_datastore, default_assay
):
    files = stored_files(store)

    with pytest.raises(
        ValueError, match=r"nCells, nCounts, nFeatures of RNA .* with mode 'r\+'"
    ):
        load_datastore(store, zarr_mode="r", default_assay=default_assay)

    assert stored_files(store) == files
    load_datastore(store)
    ds = load_datastore(store, zarr_mode="r", default_assay=default_assay)
    np.testing.assert_array_equal(
        ds.cells.fetch_all("RNA_nCounts"), make_counts().sum(axis=1)
    )


def test_a_read_only_store_refuses_a_pattern_that_it_has_no_percentages_for(
    store, load_datastore
):
    load_datastore(store, mito_pattern="G1")
    files = stored_files(store)

    for arg_name, column in (
        ("mito_pattern", "RNA_percentMito"),
        ("ribo_pattern", "RNA_percentRibo"),
    ):
        with pytest.raises(
            ValueError, match=rf"{column} .*`{arg_name}` 'G2'.* with mode 'r\+'"
        ):
            load_datastore(store, zarr_mode="r", **{arg_name: "G2"})

    for settings in ({}, {"mito_pattern": "G1"}, {"mito_pattern": ""}):
        load_datastore(store, zarr_mode="r", **settings)
    assert stored_files(store) == files


def test_a_read_only_store_without_percentages_opens_without_them(
    store, load_datastore, messages
):
    load_datastore(store, mito_pattern="", ribo_pattern="")
    files = stored_files(store)
    messages.clear()

    ds = load_datastore(store, zarr_mode="r")

    assert "RNA_percentMito" not in ds.cells.columns
    assert [m.split(" ")[0] for m in messages] == ["RNA_percentMito", "RNA_percentRibo"]
    assert stored_files(store) == files


def test_umap_with_a_density_map_reads_the_stored_neighbours(store, load_datastore):
    ds = load_datastore(store)
    ds.make_graph(feat_key="I", k=5, dims=4, n_centroids=6)

    ds.run_umap(n_epochs=20, use_density_map=True, label="dens")

    layout = np.stack([ds.cells.fetch_all(f"RNA_dens{i}") for i in (1, 2)], axis=1)
    assert layout.shape == (N_CELLS, 2) and np.isfinite(layout).all()


def test_an_integrated_graph_records_its_cells_and_neighbours(
    write_store, load_datastore
):
    x = make_counts()
    path = write_store(
        "two.zarr",
        [f"cell{i}" for i in range(N_CELLS)],
        {"RNA": (x, GENES, GENES), "ADT": (x[:, :6], GENES[:6], GENES[:6])},
    )
    ds = load_datastore(path, default_assay="RNA", assay_types={"ADT": "ADT"})
    for assay in ("RNA", "ADT"):
        ds.make_graph(from_assay=assay, feat_key="I", k=5, dims=3, n_centroids=6)

    ds.integrate_assays(["RNA", "ADT"], label="both")

    stored = load_zarr(str(path), "r")[f"{ds._integratedGraphsLoc}/both"]
    attrs = dict(stored.attrs)
    assert attrs.pop("run")
    assert attrs == {
        "n_cells": N_CELLS,
        "n_neighbors": 5,
        "made_from": {"cells": digest(np.arange(N_CELLS))},
    }
    assert type(stored.attrs["n_cells"]) is int


def test_a_subset_of_a_workspace_takes_the_cell_data_of_that_workspace(tmp_path):
    x = make_counts()
    root = load_zarr(str(tmp_path / "ws.zarr"), "w")
    ids = np.array([f"cell{i}" for i in range(N_CELLS)])
    scarf.writers.create_cell_data(root, "first", ids, ids)
    counts = scarf.writers.create_zarr_count_assay(
        root, "RNA", "first", (5, 4), N_CELLS, GENES, GENES
    )
    counts[:] = x
    ds = scarf.DataStore(
        str(tmp_path / "ws.zarr"),
        workspace="first",
        nthreads=1,
        min_features_per_cell=0,
        min_cells_per_feature=0,
    )

    scarf.SubsetZarr(
        zarr_loc=str(tmp_path / "subset.zarr"),
        assays=[ds.RNA],
        cell_idx=np.array([0, 3, 7]),
        in_workspace="first",
        out_workspace="second",
    ).dump()

    subset = load_zarr(str(tmp_path / "subset.zarr"), "r")
    assert subset["second/cellData/ids"][:].tolist() == ["cell0", "cell3", "cell7"]
    np.testing.assert_array_equal(subset["matrices/RNA/counts"][:], x[[0, 3, 7]])


# Names that callers give


@pytest.fixture
def two_assays(write_store, load_datastore):
    """A store with a graph for each of two assays."""
    x = make_counts()
    path = write_store(
        "two.zarr",
        [f"cell{i}" for i in range(N_CELLS)],
        {"RNA": (x, GENES, GENES), "ADT": (x[:, :6], GENES[:6], GENES[:6])},
    )
    ds = load_datastore(path, default_assay="RNA", assay_types={"ADT": "ADT"})
    ds.RNA.feats.insert("I__chosen", np.ones(len(GENES), dtype=bool))
    for assay, feat_key in (("ADT", "I"), ("RNA", "chosen")):
        ds.make_graph(from_assay=assay, feat_key=feat_key, k=5, dims=3, n_centroids=6)
    return ds


def stored_files(folder):
    return {p: p.read_bytes() for p in Path(folder).rglob("*") if p.is_file()}


@pytest.mark.parametrize("name", ["", "/", "\\", "//"])
def test_a_column_name_that_names_the_whole_table_touches_nothing(
    store, load_datastore, name
):
    ds = load_datastore(store)
    before = stored_files(store)
    values = np.arange(N_CELLS)

    for call in (
        lambda: ds.cells.drop(name),
        lambda: ds.cells.fetch_all(name),
        lambda: ds.cells.get_dtype(name),
        lambda: ds.cells.insert(name, values),
        lambda: ds.cells.insert(name, values, overwrite=True),
        lambda: ds.cells.reset_key(name),
        lambda: ds.RNA.feats.drop(name),
        lambda: ds.RNA.add_percent_feature("G1", name),
        lambda: ds.add_grouped_assay(group_key="I", assay_label=name),
    ):
        with pytest.raises(ValueError, match="must be a name, not"):
            call()

    assert stored_files(store) == before


def test_the_prefix_of_a_mounted_table_is_no_column(store):
    root = load_zarr(str(store), "r+")
    cells = MetaData(root["cellData"])
    first = root.create_group("first")
    create_zarr_obj_array(first, "score", np.ones(N_CELLS), np.float64)
    cells.mount_location(first, "first")

    for name in ("first_", "first_/", "first_\\"):
        with pytest.raises(KeyError, match="does not exist"):
            cells.drop(name)
        with pytest.raises(KeyError, match="does not exist"):
            cells.fetch_all(name)

    assert member_names(first) == ["score"]
    # The name is free for a column of the primary table.
    cells.insert("first_", np.arange(N_CELLS))
    assert cells.fetch_all("first_").tolist() == list(range(N_CELLS))


def test_an_integer_names_the_column_of_its_digits(store, load_datastore):
    ds = load_datastore(store)

    ds.cells.insert(1, np.arange(N_CELLS))
    ds.cells.insert(np.int64(2), np.arange(N_CELLS) + 1)
    ds.RNA.feats.insert(7, np.arange(len(GENES)))
    ds.RNA.add_percent_feature("G1$", 5)

    again = load_datastore(store)
    assert {"1", "2", "5"} <= set(again.cells.columns)
    assert again.cells.fetch_all("1").tolist() == list(range(N_CELLS))
    assert again.cells.fetch_all(1).tolist() == list(range(N_CELLS))
    assert again.cells.fetch_all(np.int64(2))[0] == 1
    assert again.RNA.feats.fetch_all("7").tolist() == list(range(len(GENES)))
    x = make_counts()
    np.testing.assert_allclose(
        again.cells.fetch_all("5"), 100 * x[:, 1] / x.sum(axis=1)
    )
    with pytest.raises(ValueError, match="1 already exists"):
        again.cells.insert(1, np.arange(N_CELLS))
    again.cells.drop(1)
    assert "1" not in again.cells.columns


def test_a_column_name_of_another_type_is_refused_by_name(store, load_datastore):
    ds = load_datastore(store)

    for name in (None, 1.5, True, ("a", "b")):
        with pytest.raises(TypeError, match="`column_name` must be text or an integer"):
            ds.cells.insert(name, np.arange(N_CELLS))
        with pytest.raises(TypeError, match="`column` must be text or an integer"):
            ds.cells.fetch_all(name)


def test_values_of_a_gene_come_from_the_prenormed_values(store, load_datastore):
    ds = load_datastore(store)
    x = make_counts()
    # The share of each cell's counts, times the size factor of the assay
    expected = 1000 * x[:, 3] / x.sum(axis=1)
    ds.RNA.save_normed_for_query(feat_key=None, batch_size=5)

    values = ds.get_cell_vals(from_assay="RNA", cell_key="I", k="G3")

    np.testing.assert_allclose(values, expected, rtol=1e-6)
    # The values are read, not computed again: changed ones come back changed.
    ds.RNA.z["prenormed/3"][:] = expected + 1
    np.testing.assert_allclose(
        ds.get_cell_vals(from_assay="RNA", cell_key="I", k="G3"), expected + 1
    )


def test_results_are_kept_under_integer_names(two_assays):
    ds = two_assays

    ds.integrate_assays(["RNA", "ADT"], label=7)
    ds.run_mapping(target_assay=ds.RNA, target_name=3, target_feat_key="self", save_k=2)
    n_cells, graph = ds.load_unified_graph("RNA", "I", "chosen", [3], 2, 0.1)

    assert member_names(ds.z["integratedGraphs"]) == ["7"]
    assert member_names(ds.RNA.z["projections"]) == ["3"]
    assert n_cells == [N_CELLS, N_CELLS]
    assert graph.shape == (2 * N_CELLS, 2 * N_CELLS)
    ds.run_unified_umap([3], feat_key="chosen", use_k=2, n_epochs=10, label=5)
    assert member_names(ds.RNA.z["projections"]) == ["3", "5"]
    assert ds.RNA.z["projections/5"].shape == (2 * N_CELLS, 2)
    ds.plot_unified_layout(layout_key=5, show_fig=False)


def test_a_label_that_names_all_results_removes_none(two_assays):
    ds = two_assays
    ds.integrate_assays(["RNA", "ADT"], label="both")
    ds.run_mapping(
        target_assay=ds.RNA, target_name="self", target_feat_key="self", save_k=2
    )

    with pytest.raises(ValueError, match="`label` must be a name, not ''"):
        ds.integrate_assays(["RNA", "ADT"], label="")
    with pytest.raises(ValueError, match="`target_name` must be a name, not '/'"):
        ds.run_mapping(
            target_assay=ds.RNA, target_name="/", target_feat_key="self", save_k=2
        )

    assert member_names(ds.z["integratedGraphs"]) == ["both"]
    assert member_names(ds.RNA.z["projections"]) == ["self"]


def test_a_workspace_without_a_name_is_refused(store, load_datastore):
    for name in ("", "/"):
        with pytest.raises(ValueError, match="`workspace` must be a name, not"):
            load_datastore(store, workspace=name)


def test_a_group_without_a_name_is_named_in_the_error(store, load_datastore):
    ds = load_datastore(store)
    ds.cells.insert("type", np.array(["", "a", "b"])[np.arange(N_CELLS) % 3])

    with pytest.raises(ValueError, match="14 of the 40 cells.*empty label.*'type'"):
        ds.run_marker_search(group_key="type", gene_batch_size=4)


# Stores that are open twice


def test_two_open_sessions_keep_what_the_other_records(store, load_datastore):
    first, second = load_datastore(store), load_datastore(store)

    second.make_graph(feat_key="I", k=5, dims=4, n_centroids=6)
    first.RNA.add_percent_feature("G1", "RNA_percentG1")
    second.RNA.feats.insert("module", np.arange(len(GENES)) % 4)
    second.add_grouped_assay(group_key="module", assay_label="Modules")
    load_datastore(store, assay_types={"Modules": "RNA"})
    first.set_default_assay("RNA")

    third = load_datastore(store)
    assert third.load_graph(symmetric=False, upper_only=False).shape == (40, 40)
    assert "RNA_percentG1" in third.RNA.attrs["percentFeatures"]
    assert type(third.Modules).__name__ == "RNAassay"


def test_relabelled_cells_of_a_key_are_stored_for_those_cells(store, load_datastore):
    ds = load_datastore(store)
    key = np.arange(N_CELLS) % 4 != 0
    ds.cells.insert("chosen", key)
    ds.cells.insert("cluster", np.arange(N_CELLS) % 3 + 1)
    ds.cells.insert("type", np.array(["x", "y", "z"])[np.arange(N_CELLS) % 3])

    ds.smart_label("cluster", "type", cell_key="chosen", new_col_name="named")

    named = ds.cells.fetch_all("named")
    assert named[~key].tolist() == ["nan"] * int((~key).sum())
    expected = np.array(["xa", "ya", "za"])[np.arange(N_CELLS) % 3]
    np.testing.assert_array_equal(named[key], expected[key])
