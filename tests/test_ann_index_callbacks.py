"""Keeping the nearest-neighbour index somewhere else than in the store.

The index is a file, which a store on S3 or in memory cannot hold.
`make_graph` and `run_mapping` hand it to `ann_index_saver` with its location,
and `ann_index_fetcher` returns the path of a file with the index of a
location. The expected graphs and neighbours are those of a local store that
keeps its own index.
"""

import fsspec
import numpy as np
import pytest
from scipy.sparse import csr_matrix

import scarf
from scarf.ann import AnnStream

GENES = [f"g{i}" for i in range(20)]


def make_counts(n_cells, seed):
    """Counts of cells in three groups, each with genes of its own."""
    rng = np.random.default_rng(seed)
    means = np.full((n_cells, len(GENES)), 2.0)
    for group in range(3):
        means[group::3, group * 5 : group * 5 + 5] = 9
    return rng.poisson(means).astype(np.uint32)


def open_store(location):
    return scarf.DataStore(
        location,
        default_assay="RNA",
        nthreads=1,
        min_features_per_cell=0,
        min_cells_per_feature=0,
    )


def write_dataset(location, counts):
    scarf.SparseToZarr(
        csr_matrix(counts),
        location,
        cell_ids=[f"c{i}" for i in range(len(counts))],
        feature_ids=GENES,
        chunk_size=(25, 10),
    ).dump()
    ds = open_store(location)
    ds.RNA.feats.insert("I__all", np.ones(len(GENES), dtype=bool))
    return ds


class IndexFiles:
    """The place of a caller for index files, with the locations of its calls."""

    def __init__(self, folder):
        self.folder = folder
        self.folder.mkdir()
        self.saved, self.fetched = [], []

    def path(self, location):
        return str(self.folder / location.replace("/", "_"))

    def save(self, index, location):
        self.saved.append(location)
        index.save_index(self.path(location))

    def fetch(self, location):
        self.fetched.append(location)
        return self.path(location)


@pytest.fixture
def files(tmp_path):
    return IndexFiles(tmp_path / "indices")


@pytest.fixture(params=["folder", "memory"])
def location(request, tmp_path):
    path = tmp_path / "with_callbacks.zarr"
    return str(path) if request.param == "folder" else f"memory://{path}"


@pytest.fixture
def own_index(tmp_path):
    """A local store that keeps its own index."""
    return write_dataset(str(tmp_path / "own_index.zarr"), make_counts(90, 0))


@pytest.fixture
def no_new_index(monkeypatch):
    def refuse(self):
        raise AssertionError("A new index was made instead of using the saved one")

    return lambda: monkeypatch.setattr(AnnStream, "_fit_ann", refuse)


def make_graph(ds, k, **callbacks):
    ds.make_graph(feat_key="all", k=k, dims=5, n_centroids=5, **callbacks)
    return ds.load_graph(symmetric=False, upper_only=False).toarray()


def own_files(tmp_path):
    return list((tmp_path / "with_callbacks.zarr").rglob("ann_idx"))


def test_the_index_is_handed_over_and_fetched(
    tmp_path, location, files, own_index, no_new_index, scarf_warnings
):
    ds = write_dataset(location, make_counts(90, 0))

    graph = make_graph(ds, 5, ann_index_saver=files.save)

    np.testing.assert_array_equal(graph, make_graph(own_index, 5))
    assert np.count_nonzero(graph) == 90 * 5
    (saved,) = files.saved
    assert saved == ds.z[saved.rsplit("/", 1)[0]].attrs["latest_ann"]
    assert own_files(tmp_path) == []
    expected = make_graph(own_index, 8)
    no_new_index()

    again = make_graph(
        open_store(location),
        8,
        ann_index_fetcher=files.fetch,
        ann_index_saver=files.save,
    )

    np.testing.assert_array_equal(again, expected)
    assert files.fetched == files.saved == [saved]
    assert own_files(tmp_path) == []
    assert not [x for x in scarf_warnings if "ndex" in x]


def mapped(ds, target, **options):
    ds.run_mapping(
        target_assay=target.RNA,
        target_name="target",
        target_feat_key="reference",
        feat_key="all",
        save_k=3,
        **options,
    )
    return {x: ds.RNA.z[f"projections/target/{x}"][:] for x in ("indices", "distances")}


def test_a_mapping_uses_the_fetched_index(
    tmp_path, location, files, own_index, no_new_index
):
    target = write_dataset(str(tmp_path / "target.zarr"), make_counts(30, 1))
    make_graph(own_index, 5)
    expected = mapped(own_index, target)
    make_graph(
        write_dataset(location, make_counts(90, 0)), 5, ann_index_saver=files.save
    )
    no_new_index()

    found = mapped(open_store(location), target, ann_index_fetcher=files.fetch)

    np.testing.assert_equal(found, expected)
    assert files.fetched == files.saved
    # Cells of the target lie among the reference cells of their group
    assert (found["indices"] % 3 == np.arange(30)[:, None] % 3).mean() > 0.9


def test_a_mapping_hands_over_the_index_of_the_common_features(
    tmp_path, location, files, own_index
):
    counts = make_counts(30, 1)
    counts[:, [3, 11]] = 0
    target = write_dataset(str(tmp_path / "target.zarr"), counts)
    options = {"exclude_missing": True, "filter_null": True}
    make_graph(own_index, 5)
    expected = mapped(own_index, target, **options)
    ds = write_dataset(location, make_counts(90, 0))
    make_graph(ds, 5, ann_index_saver=files.save)

    found = mapped(
        ds,
        target,
        ann_index_fetcher=files.fetch,
        ann_index_saver=files.save,
        **options,
    )

    np.testing.assert_equal(found, expected)
    reference, common = files.saved
    assert reference != common and "all_common_target" in common
    assert files.fetched == []
    assert own_files(tmp_path) == []


def fails(*_):
    raise ConnectionError("no answer")


@pytest.mark.parametrize(
    "fetch, warning",
    [
        (fails, "Custom `ann_index_fetcher` failed"),
        (lambda location: "nowhere/ann_idx", "expected but could not be found"),
    ],
    ids=["fails", "names no file"],
)
def test_an_index_that_cannot_be_fetched_is_made_again(
    location, files, own_index, scarf_warnings, fetch, warning
):
    ds = write_dataset(location, make_counts(90, 0))
    make_graph(ds, 5, ann_index_saver=files.save)
    make_graph(own_index, 5)
    assert not [x for x in scarf_warnings if "ndex" in x]

    graph = make_graph(ds, 8, ann_index_fetcher=fetch, ann_index_saver=files.save)

    np.testing.assert_array_equal(graph, make_graph(own_index, 8))
    assert any(warning in x for x in scarf_warnings)
    # The caller gets the new index for the same location
    assert len(files.saved) == 2 and len(set(files.saved)) == 1


def test_a_graph_is_complete_when_its_index_cannot_be_saved(
    location, own_index, scarf_warnings
):
    ds = write_dataset(location, make_counts(90, 0))

    graph = make_graph(ds, 5, ann_index_saver=fails)

    np.testing.assert_array_equal(graph, make_graph(own_index, 5))
    assert [x for x in scarf_warnings if "ndex" in x] == [
        "Custom `ann_index_saver` failed"
    ]
    np.testing.assert_array_equal(
        make_graph(open_store(location), 8, ann_index_saver=fails),
        make_graph(own_index, 8),
    )


def test_a_store_in_memory_needs_callbacks_to_keep_its_index(
    tmp_path, own_index, scarf_warnings
):
    ds = write_dataset(fsspec.get_mapper(f"memory://{tmp_path}"), make_counts(90, 0))

    for k in (5, 8):
        np.testing.assert_array_equal(make_graph(ds, k), make_graph(own_index, k))

    assert any("No custom `ann_index_saver` provided" in x for x in scarf_warnings)
    assert any("No custom `ann_index_fetcher` provided" in x for x in scarf_warnings)
