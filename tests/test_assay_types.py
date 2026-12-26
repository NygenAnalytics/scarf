"""A store that `SubsetZarr`, `AssayMerge` or `DatasetMerge` writes loads each assay as its source was loaded.

The type of an assay decides its normalization. A protein panel named `Panel` is an ADT assay only when it is opened
with that type, as its name tells nothing, and ADT counts are normalized by their centred log ratio.
"""

import numpy as np
import pytest

import scarf
from scarf.assay import ADTassay, Assay, RNAassay

N_CELLS = 10
GENES = [f"g{i}" for i in range(6)]
PROTEINS = [f"p{i}" for i in range(3)]


def counts(seed, n_features):
    return (
        np.random.default_rng(seed)
        .poisson(6.0, (N_CELLS, n_features))
        .astype(np.uint32)
        + 1
    )


def clr(x):
    """The centred log ratio of each feature across the cells, as Seurat's CLR across cells defines it."""
    x = x.astype(float)
    return np.log1p(x / np.exp(np.log1p(x).mean(axis=0)))


@pytest.fixture
def dataset(write_store, load_datastore):
    """Returns a function that writes a dataset with RNA and a panel, or RNA alone, and opens it."""

    def _dataset(name, seed, panel=True, mode="r+"):
        assays = {"RNA": (counts(seed, 6), GENES, GENES)}
        if panel:
            assays["Panel"] = (counts(seed + 1, 3), PROTEINS, PROTEINS)
        path = write_store(
            f"{name}.zarr", [f"{name}{i}" for i in range(N_CELLS)], assays
        )
        if mode == "r":
            # The store records the panel as a generic assay, and keeps its statistics
            load_datastore(path, default_assay="RNA")
        types = {"Panel": "ADT"} if panel else {}
        return load_datastore(
            path, default_assay="RNA", assay_types=types, zarr_mode=mode
        )

    return _dataset


@pytest.mark.parametrize("mode", ["r+", "r"])
def test_a_subset_loads_each_assay_as_its_source_was_loaded(
    dataset, load_datastore, tmp_path, mode
):
    # A store open only for reading takes the types for the session, and does not record them
    source = dataset("one", 0, mode=mode)
    cells = np.array([0, 2, 3, 7, 9])

    scarf.SubsetZarr(
        str(tmp_path / "part.zarr"), assays=[source.RNA, source.Panel], cell_idx=cells
    ).dump()

    part = load_datastore(tmp_path / "part.zarr", default_assay="RNA")
    assert type(part.Panel) is ADTassay and type(part.RNA) is RNAassay
    np.testing.assert_allclose(
        part.Panel.normed().compute(), clr(counts(1, 3)[cells]), rtol=1e-12
    )


def test_a_merge_loads_each_assay_as_its_sources_were_loaded(
    dataset, load_datastore, tmp_path
):
    # The second dataset has no panel, and the merge gives its cells zeros
    one, two, three = (
        dataset("one", 0),
        dataset("two", 2, panel=False),
        dataset("three", 4),
    )

    scarf.DatasetMerge(
        [one, two, three], str(tmp_path / "merged.zarr"), ["one", "two", "three"]
    ).dump(nthreads=1)
    scarf.AssayMerge(
        str(tmp_path / "proteins.zarr"),
        [one.Panel, three.Panel],
        ["one", "three"],
        "Protein",
    ).dump(nthreads=1)

    merged = load_datastore(tmp_path / "merged.zarr", default_assay="RNA")
    assert type(merged.Panel) is ADTassay and type(merged.RNA) is RNAassay
    ids = merged.cells.fetch_all("ids")
    panel = np.zeros((len(ids), 3))
    for name, seed in (("one", 1), ("three", 5)):
        mine = np.char.startswith(ids.astype(str), f"{name}__")
        panel[mine] = counts(seed, 3)[
            [int(x.split("__")[1][len(name) :]) for x in ids[mine]]
        ]
    np.testing.assert_allclose(merged.Panel.normed().compute(), clr(panel), rtol=1e-12)
    assert type(load_datastore(tmp_path / "proteins.zarr").Protein) is ADTassay


def test_an_added_assay_keeps_the_types_of_the_others(
    dataset, load_datastore, tmp_path
):
    one, two = dataset("one", 0), dataset("two", 2)
    path = str(tmp_path / "merged.zarr")
    scarf.DatasetMerge([one, two], path, ["one", "two"]).dump(nthreads=1)

    # Another assay of the same cells, which gets its type from its own sources
    scarf.AssayMerge(path, [one.RNA, two.RNA], ["one", "two"], "Genes").dump(nthreads=1)

    merged = load_datastore(path, default_assay="RNA")
    assert type(merged.Panel) is ADTassay and type(merged.Genes) is RNAassay
    assert merged.zw.attrs["assayTypes"] == {
        "Genes": "RNA",
        "Panel": "ADT",
        "RNA": "RNA",
    }


@pytest.mark.parametrize("order", [["RNA", "Panel"], ["Panel", "RNA"]])
def test_assays_of_different_types_are_not_merged(
    dataset, tmp_path, monkeypatch, order
):
    """Nothing is written, whichever assay the merge would write first."""
    monkeypatch.setattr(scarf.DatasetMerge, "get_unique_assays", lambda _: order)
    one = dataset("one", 0)
    # The second dataset opened with a generic type for the panel
    two = dataset("two", 2)
    two = scarf.DataStore(
        str(two.z.store.root), nthreads=1, assay_types={"Panel": "Assay"}
    )
    assert type(two.Panel) is Assay
    path = tmp_path / "merged.zarr"

    for merge in (
        lambda: scarf.DatasetMerge([one, two], str(path), ["one", "two"]),
        lambda: scarf.AssayMerge(
            str(path), [one.Panel, two.Panel], ["one", "two"], "Panel"
        ),
    ):
        with pytest.raises(
            ValueError, match="Panel is merged from are loaded as ADT and Assay"
        ):
            merge()
        assert not path.exists()
