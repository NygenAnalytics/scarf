"""`RNAassay.normed` and the settings of the assay that it must leave alone."""

import numpy as np
import pytest

import scarf.assay
from scarf.assay import norm_lib_size

N_CELLS = 12
GENES = [f"g{i}" for i in range(5)]
COUNTS = np.random.default_rng(0).poisson(6.0, (N_CELLS, 5)).astype(np.uint32) + 1


@pytest.fixture
def ds(write_store, load_datastore):
    path = write_store(
        "s.zarr", [f"c{i}" for i in range(N_CELLS)], {"RNA": (COUNTS, GENES, GENES)}
    )
    return load_datastore(path, default_assay="RNA")


def test_an_interrupted_normalization_does_not_change_later_ones(ds, monkeypatch):
    ds.RNA.feats.insert("I__all", np.ones(5, dtype=bool))
    before = ds.get_cell_vals(from_assay="RNA", cell_key="I", k="g3")

    def stopped(*_, **__):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(scarf.assay, "show_dask_progress", stopped)
        with pytest.raises(KeyboardInterrupt):
            ds.make_graph(feat_key="all", k=3, dims=2, n_centroids=2)

    assert ds.RNA.normMethod is norm_lib_size
    after = ds.get_cell_vals(from_assay="RNA", cell_key="I", k="g3")
    np.testing.assert_array_equal(after, before)
    np.testing.assert_allclose(after, 1000 * COUNTS[:, 3] / COUNTS.sum(axis=1))


@pytest.mark.parametrize("log_transform", [True, False])
@pytest.mark.parametrize("renormalize_subset", [True, False])
def test_values_follow_the_arguments(ds, log_transform, renormalize_subset):
    cells, genes = np.arange(2, 9), np.array([0, 3])

    found = ds.RNA.normed(
        cells, genes, renormalize_subset=renormalize_subset, log_transform=log_transform
    ).compute()

    chosen = COUNTS[cells][:, genes]
    total = (chosen if renormalize_subset else COUNTS[cells]).sum(axis=1)
    expected = 1000 * chosen / total[:, None]
    np.testing.assert_allclose(found, np.log1p(expected) if log_transform else expected)
