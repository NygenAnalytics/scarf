"""Numba's number of threads, which holds for the whole process, after a UMAP run."""

import numba
import numpy as np
import pytest

MOST = numba.config.NUMBA_NUM_THREADS
pytestmark = pytest.mark.skipif(MOST < 3, reason="needs three threads of numba")


@pytest.fixture
def ds(write_store, load_datastore):
    genes = [f"g{i}" for i in range(8)]
    counts = np.random.default_rng(0).poisson(4.0, (60, 8)).astype(np.uint32) + 1
    path = write_store(
        "s.zarr", [f"c{i}" for i in range(60)], {"RNA": (counts, genes, genes)}
    )
    ds = load_datastore(path, default_assay="RNA")
    ds.RNA.feats.insert("I__all", np.ones(8, dtype=bool))
    ds.make_graph(feat_key="all", k=5, dims=4, n_centroids=4)
    return ds


@pytest.fixture
def seen(monkeypatch):
    """The number of threads that each optimization ran with."""
    from umap import layouts

    numbers, optimize = [], layouts.optimize_layout_euclidean

    def recorded(*args, **kwargs):
        numbers.append(numba.get_num_threads())
        return optimize(*args, **kwargs)

    monkeypatch.setattr(layouts, "optimize_layout_euclidean", recorded)
    yield numbers
    numba.set_num_threads(MOST)


@pytest.mark.parametrize("before", [MOST, 2])
@pytest.mark.parametrize("density", [False, True])
def test_run_umap_gives_the_threads_back(ds, seen, before, density):
    numba.set_num_threads(before)

    ds.run_umap(n_epochs=10, nthreads=1, use_density_map=density)

    assert seen == [1]
    assert numba.get_num_threads() == before


def test_run_umap_gives_the_threads_back_after_an_error(ds, seen, monkeypatch):
    from umap import layouts

    def failing(*_, **__):
        seen.append(numba.get_num_threads())
        raise KeyboardInterrupt

    monkeypatch.setattr(layouts, "optimize_layout_euclidean", failing)
    numba.set_num_threads(MOST)

    with pytest.raises(KeyboardInterrupt):
        ds.run_umap(n_epochs=10, nthreads=2)

    assert seen == [2]
    assert numba.get_num_threads() == MOST


def test_as_many_threads_as_numba_has_are_left_alone(ds, seen):
    numba.set_num_threads(2)

    ds.run_umap(n_epochs=10, nthreads=MOST + 1)

    assert seen == [2] and numba.get_num_threads() == 2
