"""PCA fitting when the decomposition of a batch fails.

`AnnStream` fits an incremental PCA one batch at a time. It keeps the first
batch back and fits it last. The expected loadings come from scikit-learn
fitting the same batches directly.
"""

import dask.array as da
import numpy as np
import pytest
from numpy.linalg import LinAlgError
from sklearn.decomposition import IncrementalPCA
from sklearn.decomposition import _incremental_pca as incremental_pca

from scarf.ann import AnnStream

N_CELLS = 30
N_FEATURES = 6
BATCH_SIZE = 10
DIMS = 3


def make_data(n_cells=N_CELLS):
    return np.random.default_rng(0).random((n_cells, N_FEATURES))


def fit_stream(values):
    """Fits an AnnStream on a copy of `values`, with PCA on the unscaled values."""
    return AnnStream(
        # The PCA centers each batch in place, so the stream gets its own copy.
        data=da.from_array(values.copy(), chunks=(BATCH_SIZE, N_FEATURES)),
        k=5,
        n_cluster=2,
        reduction_method="pca",
        dims=DIMS,
        loadings=None,
        use_for_pca=np.ones(values.shape[0], dtype=bool),
        mu=values.mean(axis=0),
        sigma=values.std(axis=0),
        ann_metric="l2",
        ann_efc=50,
        ann_ef=50,
        ann_m=16,
        nthreads=1,
        ann_parallel=False,
        rand_state=0,
        do_kmeans_fit=False,
        disable_scaling=True,
        ann_idx=None,
        lsi_skip_first=False,
        lsi_params={},
        harmonize=False,
    )


def loadings_of(batches):
    """Returns the loadings scikit-learn gives for `batches`, fitted in order."""
    pca = IncrementalPCA(n_components=DIMS + 1, batch_size=BATCH_SIZE)
    for batch in batches:
        pca.partial_fit(batch)
    return pca.components_[:-1, :].T


def fail_on(monkeypatch, failing_call):
    """Makes the SVD inside IncrementalPCA raise LinAlgError on call `failing_call`.

    The error comes from where scikit-learn decomposes a batch, after
    `partial_fit` has set up its attributes, as a real failure does. AnnStream
    fits one batch per call, and the first batch last.
    """
    svd = incremental_pca.linalg.svd
    calls = []

    def failing_svd(*args, **kwargs):
        calls.append(None)
        if len(calls) == failing_call:
            raise LinAlgError("SVD did not converge")
        return svd(*args, **kwargs)

    monkeypatch.setattr(incremental_pca.linalg, "svd", failing_svd)
    return calls


def test_failed_last_batch_is_skipped_with_a_warning(monkeypatch, scarf_warnings):
    values = make_data()
    first, second, third = values[:10], values[10:20], values[20:]
    expected = loadings_of([second, third])
    # The first batch is the one that is fitted last, in the third call.
    calls = fail_on(monkeypatch, 3)

    stream = fit_stream(values)

    assert len(calls) == 3

    assert stream.loadings.shape == (N_FEATURES, DIMS)
    np.testing.assert_allclose(stream.loadings, expected)
    skipped = [m for m in scarf_warnings if "LinAlgError" in m]
    assert len(skipped) == 1
    assert "last batch of 10 cells" in skipped[0]
    assert "{" not in skipped[0]


def test_every_batch_is_fitted_when_none_fails(scarf_warnings):
    values = make_data()
    first, second, third = values[:10], values[10:20], values[20:]
    expected = loadings_of([second, third, first])

    stream = fit_stream(values)

    np.testing.assert_allclose(stream.loadings, expected)
    assert not [m for m in scarf_warnings if "LinAlgError" in m]


def test_failure_of_the_only_batch_is_raised(monkeypatch):
    values = make_data(n_cells=BATCH_SIZE)
    fail_on(monkeypatch, 1)

    with pytest.raises(LinAlgError, match="SVD did not converge"):
        fit_stream(values)
