"""LSI loadings fitted by `AnnStream`.

The loadings are the leading right singular vectors of the cells by features matrix. The expected vectors come from NumPy's SVD of the same matrix held in memory, which shares no code with the streaming solver in `scarf.ann`.
"""

import sys

import dask.array as da
import numpy as np
import pytest

from scarf.ann import AnnStream

# The matrices are larger than the solver's default basis of `DIMS + 100` columns. A basis as wide as the data gives the exact answer without any refinement, which would hide a fault in the refinement.
N_CELLS = 200
N_FEATURES = 150
BATCH_SIZE = 80
DIMS = 5


def matrix_with_singular_values(singular_values, seed=0):
    """Returns a cells by features matrix that has exactly `singular_values`."""
    rng = np.random.default_rng(seed)
    rank = len(singular_values)
    cells = np.linalg.qr(rng.standard_normal((N_CELLS, rank)))[0]
    features = np.linalg.qr(rng.standard_normal((N_FEATURES, rank)))[0]
    return (cells * np.asarray(singular_values)) @ features.T


def fast_decay():
    """Every singular value is 0.7 times the one before, so the leading subspaces are well separated."""
    return matrix_with_singular_values(0.7 ** np.arange(N_FEATURES))


def slow_decay():
    """Neighbouring singular values are close, so a few passes do not converge."""
    return matrix_with_singular_values(1 / np.sqrt(1 + np.arange(N_FEATURES)))


def fit_stream(
    values,
    lsi_params=None,
    lsi_skip_first=False,
    rand_state=0,
    batch_size=BATCH_SIZE,
    loadings=None,
    dims=DIMS,
):
    return AnnStream(
        data=da.from_array(values, chunks=(batch_size, values.shape[1])),
        k=5,
        n_cluster=2,
        reduction_method="lsi",
        dims=dims,
        loadings=loadings,
        use_for_pca=np.ones(values.shape[0], dtype=bool),
        mu=np.ndarray([]),
        sigma=np.ndarray([]),
        ann_metric="l2",
        ann_efc=50,
        ann_ef=50,
        ann_m=16,
        nthreads=1,
        ann_parallel=False,
        rand_state=rand_state,
        do_kmeans_fit=False,
        disable_scaling=True,
        ann_idx=None,
        lsi_skip_first=lsi_skip_first,
        lsi_params={} if lsi_params is None else lsi_params,
        harmonize=False,
    )


def right_singular_vectors(values):
    """Returns the right singular vectors as columns, largest singular value first."""
    return np.linalg.svd(values, full_matrices=False)[2].T


def largest_angle(a, b):
    """Returns the largest principal angle, in radians, between the column spaces of `a` and `b`."""
    cosines = np.linalg.svd(np.linalg.qr(a)[0].T @ np.linalg.qr(b)[0], compute_uv=False)
    return np.arccos(np.clip(cosines.min(), -1, 1))


def test_default_settings_recover_the_singular_vectors():
    values = fast_decay()
    exact = right_singular_vectors(values)[:, :DIMS]

    loadings = fit_stream(values).loadings

    assert loadings.shape == (N_FEATURES, DIMS)
    assert largest_angle(loadings, exact) < 1e-6
    # Each column is one singular vector, in the order of the singular values.
    np.testing.assert_allclose(np.abs((loadings * exact).sum(axis=0)), 1, atol=1e-9)


def test_largest_entry_of_each_loading_is_positive():
    values = fast_decay()
    exact = right_singular_vectors(values)[:, :DIMS]
    columns = np.arange(DIMS)
    exact_largest = exact[np.abs(exact).argmax(axis=0), columns]
    # NumPy returns some of these vectors with the other sign, so the rule decides something.
    assert (exact_largest < 0).any()

    loadings = fit_stream(values).loadings

    largest = loadings[np.abs(loadings).argmax(axis=0), columns]
    assert (largest > 0).all()
    np.testing.assert_allclose(loadings, exact * np.sign(exact_largest), atol=1e-8)


@pytest.mark.parametrize("lsi_params", [{}, {"n_iter": 0, "n_oversamples": 0}])
def test_loadings_are_orthonormal(lsi_params):
    loadings = fit_stream(slow_decay(), lsi_params).loadings

    np.testing.assert_allclose(loadings.T @ loadings, np.eye(DIMS), atol=1e-12)


def test_first_component_is_dropped_with_lsi_skip_first():
    values = fast_decay()
    exact = right_singular_vectors(values)

    stream = fit_stream(values, lsi_skip_first=True)

    assert stream.loadings.shape == (N_FEATURES, DIMS)
    assert largest_angle(stream.loadings, exact[:, 1 : DIMS + 1]) < 1e-6
    assert np.abs(exact[:, 0] @ stream.loadings).max() < 1e-8


def test_first_component_is_kept_without_lsi_skip_first():
    values = fast_decay()
    exact = right_singular_vectors(values)

    stream = fit_stream(values, lsi_skip_first=False)

    # The index is built for `dims` values per cell, so one more loading would not fit.
    assert stream.loadings.shape == (N_FEATURES, DIMS)
    assert stream.annIdx.dim == DIMS
    assert abs(exact[:, 0] @ stream.loadings[:, 0]) == pytest.approx(1, abs=1e-9)


def test_reduced_values_are_the_cells_on_the_singular_vectors():
    values = fast_decay()
    cells, singular_values, _ = np.linalg.svd(values, full_matrices=False)
    expected = (cells * singular_values)[:, 1 : DIMS + 1]

    stream = fit_stream(values, lsi_skip_first=True)

    np.testing.assert_allclose(
        np.abs(stream.reducer(values)), np.abs(expected), atol=1e-8
    )


def test_same_seed_gives_identical_loadings():
    values = slow_decay()

    first = fit_stream(values, rand_state=7).loadings
    second = fit_stream(values, rand_state=7).loadings

    assert np.array_equal(first, second)


def test_seed_sets_the_starting_basis():
    # Two passes with no extra columns do not converge on close singular values, so the loadings still depend on the random start.
    values = slow_decay()
    lsi_params = {"n_iter": 0, "n_oversamples": 0}

    first = fit_stream(values, lsi_params, rand_state=1).loadings
    second = fit_stream(values, lsi_params, rand_state=2).loadings

    assert largest_angle(first, second) > 0.1


def test_seeds_agree_once_the_subspace_has_converged():
    values = fast_decay()

    first = fit_stream(values, rand_state=1).loadings
    second = fit_stream(values, rand_state=2).loadings

    np.testing.assert_allclose(first, second, atol=1e-8)


def test_loadings_do_not_depend_on_the_block_size():
    values = slow_decay()

    three_blocks = fit_stream(values, batch_size=80).loadings
    two_blocks = fit_stream(values, batch_size=100).loadings

    np.testing.assert_allclose(three_blocks, two_blocks, atol=1e-10)


def test_more_passes_and_more_columns_come_closer_to_the_exact_subspace():
    values = slow_decay()
    exact = right_singular_vectors(values)[:, :DIMS]

    def angle(n_iter, n_oversamples):
        lsi_params = {"n_iter": n_iter, "n_oversamples": n_oversamples}
        return largest_angle(fit_stream(values, lsi_params).loadings, exact)

    # Angles are in radians. A subspace unrelated to the exact one is about 1.5 away.
    assert angle(0, 0) > 1
    assert angle(4, 0) > 0.1
    assert angle(40, 0) < 0.01
    assert angle(4, 20) < 0.005


def test_default_settings_are_two_refining_passes_and_100_extra_columns():
    values = slow_decay()
    exact = right_singular_vectors(values)[:, :DIMS]

    def loadings(n_iter, n_oversamples):
        return fit_stream(
            values, {"n_iter": n_iter, "n_oversamples": n_oversamples}
        ).loadings

    default = fit_stream(values).loadings

    assert np.array_equal(default, loadings(2, 100))
    assert not np.array_equal(default, loadings(1, 100))
    assert not np.array_equal(default, loadings(2, 99))
    # The refining passes do the work: the same basis without them is far from the exact subspace.
    assert largest_angle(default, exact) < 0.001
    assert largest_angle(loadings(0, 100), exact) > 0.01


def test_basis_as_wide_as_the_data_is_exact_without_refinement():
    # With every direction in the basis, the final rotation alone gives the singular vectors.
    values = slow_decay()
    exact = right_singular_vectors(values)[:, :DIMS]

    loadings = fit_stream(values, {"n_iter": 0, "n_oversamples": 10_000}).loadings

    assert largest_angle(loadings, exact) < 1e-6


@pytest.mark.parametrize("rank", [0, 1, 3])
def test_rank_below_dims_gives_finite_orthonormal_loadings(rank):
    values = matrix_with_singular_values([4.0, 2.0, 1.0][:rank])
    assert np.linalg.matrix_rank(values) == rank < DIMS

    stream = fit_stream(values)

    assert np.isfinite(stream.loadings).all()
    np.testing.assert_allclose(
        stream.loadings.T @ stream.loadings, np.eye(DIMS), atol=1e-10
    )
    if rank:
        exact = right_singular_vectors(values)[:, :rank]
        assert largest_angle(stream.loadings[:, :rank], exact) < 1e-6
    # The loadings past the rank are orthogonal to every cell.
    assert np.abs(stream.reducer(values)[:, rank:]).max() < 1e-10


def test_more_components_than_features_is_refused():
    values = np.random.default_rng(0).random((N_CELLS, DIMS))

    with pytest.raises(
        ValueError, match=f"{DIMS + 1} components.*only {DIMS} features"
    ):
        fit_stream(values, lsi_skip_first=True)


@pytest.mark.parametrize(
    "lsi_params, named",
    [
        ({"power_iters": 2}, ["'power_iters'"]),
        (
            {"n_iter": 1, "extra_samples": 100, "onepass": True},
            ["'extra_samples'", "'onepass'"],
        ),
        ({"N_ITER": 1}, ["'N_ITER'"]),
        ({3: 1}, ["3"]),
    ],
)
def test_unknown_lsi_parameter_is_refused(lsi_params, named):
    with pytest.raises(ValueError) as error:
        fit_stream(fast_decay(), lsi_params)

    message = str(error.value)
    for name in named:
        assert name in message
    assert "accepts only: n_iter, n_oversamples" in message
    # An accepted key that came with the unknown one is not reported as unknown.
    assert "Unknown LSI parameter: 'n_iter'" not in message


@pytest.mark.parametrize("name", ["n_iter", "n_oversamples"])
@pytest.mark.parametrize("value", [-1, 1.0, 2.5, "3", None, True, [1]])
def test_lsi_parameter_that_is_not_a_count_is_refused(name, value):
    with pytest.raises(ValueError, match=f"`{name}` must be a non-negative integer"):
        fit_stream(fast_decay(), {name: value})


def test_numpy_integers_and_zero_are_accepted():
    values = slow_decay()
    lsi_params = {"n_iter": np.int64(0), "n_oversamples": np.int32(0)}

    loadings = fit_stream(values, lsi_params).loadings

    expected = fit_stream(values, {"n_iter": 0, "n_oversamples": 0}).loadings
    assert np.array_equal(loadings, expected)
    assert not np.allclose(loadings, fit_stream(values).loadings, atol=1e-3)
    # The solver reads the settings and leaves the dictionary as it was given.
    assert lsi_params == {"n_iter": 0, "n_oversamples": 0}


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("cell", [0, N_CELLS - 1])
def test_non_finite_values_are_refused(bad_value, cell):
    values = fast_decay()
    values[cell, 3] = bad_value

    with pytest.raises(ValueError, match="NaN or infinite values"):
        fit_stream(values)


def test_stored_loadings_are_used_without_fitting(monkeypatch):
    values = fast_decay()
    stored = np.random.default_rng(1).random((N_FEATURES, 3))

    def no_fit(*args, **kwargs):
        raise AssertionError("LSI was fitted although loadings were given")

    monkeypatch.setattr(AnnStream, "_fit_lsi", no_fit)
    stream = fit_stream(values, loadings=stored)

    assert np.array_equal(stream.loadings, stored)
    assert stream.dims == 3
    np.testing.assert_allclose(stream.reducer(values), values @ stored)


def test_lsi_fits_without_gensim(monkeypatch):
    # Scarf fitted LSI with gensim up to 0.33.0. A None entry makes any import of gensim fail.
    monkeypatch.setitem(sys.modules, "gensim", None)
    values = fast_decay()

    loadings = fit_stream(values).loadings

    assert largest_angle(loadings, right_singular_vectors(values)[:, :DIMS]) < 1e-6
