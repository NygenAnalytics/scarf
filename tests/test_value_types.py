"""`subset_assay_zarr` and `to_mtx` keep the values of an assay, whatever their type."""

import gzip

import numpy as np
import pytest
from scipy import io

from scarf.utils import load_zarr
from scarf.writers import subset_assay_zarr, to_mtx

N_CELLS, N_FEATURES = 12, 5
CELLS = [f"c{i}" for i in range(N_CELLS)]
FEATURES = [f"f{i}" for i in range(N_FEATURES)]


def values_of(dtype):
    """Fractions below 1, numbers beyond 16 bits, negative numbers and zeros, as the dtype holds them."""
    rng = np.random.default_rng(4)
    if np.dtype(dtype).kind == "f":
        values = rng.random((N_CELLS, N_FEATURES)) * 0.4
    elif np.dtype(dtype).kind == "i":
        values = rng.integers(-100_000, 100_000, (N_CELLS, N_FEATURES))
    else:
        values = rng.integers(0, np.iinfo(dtype).max, (N_CELLS, N_FEATURES))
    values[rng.random((N_CELLS, N_FEATURES)) < 0.3] = 0
    return values.astype(dtype)


@pytest.mark.parametrize("dtype", ["float32", "float64", "uint16", "int64"])
def test_a_subset_of_an_assay_keeps_its_values(write_store, dtype):
    values = values_of(dtype)
    path = write_store("s.zarr", CELLS, {"Scores": (values, FEATURES, FEATURES)})
    cells, features = np.array([1, 4, 5, 9, 11]), np.array([0, 3, 4])

    subset_assay_zarr(
        str(path), "Scores/counts", "Scores/part", cells, features, (2, 2)
    )

    part = load_zarr(str(path), "r")["Scores/part"]
    assert part.dtype == values.dtype
    np.testing.assert_array_equal(part[:], values[np.ix_(cells, features)])


@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize(
    "dtype, field", [("float32", "real"), ("float64", "real"), ("uint32", "integer")]
)
def test_a_matrix_market_file_holds_the_values_of_the_assay(
    write_store, load_datastore, tmp_path, dtype, field, compress
):
    values = values_of(dtype)
    path = write_store("s.zarr", CELLS, {"Scores": (values, FEATURES, FEATURES)})
    ds = load_datastore(path, default_assay="Scores")

    to_mtx(ds.Scores, str(tmp_path / "mtx"), compress=compress)

    matrix = tmp_path / "mtx" / ("matrix.mtx.gz" if compress else "matrix.mtx")
    with gzip.open(matrix, "rt") if compress else open(matrix) as handle:
        assert (
            handle.readline() == f"%%MatrixMarket matrix coordinate {field} general\n"
        )
    # Read by SciPy, with the features as rows
    read = io.mmread(str(matrix)).toarray().T
    np.testing.assert_array_equal(read.astype(dtype), values)
