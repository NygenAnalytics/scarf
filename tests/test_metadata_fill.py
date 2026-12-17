"""Columns inserted for a subset of the rows of a table.

`MetaData.insert` takes one value per row of a boolean key and fills the other
rows. Releases up to 0.33.0 built the column by casting uninitialised float
memory to the column's type, which raised NumPy cast warnings for integer
columns whenever that memory held a value outside the integer range.
"""

import warnings

import numpy as np
import pytest
import zarr

from scarf.utils import load_zarr

from scarf.metadata import MetaData
from scarf.writers import create_cell_data

N_ROWS = 9
ACTIVE = np.array([1, 1, 1, 1, 0, 0, 1, 1, 1], dtype=bool)


@pytest.fixture
def table(tmp_path):
    root = load_zarr(str(tmp_path / "table.zarr"), "w")
    ids = np.array([f"cell{i}" for i in range(N_ROWS)])
    metadata = MetaData(create_cell_data(root, None, ids, ids))
    metadata.insert("subset", ACTIVE, fill_value=False)
    return metadata


@pytest.fixture
def float_memory_is_nan(monkeypatch):
    """Makes every new float array start as NaN, the worst case of uninitialised memory."""
    empty = np.empty

    def nan_filled(shape, dtype=float, **kwargs):
        values = empty(shape, dtype=dtype, **kwargs)
        if np.issubdtype(values.dtype, np.floating):
            values[...] = np.nan
        return values

    monkeypatch.setattr(np, "empty", nan_filled)


@pytest.mark.parametrize("dtype", [np.int64, np.uint8, np.int32])
def test_integer_column_of_a_subset_is_filled_without_cast_warnings(
    table, float_memory_is_nan, dtype
):
    values = np.arange(1, ACTIVE.sum() + 1, dtype=dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table.insert("cluster", values, key="subset")
    stored = table.fetch_all("cluster")
    assert stored.dtype == dtype
    np.testing.assert_array_equal(stored[ACTIVE], values)
    np.testing.assert_array_equal(stored[~ACTIVE], 0)


def test_float_column_of_a_subset_is_filled_with_nan(table):
    values = np.linspace(0.5, 3.5, ACTIVE.sum())
    table.insert("score", values, key="subset")
    stored = table.fetch_all("score")
    np.testing.assert_array_equal(stored[ACTIVE], values)
    assert np.isnan(stored[~ACTIVE]).all()


def test_text_column_of_a_subset_keeps_its_width(table):
    values = np.array([f"type{i}" for i in range(ACTIVE.sum())])
    table.insert("label", values, fill_value="NA", key="subset")
    stored = table.fetch_all("label")
    np.testing.assert_array_equal(stored[ACTIVE], values)
    np.testing.assert_array_equal(stored[~ACTIVE], "NA")
