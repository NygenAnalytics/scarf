"""Columns inserted for a subset of the rows of a table.

`MetaData.insert` takes one value per row of a boolean key and fills the other
rows. Releases up to 0.33.0 built the column by casting uninitialised float
memory to the column's type, which raised NumPy cast warnings for integer
columns whenever that memory held a value outside the integer range.
"""

import warnings

import numpy as np
import pytest

from scarf.metadata import MetaData
from scarf.utils import load_zarr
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


@pytest.mark.parametrize("kind", ["U", "S", "O"])
def test_the_fill_value_of_text_is_not_cut(table, kind):
    # Labels of one letter, one of which is the start of "nan"
    values = np.array(list("nmenmen"), dtype=kind)

    table.insert("state", values, key="subset")
    table.insert("named", values, fill_value="unknown", key="subset")

    expected = np.full(N_ROWS, "nan", dtype="<U7")
    expected[ACTIVE] = list("nmenmen")
    np.testing.assert_array_equal(table.fetch_all("state"), expected)
    np.testing.assert_array_equal(table.fetch_all("named")[~ACTIVE], "unknown")
    np.testing.assert_array_equal(table.fetch("named", key="subset"), list("nmenmen"))


@pytest.mark.parametrize("dtype", [np.int64, np.uint8])
def test_zero_is_not_filled_in_where_it_is_a_label(table, dtype):
    values = np.arange(ACTIVE.sum(), dtype=dtype)

    with pytest.raises(ValueError, match="`values` hold 0, .* `subset` leaves out"):
        table.insert("cluster", values, key="subset")
    assert "cluster" not in table.columns

    # A value that the caller chooses is taken, also 0.
    table.insert("cluster", values, fill_value=0, key="subset")
    np.testing.assert_array_equal(table.fetch_all("cluster")[~ACTIVE], 0)
    table.insert("marked", values.astype(np.int64), fill_value=-1, key="subset")
    np.testing.assert_array_equal(table.fetch_all("marked")[~ACTIVE], -1)
    np.testing.assert_array_equal(table.fetch("marked", key="subset"), values)


def test_a_column_for_all_rows_may_hold_zeros_and_false(table):
    table.insert("cluster", np.arange(N_ROWS))
    table.insert("flag", np.arange(ACTIVE.sum()) % 2 == 0, key="subset")

    assert table.fetch_all("cluster").tolist() == list(range(N_ROWS))
    assert not table.fetch_all("flag")[~ACTIVE].any()


def test_negative_integers_need_a_fill_value_only_for_rows_without_one(table):
    complete = np.arange(N_ROWS) - 4

    table.insert("shift", complete)

    assert table.fetch_all("shift").tolist() == complete.tolist()
    with pytest.raises(ValueError, match="fill_value"):
        table.insert("part", complete[: ACTIVE.sum()], key="subset")
    table.insert("part", complete[: ACTIVE.sum()], fill_value=9, key="subset")
    assert table.fetch_all("part")[~ACTIVE].tolist() == [9, 9]


def test_a_column_of_the_wrong_length_is_refused_for_its_length(table):
    for values in ([-1, 2], [0, 1], [0.5], ["a"], []):
        with pytest.raises(ValueError, match=rf"incorrect length \({len(values)}\)"):
            table.insert("short", np.array(values), key="subset")
    assert "short" not in table.columns


@pytest.mark.parametrize("dtype", [np.int8, np.int64, np.uint8, np.uint32, np.uint64])
def test_the_fill_value_that_the_error_names_can_be_used(table, dtype):
    values = np.arange(ACTIVE.sum(), dtype=dtype)
    with pytest.raises(ValueError, match="such as ") as error:
        table.insert("cluster", values, key="subset")
    named = int(str(error.value).rsplit("such as ", 1)[1].rstrip("."))

    table.insert("cluster", values, fill_value=named, key="subset")

    stored = table.fetch_all("cluster")
    assert stored.dtype == dtype and named not in values
    assert stored[ACTIVE].tolist() == values.tolist()
    assert stored[~ACTIVE].tolist() == [named] * int((~ACTIVE).sum())
