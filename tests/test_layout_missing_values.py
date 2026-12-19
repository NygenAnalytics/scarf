"""Cells without a value in the column that colours a layout, such as unscored cells of a pseudotime."""

import matplotlib
import numpy as np
import pytest
from matplotlib.colors import to_hex

from scarf._colormaps import deep

matplotlib.use("agg")

N_CELLS = 20
GREY = to_hex("lightgrey")


@pytest.fixture
def ds(write_store, load_datastore):
    counts = np.random.default_rng(0).poisson(3.0, (N_CELLS, 5)).astype(np.uint32)
    genes = [f"g{i}" for i in range(5)]
    cells = [f"c{i}" for i in range(N_CELLS)]
    ds = load_datastore(write_store("s.zarr", cells, {"RNA": (counts, genes, genes)}))
    ds.cells.insert("layout1", np.arange(N_CELLS) / 1)
    ds.cells.insert("layout2", np.arange(N_CELLS) / 1)
    return ds


def drawn(ds, values, **kwargs):
    """The colour of each cell, the order in which cells are drawn and the colour bar's range."""
    ds.cells.insert("score", values, overwrite=True)
    axes = ds.plot_layout(
        layout_key="layout", color_by="score", show_fig=False, **kwargs
    )
    points = axes[0, 0].collections[0]
    order = points.get_offsets()[:, 0].astype(int)
    colors = np.empty(N_CELLS, dtype=object)
    colors[order] = [to_hex(c) for c in points.get_facecolor()]
    bars = [a.get_xlim() for a in axes[0, 0].figure.axes if a is not axes[0, 0]]
    return colors.tolist(), order.tolist(), bars[0]


def test_cells_without_a_value_are_light_grey_and_have_no_part_in_the_scale(ds):
    # Values far from zero, which stood for a missing value before
    values = np.linspace(5, 10, N_CELLS)
    values[[2, 7]] = np.nan

    colors, _, bar = drawn(ds, values, clip_fraction=0, mask_color="red")

    expected = [to_hex(deep((v - 5) / 5)) for v in values]
    expected[2] = expected[7] = GREY
    assert colors == expected
    assert bar == (5, 10)


def test_outliers_are_clipped_also_when_cells_have_no_value(ds):
    values = np.arange(N_CELLS) / 1
    values[0], values[-1] = np.nan, 1e6

    _, _, bar = drawn(ds, values, clip_fraction=0.1)

    low, high = np.percentile(values[1:], [10, 90])
    np.testing.assert_allclose(bar, (low, high))


def test_cells_without_a_value_lie_below_the_others_when_sorted(ds):
    values = np.arange(N_CELLS)[::-1] / 1
    values[[0, 5]] = np.nan

    _, order, _ = drawn(ds, values, sort_values=True)

    assert set(order[:2]) == {0, 5}
    assert order[2:] == [i for i in range(N_CELLS)[::-1] if i not in (0, 5)]


def test_one_value_is_drawn_apart_from_none(ds):
    values = np.full(N_CELLS, np.nan)
    assert set(drawn(ds, values)[0]) == {GREY}
    values[:5] = 3.0

    colors, _, _ = drawn(ds, values, default_color="blue")

    assert colors == [to_hex("blue")] * 5 + [GREY] * (N_CELLS - 5)


def test_a_layout_without_missing_values_is_drawn_as_before(ds):
    values = np.random.default_rng(1).random(N_CELLS)

    colors, order, _ = drawn(ds, values, clip_fraction=0)

    scaled = (values - values.min()) / (values.max() - values.min())
    assert colors == [to_hex(deep(v)) for v in scaled]
    assert order == list(range(N_CELLS))
