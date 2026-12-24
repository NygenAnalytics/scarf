"""`DataStore.plot_cells_composition`, against shares counted by hand and the colours that `plot_layout` draws."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_hex

# Eight cells: a group and a value each, and a layout to draw them on
GROUPS = np.array(["b", "a", "a", "b", "a", "c", "a", "b"])
VALUES = np.array(["x", "y", "x", "x", "x", "y", "", "y"])
SIZES = np.array([1, 2, 1, 1, 1, 2, np.nan, 2])
# By hand: group a has x, y, x and an empty value, which counts as NA; b has x, x, y; c has y
SHARES = {
    "NA": {"a": 1 / 4, "b": 0, "c": 0},
    "x": {"a": 2 / 4, "b": 2 / 3, "c": 0},
    "y": {"a": 1 / 4, "b": 1 / 3, "c": 1},
}


@pytest.fixture
def ds(write_store, load_datastore):
    counts = np.arange(1, 25, dtype=np.uint32).reshape(8, 3)
    path = write_store(
        "s.zarr",
        [f"c{i}" for i in range(8)],
        {"RNA": (counts, ["g0", "g1", "g2"], ["G0", "G1", "G2"])},
    )
    store = load_datastore(path, default_assay="RNA")
    for name, values in {"group": GROUPS, "value": VALUES, "size": SIZES}.items():
        store.cells.insert(name, values, overwrite=True)
    store.cells.insert("L1", np.arange(8.0), overwrite=True)
    store.cells.insert("L2", np.arange(8.0) % 3, overwrite=True)
    yield store
    plt.close("all")


def bars(ax):
    """The height, the bottom and the colour of each bar of each value, in the order of the groups."""
    return {
        container.get_label(): [
            (round(p.get_height(), 6), round(p.get_y(), 6), to_hex(p.get_facecolor()))
            for p in container
        ]
        for container in ax.containers
    }


def test_each_group_divides_into_the_shares_of_its_values(ds):
    ax = ds.plot_cells_composition(group_key="group", color_by="value", show_fig=False)

    drawn = bars(ax)
    assert sorted(drawn) == ["NA", "x", "y"]
    assert [x.get_text() for x in ax.get_xticklabels()] == ["a", "b", "c"]
    assert [x.get_text() for x in ax.get_legend().get_texts()] == ["NA", "x", "y"]
    for value, shares in SHARES.items():
        assert [h for h, _, _ in drawn[value]] == pytest.approx(
            [shares[g] for g in "abc"]
        )
    # Stacked: each bar starts where the bars of the values before it end, and the parts add up to 1
    tops = np.zeros(3)
    for value in ("NA", "x", "y"):
        assert [b for _, b, _ in drawn[value]] == pytest.approx(tops)
        tops += [h for h, _, _ in drawn[value]]
    assert tops == pytest.approx(1)


def test_values_have_the_colours_of_the_layout(ds):
    kinds = np.array(["x", "y", "x", "x", "x", "y", "z", "y"])
    ds.cells.insert("kind", kinds, overwrite=True)
    layout = ds.plot_layout(layout_key="L", color_by="kind", show_fig=False)
    points = layout[0, 0].collections[0].get_facecolors()
    of_layout = {value: to_hex(points[i]) for i, value in enumerate(kinds)}

    drawn = bars(
        ds.plot_cells_composition(group_key="group", color_by="kind", show_fig=False)
    )

    colours = {value: bars_of[0][2] for value, bars_of in drawn.items()}
    assert colours == of_layout and len(set(colours.values())) == 3
    # Empty text is drawn as NA is
    drawn = bars(
        ds.plot_cells_composition(group_key="group", color_by="value", show_fig=False)
    )
    assert drawn["NA"][0][2] == "#000000"
    chosen = {"NA": "#0000ff", "x": "#ff0000", "y": "#00ff00"}
    drawn = bars(
        ds.plot_cells_composition(
            group_key="group", color_by="value", color_key=chosen, show_fig=False
        )
    )
    assert {value: bars_of[0][2] for value, bars_of in drawn.items()} == chosen


def test_only_the_cells_of_the_key_count_and_a_missing_value_counts_as_na(ds):
    ds.cells.insert("kept", np.arange(8) != 2, overwrite=True)

    drawn = bars(
        ds.plot_cells_composition(
            group_key="group", color_by="size", cell_key="kept", show_fig=False
        )
    )

    # Group a keeps the cells of sizes 2, 1 and NaN
    assert [h for h, _, _ in drawn["NA"]] == pytest.approx([1 / 3, 0, 0])
    assert [h for h, _, _ in drawn["1.0"]] == pytest.approx([1 / 3, 2 / 3, 0])
    assert [h for h, _, _ in drawn["2.0"]] == pytest.approx([1 / 3, 1 / 3, 1])


def test_the_figure_is_saved_and_drawn_on_the_given_axes(ds, tmp_path):
    _, ax = plt.subplots()
    path = tmp_path / "composition.png"

    returned = ds.plot_cells_composition(
        group_key="group", color_by="value", ax=ax, savename=str(path), show_fig=False
    )

    assert returned is ax and len(ax.containers) == 3
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize("given", [{"group_key": "group"}, {"color_by": "value"}])
def test_both_columns_are_required(ds, given):
    with pytest.raises(ValueError, match="`group_key` and `color_by`"):
        ds.plot_cells_composition(**given, show_fig=False)


def test_the_figure_is_shown_by_default(ds, monkeypatch):
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))

    returned = ds.plot_cells_composition(group_key="group", color_by="value")

    assert returned is None and len(shown) == 1
    assert len(shown[0].axes[0].containers) == 3
