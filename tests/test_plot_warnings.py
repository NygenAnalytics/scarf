"""Plots that used to print warnings from pandas and NumPy into every tutorial."""

import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest

from scarf.plots import plot_mean_var, plot_scatter

matplotlib.use("agg")


@pytest.fixture
def layout():
    rng = np.random.default_rng(0)
    groups = pd.Categorical(
        ["a"] * 6 + ["b"] * 4, categories=["a", "b", "without_cells"]
    )
    return pd.DataFrame(
        {"x": rng.random(10), "y": rng.random(10), "group": groups}
    )


def test_categorical_legend_is_drawn_without_pandas_warnings(layout):
    # pandas warns when a groupby of a categorical column leaves `observed`
    # to its default, which changes in pandas 3.
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        axes = plot_scatter([layout], show_fig=False, legend_onside=True)
    legend = np.ravel(axes)[0].get_legend()
    labels = [text.get_text() for text in legend.get_texts()]
    # Only the categories that have cells are drawn and listed.
    assert labels == ["a", "b"]


def test_mean_variance_plot_leaves_out_features_without_expression(monkeypatch):
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)
    means = np.array([0.0, 1.0, 2.0, 4.0])
    variances = np.array([1.0, 0.0, 2.0, 8.0])
    hvg = np.array([False, False, True, True])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        plot_mean_var(means, variances, np.array([1, 5, 10, 20]), hvg)
    other, selected = plt.gca().collections
    # The two features with a zero are not finite on the log axes, and
    # matplotlib masks them.
    assert np.ma.count(other.get_offsets()) == 0
    np.testing.assert_array_equal(selected.get_offsets(), [[1.0, 1.0], [2.0, 3.0]])
    plt.close("all")
