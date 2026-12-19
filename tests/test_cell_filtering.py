"""Cell filtering with limits that come from the values of each column."""

import numpy as np
import pytest

N_CELLS = 60
GENES = [f"g{i}" for i in range(12)]
COUNTS = np.random.default_rng(0).poisson(1.0, (N_CELLS, 12)).astype(np.uint32)
# The distance of the 1% and 99% quantiles from the median, in standard deviations
Z = 2.3263478740408408


@pytest.fixture
def ds(write_store, load_datastore):
    counts = COUNTS.copy()
    counts[7] *= 30
    cells = [f"c{i}" for i in range(N_CELLS)]
    return load_datastore(
        write_store("s.zarr", cells, {"RNA": (counts, GENES, GENES)}),
        default_assay="RNA",
    )


def inside_limits(values):
    distance = Z * values.std()
    return (values > np.median(values) - distance) & (
        values < np.median(values) + distance
    )


@pytest.mark.parametrize("show_qc_plots", [False, True])
def test_columns_with_one_value_filter_nothing(ds, scarf_warnings, show_qc_plots):
    # 0.36.0 left out all cells, because the limits of such a column are NaN.
    # `SubsetZarr` copies such a column when it takes cells without these counts.
    ds.cells.insert("RNA_percentMito", np.zeros(N_CELLS))
    expected = inside_limits(ds.cells.fetch_all("RNA_nCounts")) & inside_limits(
        ds.cells.fetch_all("RNA_nFeatures")
    )

    ds.auto_filter_cells(show_qc_plots=show_qc_plots)

    assert ds.cells.fetch_all("I").tolist() == expected.tolist()
    assert not expected[7] and expected.sum() > 50
    ignored = [x.split()[0] for x in scarf_warnings if "Will ignore" in x]
    assert ignored == ["RNA_percentMito"]


@pytest.mark.parametrize(
    "values",
    [
        np.full(N_CELLS, 3),
        # The deviation of these is not zero, as their mean is rounded
        np.full(N_CELLS, 0.1),
        np.r_[np.nan, np.arange(N_CELLS - 1.0)],
    ],
    ids=["integers", "fractions", "one is NaN"],
)
@pytest.mark.parametrize("show_qc_plots", [False, True])
def test_a_column_without_limits_is_ignored(ds, values, show_qc_plots):
    ds.cells.insert("score", values)

    ds.auto_filter_cells(attrs=["score"], show_qc_plots=show_qc_plots)

    assert ds.cells.fetch_all("I").all()


def test_hvgs_need_selected_cells(ds):
    ds.cells.insert("none", np.zeros(N_CELLS, dtype=bool))

    with pytest.raises(ValueError, match="No cells are selected, as `none` is False"):
        ds.mark_hvgs(cell_key="none", top_n=3, show_plot=False)
