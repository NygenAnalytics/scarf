"""Normalized values of stores whose counts are kept in different dtypes.

A store keeps the dtype of the counts it was imported from. Each test writes
small counts in several dtypes and compares the normalized values with values
derived by hand from the counts.
"""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

INTEGER_DTYPES = [
    "uint8",
    "int8",
    "uint16",
    "int16",
    "uint32",
    "int32",
    "uint64",
    "int64",
]

# RNA counts of four cells, small enough for an 8-bit dtype. The cells have
# 1000, 500, 250 and 800 counts, so with the size factor of 1000 their
# normalized values are 1, 2, 4 and 1.25 times the counts.
RNA_COUNTS = np.array(
    [
        [3, 70, 127, 50, 125, 125, 125, 125, 125, 125],
        [0, 66, 0, 59, 100, 35, 0, 90, 75, 75],
        [1, 0, 67, 57, 0, 82, 0, 0, 43, 0],
        [80, 80, 80, 80, 80, 80, 80, 80, 80, 80],
    ]
)
RNA_NORMED = RNA_COUNTS * np.array([[1], [2], [4], [1.25]])
# The first four features add up to 250, 125, 125 and 320 counts in the four
# cells. Normalized by these features alone, the values are 4, 8, 8 and 3.125
# times the counts.
SUBSET = np.arange(4)
SUBSET_NORMED = RNA_COUNTS[:, SUBSET] * np.array([[4], [8], [8], [3.125]])

# ADT counts of four cells. CLR divides the counts of a feature by the
# geometric mean of its counts plus one, which is 128, 8 and 2 for the three
# features, and returns the logarithm of the ratio plus one.
ADT_COUNTS = np.array(
    [
        [127, 3, 0],
        [127, 15, 3],
        [127, 3, 3],
        [127, 15, 0],
    ]
)
ADT_NORMED = np.log(
    [
        [255 / 128, 11 / 8, 1],
        [255 / 128, 23 / 8, 5 / 2],
        [255 / 128, 11 / 8, 5 / 2],
        [255 / 128, 23 / 8, 1],
    ]
)

# ATAC counts of six cells. TF-IDF divides a count by the number of features
# of its cell, which is 2, 2, 1, 2, 1 and 1. It multiplies by log2(1 + 6 /
# (cells + 1)) for a feature found in that many of the six cells: the features
# are found in 1, 5, 2 and 1 cells, which gives 2, 1, log2(3) and 2.
ATAC_COUNTS = np.array(
    [
        [100, 2, 0, 0],
        [0, 4, 8, 0],
        [0, 127, 0, 0],
        [0, 6, 3, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 10],
    ]
)
ATAC_NORMED = np.array(
    [
        [100, 1, 0, 0],
        [0, 2, 4 * np.log2(3), 0],
        [0, 127, 0, 0],
        [0, 3, 1.5 * np.log2(3), 0],
        [0, 1, 0, 0],
        [0, 0, 0, 20],
    ]
)


@pytest.fixture
def open_counts(write_store, load_datastore):
    """Returns a function that writes a store with one assay and opens it."""
    n_stores = 0

    def _open(counts, assay_name="RNA"):
        nonlocal n_stores
        n_stores += 1
        names = [f"gene{i}" for i in range(counts.shape[1])]
        path = write_store(
            f"store_{n_stores}.zarr",
            [f"cell{i}" for i in range(counts.shape[0])],
            {assay_name: (counts, names, names)},
            chunk_size=(3, 4),
        )
        return load_datastore(path)

    return _open


@pytest.mark.parametrize("layout", ["csr", "dense"])
@pytest.mark.parametrize("dtype", ["uint8", "uint16"])
def test_counts_imported_from_h5ad_keep_their_dtype_and_are_normalized(
    dtype, layout, write_h5ad, import_h5ad, load_datastore
):
    # Every cell has 1000 counts, so the normalized values equal the counts.
    x = np.array(
        [
            [3, 70, 250, 200, 222, 255],
            [0, 0, 250, 250, 250, 250],
            [66, 65, 180, 189, 245, 255],
            [100, 100, 200, 200, 200, 200],
        ],
        dtype=dtype,
    )
    h5ad_path = write_h5ad(sp.csr_matrix(x) if layout == "csr" else x)

    root = import_h5ad(h5ad_path, batch_size=2, chunk_size=(2, 4))

    assert root["RNA/counts"].dtype == np.dtype(dtype)
    normed = load_datastore(str(root.store.root)).RNA.normed()
    assert normed.dtype == np.float64
    np.testing.assert_array_equal(normed.compute(), x.astype(np.float64))


@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
def test_library_size_normalization_of_integer_counts(dtype, open_counts):
    rna = open_counts(RNA_COUNTS.astype(dtype)).RNA

    normed = rna.normed()

    assert normed.dtype == np.float64
    np.testing.assert_array_equal(normed.compute(), RNA_NORMED)


@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
def test_log_transformed_normalization_of_integer_counts(dtype, open_counts):
    rna = open_counts(RNA_COUNTS.astype(dtype)).RNA

    normed = rna.normed(log_transform=True)

    assert normed.dtype == np.float64
    np.testing.assert_array_equal(normed.compute(), np.log1p(RNA_NORMED))


@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
def test_normalization_by_a_feature_subset_of_integer_counts(dtype, open_counts):
    rna = open_counts(RNA_COUNTS.astype(dtype)).RNA

    normed = rna.normed(feat_idx=SUBSET, renormalize_subset=True)

    assert normed.dtype == np.float64
    np.testing.assert_array_equal(normed.compute(), SUBSET_NORMED)


@pytest.mark.parametrize("dtype", ["uint32", "int32"])
def test_counts_above_a_thousandth_of_the_largest_32_bit_value(dtype, open_counts):
    # 1000 x 4,294,967 is the largest product with the size factor that fits
    # in 32 bits. Both cells have 10,000,000 counts, so the normalized values
    # are the counts divided by 10,000.
    counts = np.array(
        [
            [5_000_000, 3_000_000, 2_000_000],
            [4_294_967, 4_294_968, 1_410_065],
        ]
    )

    normed = open_counts(counts.astype(dtype)).RNA.normed().compute()

    np.testing.assert_array_equal(normed, counts / 10_000)


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "uint32"])
def test_counts_are_multiplied_by_the_size_factor_before_the_division(
    dtype, open_counts
):
    """The product is exact, so the division is the only step that rounds.

    Stores of uint32 counts were normalized in this order before integer
    counts were converted, so their values stay the same bit for bit.
    """
    rng = np.random.default_rng(3)
    counts = rng.integers(0, 200, size=(12, 9))
    counts[:, 0] += 1
    totals = counts.sum(axis=1).reshape(-1, 1)
    expected = (1000 * counts) / totals
    # Dividing first rounds twice and gives other values, so the comparison
    # below tells the two orders apart.
    assert not np.array_equal(counts / totals * 1000, expected)

    normed = open_counts(counts.astype(dtype)).RNA.normed().compute()

    np.testing.assert_array_equal(normed, expected)


def test_float32_counts_are_multiplied_in_float32(open_counts):
    """Counts stored as floats are normalized in the dtype they are stored in."""
    rng = np.random.default_rng(5)
    counts = (rng.random((12, 9)) * 50 + 1).astype(np.float32)
    ds = open_counts(counts)
    totals = ds.cells.fetch_all("RNA_nCounts").reshape(-1, 1)
    expected = (np.float32(1000) * counts).astype(np.float64) / totals
    # A product in float64 gives other values, so the comparison below tells
    # the two apart.
    assert not np.array_equal(1000 * counts.astype(np.float64) / totals, expected)

    normed = ds.RNA.normed()

    assert normed.dtype == np.float64
    np.testing.assert_array_equal(normed.compute(), expected)


@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
def test_clr_normalization_of_integer_counts(dtype, open_counts):
    adt = open_counts(ADT_COUNTS.astype(dtype), "ADT").ADT

    normed = adt.normed()

    assert normed.dtype == np.float64
    np.testing.assert_allclose(normed.compute(), ADT_NORMED, rtol=1e-12, atol=0)


def test_clr_normalization_of_boolean_counts(open_counts):
    # The first feature is found in every cell and the second in every other
    # cell, so the geometric means of their counts plus one are 2 and the
    # square root of 2.
    counts = np.array([[1, 1], [1, 0], [1, 1], [1, 0]], dtype=bool)
    found = np.log(1 + 1 / np.sqrt(2))
    expected = np.array([[np.log(1.5), found], [np.log(1.5), 0]] * 2)

    normed = open_counts(counts, "ADT").ADT.normed()

    assert normed.dtype == np.float64
    np.testing.assert_allclose(normed.compute(), expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
def test_tf_idf_normalization_of_integer_counts(dtype, open_counts):
    atac = open_counts(ATAC_COUNTS.astype(dtype), "ATAC").ATAC

    normed = atac.normed()

    assert normed.dtype == np.float64
    np.testing.assert_allclose(normed.compute(), ATAC_NORMED, rtol=1e-12, atol=0)


def test_feature_statistics_of_uint16_counts(open_counts):
    rna = open_counts(RNA_COUNTS.astype(np.uint16)).RNA

    rna.set_feature_stats("I")

    stats = rna.z["summary_stats_I"]
    totals = RNA_NORMED.sum(axis=0)
    n_cells = (RNA_COUNTS > 0).sum(axis=0)
    expected = {
        "normed_n": n_cells,
        "normed_tot": totals,
        "avg": totals / 4,
        "nz_mean": totals / n_cells,
        "sigmas": RNA_NORMED.var(axis=0),
    }
    assert sorted(stats.keys()) == sorted(expected)
    for name, values in expected.items():
        np.testing.assert_allclose(
            stats[name][:], values, rtol=1e-12, atol=0, err_msg=name
        )


def test_expression_of_a_feature_of_uint16_counts(open_counts):
    ds = open_counts(RNA_COUNTS.astype(np.uint16))

    values = ds.get_cell_vals(from_assay="RNA", cell_key="I", k="gene2")

    np.testing.assert_array_equal(values, RNA_NORMED[:, 2])


def test_saved_normalized_data_of_uint16_counts(open_counts):
    rna = open_counts(RNA_COUNTS.astype(np.uint16)).RNA
    rna.feats.insert("I__subset", np.isin(np.arange(10), SUBSET), fill_value=False)

    saved = rna.save_normalized_data(
        cell_key="I",
        feat_key="subset",
        batch_size=3,
        location="normed__I__subset",
        log_transform=True,
        renormalize_subset=True,
        update_keys=False,
    )

    np.testing.assert_array_equal(saved.compute(), np.log1p(SUBSET_NORMED))


def test_feature_wise_batches_of_uint16_counts(open_counts):
    rna = open_counts(RNA_COUNTS.astype(np.uint16)).RNA

    batches = rna.iter_normed_feature_wise("I", "I", batch_size=4, msg=None)

    normed = pd.concat(batches, axis=1)
    assert normed.columns.tolist() == list(range(10))
    np.testing.assert_array_equal(normed.to_numpy(), RNA_NORMED)
