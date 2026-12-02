"""Gene name patterns: `MetaData.grep` and the percentMito and percentRibo columns.

The stores are written in each test from a small count matrix, and the
expected percentages are computed from that matrix with numpy.
"""

import re

import numpy as np
import pytest
import zarr
from scipy.sparse import csr_matrix

import scarf
from scarf.utils import logger
from scarf.writers import create_zarr_count_assay

GENES = [
    "MT-CO1",  # 0: human mitochondrial
    "mt-Co1",  # 1: mouse mitochondrial
    "MTOR",  # 2
    "MTHFR",  # 3
    "MT1A",  # 4
    "MT2A",  # 5
    "RPS6",  # 6
    "Rpl13",  # 7
    "MRPS12",  # 8
    "ACTB",  # 9
    "SMTN",  # 10: holds "MT", but not at the start
    "TRPS1",  # 11: holds "RPS", but not at the start
    "HLA-A",  # 12
    "H2-K1",  # 13
    "Ccnb1",  # 14
    "HIST1H1A",  # 15
    "MT-ND6",  # 16: no counts in any cell, so not active under key I
]
MITOCHONDRIAL = [0, 1, 16]
STARTS_WITH_MT = [0, 1, 2, 3, 4, 5, 16]
RIBOSOMAL = [6, 7, 8]
N_CELLS = 8


def make_counts():
    counts = np.random.default_rng(42).integers(1, 40, size=(N_CELLS, len(GENES)))
    counts[:, GENES.index("MT-ND6")] = 0
    # Cell 0 has 100 counts: 20 mitochondrial, 20 MTOR and 15 ribosomal
    counts[0] = [10, 10, 20, 0, 0, 0, 5, 5, 5, 45, 0, 0, 0, 0, 0, 0, 0]
    return counts


def percent(counts, columns):
    return 100 * counts[:, columns].sum(axis=1) / counts.sum(axis=1)


def write_store(path, counts, gene_names=GENES):
    scarf.SparseToZarr(
        csr_matrix(counts.astype(np.uint32)),
        str(path),
        cell_ids=[f"cell{i}" for i in range(counts.shape[0])],
        feature_ids=[f"id{i}" for i in range(counts.shape[1])],
        feature_names=gene_names,
        assay_name="RNA",
    ).dump()
    return str(path)


def open_store(path, **kwargs):
    return scarf.DataStore(
        path,
        default_assay="RNA",
        min_features_per_cell=0,
        min_cells_per_feature=0,
        nthreads=1,
        **kwargs,
    )


@pytest.fixture(scope="module")
def feats(tmp_path_factory):
    path = write_store(tmp_path_factory.mktemp("grep") / "store.zarr", make_counts())
    return open_store(path).RNA.feats


@pytest.fixture
def store_path(tmp_path):
    return write_store(tmp_path / "store.zarr", make_counts())


# Patterns that upper-casing left intact (literal text, anchors, alternatives,
# upper-case escapes) select the same names as in 0.32.5, which upper-cased
# both the names and the pattern.
@pytest.mark.parametrize(
    "pattern, expected",
    [
        ("MT-|mt", ["MT-CO1", "MT-ND6", "MT1A", "MT2A", "MTHFR", "MTOR"]),
        ("^MT-|^mt", ["MT-CO1", "MT-ND6", "MT1A", "MT2A", "MTHFR", "MTOR"]),
        ("^MT-", ["MT-CO1", "MT-ND6"]),
        ("MT-", ["MT-CO1", "MT-ND6"]),
        ("mt-", ["MT-CO1", "MT-ND6"]),
        ("RPS|RPL|MRPS|MRPL", ["MRPS12", "RPL13", "RPS6"]),
        (
            "^MT-|^RPS|^RPL|^MRPS|^MRPL|^CCN|^HLA-|^H2-|^HIST",
            [
                "CCNB1",
                "H2-K1",
                "HIST1H1A",
                "HLA-A",
                "MRPS12",
                "MT-CO1",
                "MT-ND6",
                "RPL13",
                "RPS6",
            ],
        ),
        ("^RP[sl][0-9]+$", ["RPL13", "RPS6"]),
        ("actb$", ["ACTB"]),
        (r"\AMT-.*\Z", ["MT-CO1", "MT-ND6"]),
        (r"MT\S", ["MT-CO1", "MT-ND6", "MT1A", "MT2A", "MTHFR", "MTOR"]),
        ("XIST", []),
    ],
)
def test_patterns_without_lower_case_escapes_select_the_same_names_as_before(
    feats, pattern, expected
):
    assert feats.grep(pattern) == expected


# 0.32.5 upper-cased these patterns, which turned each escape into its
# opposite and the inline flag into an error.
@pytest.mark.parametrize(
    "pattern, expected",
    [
        (r"MT\d", ["MT1A", "MT2A"]),
        (r"MT\w", ["MT1A", "MT2A", "MTHFR", "MTOR"]),
        (r"MT\b", ["MT-CO1", "MT-ND6"]),
        (r"MT[^\s]", ["MT-CO1", "MT-ND6", "MT1A", "MT2A", "MTHFR", "MTOR"]),
        (r"^MT-\w+\d$", ["MT-CO1", "MT-ND6"]),
        (r"^mt-[a-z]{2}\d$", ["MT-CO1", "MT-ND6"]),
        (r"^RP[SL][\d]+$", ["RPL13", "RPS6"]),
        (r"^H\d-", ["H2-K1"]),
        (r"(?i)^mt-", ["MT-CO1", "MT-ND6"]),
    ],
)
def test_escapes_and_character_classes_keep_their_meaning(feats, pattern, expected):
    assert feats.grep(pattern) == expected


def test_grep_returns_sorted_unique_upper_case_names(feats):
    # "MT-CO1" and "mt-Co1" are two features with one upper-case name
    names = feats.grep("mt-co1|rp")
    assert names == ["MT-CO1", "RPL13", "RPS6"]
    assert isinstance(names, list)
    assert all(isinstance(name, str) for name in names)


def test_grep_result_finds_every_feature_with_a_matched_name(feats):
    index = feats.get_index_by(feats.grep("^MT-"), "names")
    assert sorted(index.tolist()) == MITOCHONDRIAL


def test_only_valid_leaves_out_inactive_features(feats):
    assert not feats.fetch_all("I")[GENES.index("MT-ND6")]
    assert feats.grep("^MT-", only_valid=True) == ["MT-CO1"]
    assert feats.grep("^MT-", only_valid=False) == ["MT-CO1", "MT-ND6"]


def test_invalid_pattern_raises(feats):
    with pytest.raises(re.error):
        feats.grep("MT-(")


def test_new_store_uses_the_default_patterns(store_path):
    counts = make_counts()
    ds = open_store(store_path)

    assert dict(ds.RNA.attrs["percentFeatures"]) == {
        "RNA_percentMito": "^MT-",
        "RNA_percentRibo": "RPS|RPL|MRPS|MRPL",
    }
    mito = ds.cells.fetch_all("RNA_percentMito")
    ribo = ds.cells.fetch_all("RNA_percentRibo")
    assert mito[0] == 20.0
    assert ribo[0] == 15.0
    np.testing.assert_allclose(mito, percent(counts, MITOCHONDRIAL), rtol=1e-12)
    np.testing.assert_allclose(ribo, percent(counts, RIBOSOMAL), rtol=1e-12)


def test_default_pattern_matches_mouse_genes_but_not_mtor(tmp_path):
    genes = ["mt-Co1", "mt-Nd1", "Mtor", "Mthfr", "Mt1", "Rps6", "Actb"]
    counts = np.random.default_rng(3).integers(1, 40, size=(N_CELLS, len(genes)))
    ds = open_store(write_store(tmp_path / "mouse.zarr", counts, genes))

    np.testing.assert_allclose(
        ds.cells.fetch_all("RNA_percentMito"), percent(counts, [0, 1]), rtol=1e-12
    )


def test_pattern_with_an_escape_selects_the_mitochondrial_genes(store_path):
    ds = open_store(store_path, mito_pattern=r"^MT-\w+\d$")

    assert ds.RNA.attrs["percentFeatures"]["RNA_percentMito"] == r"^MT-\w+\d$"
    np.testing.assert_allclose(
        ds.cells.fetch_all("RNA_percentMito"),
        percent(make_counts(), MITOCHONDRIAL),
        rtol=1e-12,
    )


def test_reopening_without_a_pattern_keeps_values_of_the_old_default(store_path):
    counts = make_counts()
    # 0.32.5 recorded this pattern when no pattern was passed
    ds = open_store(store_path, mito_pattern="MT-|mt")
    saved = ds.cells.fetch_all("RNA_percentMito")
    assert saved[0] == 40.0
    np.testing.assert_allclose(saved, percent(counts, STARTS_WITH_MT), rtol=1e-12)

    ds = open_store(store_path)

    assert ds.RNA.attrs["percentFeatures"]["RNA_percentMito"] == "MT-|mt"
    np.testing.assert_array_equal(ds.cells.fetch_all("RNA_percentMito"), saved)


@pytest.mark.parametrize(
    "argument, column, pattern, columns",
    [
        ("mito_pattern", "RNA_percentMito", "MTOR", [GENES.index("MTOR")]),
        ("ribo_pattern", "RNA_percentRibo", "RPS6$", [GENES.index("RPS6")]),
    ],
)
def test_reopening_without_a_pattern_keeps_values_of_a_custom_pattern(
    store_path, argument, column, pattern, columns
):
    ds = open_store(store_path, **{argument: pattern})
    saved = ds.cells.fetch_all(column)
    np.testing.assert_allclose(saved, percent(make_counts(), columns), rtol=1e-12)

    messages = []
    sink = logger.add(messages.append, level="INFO", format="{message}")
    try:
        ds = open_store(store_path)
    finally:
        logger.remove(sink)

    assert ds.RNA.attrs["percentFeatures"][column] == pattern
    np.testing.assert_array_equal(ds.cells.fetch_all(column), saved)
    kept = [m for m in messages if m.startswith(f"Keeping {column}")]
    assert len(kept) == 1
    assert f"'{pattern}'" in kept[0] and f"`{argument}`" in kept[0]


def test_reopening_with_another_pattern_recomputes(store_path):
    counts = make_counts()
    open_store(store_path, mito_pattern="MT-|mt", ribo_pattern="RPS6$")

    ds = open_store(store_path, mito_pattern="^MT-", ribo_pattern="RPS|RPL")

    assert dict(ds.RNA.attrs["percentFeatures"]) == {
        "RNA_percentMito": "^MT-",
        "RNA_percentRibo": "RPS|RPL",
    }
    mito = ds.cells.fetch_all("RNA_percentMito")
    assert mito[0] == 20.0
    np.testing.assert_allclose(mito, percent(counts, MITOCHONDRIAL), rtol=1e-12)
    np.testing.assert_allclose(
        ds.cells.fetch_all("RNA_percentRibo"),
        percent(counts, [GENES.index("RPS6"), GENES.index("Rpl13")]),
        rtol=1e-12,
    )


@pytest.mark.parametrize("reopen_pattern", [None, "^MT-"])
def test_saved_values_are_not_recomputed_for_the_saved_pattern(
    store_path, reopen_pattern
):
    ds = open_store(store_path, mito_pattern="^MT-")
    # A marker value shows whether the next open writes the column again
    marker = np.full(N_CELLS, -1.0)
    ds.cells.insert("RNA_percentMito", marker, overwrite=True)

    ds = open_store(store_path, mito_pattern=reopen_pattern)

    np.testing.assert_array_equal(ds.cells.fetch_all("RNA_percentMito"), marker)
    assert ds.RNA.attrs["percentFeatures"]["RNA_percentMito"] == "^MT-"


def test_empty_pattern_skips_the_percentage(store_path):
    ds = open_store(store_path, mito_pattern="")

    assert "RNA_percentMito" not in ds.cells.columns
    assert dict(ds.RNA.attrs["percentFeatures"]) == {
        "RNA_percentRibo": "RPS|RPL|MRPS|MRPL"
    }

    ds = open_store(store_path, mito_pattern="MTOR")
    saved = ds.cells.fetch_all("RNA_percentMito")
    ds = open_store(store_path, mito_pattern="")

    assert ds.RNA.attrs["percentFeatures"]["RNA_percentMito"] == "MTOR"
    np.testing.assert_array_equal(ds.cells.fetch_all("RNA_percentMito"), saved)


def test_store_without_mitochondrial_genes_gets_no_column(tmp_path):
    genes = ["MTOR", "MT1A", "RPS6", "ACTB"]
    counts = np.random.default_rng(5).integers(1, 40, size=(N_CELLS, len(genes)))
    path = write_store(tmp_path / "nomito.zarr", counts, genes)

    for _ in range(2):
        ds = open_store(path)
        assert "RNA_percentMito" not in ds.cells.columns
        assert ds.RNA.attrs["percentFeatures"]["RNA_percentMito"] == "^MT-"


def test_each_assay_keeps_or_computes_its_own_percentage(store_path):
    counts = make_counts()
    open_store(store_path, mito_pattern="MTOR")
    # A second RNA-type assay that has no saved percentage. Its name sorts
    # before "RNA", so it is handled first.
    other_genes = ["mt-Nd1", "Mtor", "Actb"]
    other_counts = np.random.default_rng(9).integers(1, 40, size=(N_CELLS, 3))
    group = zarr.open(store_path, mode="r+")
    counts_array = create_zarr_count_assay(
        group,
        "GeneActivity",
        None,
        (1000, 1000),
        N_CELLS,
        ["a", "b", "c"],
        other_genes,
        "uint32",
    )
    counts_array[:] = other_counts.astype(np.uint32)

    ds = open_store(store_path)

    assert ds.assay_names == ["GeneActivity", "RNA"]
    assert ds.RNA.attrs["percentFeatures"]["RNA_percentMito"] == "MTOR"
    np.testing.assert_allclose(
        ds.cells.fetch_all("RNA_percentMito"),
        percent(counts, [GENES.index("MTOR")]),
        rtol=1e-12,
    )
    assert (
        ds.GeneActivity.attrs["percentFeatures"]["GeneActivity_percentMito"] == "^MT-"
    )
    np.testing.assert_allclose(
        ds.cells.fetch_all("GeneActivity_percentMito"),
        percent(other_counts, [0]),
        rtol=1e-12,
    )
