"""H5AD inspection: which matrix holds the counts and which keys read the file.

The files are written with anndata and h5py, and each result is compared with
what went into the file. Most tests come from CyteArc's tests of the same
inspector; the expected warnings say what a Scarf import does.
"""

from pathlib import Path
from typing import Any

import anndata
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csc_matrix, csr_matrix

import scarf
import scarf._readers._h5ad_inspect as inspection_module
from scarf._readers._h5ad_inspect import (
    _dense_counts,
    _MatrixCandidate,
    _name_tier,
    _read_text_scalar,
    _sample_windows,
    _sampled_counts,
    _sparse_counts,
)
from scarf.readers import H5adInspectResult, inspect_h5ad


def _text(*values: bytes) -> np.ndarray:
    """Return byte strings as AnnData writes text, of variable length, which h5py reads as bytes."""
    return np.array(values, dtype=h5py.string_dtype())


def _write_sparse_group(parent, key, values, *, encoding_type="csr_matrix"):
    matrix_type = csc_matrix if encoding_type in {"csc", "csc_matrix"} else csr_matrix
    matrix = matrix_type(values)
    sparse = parent.create_group(key)
    sparse.attrs["encoding-type"] = encoding_type
    sparse.attrs["encoding-version"] = "0.1.0"
    sparse.attrs["shape"] = matrix.shape
    sparse.create_dataset("data", data=matrix.data)
    sparse.create_dataset("indices", data=matrix.indices.astype(np.int64))
    sparse.create_dataset("indptr", data=matrix.indptr.astype(np.int64))
    return matrix


def _inspect_file(tmp_path, build, **kwargs) -> H5adInspectResult:
    """Write an H5AD file through ``build`` and inspect it."""
    path = tmp_path / "inspected.h5ad"
    with h5py.File(path, mode="w") as h5:
        build(h5)
    return inspect_h5ad(str(path), **kwargs)


def _h5ad_with(path: Path, members: dict[str, Any]) -> str:
    """Write a four-cell, three-gene H5AD file, then replace the given members.

    Each key is a member's path in the file. A dict writes a group of those
    datasets, such as the values and mask of an index, and None removes the
    member.
    """
    adata = anndata.AnnData(csr_matrix(np.ones((4, 3), dtype=np.float32)))
    adata.obs_names = [f"c{index}" for index in range(4)]
    adata.var_names = [f"g{index}" for index in range(3)]
    adata.write_h5ad(path)
    with h5py.File(path, "r+") as h5:
        for location, data in members.items():
            if location in h5:
                del h5[location]
            if isinstance(data, dict):
                group = h5.create_group(location)
                for name, values in data.items():
                    group.create_dataset(name, data=values)
            elif data is not None:
                h5.create_dataset(location, data=data)
    return str(path)


def _write_matrices(path: Path, matrices: dict, n_cells: int, n_genes: int) -> str:
    """Write an H5AD file whose ``matrices`` are its candidate count matrices."""
    adata = anndata.AnnData(
        X=matrices.pop("X", None),
        obs=pd.DataFrame(index=[f"c{index}" for index in range(n_cells)]),
        var=pd.DataFrame(index=[f"g{index}" for index in range(n_genes)]),
    )
    for name, values in matrices.items():
        adata.layers[name] = values
    adata.write_h5ad(path)
    return str(path)


def test_inspection_is_exported_from_the_package_and_the_readers_module() -> None:
    assert scarf.inspect_h5ad is inspect_h5ad
    assert scarf.H5adInspectResult is H5adInspectResult
    assert {"inspect_h5ad", "H5adInspectResult"} <= set(scarf.readers.__all__)


# Which values are counts.


@pytest.mark.parametrize(
    ("values", "integer_like", "total"),
    [
        (np.asarray([1, 2, 3], dtype=np.int32), True, 6.0),
        (np.asarray([1, -2, 3], dtype=np.int32), False, 0.0),
        (np.asarray([0.0, 2.0, 4.0]), True, 6.0),
        (np.asarray([1.0, 2.0, np.nan]), False, 0.0),
        # Infinity is non-negative, and rounds to itself.
        (np.asarray([1.0, 2.0, np.inf]), False, 0.0),
        (np.asarray([1.0, 2.0, -3.0]), False, 0.0),
        (np.asarray([1.0, 2.5]), False, 0.0),
        # A value within 1e-8 of a whole number is not whole.
        (np.asarray([1.0, 2.0 + 1e-10]), False, 0.0),
        (np.asarray([], dtype=np.float32), False, 0.0),
        # Stored zeros alone are no evidence of counts.
        (np.asarray([0.0, 0.0, 0.0]), False, 0.0),
        (np.asarray([0, 0], dtype=np.uint8), False, 0.0),
        # A boolean is the count 0 or 1.
        (np.asarray([True, False, True, True]), True, 3.0),
        (np.asarray([False, False]), False, 0.0),
    ],
)
def test_sampled_counts_must_be_finite_non_negative_whole_and_not_all_zero(
    tmp_path, values, integer_like, total
):
    path = tmp_path / "values.h5"
    with h5py.File(path, "w") as h5:
        h5.create_dataset("data", data=values)
    with h5py.File(path, "r") as h5:
        assert _sparse_counts(h5["data"]) == (integer_like, total)


@pytest.mark.parametrize(
    "values",
    [
        [0.0, 1.0, 7.0],
        [1.0, 2.0 + 1e-10],
        [3.0 - 1e-12, 1.0],
        [1e-9],
        [4.0, 0.5],
        [16777216.0, 3.0],
    ],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_value_is_whole_only_when_it_equals_its_integer_part(values, dtype) -> None:
    sample = np.asarray(values, dtype=dtype)

    # Python tells a whole float without NumPy.
    whole = all(float(value).is_integer() for value in sample.tolist())
    assert _sampled_counts(sample) is whole


def test_sampled_values_must_be_numbers_or_booleans() -> None:
    # Stored text is not counts, even when it spells whole numbers.
    assert _sampled_counts(np.asarray([b"1", b"2"])) is False
    assert _sampled_counts(np.asarray(["1", "2"])) is False
    assert _sampled_counts(np.asarray([], dtype=np.float32)) is False
    assert _sampled_counts(np.asarray([0, 3], dtype=np.uint8)) is True
    assert _sampled_counts(np.asarray([True, False])) is True


def test_sample_windows_spread_over_the_values() -> None:
    assert _sample_windows(0, 4) == []
    assert _sample_windows(3, 10) == [slice(0, 3)]
    windows = _sample_windows(100_000, 1024)
    assert len(windows) == 32
    assert windows[0] == slice(0, 1024)
    assert windows[-1] == slice(100_000 - 1024, 100_000)
    # Every window holds 1,024 values, and they start at the multiples of
    # 98,976 / 31, rounded down.
    assert {window.stop - window.start for window in windows} == {1024}
    assert set(np.diff([window.start for window in windows]).tolist()) == {3192, 3193}


def test_sample_windows_reach_the_end_of_more_values_than_32_bits_count() -> None:
    size = 2**33 + 5
    windows = _sample_windows(size, 1024)

    assert len(windows) == 32
    assert windows[0] == slice(0, 1024)
    assert windows[-1] == slice(size - 1024, size)
    assert all(0 <= window.start < window.stop <= size for window in windows)


def test_dense_matrix_without_columns_holds_no_counts(tmp_path) -> None:
    path = tmp_path / "dense.h5"
    with h5py.File(path, "w") as h5:
        h5.create_dataset("wide", data=np.zeros((3, 0)))
        h5.create_dataset("counts", data=np.asarray([[1, 2], [3, 4]], dtype=np.uint8))
        h5.create_dataset("fractions", data=np.asarray([[1.0, 2.5], [3.0, 4.0]]))
    with h5py.File(path, "r") as h5:
        assert _dense_counts(h5["wide"]) == (False, 0.0)
        assert _dense_counts(h5["counts"]) == (True, 10.0)
        assert _dense_counts(h5["fractions"]) == (False, 0.0)


def test_inspection_samples_values_across_the_whole_matrix(tmp_path) -> None:
    # Whole values first, fractions after them: neither the first window of
    # 1,024 sparse values nor the first 20 dense rows holds a fraction.
    values = np.ones((40, 50), dtype=np.float32)
    values[21:] = 0.5
    dense = values.copy()
    dense[:10] = 0
    path = tmp_path / "sampled.h5ad"
    with h5py.File(path, "w") as h5:
        _write_sparse_group(h5, "X", values)
        h5.create_group("layers").create_dataset("dense", data=dense)
        h5.create_group("obs").create_dataset(
            "_index", data=np.asarray([f"c{index}".encode() for index in range(40)])
        )

    with h5py.File(path, "r") as h5:
        candidates = inspection_module._matrix_candidates(h5)
    # Matrices without counts estimate no total and rank by their name.
    assert candidates == [
        _MatrixCandidate("X", "csr", (40, 50), integerLike=False),
        _MatrixCandidate("layers/dense", "dense", (40, 50), integerLike=False),
    ]


# Which matrix is chosen.


@pytest.mark.parametrize(
    ("key", "tier"),
    [
        ("raw/X", 0),
        ("raw.X", 0),
        ("layers/counts", 0),
        ("layers/Raw_Counts", 0),
        ("X", 1),
        ("layers/spliced", 2),
        ("layers/matrix", 3),
        ("raw/layers/counts", 3),
        ("layers/unspliced", 4),
        ("layers/ambiguous", 4),
    ],
)
def test_count_matrix_names_rank_by_convention(key, tier) -> None:
    assert _name_tier(key) == tier


@pytest.mark.parametrize(
    ("layers", "chosen"),
    [
        # A counts layer outranks integer X, which outranks spliced counts.
        ({"X": 2, "counts": 1, "spliced": 3}, "layers/counts"),
        ({"X": 1, "spliced": 3, "unspliced": 5}, "X"),
        ({"spliced": 1, "unspliced": 5, "ambiguous": 9}, "layers/spliced"),
        # Matrices of one tier rank by their total counts.
        ({"first": 1, "second": 4}, "layers/second"),
        ({"raw_counts": 1, "counts": 3}, "layers/counts"),
    ],
)
def test_inspection_prefers_conventional_count_names(tmp_path, layers, chosen):
    rng = np.random.default_rng(1)
    matrices = {
        name: csr_matrix(rng.poisson(scale, size=(20, 6)).astype(np.float32))
        for name, scale in layers.items()
    }
    path = _write_matrices(tmp_path / "counts.h5ad", matrices, 20, 6)

    inspection = inspect_h5ad(path)

    assert inspection.matrixKey == chosen
    assert inspection.integerLike is True
    assert (inspection.nCells, inspection.nFeatures) == (20, 6)


def test_inspection_chooses_the_total_counts_of_velocity_data(
    tmp_path, scarf_warnings
) -> None:
    rng = np.random.default_rng(0)
    spliced = rng.poisson(3, size=(30, 10))
    unspliced = rng.poisson(1, size=(30, 10))
    ambiguous = rng.poisson(0.2, size=(30, 10))

    def normalized(values):
        totals = values.sum(axis=1, keepdims=True).clip(1)
        return csr_matrix(np.log1p(values / totals * 1e4).astype(np.float32))

    path = _write_matrices(
        tmp_path / "velocity.h5ad",
        {
            "X": normalized(spliced + unspliced),
            "spliced": normalized(spliced),
            "unspliced": normalized(unspliced),
            "ambiguous": csr_matrix(ambiguous),
            "matrix": csr_matrix(spliced + unspliced + ambiguous),
        },
        30,
        10,
    )
    inspection = inspect_h5ad(path)

    # A tie by name would fall to the alphabetically first layer, the
    # ambiguous reads.
    assert inspection.matrixKey == "layers/matrix"
    assert inspection.matrixCandidates[:2] == ("layers/matrix", "layers/ambiguous")
    assert set(inspection.matrixCandidates[2:]) == {
        "X",
        "layers/spliced",
        "layers/unspliced",
    }
    assert inspection.layers == ("ambiguous", "matrix", "spliced", "unspliced")
    (warning,) = [
        m for m in scarf_warnings if "Several matrices hold integer counts" in m
    ]
    assert warning.startswith(
        "Several matrices hold integer counts: layers/matrix (about "
    )
    assert "layers/ambiguous (about " in warning
    assert warning.endswith(
        "inspect_h5ad chose layers/matrix; review the choice and pass matrix_key "
        "to choose another"
    )
    scarf_warnings.clear()
    forced = inspect_h5ad(path, matrix_key="layers/ambiguous")
    assert forced.matrixKey == "layers/ambiguous"
    assert forced.matrixCandidates == inspection.matrixCandidates
    assert not any("Several matrices" in message for message in scarf_warnings)


def test_a_matrix_key_that_names_no_candidate_is_refused(tmp_path) -> None:
    path = _write_matrices(
        tmp_path / "counts.h5ad",
        {"X": csr_matrix(np.ones((4, 3), dtype=np.float32))},
        4,
        3,
    )

    with pytest.raises(
        ValueError, match=r"matrix_key 'layers/counts' not found\. Available: X$"
    ):
        inspect_h5ad(path, matrix_key="layers/counts")


def test_inspection_skips_a_null_x(tmp_path) -> None:
    rng = np.random.default_rng(2)
    counts = csr_matrix(rng.poisson(2, size=(20, 6)).astype(np.float32))
    path = _write_matrices(tmp_path / "null_x.h5ad", {"counts": counts}, 20, 6)
    # anndata before 0.13 writes X=None as a null dataspace without a shape.
    with h5py.File(path, "r+") as h5:
        if "X" in h5:
            del h5["X"]
        h5.create_dataset("X", data=h5py.Empty("f4"))
        h5["X"].attrs["encoding-type"] = "null"
        h5["X"].attrs["encoding-version"] = "0.1.0"

    inspection = inspect_h5ad(path)

    assert inspection.matrixKey == "layers/counts"
    assert inspection.matrixCandidates == ("layers/counts",)


def test_a_file_without_counts_says_so_and_warns_of_no_competition(
    tmp_path, scarf_warnings
) -> None:
    rng = np.random.default_rng(2)
    normalized = csr_matrix(rng.random((6, 4)).astype(np.float32))
    path = _write_matrices(
        tmp_path / "normalized.h5ad",
        {"X": normalized, "scaled": normalized.copy()},
        6,
        4,
    )
    inspection = inspect_h5ad(path)

    assert inspection.integerLike is False
    assert (inspection.matrixKey, inspection.matrixCandidates) == (
        "X",
        ("X", "layers/scaled"),
    )
    assert scarf_warnings == []

    # Counts in a layer that the features do not describe cannot be chosen,
    # so they do not compete with the chosen matrix either.
    with h5py.File(path, "r+") as h5:
        h5["layers"].create_dataset("counts", data=rng.poisson(2, size=(6, 5)))
    inspection = inspect_h5ad(path)

    assert inspection.integerLike is False
    assert (inspection.matrixKey, inspection.matrixCandidates) == (
        "X",
        ("layers/counts", "X", "layers/scaled"),
    )
    (warning,) = scarf_warnings
    assert warning == (
        "Ignoring matrix candidate layers/counts: feature metadata group `var` "
        "length 4 does not match feature count 5"
    )


def test_a_matrix_of_zeros_never_ranks_before_counts(tmp_path) -> None:
    rng = np.random.default_rng(4)
    counts = rng.poisson(2, size=(20, 6)).astype(np.float32)
    counts[:, 0] += 1
    path = _write_matrices(
        tmp_path / "zeros.h5ad",
        {"X": np.zeros((20, 6), dtype=np.float32), "spliced": csr_matrix(counts)},
        20,
        6,
    )

    inspection = inspect_h5ad(path)

    # X outranks a spliced layer by name, but it holds no counts.
    assert inspection.matrixKey == "layers/spliced"
    assert inspection.matrixCandidates == ("layers/spliced", "X")


@pytest.mark.parametrize("layout", ["sparse", "dense"])
def test_a_boolean_matrix_is_a_candidate_that_holds_counts(tmp_path, layout) -> None:
    values = np.array([[True, False], [False, True], [True, True]])

    def build(h5):
        if layout == "sparse":
            _write_sparse_group(h5, "X", values)
        else:
            h5.create_dataset("X", data=values)
        h5.create_group("obs").create_dataset(
            "_index", data=np.array([b"c0", b"c1", b"c2"])
        )

    inspection = _inspect_file(tmp_path, build)

    assert inspection.matrixCandidates == ("X",)
    assert inspection.integerLike is True
    assert (inspection.nCells, inspection.nFeatures) == (3, 2)


def test_sparse_values_without_entries_are_not_integer_like(tmp_path) -> None:
    def build(h5):
        # A sparse matrix without entries holds no evidence of counts.
        _write_sparse_group(h5, "X", np.zeros((2, 2), dtype=np.float32))
        h5.create_group("obs").create_dataset("_index", data=np.array([b"c0", b"c1"]))

    inspection = _inspect_file(tmp_path, build)

    assert inspection.matrixEncoding == "csr"
    assert inspection.integerLike is False


def test_dense_candidates_are_numeric_and_two_dimensional(tmp_path) -> None:
    def build(h5):
        h5.create_dataset("X", data=np.array([[1, 0], [0, 2]], dtype=np.int32))
        layers = h5.create_group("layers")
        # A text grid, a vector and a cube are no count matrix candidates.
        layers.create_dataset("labels", data=np.array([[b"a", b"b"], [b"c", b"d"]]))
        layers.create_dataset("vector", data=np.arange(2))
        layers.create_dataset("cube", data=np.zeros((2, 2, 2)))
        h5.create_group("obs").create_dataset("_index", data=np.array([b"c0", b"c1"]))

    inspection = _inspect_file(tmp_path, build)
    assert inspection.matrixCandidates == ("X",)
    assert inspection.matrixEncoding == "dense"
    assert inspection.integerLike is True
    assert inspection.layers == ("cube", "labels", "vector")

    def build_empty(h5):
        h5.create_dataset("X", data=np.zeros((0, 3), dtype=np.float32))

    empty = _inspect_file(tmp_path, build_empty)
    assert (empty.nCells, empty.nFeatures) == (0, 3)
    # An empty matrix offers no sample to call integer-like.
    assert empty.integerLike is False


def test_matrices_in_the_annotation_groups_are_no_candidates(tmp_path) -> None:
    counts = np.array([[1, 0, 2], [0, 3, 0]], dtype=np.uint16)

    def build(h5):
        _write_sparse_group(h5, "X", counts)
        h5.create_group("obs").create_dataset("_index", data=np.array([b"c0", b"c1"]))
        graph = np.array([[0, 1], [1, 0]], dtype=np.uint16)
        _write_sparse_group(h5, "obsp/connectivities", graph)
        _write_sparse_group(h5, "varp/correlation", np.eye(3, dtype=np.uint16))
        _write_sparse_group(h5, "uns/neighbors/distances", graph)
        # Two-dimensional whole numbers, one row for each cell or feature.
        for group, rows in (
            ("obsm", 2),
            ("obs", 2),
            ("varm", 3),
            ("var", 3),
            ("raw/varm", 3),
            ("raw/var", 3),
            ("raw.varm", 3),
            ("raw.var", 3),
        ):
            h5.require_group(group).create_dataset(
                "X_pca", data=np.ones((rows, 4), dtype=np.uint16)
            )

    inspection = _inspect_file(tmp_path, build)

    assert inspection.matrixCandidates == ("X",)
    assert (inspection.nCells, inspection.nFeatures) == (2, 3)


def test_a_matrix_stored_by_columns_is_reported_as_csc(tmp_path) -> None:
    values = np.array([[1, 0, 2], [0, 3, 0], [4, 0, 5], [0, 6, 0]], dtype=np.uint16)

    def build(h5):
        _write_sparse_group(h5, "X", values, encoding_type="csc_matrix")
        layers = h5.create_group("layers")
        # Files written before AnnData 0.7 name the layout in h5sparse_format.
        older = _write_sparse_group(layers, "older", values, encoding_type="csc")
        del layers["older"].attrs["encoding-type"]
        del layers["older"].attrs["shape"]
        layers["older"].attrs["h5sparse_format"] = "csc"
        layers["older"].attrs["h5sparse_shape"] = older.shape
        h5.create_group("obs").create_dataset(
            "_index", data=np.array([b"c0", b"c1", b"c2", b"c3"])
        )
        h5.create_group("var").create_dataset(
            "_index", data=np.array([b"g0", b"g1", b"g2"])
        )

    path = tmp_path / "inspected.h5ad"
    inspection = _inspect_file(tmp_path, build)
    older = inspect_h5ad(str(path), matrix_key="layers/older")

    for result in (inspection, older):
        assert result.matrixEncoding == "csc"
        assert result.integerLike is True
        # The shape is that of the matrix, cells by features, in either layout.
        assert (result.nCells, result.nFeatures) == (4, 3)
    assert inspection.matrixKey == "X"
    assert older.matrixKey == "layers/older"
    # The pointers of a CSC matrix count the features, not the cells.
    with h5py.File(path, "r") as h5:
        assert h5["X/indptr"].shape == (4,)


@pytest.mark.parametrize(
    ("missing_attribute", "reason"),
    [
        ("encoding-type", "with unknown encoding: X"),
        ("shape", "without a shape attribute: X"),
    ],
)
def test_sparse_groups_need_an_encoding_and_a_shape(
    tmp_path, scarf_warnings, missing_attribute, reason
):
    matrix = csr_matrix(np.array([[1, 0, 2], [0, 3, 0], [4, 0, 5]], dtype=np.uint16))

    def build(h5):
        sparse = h5.create_group("X")
        sparse.create_dataset("data", data=matrix.data)
        sparse.create_dataset("indices", data=matrix.indices.astype(np.int64))
        sparse.create_dataset("indptr", data=matrix.indptr.astype(np.int64))
        attributes = {"encoding-type": "csr_matrix", "shape": matrix.shape}
        del attributes[missing_attribute]
        sparse.attrs.update(attributes)
        h5.create_group("obs").create_dataset(
            "cell_id", data=np.array([b"a", b"b", b"c"])
        )

    with pytest.raises(ValueError, match="No sparse or numeric 2D matrix"):
        _inspect_file(tmp_path, build)
    (warning,) = scarf_warnings
    assert warning == (
        f"Ignoring sparse matrix candidate {reason}. H5adReader still reads the "
        "matrix when matrix_key names it"
    )


def test_a_sparse_group_of_another_encoding_is_left_out(tmp_path) -> None:
    def build(h5):
        _write_sparse_group(h5, "X", np.eye(2, dtype=np.uint8), encoding_type="coo")
        h5.create_group("layers").create_dataset(
            "counts", data=np.eye(2, dtype=np.uint8)
        )

    assert _inspect_file(tmp_path, build).matrixCandidates == ("layers/counts",)


def test_a_file_without_a_numeric_matrix_is_refused(tmp_path) -> None:
    def build(h5):
        h5.create_group("obs").create_dataset("barcode", data=np.array([b"c0"]))
        h5.create_group("var").create_dataset("gene_ids", data=np.array([b"g0"]))

    with pytest.raises(ValueError, match="No sparse or numeric 2D matrix"):
        _inspect_file(tmp_path, build)


def test_matrix_and_layer_names_that_are_not_utf8_are_left_out(
    tmp_path, monkeypatch, scarf_warnings
) -> None:
    monkeypatch.chdir(tmp_path)
    path = _h5ad_with(Path("names.h5ad"), {})
    with h5py.File(path, "r+") as h5:
        layers = h5.require_group("layers")
        layers.create_dataset(b"c\xe9", data=np.ones((4, 3), dtype=np.float32))
        layers.create_dataset("counts", data=np.ones((4, 3), dtype=np.float32))
        _write_sparse_group(layers, b"s\xe9", np.ones((4, 3), dtype=np.float32))
        h5.require_group("uns").create_dataset(b"u\xe9", data=np.arange(3))
        h5.require_group("obsm").create_dataset(b"X_\xe9", data=np.ones((4, 2)))

    inspection = inspect_h5ad(path)

    # A matrix that no reader argument can name is no candidate.
    for layer in ("c", "s"):
        assert (
            f"Ignoring matrix candidate b'layers/{layer}\\xe9': its path is not UTF-8 "
            "text" in scarf_warnings
        )
    assert inspection.layers == ("counts",)
    assert set(inspection.matrixCandidates) == {"X", "layers/counts"}


# Which feature table describes the matrix.


def test_inspection_prefers_dimension_matched_raw_counts(tmp_path) -> None:
    def build(h5):
        _write_sparse_group(
            h5, "X", np.array([[0.1, 0.0], [0.0, 1.5]], dtype=np.float32)
        )
        _write_sparse_group(
            h5, "raw/X", np.array([[1, 0, 3], [0, 2, 0]], dtype=np.uint16)
        )
        h5.create_group("layers").create_dataset(
            "scaled", data=np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        )
        obs = h5.create_group("obs")
        obs.create_dataset("barcode", data=np.array([b"cell-a", b"cell-b"]))
        obs.create_dataset("batch", data=np.array([0, 1], dtype=np.int8))
        obs.create_group("categories").create_dataset(
            "batch", data=np.array([b"A", b"B"])
        )
        h5.create_group("var").create_dataset("gene_ids", data=np.array([b"v1", b"v2"]))
        raw_var = h5.create_group("raw/var")
        raw_var.create_dataset(
            "gene_ids",
            data=np.array([b"ENSG00000000001", b"ENSG00000000002", b"AB-1"]),
        )
        raw_var.create_dataset(
            "gene_symbol", data=np.array([b"GENE1", b"GENE2", b"CD3"])
        )
        raw_var.create_dataset(
            "feature_types",
            data=np.array(
                [b"Gene Expression", b"Gene Expression", b"Antibody Capture"]
            ),
        )
        uns = h5.create_group("uns")
        uns.create_dataset("title", data=np.bytes_("Discovery fixture"))
        uns.create_dataset("citation", data=np.bytes_("Synthetic citation"))

    inspection = _inspect_file(tmp_path, build)

    assert inspection.matrixKey == "raw/X"
    assert inspection.matrixCandidates == ("raw/X", "layers/scaled", "X")
    assert inspection.matrixEncoding == "csr"
    assert inspection.integerLike is True
    assert inspection.cellAttrsKey == "obs"
    assert inspection.featureAttrsKey == "raw/var"
    assert inspection.cellIdsKey == "barcode"
    assert inspection.featureIdsKey == "gene_ids"
    assert inspection.featureNameKey == "gene_symbol"
    assert inspection.categoryNamesKey == "categories"
    assert inspection.assaySplitKey == "feature_types"
    assert inspection.suggestedAssays == {"RNA": 2, "ADT": 1}
    assert inspection.layers == ("scaled",)
    assert inspection.title == "Discovery fixture"
    assert inspection.description == "Synthetic citation"
    assert (inspection.nCells, inspection.nFeatures) == (2, 3)
    assert inspection.to_reader_kwargs() == {
        "h5ad_fn": str(tmp_path / "inspected.h5ad"),
        "cell_attrs_key": "obs",
        "cell_ids_key": "barcode",
        "feature_attrs_key": "raw/var",
        "feature_ids_key": "gene_ids",
        "feature_name_key": "gene_symbol",
        "matrix_key": "raw/X",
        "category_names_key": "categories",
    }


def test_a_raw_matrix_that_raw_var_does_not_fit_is_left_out(
    tmp_path, scarf_warnings
) -> None:
    def build(h5):
        # raw/X is integer and ranks first, but raw/var holds two features
        # for its three columns.
        _write_sparse_group(h5, "raw/X", np.array([[1, 0, 3], [0, 2, 0]], np.uint16))
        h5.create_group("raw/var").create_dataset(
            "gene_ids", data=np.array([b"r1", b"r2"])
        )
        _write_sparse_group(h5, "X", np.array([[1, 0], [0, 2]], np.uint16))
        h5.create_group("var").create_dataset("gene_ids", data=np.array([b"a", b"b"]))
        h5.create_group("obs").create_dataset("_index", data=np.array([b"c0", b"c1"]))

    inspection = _inspect_file(tmp_path, build)

    assert (inspection.matrixKey, inspection.featureAttrsKey) == ("X", "var")
    assert (
        "Ignoring matrix candidate raw/X: feature metadata group `raw/var` "
        "length 2 does not match feature count 3" in scarf_warnings
    )


def test_x_keeps_var_beside_a_raw_var_of_another_length(tmp_path) -> None:
    def build(h5):
        _write_sparse_group(h5, "X", np.array([[1, 0], [0, 2]], dtype=np.uint16))
        h5.create_group("obs").create_dataset("barcode", data=np.array([b"c1", b"c2"]))
        var = h5.create_group("var")
        var.create_dataset(
            "opaque_long", data=np.array([b"ENSG00000000001", b"ENSG00000000002"])
        )
        var.create_dataset("opaque_short", data=np.array([b"G1", b"G2"]))
        h5.create_group("raw/var").create_dataset(
            "gene_ids", data=np.array([b"raw1", b"raw2", b"raw3"])
        )

    inspection = _inspect_file(tmp_path, build)

    assert inspection.featureAttrsKey == "var"
    # Without a conventional name, the longer unique text holds the IDs and
    # the shorter the names.
    assert inspection.featureIdsKey == "opaque_long"
    assert inspection.featureNameKey == "opaque_short"


@pytest.mark.parametrize(
    ("matrix", "table", "other"),
    [("raw/X", "raw/var", "var"), ("raw.X", "raw.var", "var"), ("X", "var", "raw/var")],
)
def test_a_matrix_without_its_table_borrows_the_one_that_fits(
    tmp_path, matrix, table, other
) -> None:
    def build(h5):
        _write_sparse_group(h5, matrix, np.array([[1, 0, 3], [0, 2, 0]], np.uint16))
        h5.create_group(other).create_dataset(
            "gene_ids", data=np.array([b"a", b"b", b"c"])
        )
        h5.create_group("obs").create_dataset("_index", data=np.array([b"c0", b"c1"]))

    inspection = _inspect_file(tmp_path, build)

    # The matrix has no table of its own, so it takes the one of its three
    # features.
    assert (inspection.matrixKey, inspection.featureAttrsKey) == (matrix, other)
    assert inspection.featureIdsKey == "gene_ids"


def test_matrices_that_no_feature_table_fits_are_refused(
    tmp_path, scarf_warnings
) -> None:
    def build(h5):
        _write_sparse_group(h5, "raw/X", np.array([[1, 0, 3], [0, 2, 0]], np.uint16))
        _write_sparse_group(h5, "X", np.array([[1, 0, 3], [0, 2, 0]], np.uint16))
        h5.create_group("var").create_dataset("gene_ids", data=np.array([b"a", b"b"]))
        h5.create_group("obs").create_dataset("_index", data=np.array([b"c0", b"c1"]))

    with pytest.raises(
        ValueError, match="No matrix candidate matches the obs and var dimensions"
    ):
        _inspect_file(tmp_path, build)
    # raw/X has no raw/var and var does not match it; X does not match var.
    assert (
        "Ignoring matrix candidate raw/X: no feature metadata group has 3 rows"
        in scarf_warnings
    )


def test_a_matrix_of_other_cells_than_obs_is_left_out(tmp_path, scarf_warnings):
    def build(h5):
        _write_sparse_group(
            h5, "X", np.array([[1, 0], [0, 2], [3, 0]], dtype=np.uint16)
        )
        _write_sparse_group(
            h5.create_group("layers"),
            "counts",
            np.array([[1, 0], [0, 2]], dtype=np.uint16),
        )
        h5.create_group("obs").create_dataset("barcode", data=np.array([b"c0", b"c1"]))
        h5.create_group("var").create_dataset("gene_ids", data=np.array([b"g0", b"g1"]))

    inspection = _inspect_file(tmp_path, build)

    assert inspection.matrixKey == "layers/counts"
    assert (inspection.nCells, inspection.nFeatures) == (2, 2)
    assert scarf_warnings == []

    with pytest.raises(ValueError, match="No matrix candidate matches"):
        inspect_h5ad(str(tmp_path / "inspected.h5ad"), matrix_key="X")
    assert scarf_warnings == [
        "Ignoring matrix candidate X: 3 rows do not match obs length 2"
    ]


def test_inspection_counts_the_cells_of_a_column_when_the_index_holds_no_rows(
    tmp_path, scarf_warnings
) -> None:
    def build(h5):
        h5.create_dataset("X", data=np.ones((3, 2), dtype=np.float32))
        # The conventional name ranks first, but it holds two cells.
        h5.create_group("layers").create_dataset(
            "counts", data=np.ones((2, 2), dtype=np.float32)
        )
        obs = h5.create_group("obs")
        # The index names a group of no known encoding, which holds no rows.
        obs.attrs["_index"] = "cell_id"
        obs.create_group("cell_id").create_dataset("x", data=np.arange(5))
        obs.create_dataset("batch", data=np.array([1, 2, 3]))
        var = h5.create_group("var")
        var.attrs["_index"] = "_index"
        var.create_dataset("_index", data=_text(b"g0", b"g1"))

    inspection = _inspect_file(tmp_path, build)

    # The obs table holds the three cells of its column 'batch'.
    assert inspection.matrixKey == "X"
    assert inspection.nCells == 3
    assert (
        "Ignoring matrix candidate layers/counts: 2 rows do not match obs length 3"
        in scarf_warnings
    )


def test_table_lengths_come_from_the_named_index_and_from_categorical_codes(
    tmp_path,
) -> None:
    def build(h5):
        _write_sparse_group(h5, "X", np.array([[1, 0, 2], [0, 3, 0]], dtype=np.uint16))
        obs = h5.create_group("obs")
        obs.attrs["_index"] = "barcode"
        barcode = obs.create_group("barcode")
        barcode.create_dataset("codes", data=np.array([0, 1], dtype=np.int8))
        barcode.create_dataset("categories", data=np.array([b"c0", b"c1"]))
        obs.create_dataset("batch", data=np.array([0, 1], dtype=np.int8))
        var = h5.create_group("var")
        var.attrs["_index"] = "gene_ids"
        var.create_dataset("gene_ids", data=np.array([b"g0", b"g1", b"g2"]))
        var.create_dataset("gene_symbol", data=np.array([b"A", b"B", b"C"]))

    inspection = _inspect_file(tmp_path, build)

    assert (inspection.nCells, inspection.nFeatures) == (2, 3)
    assert inspection.cellIdsKey == "barcode"
    assert inspection.featureIdsKey == "gene_ids"
    assert inspection.featureNameKey == "gene_symbol"


def test_a_matrix_without_var_keeps_the_conventional_keys(tmp_path) -> None:
    def build(h5):
        _write_sparse_group(h5, "X", np.array([[1, 0], [0, 2]], dtype=np.uint16))
        h5.create_group("obs").create_dataset("barcode", data=np.array([b"c0", b"c1"]))

    inspection = _inspect_file(tmp_path, build)

    assert inspection.featureAttrsKey == "var"
    assert (inspection.featureIdsKey, inspection.featureNameKey) == ("_index", "_index")
    assert (inspection.nCells, inspection.nFeatures) == (2, 2)


# Which columns hold the IDs and the names.


def test_inspection_reads_indexes_that_anndata_writes(tmp_path) -> None:
    n_cells, n_genes = 8, 4
    obs = pd.DataFrame(
        {
            "sample": pd.Categorical(["s1"] * 4 + ["s2"] * 4),
            # A unique numeric column must not be mistaken for the cell IDs.
            "n_genes": np.arange(n_cells, dtype=np.int64) * 10,
        },
        index=[f"AAACCTG-{index}" for index in range(n_cells)],
    )
    var = pd.DataFrame(
        {
            "gene_symbols": [f"SYM{index}" for index in range(n_genes)],
            "feature_types": pd.Categorical(["Gene Expression"] * n_genes),
        },
        index=[f"ENSG{index:05d}" for index in range(n_genes)],
    )
    path = tmp_path / "anndata.h5ad"
    anndata.AnnData(
        X=csr_matrix(np.ones((n_cells, n_genes), dtype=np.float32)), obs=obs, var=var
    ).write_h5ad(path)

    inspection = inspect_h5ad(str(path))

    assert inspection.cellIdsKey == "_index"
    assert inspection.featureIdsKey == "_index"
    assert inspection.featureNameKey == "gene_symbols"
    assert inspection.categoryNamesKey == "__categories"
    assert inspection.assaySplitKey == "feature_types"
    assert inspection.suggestedAssays == {"RNA": 4}


def test_feature_ids_come_from_gene_ids_and_names_from_the_index(tmp_path) -> None:
    text = h5py.string_dtype()

    def build(h5):
        _write_sparse_group(h5, "X", np.array([[1, 0, 2], [0, 3, 1]], dtype=np.uint16))
        obs = h5.create_group("obs")
        obs.attrs["_index"] = "_index"
        obs.create_dataset(
            "_index", data=np.array(["c0", "c1"], dtype=object), dtype=text
        )
        var = h5.create_group("var")
        var.attrs["_index"] = "_index"
        # scanpy.read_10x_h5 keeps symbols in the index and IDs in gene_ids.
        var.create_dataset(
            "_index",
            data=np.array(["MIR1302-2HG", "FAM138A", "OR4F5"], dtype=object),
            dtype=text,
        )
        var.create_dataset(
            "gene_ids",
            data=np.array(
                ["ENSG00000243485", "ENSG00000237613", "ENSG00000186092"], dtype=object
            ),
            dtype=text,
        )
        for name, value in (("feature_types", "Gene Expression"), ("genome", "GRCh38")):
            column = var.create_group(name)
            column.attrs["encoding-type"] = "categorical"
            column.create_dataset("codes", data=np.zeros(3, dtype=np.int8))
            column.create_dataset(
                "categories", data=np.array([value], dtype=object), dtype=text
            )

    inspection = _inspect_file(tmp_path, build)

    assert inspection.featureIdsKey == "gene_ids"
    assert inspection.featureNameKey == "_index"


@pytest.mark.filterwarnings("ignore:Observation names are not unique")
def test_columns_of_ids_win_over_an_index_that_repeats(tmp_path) -> None:
    n_cells, n_genes = 6, 4
    var = pd.DataFrame(index=[f"SYM{index}" for index in range(n_genes)])
    var["gene_ids"] = [f"ENSG{index}" for index in range(n_genes)]
    var["gene_name"] = [f"SYM{index}" for index in range(n_genes)]
    obs = pd.DataFrame(index=[f"c{index % 3}" for index in range(n_cells)])
    obs["barcode"] = [f"bc{index}" for index in range(n_cells)]
    counts = csr_matrix(np.arange(n_cells * n_genes).reshape(n_cells, n_genes) % 3)
    path = tmp_path / "index.h5ad"
    anndata.AnnData(X=counts.astype(np.float32), obs=obs, var=var).write_h5ad(path)

    inspection = inspect_h5ad(str(path))

    assert (inspection.featureIdsKey, inspection.featureNameKey) == (
        "gene_ids",
        "gene_name",
    )
    assert inspection.cellIdsKey == "barcode"


def _duplicated_cells(tmp_path: Path, **columns) -> str:
    obs = pd.DataFrame(index=["c0", "c1", "c0", "c2"])
    for name, values in columns.items():
        obs[name] = values
    adata = anndata.AnnData(
        X=csr_matrix(np.arange(8, dtype=np.float32).reshape(4, 2)),
        obs=obs,
        var=pd.DataFrame(index=["g0", "g1"]),
    )
    path = tmp_path / "duplicates.h5ad"
    adata.write_h5ad(path)
    return str(path)


@pytest.mark.filterwarnings("ignore:Observation names are not unique")
def test_unique_numbers_beside_a_repeating_index_are_not_cell_ids(
    tmp_path, scarf_warnings
) -> None:
    # A unique float score and a unique count are not IDs.
    path = _duplicated_cells(
        tmp_path, score=[0.1, 0.2, 0.3, 0.4], n_counts=[10, 20, 30, 40]
    )

    inspection = inspect_h5ad(path)

    assert inspection.cellIdsKey == "_index"
    (warning,) = scarf_warnings
    assert warning == (
        "The cell IDs in the obs index '_index' repeat values, and no other column "
        "holds unique text IDs. An import stores repeated cell IDs as they are"
    )


@pytest.mark.filterwarnings("ignore:Observation names are not unique")
def test_preferred_integer_cell_ids_are_identifiers(tmp_path) -> None:
    path = _duplicated_cells(tmp_path, cell_id=[5, 6, 7, 8])

    assert inspect_h5ad(path).cellIdsKey == "cell_id"


def test_tables_without_unique_columns_get_generated_ids(
    tmp_path, scarf_warnings
) -> None:
    def build(h5):
        _write_sparse_group(h5, "X", np.array([[1, 0], [0, 2]], dtype=np.uint16))
        h5.create_group("obs").create_dataset("batch", data=np.array([b"A", b"A"]))
        h5.create_group("var").create_dataset("score", data=np.array([1.0, 2.0]))

    inspection = _inspect_file(tmp_path, build)

    assert inspection.cellIdsKey == "_index"
    assert inspection.featureIdsKey == "_index"
    assert inspection.featureNameKey == "_index"
    assert scarf_warnings == [
        "No feature ID or name column found; generated IDs will be used",
        "No cell ID column found; generated IDs will be used",
    ]


def test_an_obs_table_without_columns_gives_the_default_cell_id_key(tmp_path) -> None:
    def build(h5):
        _write_sparse_group(h5, "X", np.array([[1, 0], [0, 2], [3, 0]], np.uint16))
        # An obs group without columns holds neither IDs nor a length.
        h5.create_group("obs").create_group("__categories")
        h5.create_group("var").create_dataset("gene_ids", data=np.array([b"a", b"b"]))

    inspection = _inspect_file(tmp_path, build)
    assert inspection.cellIdsKey == "_index"
    assert (inspection.nCells, inspection.nFeatures) == (3, 2)
    assert inspection.featureIdsKey == "gene_ids"

    def build_without_obs(h5):
        _write_sparse_group(h5, "X", np.array([[1, 0], [0, 2]], np.uint16))
        h5.create_group("var").create_dataset("gene_ids", data=np.array([b"a", b"b"]))

    assert _inspect_file(tmp_path, build_without_obs).cellIdsKey == "_index"


def test_cell_id_columns_that_do_not_fit_the_cells_are_skipped(tmp_path) -> None:
    def build(h5):
        _write_sparse_group(h5, "X", np.array([[1, 0], [0, 2]], np.uint16))
        obs = h5.create_group("obs")
        obs.attrs["_index"] = "names"
        # The named index repeats a value, and the preferred cell_id column
        # holds one value more than there are cells.
        obs.create_dataset("names", data=np.array([b"x", b"x"]))
        obs.create_dataset("cell_id", data=np.array([b"a", b"b", b"c"]))
        obs.create_dataset("sequence", data=np.array([b"AC", b"GT"]))

    assert _inspect_file(tmp_path, build).cellIdsKey == "sequence"


def test_columns_that_cannot_be_decoded_are_skipped(tmp_path) -> None:
    def build(h5):
        _write_sparse_group(h5, "X", np.array([[1, 0], [0, 2]], np.uint16))
        obs = h5.create_group("obs")
        broken = obs.create_group("barcode")
        broken.attrs["encoding-type"] = "nullable-string-array"
        broken.create_dataset("values", data=np.array([b"a", b"b"]))
        broken.create_dataset("mask", data=np.array([False]))
        # Each value of this column is an array, not one value.
        lengths = (2, 3)
        obs.create_dataset(
            "cell_id",
            data=np.array(
                [np.arange(n, dtype=np.int64) for n in lengths], dtype=object
            ),
            dtype=h5py.vlen_dtype(np.int64),
        )
        obs.create_dataset("well", data=np.array([b"A1", b"A2"]))

    # The barcode mask does not align with its values, so the next unique
    # text column holds the IDs.
    assert _inspect_file(tmp_path, build).cellIdsKey == "well"


def test_a_group_column_whose_text_is_not_utf8_is_skipped(tmp_path) -> None:
    def build(h5):
        _write_sparse_group(h5, "X", np.array([[1, 0], [0, 2]], np.uint16))
        obs = h5.create_group("obs")
        # An import skips such a column with a warning, so inspection does
        # not refuse the file for it.
        broken = obs.create_group("barcode")
        broken.create_dataset("codes", data=np.array([0, 1], dtype=np.int8))
        broken.create_dataset("categories", data=np.array([b"caf\xe9", b"tea"]))
        obs.create_dataset("well", data=np.array([b"A1", b"A2"]))

    assert _inspect_file(tmp_path, build).cellIdsKey == "well"


def test_a_name_that_is_no_column_of_its_table_reads_as_no_column(tmp_path) -> None:
    path = tmp_path / "tables.h5"
    with h5py.File(path, "w") as h5:
        obs = h5.create_group("obs")
        obs.create_dataset("_index", data=np.array([b"c0", b"c1"]))
        # A group of no known encoding is not a column.
        obs.create_group("nested").create_dataset("x", data=np.arange(2))
        h5.create_dataset(
            "var", data=np.array([(b"g0",), (b"g1",)], dtype=[("index", "S2")])
        )
    with h5py.File(path, "r") as h5:
        read = inspection_module._read_column
        assert read(h5["obs"], "_index").tolist() == [b"c0", b"c1"]
        assert read(h5["obs"], "absent") is None
        assert read(h5["obs"], "nested") is None
        assert read(h5["var"], "index").tolist() == [b"g0", b"g1"]
        assert read(h5["var"], "absent") is None
        # A dataset without fields holds no column.
        assert read(h5["obs/_index"], "index") is None


def test_feature_names_are_the_ids_without_unique_ids(tmp_path) -> None:
    def build(h5):
        _write_sparse_group(h5, "X", np.array([[1, 0], [0, 2]], np.uint16))
        h5.create_group("obs").create_dataset("_index", data=np.array([b"c0", b"c1"]))
        h5.create_group("var").create_dataset(
            "gene_symbols", data=np.array([b"GENE", b"GENE"])
        )

    inspection = _inspect_file(tmp_path, build)

    assert inspection.featureIdsKey == "gene_symbols"
    assert inspection.featureNameKey == "gene_symbols"


def test_a_name_column_that_holds_numbers_is_not_the_feature_names(tmp_path) -> None:
    def build(h5):
        _write_sparse_group(h5, "X", np.array([[1, 0], [0, 2]], np.uint16))
        h5.create_group("obs").create_dataset("_index", data=np.array([b"c0", b"c1"]))
        var = h5.create_group("var")
        var.create_dataset("_index", data=np.array([b"g0", b"g1"]))
        var.create_dataset("name", data=np.array([1, 2]))

    inspection = _inspect_file(tmp_path, build)

    assert (inspection.featureIdsKey, inspection.featureNameKey) == ("_index", "_index")


def test_a_text_column_without_values_still_holds_the_feature_ids(tmp_path) -> None:
    def build(h5):
        _write_sparse_group(h5, "X", np.array([[1], [2]], np.uint16))
        h5.create_group("obs").create_dataset("_index", data=np.array([b"c0", b"c1"]))
        var = h5.create_group("var")
        # One feature, whose only text column is missing for it.
        missing = var.create_group("alias")
        missing.attrs["encoding-type"] = "nullable-string-array"
        missing.create_dataset("values", data=np.array([b""]))
        missing.create_dataset("mask", data=np.array([True]))

    inspection = _inspect_file(tmp_path, build)

    assert inspection.featureIdsKey == "alias"
    assert inspection.featureNameKey == "alias"


def test_feature_types_that_are_gene_biotypes_suggest_no_assays(tmp_path) -> None:
    def build(h5):
        _write_sparse_group(h5, "X", np.array([[1, 0], [0, 2]], dtype=np.int32))
        h5.create_group("obs").create_dataset("_index", data=np.array([b"c1", b"c2"]))
        var = h5.create_group("var")
        var.create_dataset("_index", data=np.array([b"ENSG1", b"ENSG2"]))
        # CELLxGENE keeps the biotype of each gene in feature_type.
        var.create_dataset(
            "feature_type", data=np.array([b"protein_coding", b"lncRNA"])
        )

    inspection = _inspect_file(tmp_path, build)

    assert inspection.assaySplitKey is None
    assert inspection.suggestedAssays == {}


def test_feature_types_of_another_length_than_the_features_suggest_no_assays(
    tmp_path,
) -> None:
    def build(h5):
        _write_sparse_group(h5, "X", np.array([[1, 0], [0, 2]], dtype=np.int32))
        h5.create_group("obs").create_dataset("_index", data=np.array([b"c1", b"c2"]))
        var = h5.create_group("var")
        var.create_dataset("_index", data=np.array([b"ENSG1", b"ENSG2"]))
        var.create_dataset("feature_types", data=np.array([b"Gene Expression"] * 3))

    assert _inspect_file(tmp_path, build).assaySplitKey is None


def test_a_column_named_categories_is_not_the_group_of_categories(tmp_path) -> None:
    def build(h5):
        h5.create_dataset("X", data=np.ones((3, 2), dtype=np.float32))
        obs = h5.create_group("obs")
        obs.attrs["_index"] = "_index"
        obs.create_dataset("_index", data=_text(b"c0", b"c1", b"c2"))
        obs.create_dataset("categories", data=_text(b"a", b"b", b"a"))
        # AnnData 0.7 kept the categories of integer codes in '__categories'.
        obs.create_dataset("batch", data=np.array([0, 1, 0], dtype=np.int8))
        obs.create_group("__categories").create_dataset("batch", data=_text(b"x", b"y"))
        var = h5.create_group("var")
        var.attrs["_index"] = "_index"
        var.create_dataset("_index", data=_text(b"g0", b"g1"))

    # A dataset named 'categories' is a column, not a group of categories.
    assert _inspect_file(tmp_path, build).categoryNamesKey == "__categories"


def _write_table(h5, key, columns, *, column_order: bool) -> None:
    table = h5.create_group(key)
    table.attrs["encoding-type"] = "dataframe"
    table.attrs["_index"] = "_index"
    for name, values in columns.items():
        table.create_dataset(name, data=values)
    if column_order:
        # AnnData lists every column except the index by its full name.
        names = [name for name in columns if name != "_index"]
        table.attrs.create("column-order", names, dtype=h5py.string_dtype())


@pytest.mark.parametrize(
    ("column_order", "cell_ids_key"), [(True, "cell/id"), (False, "_index")]
)
def test_an_id_column_that_hdf5_nests_is_found_through_column_order(
    tmp_path, column_order, cell_ids_key
):
    def build(h5):
        _write_sparse_group(
            h5, "X", np.asarray([[1, 0], [2, 3], [0, 4]], dtype=np.int32)
        )
        # Old AnnData wrote the column 'cell/id' as the dataset 'id' in the
        # group 'cell'. It is the only unique column of the table.
        _write_table(
            h5,
            "obs",
            {
                "_index": np.asarray([b"dup", b"dup", b"other"]),
                "cell/id": np.asarray([b"cell-a", b"cell-b", b"cell-c"]),
                "sample": np.asarray([b"s1", b"s1", b"s2"]),
            },
            column_order=column_order,
        )
        _write_table(
            h5,
            "var",
            {"_index": np.asarray([b"ENSG01", b"ENSG02"])},
            column_order=column_order,
        )

    # Without column-order only the direct members of the table are columns.
    assert _inspect_file(tmp_path, build).cellIdsKey == cell_ids_key


# The title and the description.


def test_text_scalars_accept_only_scalar_or_one_element_datasets(tmp_path) -> None:
    path = tmp_path / "text.h5"
    with h5py.File(path, "w") as h5:
        uns = h5.create_group("uns")
        uns.create_dataset("title", data=np.asarray([b"one"]))
        uns.create_dataset("description", data=np.asarray([b"a", b"b"]))
        uns.create_dataset("citation", data=np.bytes_("cited"))
    with h5py.File(path, "r") as h5:
        assert _read_text_scalar(h5, "uns/title", 500) == "one"
        assert _read_text_scalar(h5, "uns/description", 500) is None
        assert _read_text_scalar(h5, "uns/citation", 4) == "cite"
        assert _read_text_scalar(h5, "uns", 500) is None
        assert _read_text_scalar(h5, "uns/missing", 500) is None


def test_a_title_and_description_of_numbers_are_read_as_text(tmp_path) -> None:
    def build(h5):
        h5.create_dataset("X", data=np.ones((3, 2), dtype=np.float32))
        uns = h5.create_group("uns")
        uns.create_dataset("title", data=np.int64(2024))
        uns.create_dataset("description", data=np.array([1.5]))

    inspection = _inspect_file(tmp_path, build)

    assert (inspection.title, inspection.description) == ("2024", "1.5")


@pytest.mark.parametrize(
    ("members", "title", "description", "warning"),
    [
        pytest.param(
            {
                "uns/title": np.bytes_(b"Caf\xe9 atlas"),
                "uns/description": np.bytes_(b"ok"),
            },
            None,
            "ok",
            "Leaving out uns/title of 'inspected.h5ad': it holds b'Caf\\xe9 atlas', "
            "which is not UTF-8 text",
            id="title",
        ),
        pytest.param(
            # One element of variable length, as AnnData writes a list. The
            # citation stands in for it, as for a file without a description.
            {
                "uns/description": _text(b"\xffcells"),
                "uns/citation": np.bytes_(b"Smith 2026"),
            },
            None,
            "Smith 2026",
            "Leaving out uns/description of 'inspected.h5ad': it holds "
            "b'\\xffcells', which is not UTF-8 text",
            id="description",
        ),
        pytest.param(
            {"uns/citation": np.bytes_(b"S\xe3o Paulo")},
            None,
            None,
            "Leaving out uns/citation of 'inspected.h5ad': it holds b'S\\xe3o Paulo', "
            "which is not UTF-8 text",
            id="citation",
        ),
    ],
)
def test_uns_text_that_is_not_utf8_is_left_out_with_a_warning(
    tmp_path, monkeypatch, scarf_warnings, members, title, description, warning
) -> None:
    monkeypatch.chdir(tmp_path)
    path = _h5ad_with(Path("inspected.h5ad"), members)

    inspection = inspect_h5ad(path)

    assert (inspection.title, inspection.description) == (title, description)
    assert scarf_warnings == [warning]


# Text and names that are not UTF-8.


@pytest.mark.parametrize(
    ("members", "message"),
    [
        pytest.param(
            {"obs/_index": np.array([b"c0", b"caf\xe9", b"c2", b"c3"])},
            "H5AD tables must hold UTF-8 text; row 2 of the obs index '_index' of "
            "'inspected.h5ad' holds b'caf\\xe9'",
            id="cell-index",
        ),
        pytest.param(
            {"obs/_index": _text(b"c0", b"c1", b"c2", b"\xff3")},
            "H5AD tables must hold UTF-8 text; row 4 of the obs index '_index' of "
            "'inspected.h5ad' holds b'\\xff3'",
            id="cell-index-of-variable-length",
        ),
        pytest.param(
            {"var/_index": np.array([b"g\xe9", b"g1", b"g2"], dtype="S3")},
            "H5AD tables must hold UTF-8 text; row 1 of the var index '_index' of "
            "'inspected.h5ad' holds b'g\\xe9'",
            id="fixed-length-feature-index",
        ),
        pytest.param(
            # Not an ID or a name, but an import fails on it as metadata.
            {"var/description": np.array([b"tea", b"milk", b"caf\xe9"])},
            "H5AD tables must hold UTF-8 text; row 3 of the var column "
            "'description' of 'inspected.h5ad' holds b'caf\\xe9'",
            id="feature-column",
        ),
    ],
)
def test_inspection_refuses_table_text_that_is_not_utf8(
    tmp_path, monkeypatch, members, message
) -> None:
    monkeypatch.chdir(tmp_path)
    path = _h5ad_with(Path("inspected.h5ad"), members)

    with pytest.raises(ValueError) as refused:
        inspect_h5ad(path)

    # A decode would raise a UnicodeDecodeError that names no column.
    assert type(refused.value) is ValueError
    assert str(refused.value) == message


def _attribute(table: str, name: str, value: Any, *, text: bool = False) -> Any:
    """Return an edit that sets an attribute of ``table``, as text of variable length with ``text``."""

    def edit(h5: h5py.File) -> None:
        if text:
            h5[table].attrs.create(name, value, dtype=h5py.string_dtype())
        else:
            h5[table].attrs[name] = value

    return edit


_IGNORED = ". Inspection ignores the attribute, as H5adReader does"


@pytest.mark.parametrize(
    ("edit", "warning"),
    [
        pytest.param(
            _attribute("obs", "column-order", np.array([b"k\xe9"])),
            "H5AD column names must be UTF-8 text; the column-order attribute of "
            "the obs table of 'ignored.h5ad' holds b'k\\xe9'",
            id="fixed-width-column-order",
        ),
        pytest.param(
            # h5py reads text of variable length that is not UTF-8 as lone
            # surrogates.
            _attribute(
                "var", "column-order", np.array([b"k\xe9"], dtype=object), text=True
            ),
            "H5AD column names must be UTF-8 text; the column-order attribute of "
            "the var table of 'ignored.h5ad' holds b'k\\xe9'",
            id="column-order-of-variable-length",
        ),
        pytest.param(
            _attribute("obs", "column-order", np.array([1, 2])),
            "H5AD table '/obs' has a column-order attribute that does not list "
            "column names",
            id="column-order-of-numbers",
        ),
        pytest.param(
            _attribute("var", "_index", np.bytes_(b"_ind\xe9")),
            "H5AD column names must be UTF-8 text; the _index attribute of the var "
            "table of 'ignored.h5ad' holds b'_ind\\xe9'",
            id="fixed-width-index-attribute",
        ),
        pytest.param(
            _attribute("obs", "_index", b"_ind\xe9", text=True),
            "H5AD column names must be UTF-8 text; the _index attribute of the obs "
            "table of 'ignored.h5ad' holds b'_ind\\xe9'",
            id="index-attribute-of-variable-length",
        ),
    ],
)
def test_table_attributes_that_cannot_be_read_are_ignored_with_a_warning(
    tmp_path, monkeypatch, scarf_warnings, edit, warning
) -> None:
    monkeypatch.chdir(tmp_path)
    path = _h5ad_with(Path("ignored.h5ad"), {})
    with h5py.File(path, "r+") as h5:
        edit(h5)

    inspection = inspect_h5ad(path)

    # H5adReader reads neither attribute of such a file, which imports, so
    # the IDs are found as in a file without the attribute.
    assert scarf_warnings == [warning + _IGNORED]
    assert inspection.cellIdsKey == "_index"
    assert (inspection.featureIdsKey, inspection.featureNameKey) == (
        "_index",
        "_index",
    )
    assert (inspection.nCells, inspection.nFeatures) == (4, 3)


@pytest.mark.parametrize("table", ["obs", "var"])
def test_a_table_member_whose_name_is_not_utf8_is_refused(
    tmp_path, monkeypatch, table
) -> None:
    monkeypatch.chdir(tmp_path)
    path = _h5ad_with(Path("refused.h5ad"), {})
    with h5py.File(path, "r+") as h5:
        h5[table].create_dataset(b"n\xe9", data=np.arange(len(h5[table]["_index"])))

    # No import can store a column under such a name.
    with pytest.raises(ValueError) as refused:
        inspect_h5ad(path)

    assert str(refused.value) == (
        f"H5AD column names must be UTF-8 text; the {table} table of 'refused.h5ad' "
        "holds a member named b'n\\xe9'"
    )


def test_a_nested_member_whose_name_is_not_utf8_is_left_out(
    tmp_path, monkeypatch, scarf_warnings
) -> None:
    monkeypatch.chdir(tmp_path)
    path = _h5ad_with(Path("nested.h5ad"), {})
    with h5py.File(path, "r+") as h5:
        # Old AnnData nested a column named "a/b" into groups, which also
        # hold a member whose name is not UTF-8 text here. H5adReader reads
        # the direct members of a table alone.
        group = h5["obs"].create_group("a")
        group.create_dataset("b", data=np.arange(4))
        group.create_dataset(b"x\xe9", data=np.arange(4))
        h5["obs"].attrs.create("column-order", ["a/b"], dtype=h5py.string_dtype())

    inspection = inspect_h5ad(path)

    assert inspection.cellIdsKey == "_index"
    assert scarf_warnings == []


# What a warning says of the IDs that inspection chose.

_MISSING = ". An import stores a blank ID as it is and a missing ID as nan"
_NO_CELL_COLUMN = ", and no other column holds unique text IDs"
_NO_FEATURE_COLUMN = ", and no other column holds text feature IDs or names"


@pytest.mark.parametrize(
    ("members", "warning", "keys"),
    [
        pytest.param(
            {"obs/_index": np.array([0.5, 1.5, 2.5, 3.5])},
            "The cell IDs in the obs index '_index' are floating-point numbers"
            + _NO_CELL_COLUMN
            + ". An import stores the values as they are, not as text",
            ("_index", "_index"),
            id="floating-point-cell-ids",
        ),
        pytest.param(
            {"obs/_index": np.array([0.5, np.nan, 2.5, np.nan])},
            "The cell IDs in the obs index '_index' include missing or blank "
            "values, the first in row 2" + _NO_CELL_COLUMN + _MISSING,
            ("_index", "_index"),
            id="nan-cell-ids",
        ),
        pytest.param(
            # Text with two missing rows, which inspection does not take for
            # unique IDs.
            {
                "obs/_index": {
                    "values": _text(b"c0", b"", b"c2", b""),
                    "mask": np.array([False, True, False, True]),
                }
            },
            "The cell IDs in the obs index '_index' include missing or blank "
            "values, the first in row 2" + _NO_CELL_COLUMN + _MISSING,
            ("_index", "_index"),
            id="missing-text-cell-ids",
        ),
        pytest.param(
            {"obs/_index": np.array([1.5, 1.5, 2.5, 3.5])},
            "The cell IDs in the obs index '_index' repeat values"
            + _NO_CELL_COLUMN
            + ". An import stores repeated cell IDs as they are",
            ("_index", "_index"),
            id="repeated-floating-point-cell-ids",
        ),
        pytest.param(
            {
                "obs/_index": {
                    "values": _text(b"c0", b"c1", b"c2", b"c3"),
                    "mask": np.zeros(3, dtype=bool),
                }
            },
            "The cell IDs in the obs index '_index' cannot be read"
            + _NO_CELL_COLUMN
            + ". An import of the file fails",
            ("_index", "_index"),
            id="unreadable-cell-ids",
        ),
        pytest.param(
            {"obs/_index": None, "obs/batch": _text(b"a", b"a", b"b", b"b")},
            "No cell ID column found; generated IDs will be used",
            ("_index", "_index"),
            id="no-cell-index",
        ),
        pytest.param(
            {"var/_index": np.array([7, 8, 9])},
            "The feature IDs in the var index '_index' are integers"
            + _NO_FEATURE_COLUMN
            + ". An import stores the text of each as the feature's ID and name",
            ("_index", "_index"),
            id="integer-feature-ids",
        ),
        pytest.param(
            {"var/_index": np.array([np.nan, 1.5, 2.5])},
            "The feature IDs in the var index '_index' include missing or blank "
            "values, the first in row 1" + _NO_FEATURE_COLUMN + _MISSING,
            ("_index", "_index"),
            id="nan-feature-ids",
        ),
        pytest.param(
            {"var/_index": np.array([7, 7, 9])},
            "The feature IDs in the var index '_index' repeat values"
            + _NO_FEATURE_COLUMN
            + ". An import renames each repeated feature ID",
            ("_index", "_index"),
            id="repeated-integer-feature-ids",
        ),
        pytest.param(
            {"var/_index": None, "var/score": np.array([1.0, 2.0, 3.0])},
            "No feature ID or name column found; generated IDs will be used",
            ("_index", "_index"),
            id="no-feature-index",
        ),
        pytest.param(
            # Unique integers are the cell IDs, which an import stores as
            # numbers where other stores hold text.
            {"obs/_index": np.array([5, 6, 7, 8])},
            "The cell IDs in the obs index '_index' are integers. An import "
            "stores them as numbers, not as text",
            ("_index", "_index"),
            id="integer-cell-ids",
        ),
        pytest.param(
            # One missing value leaves the other IDs unique, so inspection
            # takes the index for the IDs.
            {
                "obs/_index": {
                    "values": _text(b"c0", b"", b"c2", b"c3"),
                    "mask": np.array([False, True, False, False]),
                }
            },
            "The cell IDs in the obs index '_index' include missing or blank "
            "values, the first in row 2" + _MISSING,
            ("_index", "_index"),
            id="one-missing-cell-id-of-unique-ones",
        ),
        pytest.param(
            {"obs/_index": _text(b"c0", b"c1", b"c2", b" ")},
            "The cell IDs in the obs index '_index' include missing or blank "
            "values, the first in row 4" + _MISSING,
            ("_index", "_index"),
            id="one-blank-cell-id-of-unique-ones",
        ),
        pytest.param(
            # The index repeats, so inspection takes the barcodes for the IDs.
            {
                "obs/_index": _text(b"c0", b"c0", b"c2", b"c3"),
                "obs/barcode": _text(b"AC", b"", b"GT", b"TT"),
            },
            "The cell IDs in the obs column 'barcode' include missing or blank "
            "values, the first in row 2" + _MISSING,
            ("barcode", "_index"),
            id="blank-cell-id-in-a-barcode-column",
        ),
        pytest.param(
            {
                "var/_index": {
                    "values": _text(b"g0", b"g1", b""),
                    "mask": np.array([False, False, True]),
                }
            },
            "The feature IDs in the var index '_index' include missing or blank "
            "values, the first in row 3" + _MISSING,
            ("_index", "_index"),
            id="one-missing-feature-id-of-unique-ones",
        ),
        pytest.param(
            # An ID column wins over the index of symbols.
            {"var/gene_ids": _text(b"E0", b" ", b"E2")},
            "The feature IDs in the var column 'gene_ids' include missing or "
            "blank values, the first in row 2" + _MISSING,
            ("_index", "gene_ids"),
            id="blank-feature-id-in-an-id-column",
        ),
    ],
)
def test_inspection_warns_of_ids_that_are_missing_repeated_or_not_text(
    tmp_path, scarf_warnings, members, warning, keys
) -> None:
    path = _h5ad_with(tmp_path / "inspected.h5ad", members)

    inspection = inspect_h5ad(path)

    assert scarf_warnings == ([] if warning is None else [warning])
    assert (inspection.cellIdsKey, inspection.featureIdsKey) == keys
