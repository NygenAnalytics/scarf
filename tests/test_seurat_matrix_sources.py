"""The matrix sources of the Seurat importer read each supported matrix in bounded blocks of cells.

The sources cover R's sparse and dense matrices, HDF5 and AnnData files,
BPCells matrices and fragments, and the delayed operations that DelayedArray
and BPCells record. Matrices are built in the tests with NumPy, SciPy and
h5py, and each read is compared with the values that were written.
"""

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.sparse import csc_matrix, csr_matrix, issparse

from scarf._readers._seurat import (
    AxisMinimumMatrixSource,
    BaseMatrixSource,
    BPCellsDirectoryMatrixSource,
    BPCellsHDF5MatrixSource,
    BPCellsMemoryMatrixSource,
    BinaryTransformMatrixSource,
    CellBindMatrixSource,
    CscMatrixSource,
    DelayedSubassignmentMatrixSource,
    DenseMatrixSource,
    DtypeMatrixSource,
    FeatureBindMatrixSource,
    FragmentDerivedMatrixSource,
    FragmentSource,
    H5ADMatrixSource,
    H5SparseMatrixSource,
    HDF5CompressedMatrixSource,
    HDF5DenseMatrixSource,
    LayerPlacement,
    LayerStitchMatrixSource,
    LinearResidualMatrixSource,
    MappedMatrixSource,
    MaskMatrixSource,
    MatrixMultiplySource,
    MatrixSource,
    MatrixSourceError,
    MemoryEstimate,
    PearsonResidualMatrixSource,
    RankMatrixSource,
    RenamedMatrixSource,
    ReshapedHDF5ArrayMatrixSource,
    ResourceLimitError,
    ScaleShiftMatrixSource,
    SidecarPathResolver,
    SourceLimits,
    Subassignment,
    TenXMatrixSource,
    TransposeMatrixSource,
    UnaryTransformMatrixSource,
    UnsafeSidecarError,
    UnsupportedMatrixOperation,
    build_matrix_operation,
    decode_bp128,
    fragment_source_from_slots,
    matrix_source_from_slots,
    read_hdf5_names,
    require_filesystem_path,
    validate_hdf5_file,
)
from scarf._readers._seurat.paths import (
    read_hdf5_shape,
    require_hdf5_datasets,
    require_hdf5_group,
)
from scarf._readers._seurat.sources import (
    prepare_matrix_sources,
    release_temporary_storage,
)
from scarf._readers._support.memory_budget import MemoryBudgetError


def test_bpcells_numeric_read_detects_truncation_after_size_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scarf._readers._seurat.bpcells import _DirectoryArrayStore

    (tmp_path / "version").write_text(
        "unpacked-uint-matrix-v1\n", encoding="utf-8", newline="\n"
    )
    _write_numeric_file(tmp_path, "values", np.array([1, 2], dtype=np.uint32))
    store = _DirectoryArrayStore(tmp_path, SourceLimits())
    numeric_info = store.numeric_info

    def truncate_after_stat(name):
        info = numeric_info(name)
        with (tmp_path / name).open("r+b") as handle:
            handle.truncate(8)
        return info

    monkeypatch.setattr(store, "numeric_info", truncate_after_stat)
    with pytest.raises(
        MatrixSourceError, match="^short read from BPCells numeric array 'values'$"
    ):
        store.read_numeric("values")
    assert (tmp_path / "values").stat().st_size == 8


@pytest.mark.parametrize(
    ("retained_rows", "message"),
    [
        (0, "^fragment chromosome 0 ended unexpectedly$"),
        (127, "^BPCells end_max has an invalid length$"),
    ],
)
def test_fragment_validation_detects_hdf5_arrays_shrinking_during_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    retained_rows: int,
    message: str,
) -> None:
    from scarf._readers._seurat.bpcells import _HDF5ArrayStore
    from scarf._readers._seurat.fragments import StoredFragmentSource

    path = tmp_path / "fragments.h5"
    _write_fragment_hdf5(
        path,
        {
            "version": "unpacked-fragments-v2",
            "chr_names": ["chr1"],
            "cell_names": ["c1"],
            "chr_ptr": np.array([0, 128], dtype=np.uint64),
            "end_max": np.array([128], dtype=np.uint32),
            "cell": np.zeros(128, dtype=np.uint32),
            "start": np.arange(128, dtype=np.uint32),
            "end": np.arange(1, 129, dtype=np.uint32),
        },
        version=2,
    )
    store = _HDF5ArrayStore(path, "fragments", SourceLimits())
    numeric_info = store.numeric_info
    calls: dict[str, int] = {}

    def truncate_after_validation(name):
        info = numeric_info(name)
        calls[name] = calls.get(name, 0) + 1
        if name in {"cell", "start", "end"} and calls[name] == 2:
            with h5py.File(path, "a") as handle:
                group = handle["fragments"]
                values = group[name][:retained_rows]
                del group[name]
                group.create_dataset(name, data=values)
        return info

    monkeypatch.setattr(store, "numeric_info", truncate_after_validation)
    with pytest.raises(MatrixSourceError, match=message):
        StoredFragmentSource(store, object_path="$", class_name="FragmentsHDF5")
    with h5py.File(path, "r") as handle:
        assert all(
            handle[f"fragments/{name}"].shape == (retained_rows,)
            for name in ("cell", "start", "end")
        )


_HEADERS = {
    ("u", 4): b"UINT32v1",
    ("u", 8): b"UINT64v1",
    ("f", 4): b"FLOATSv1",
    ("f", 8): b"DOUBLEv1",
}


class _TrackedVector:
    def __init__(self, values: Sequence[int] | NDArray[Any]) -> None:
        self.values = np.asarray(values)
        self.shape = self.values.shape
        self.dtype = self.values.dtype
        self.reads: list[tuple[int | None, int | None]] = []

    def __getitem__(self, key: slice) -> NDArray[Any]:
        assert isinstance(key, slice)
        self.reads.append((key.start, key.stop))
        return self.values[key]


def _pack_bp128_block(
    values: Sequence[int] | NDArray[Any],
) -> NDArray[np.uint32]:
    values = np.asarray(values, dtype=np.uint32)
    assert values.shape == (128,)
    bits = max((int(value).bit_length() for value in values), default=0)
    if bits == 0:
        return np.empty(0, dtype=np.uint32)
    packed: NDArray[np.uint64] = np.zeros((bits, 4), dtype=np.uint64)
    mask = (1 << bits) - 1 if bits < 32 else 0xFFFFFFFF
    for vector_index in range(32):
        lanes = values[vector_index * 4 : vector_index * 4 + 4].astype(np.uint64)
        lanes &= np.uint64(mask)
        bit_position = vector_index * bits
        word_index = bit_position // 32
        shift = bit_position & 31
        packed[word_index] |= (lanes << np.uint64(shift)) & np.uint64(0xFFFFFFFF)
        if shift + bits > 32:
            packed[word_index + 1] |= lanes >> np.uint64(32 - shift)
    return packed.astype(np.uint32).reshape(-1)


def _encode_bp128(
    values: Sequence[int] | NDArray[Any],
    transform: str,
) -> tuple[
    NDArray[np.uint32],
    NDArray[np.uint32],
    NDArray[np.uint64],
    NDArray[np.uint32],
]:
    values = np.asarray(values, dtype=np.uint32)
    data_parts: list[NDArray[np.uint32]] = []
    indexes: list[int] = [0]
    starts: list[int] = []
    for block_start in range(0, values.size, 128):
        block = values[block_start : block_start + 128]
        if block.size < 128:
            pad_value = int(block[-1]) if block.size else 0
            block = np.pad(
                block,
                (0, 128 - block.size),
                constant_values=pad_value,
            )
        if transform == "m1":
            assert np.all(block > 0)
            encoded = block - np.uint32(1)
        elif transform == "d1z":
            starts.append(int(block[0]))
            signed = block.astype(np.int64)
            differences = np.diff(signed, prepend=signed[0])
            encoded = np.where(
                differences >= 0,
                differences * 2,
                -differences * 2 - 1,
            ).astype(np.uint32)
        elif transform == "d1":
            starts.append(int(block[0]))
            previous = np.concatenate((block[:1], block[:-1]))
            encoded = block - previous
        elif transform == "plain":
            encoded = block
        else:
            raise AssertionError(transform)
        packed = _pack_bp128_block(encoded)
        data_parts.append(packed)
        indexes.append(indexes[-1] + packed.size)
    data = np.concatenate(data_parts) if data_parts else np.empty(0, dtype=np.uint32)
    return (
        data,
        np.asarray(indexes, dtype=np.uint32),
        np.asarray([0, len(indexes)], dtype=np.uint64),
        np.asarray(starts, dtype=np.uint32),
    )


def _write_numeric_file(directory: Path, name: str, values: Any) -> None:
    values = np.asarray(values)
    key = (values.dtype.kind, values.dtype.itemsize)
    assert key in _HEADERS
    little_endian = values.astype(values.dtype.newbyteorder("<"), copy=False)
    (directory / name).write_bytes(_HEADERS[key] + little_endian.tobytes(order="C"))


def _matrix_arrays(
    values: NDArray[Any],
    storage_order: str,
) -> tuple[NDArray[Any], NDArray[np.uint32], NDArray[Any]]:
    matrix = csc_matrix(values) if storage_order == "col" else csr_matrix(values)
    return (
        np.asarray(matrix.data),
        matrix.indices.astype(np.uint32),
        matrix.indptr,
    )


def _bpcells_payload(
    values: NDArray[Any],
    *,
    packed: bool,
    version: int,
    storage_order: str,
) -> dict[str, Any]:
    data, indexes, pointers = _matrix_arrays(values, storage_order)
    datatype = {
        np.dtype(np.uint32): "uint",
        np.dtype(np.float32): "float",
        np.dtype(np.float64): "double",
    }[values.dtype]
    payload = {
        "version": f"{'packed' if packed else 'unpacked'}-{datatype}-matrix-v{version}",
        "shape": np.asarray(values.shape, dtype=np.uint32),
        "idxptr": pointers.astype(np.uint32 if version == 1 else np.uint64),
        "storage_order": storage_order,
        "row_names": tuple(f"f{index}" for index in range(values.shape[0])),
        "col_names": tuple(f"c{index}" for index in range(values.shape[1])),
    }
    if not packed:
        payload["index"] = indexes
        payload["val"] = data
        return payload
    (
        payload["index_data"],
        payload["index_idx"],
        payload["index_idx_offsets"],
        payload["index_starts"],
    ) = _encode_bp128(indexes, "d1z")
    if datatype == "uint":
        (
            payload["val_data"],
            payload["val_idx"],
            payload["val_idx_offsets"],
            _,
        ) = _encode_bp128(data, "m1")
    else:
        payload["val"] = data
    return payload


def _write_bpcells_directory(
    path: Path,
    payload: dict[str, Any],
    *,
    version: int,
) -> None:
    path.mkdir()
    (path / "version").write_text(
        payload["version"] + "\n", encoding="utf-8", newline="\n"
    )
    (path / "storage_order").write_text(
        payload["storage_order"] + "\n", encoding="utf-8", newline="\n"
    )
    (path / "row_names").write_text(
        "\n".join(payload["row_names"]) + "\n", encoding="utf-8", newline="\n"
    )
    (path / "col_names").write_text(
        "\n".join(payload["col_names"]) + "\n", encoding="utf-8", newline="\n"
    )
    for name, values in payload.items():
        if name in {
            "version",
            "storage_order",
            "row_names",
            "col_names",
        }:
            continue
        if version == 1 and name.endswith("_idx_offsets"):
            continue
        _write_numeric_file(path, name, values)


def _write_bpcells_hdf5(
    path: Path,
    payload: dict[str, Any],
    *,
    version: int,
) -> None:
    string_dtype = h5py.string_dtype("utf-8")
    with h5py.File(path, mode="w") as handle:
        group = handle.create_group("matrix")
        group.attrs["version"] = payload["version"]
        group.create_dataset(
            "storage_order",
            data=np.asarray(payload["storage_order"], dtype=string_dtype),
        )
        group.create_dataset(
            "row_names",
            data=np.asarray(payload["row_names"], dtype=string_dtype),
        )
        group.create_dataset(
            "col_names",
            data=np.asarray(payload["col_names"], dtype=string_dtype),
        )
        for name, values in payload.items():
            if name in {
                "version",
                "storage_order",
                "row_names",
                "col_names",
            }:
                continue
            if version == 1 and name.endswith("_idx_offsets"):
                continue
            group.create_dataset(name, data=values)


def _memory_matrix_value(value: Any) -> Any:
    if not isinstance(value, np.ndarray):
        return value
    if value.dtype == np.dtype(np.uint32):
        return value.view(np.int32)
    if value.dtype == np.dtype(np.uint64):
        return value.astype(np.float64)
    if value.dtype == np.dtype(np.float32):
        return value.view(np.int32)
    return value


def _memory_matrix_spec(
    payload: dict[str, Any],
    *,
    packed: bool,
    datatype: str,
    version: int,
) -> dict[str, Any]:
    class_datatype = "uint32_t" if datatype == "uint" else datatype
    slots = {
        name: _memory_matrix_value(value)
        for name, value in payload.items()
        if name
        not in {
            "shape",
            "storage_order",
            "row_names",
            "col_names",
        }
        and not (version == 1 and name.endswith("_idx_offsets"))
    }
    slots.update(
        {
            "version": payload["version"],
            "dim": payload["shape"].astype(np.float64),
            "transpose": payload["storage_order"] == "row",
            "dimnames": [payload["row_names"], payload["col_names"]],
        }
    )
    return {
        "class": [
            f"{'Packed' if packed else 'Unpacked'}MatrixMem_{class_datatype}",
            "IterableMatrix",
        ],
        "slots": slots,
    }


def _fragment_payload(*, packed: bool, version: int) -> dict[str, Any]:
    cells = np.asarray([0, 1, 0, 2, 1, 2, 0], dtype=np.uint32)
    starts = np.asarray([0, 5, 10, 12, 20, 1, 4], dtype=np.uint32)
    ends = np.asarray([10, 15, 20, 18, 30, 9, 12], dtype=np.uint32)
    payload: dict[str, Any] = {
        "version": f"{'packed' if packed else 'unpacked'}-fragments-v{version}",
        "end_max": np.asarray([30], dtype=np.uint32),
        "chr_ptr": np.asarray(
            [0, 5, 5, 7],
            dtype=np.uint32 if version == 1 else np.uint64,
        ),
        "chr_names": ("chr1", "chr2"),
        "cell_names": ("c1", "c2", "c3"),
    }
    if not packed:
        payload.update({"cell": cells, "start": starts, "end": ends})
        return payload
    for name, values, transform in (
        ("cell", cells, "plain"),
        ("start", starts, "d1"),
        ("end", ends - starts, "plain"),
    ):
        data, indexes, offsets, block_starts = _encode_bp128(values, transform)
        payload[f"{name}_data"] = data
        payload[f"{name}_idx"] = indexes
        payload[f"{name}_idx_offsets"] = offsets
        if name == "start":
            payload["start_starts"] = block_starts
    return payload


def _write_fragment_directory(
    path: Path,
    payload: dict[str, Any],
    *,
    version: int,
) -> None:
    path.mkdir()
    (path / "version").write_text(
        payload["version"] + "\n", encoding="utf-8", newline="\n"
    )
    (path / "chr_names").write_text(
        "\n".join(payload["chr_names"]) + "\n", encoding="utf-8", newline="\n"
    )
    (path / "cell_names").write_text(
        "\n".join(payload["cell_names"]) + "\n", encoding="utf-8", newline="\n"
    )
    for name, values in payload.items():
        if name in {"version", "chr_names", "cell_names"}:
            continue
        if version == 1 and name.endswith("_idx_offsets"):
            continue
        _write_numeric_file(path, name, values)


def _write_fragment_hdf5(
    path: Path,
    payload: dict[str, Any],
    *,
    version: int,
) -> None:
    string_dtype = h5py.string_dtype("utf-8")
    with h5py.File(path, mode="w") as handle:
        group = handle.create_group("fragments")
        group.attrs["version"] = payload["version"]
        group.create_dataset(
            "chr_names",
            data=np.asarray(payload["chr_names"], dtype=string_dtype),
        )
        group.create_dataset(
            "cell_names",
            data=np.asarray(payload["cell_names"], dtype=string_dtype),
        )
        for name, values in payload.items():
            if name in {"version", "chr_names", "cell_names"}:
                continue
            if version == 1 and name.endswith("_idx_offsets"):
                continue
            group.create_dataset(name, data=values)


def _memory_fragment_value(value: Any) -> Any:
    if not isinstance(value, np.ndarray):
        return value
    if value.dtype == np.dtype(np.uint32):
        return value.view(np.int32)
    if value.dtype == np.dtype(np.uint64):
        return value.astype(np.float64)
    return value


def _fragment_leaf_spec(
    tmp_path: Path,
    *,
    backend: str,
    packed: bool,
    version: int,
) -> dict[str, Any]:
    payload = _fragment_payload(packed=packed, version=version)
    if backend == "memory":
        slots = {name: _memory_fragment_value(value) for name, value in payload.items()}
        slots["version"] = [payload["version"]]
        return {
            "class": [
                "PackedMemFragments" if packed else "UnpackedMemFragments",
                "IterableFragments",
            ],
            "slots": slots,
        }
    if backend == "directory":
        path = tmp_path / f"fragments-{packed}-{version}"
        _write_fragment_directory(path, payload, version=version)
        return {
            "class": ["FragmentsDir", "IterableFragments"],
            "slots": {
                "dir": path.name,
                "compressed": packed,
                "buffer_size": 128,
                "chr_names": payload["chr_names"],
                "cell_names": payload["cell_names"],
            },
        }
    if backend == "hdf5":
        path = tmp_path / f"fragments-{packed}-{version}.h5"
        _write_fragment_hdf5(path, payload, version=version)
        return {
            "class": ["FragmentsHDF5", "IterableFragments"],
            "slots": {
                "path": path.name,
                "group": "fragments",
                "compressed": packed,
                "buffer_size": 128,
                "chr_names": payload["chr_names"],
                "cell_names": payload["cell_names"],
            },
        }
    raise AssertionError(backend)


def _peak_matrix_spec(
    fragments: dict[str, Any],
    mode: str,
    *,
    transpose: bool = True,
) -> dict[str, Any]:
    feature_names = ("p0", "p_span", "p1", "p2", "p_chr2")
    cell_names = ("c1", "c2", "c3")
    return {
        "class": ["PeakMatrix", "IterableMatrix"],
        "slots": {
            "fragments": fragments,
            "chr_id": np.asarray([0, 0, 0, 0, 1], dtype=np.int32),
            "start": np.asarray([0, 11, 10, 5, 0], dtype=np.int32),
            "end": np.asarray([10, 14, 20, 25, 10], dtype=np.int32),
            "chr_levels": ("chr1", "chr2"),
            "mode": [mode],
            "transpose": transpose,
            "dim": (5, 3) if transpose else (3, 5),
            "dimnames": (
                (feature_names, cell_names)
                if transpose
                else (cell_names, feature_names)
            ),
        },
    }


def _tile_matrix_spec(
    fragments: dict[str, Any],
    mode: str,
    *,
    transpose: bool = True,
) -> dict[str, Any]:
    feature_names = ("t0", "t1", "t2", "t3", "t4")
    cell_names = ("c1", "c2", "c3")
    return {
        "class": ["TileMatrix", "IterableMatrix"],
        "slots": {
            "fragments": fragments,
            "chr_id": np.asarray([0, 1], dtype=np.int32),
            "start": np.asarray([0, 0], dtype=np.int32),
            "end": np.asarray([30, 15], dtype=np.int32),
            "tile_width": np.asarray([10, 10], dtype=np.int32),
            "chr_levels": ("chr1", "chr2"),
            "mode": [mode],
            "transpose": transpose,
            "dim": (5, 3) if transpose else (3, 5),
            "dimnames": (
                (feature_names, cell_names)
                if transpose
                else (cell_names, feature_names)
            ),
        },
    }


def _write_h5_sparse_group(
    parent: h5py.Group | h5py.File,
    name: str,
    values: NDArray[Any],
    layout: str,
) -> h5py.Group:
    matrix = csr_matrix(values) if layout == "csr" else csc_matrix(values)
    group = parent.create_group(name)
    group.attrs["shape"] = matrix.shape
    group.attrs["encoding-type"] = f"{layout}_matrix"
    group.create_dataset("data", data=matrix.data)
    group.create_dataset("indices", data=matrix.indices.astype(np.int64))
    group.create_dataset("indptr", data=matrix.indptr.astype(np.int64))
    return group


def _write_axis_names(
    handle: h5py.File,
    features: Sequence[str],
    cells: Sequence[str],
) -> None:
    obs = handle.create_group("obs")
    obs.attrs["_index"] = "_index"
    obs.create_dataset("_index", data=np.asarray(cells, dtype="S"))
    var = handle.create_group("var")
    var.attrs["_index"] = "_index"
    var.create_dataset("_index", data=np.asarray(features, dtype="S"))


def test_dense_r_column_major_source_is_bounded_and_oriented() -> None:
    feature_by_cell = np.asarray([[1, 2, 3], [4, 5, 6]], dtype=np.int16, order="F")
    tracked = _TrackedVector(feature_by_cell.ravel(order="F"))
    source = DenseMatrixSource(
        tracked,
        feature_by_cell.shape,
        row_names=["g1", "g2"],
        column_names=["c1", "c2", "c3"],
    )

    assert isinstance(source, MatrixSource)
    assert source.shape == (2, 3)
    assert source.dtype == np.dtype(np.int16)
    assert source.row_names == ("g1", "g2")
    assert source.column_names == ("c1", "c2", "c3")
    np.testing.assert_array_equal(source.read_cells(1, 3), [[2, 5], [3, 6]])
    assert tracked.reads == [(2, 6)]
    # Two cells of two int16 values: the 8-byte column window and its output.
    # Only the five names (2 UTF-8 bytes and an 8-byte reference each) stay
    # resident, because the vector is read lazily.
    assert source.estimate_read_memory(1, 3) == MemoryEstimate(50, 8, 8)


def test_dense_source_enforces_block_memory_limit() -> None:
    source = DenseMatrixSource(
        np.arange(6, dtype=np.float64).reshape(3, 2),
        limits=SourceLimits(maxBlockBytes=32),
    )
    with pytest.raises(ResourceLimitError, match="maxBlockBytes=32"):
        source.read_cells(0, 2)


def test_matrix_source_public_accessors_bounds_and_dtype_validation() -> None:
    source = DenseMatrixSource(
        np.arange(6, dtype=np.int16).reshape(2, 3),
        row_names=["f1", "f2"],
        column_names=["c1", "c2", "c3"],
    )

    assert source.row_names == ("f1", "f2")
    assert source.column_names == ("c1", "c2", "c3")
    assert source.n_features == 2
    assert source.n_cells == 3
    assert source.is_sparse is False
    assert source.zero_preserving is True

    # One cell of two int16 values; the in-memory array (12 bytes) and the
    # five names (50 bytes) are resident.
    assert source.estimate_read_memory(0, 1) == MemoryEstimate(62, 4, 4)

    with pytest.raises(TypeError, match="cell bounds must be integers"):
        source.read_cells(True, 1)
    with pytest.raises(IndexError, match=r"cell window \[-1, 1\)"):
        source.read_cells(-1, 1)
    with pytest.raises(MatrixSourceError, match="exactly two dimensions"):
        DenseMatrixSource(np.arange(2), shape=(1, 1, 2))
    with pytest.raises(MatrixSourceError, match="cannot be negative"):
        DenseMatrixSource(np.empty((1, 1)), shape=(-1, 1))
    with pytest.raises(TypeError, match="not numeric"):
        DenseMatrixSource(np.asarray([["text"]]))
    with pytest.raises(TypeError, match="not numeric"):
        DenseMatrixSource(np.asarray([[object()]], dtype=object))
    with pytest.raises(TypeError, match="not numeric"):
        DtypeMatrixSource(source, np.dtype("datetime64[D]"))

    cast = DtypeMatrixSource(source, np.float32)
    values = cast.read_cells(0, 2)
    assert values.dtype == np.dtype(np.float32)
    np.testing.assert_array_equal(values, [[0, 3], [1, 4]])


def test_csc_source_preserves_matrix_classes_and_orientation() -> None:
    feature_by_cell = np.asarray([[0, 2, 0], [1, 0, 3], [4, 5, 0]], dtype=np.float64)
    matrix = csc_matrix(feature_by_cell)
    source = CscMatrixSource(
        matrix.data,
        matrix.indices,
        matrix.indptr,
        matrix.shape,
        class_name="dgCMatrix",
    )

    assert source.is_sparse
    assert source.nnz == matrix.nnz
    np.testing.assert_array_equal(
        source.read_cells(1, 3).toarray(),
        feature_by_cell[:, 1:3].T,
    )

    pattern = CscMatrixSource(
        None,
        matrix.indices,
        matrix.indptr,
        matrix.shape,
        class_name="ngCMatrix",
    )
    np.testing.assert_array_equal(
        pattern.read_cells(0, 3).toarray(),
        (feature_by_cell != 0).T,
    )


def test_csc_source_validates_offsets_indexes_and_limits() -> None:
    with pytest.raises(MatrixSourceError, match="nondecreasing"):
        CscMatrixSource([1], [0], [0, 1, 0], (2, 2))
    with pytest.raises(MatrixSourceError, match="out-of-range"):
        CscMatrixSource([1], [2], [0, 1], (2, 1))
    with pytest.raises(ResourceLimitError, match="maxNnz=1"):
        CscMatrixSource(
            [1, 2],
            [0, 1],
            [0, 2],
            (2, 1),
            limits=SourceLimits(maxNnz=1),
        )


def test_mapping_transpose_and_bind_sources() -> None:
    first_values = np.asarray([[1, 2, 3], [4, 5, 6]])
    first = DenseMatrixSource(
        first_values,
        row_names=["f1", "f2"],
        column_names=["c1", "c2", "c3"],
    )
    mapped = MappedMatrixSource(
        first,
        feature_indices=[1, 0, 1],
        cell_indices=[2, 0],
    )
    np.testing.assert_array_equal(
        mapped.read_cells(0, 2),
        [[6, 3, 6], [4, 1, 4]],
    )

    transposed = TransposeMatrixSource(first, tile_cells=1)
    assert transposed.shape == (3, 2)
    np.testing.assert_array_equal(
        transposed.read_cells(0, 2),
        first_values,
    )

    second_features = DenseMatrixSource(
        np.asarray([[7, 8, 9]]),
        row_names=["f3"],
        column_names=["c1", "c2", "c3"],
    )
    feature_bound = FeatureBindMatrixSource([first, second_features])
    np.testing.assert_array_equal(
        feature_bound.read_cells(0, 3),
        np.vstack([first_values, [[7, 8, 9]]]).T,
    )

    second_cells = DenseMatrixSource(
        np.asarray([[7], [8]]),
        row_names=["f1", "f2"],
        column_names=["c4"],
    )
    cell_bound = CellBindMatrixSource([first, second_cells])
    np.testing.assert_array_equal(
        cell_bound.read_cells(2, 4),
        [[3, 6], [7, 8]],
    )


def test_layer_stitching_maps_global_axes_and_rejects_conflicts() -> None:
    layer_one = DenseMatrixSource(
        np.asarray([[1, 2], [3, 4]]),
        row_names=["f1", "f2"],
        column_names=["c1", "c3"],
    )
    layer_two = DenseMatrixSource(
        np.asarray([[5], [6]]),
        row_names=["f2", "f3"],
        column_names=["c2"],
    )
    stitched = LayerStitchMatrixSource(
        [layer_one, layer_two],
        row_names=["f1", "f2", "f3"],
        column_names=["c1", "c2", "c3"],
    )
    np.testing.assert_array_equal(
        stitched.read_cells(0, 3).toarray(),
        [[1, 3, 0], [0, 5, 6], [2, 4, 0]],
    )

    conflicting = DenseMatrixSource(
        np.asarray([[9]]),
        row_names=["f2"],
        column_names=["c1"],
    )
    with pytest.raises(MatrixSourceError, match="coordinate conflict"):
        LayerStitchMatrixSource(
            [
                LayerPlacement(layer_one, name="counts.1"),
                LayerPlacement(conflicting, name="counts.2"),
            ],
            row_names=["f1", "f2", "f3"],
            column_names=["c1", "c2", "c3"],
        )


def test_local_transforms_mask_and_subassignment() -> None:
    values = np.asarray([[0, 2], [3, 0]], dtype=np.float64)
    sparse_matrix = csc_matrix(values)
    source = CscMatrixSource(
        sparse_matrix.data,
        sparse_matrix.indices,
        sparse_matrix.indptr,
        sparse_matrix.shape,
    )
    log_source = UnaryTransformMatrixSource(source, "log1p")
    assert log_source.is_sparse
    np.testing.assert_allclose(
        log_source.read_cells(0, 2).toarray(),
        np.log1p(values.T),
    )

    exp_source = UnaryTransformMatrixSource(source, "exp")
    assert not exp_source.is_sparse
    np.testing.assert_allclose(
        exp_source.read_cells(0, 2),
        np.exp(values.T),
    )

    doubled = BinaryTransformMatrixSource(source, 2, "multiply")
    np.testing.assert_array_equal(doubled.read_cells(0, 2).toarray(), values.T * 2)
    added = BinaryTransformMatrixSource(source, 1, "add")
    assert not added.is_sparse
    np.testing.assert_array_equal(added.read_cells(0, 2), values.T + 1)

    mask = DenseMatrixSource(np.asarray([[True, False], [False, True]]))
    masked = MaskMatrixSource(source, mask)
    np.testing.assert_array_equal(
        masked.read_cells(0, 2).toarray(),
        [[0, 0], [0, 0]],
    )

    assigned = DelayedSubassignmentMatrixSource(
        source,
        [
            Subassignment([0], [1], 7),
            Subassignment([1], [0], np.asarray([[8]])),
        ],
    )
    np.testing.assert_array_equal(assigned.read_cells(0, 2), [[0, 8], [7, 0]])


def test_binary_matrix_operations_cover_sparse_and_reverse_paths() -> None:
    left_values = np.asarray([[1, 0, 2], [0, 3, 4]], dtype=np.int32)
    right_values = np.asarray([[0, 5, 2], [7, 0, 1]], dtype=np.int32)

    def sparse_source(values: NDArray[Any]) -> CscMatrixSource:
        matrix = csc_matrix(values)
        return CscMatrixSource(
            matrix.data,
            matrix.indices,
            matrix.indptr,
            matrix.shape,
        )

    left = sparse_source(left_values)
    right = sparse_source(right_values)
    operations = {
        "add": np.add,
        "subtract": np.subtract,
        "multiply": np.multiply,
        "minimum": np.minimum,
        "maximum": np.maximum,
        "logical_and": np.logical_and,
    }
    for operation, function in operations.items():
        transformed = BinaryTransformMatrixSource(left, right, operation)
        assert transformed.is_sparse
        np.testing.assert_array_equal(
            transformed.read_cells(0, 3).toarray(),
            function(left_values.T, right_values.T),
        )

    reverse_sparse = BinaryTransformMatrixSource(
        left,
        2,
        "multiply",
        reverse=True,
    )
    np.testing.assert_array_equal(
        reverse_sparse.read_cells(0, 3).toarray(),
        left_values.T * 2,
    )
    reverse_dense = BinaryTransformMatrixSource(
        left,
        10,
        "subtract",
        reverse=True,
    )
    assert not reverse_dense.is_sparse
    np.testing.assert_array_equal(
        reverse_dense.read_cells(0, 3),
        10 - left_values.T,
    )

    with pytest.raises(TypeError, match="numeric scalar"):
        BinaryTransformMatrixSource(left, object(), "add")
    with pytest.raises(MatrixSourceError, match="reversed binary operations"):
        BinaryTransformMatrixSource(left, right, "add", reverse=True)
    with pytest.raises(MatrixSourceError, match="source shapes differ"):
        BinaryTransformMatrixSource(
            left,
            DenseMatrixSource(np.ones((1, 1))),
            "add",
        )


# What NumPy 2.5 does with a Python integer that an integer array's dtype
# cannot hold: the operation, the dtype, the integer, whether the integer is
# the left operand, and the error that NumPy 2.5 raised.
_INTEGERS_THAT_NUMPY_2_REFUSES = [
    ("multiply", np.uint8, 1000, False, "Python integer 1000 out of bounds for uint8"),
    ("*", np.uint8, 1000, True, "Python integer 1000 out of bounds for uint8"),
    ("add", np.uint8, -1, False, "Python integer -1 out of bounds for uint8"),
    ("subtract", np.int8, 200, True, "Python integer 200 out of bounds for int8"),
    (
        "minimum",
        np.uint16,
        70000,
        False,
        "Python integer 70000 out of bounds for uint16",
    ),
    ("pmax", np.uint32, -1, False, "Python integer -1 out of bounds for uint32"),
    ("%/%", np.int16, 40000, False, "Python integer 40000 out of bounds for int16"),
    ("%%", np.int32, 2**31, False, "Python integer 2147483648 out of bounds for int32"),
    ("^", np.uint64, -1, False, "Python integer -1 out of bounds for uint64"),
]


@pytest.mark.parametrize(
    ("operation", "dtype", "integer", "reverse", "message"),
    _INTEGERS_THAT_NUMPY_2_REFUSES,
)
@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
def test_an_integer_that_the_seed_dtype_cannot_hold_is_refused_as_numpy_2_does(
    operation, dtype, integer, reverse, message, sparse
) -> None:
    # NumPy 1.26 chose a wider dtype by the value, in which the result
    # wrapped: uint8 [200, 3] * 1000 gave uint16 [3392, 3000].
    values = np.asarray([[100, 3]], dtype=dtype)
    matrix = csc_matrix(values)
    left = (
        CscMatrixSource(matrix.data, matrix.indices, matrix.indptr, matrix.shape)
        if sparse
        else DenseMatrixSource(values)
    )
    assert left.dtype == np.dtype(dtype)
    with pytest.raises(OverflowError, match=f"^{re.escape(message)}$"):
        BinaryTransformMatrixSource(left, integer, operation, reverse=reverse)
    with pytest.raises(OverflowError, match=f"^{re.escape(message)}$"):
        build_matrix_operation(
            {
                "operation": "binary",
                "source": left,
                "right": integer,
                "function": operation,
                "reverse": reverse,
            }
        )


def test_integers_that_numpy_2_holds_give_the_values_of_numpy_2() -> None:
    left = DenseMatrixSource(np.asarray([[100, 3]], dtype=np.uint8))
    # Values and dtypes that NumPy 2.5 gave for uint8 [100, 3].
    cases = [
        ("divide", 1000, False, np.float64, [[0.1], [0.003]]),
        ("/", 1000, True, np.float64, [[10.0], [1000 / 3]]),
        ("greater", 1000, False, np.bool_, [[False], [False]]),
        ("<", -1, False, np.bool_, [[False], [False]]),
        ("==", 1000, True, np.bool_, [[False], [False]]),
        ("multiply", 2, False, np.uint8, [[200], [6]]),
        ("add", 255, False, np.uint8, [[99], [2]]),
        ("maximum", 3.5, False, np.float64, [[100.0], [3.5]]),
    ]
    for operation, scalar, reverse, dtype, expected in cases:
        transformed = BinaryTransformMatrixSource(
            left, scalar, operation, reverse=reverse
        )
        assert transformed.dtype == np.dtype(dtype), operation
        block = transformed.read_cells(0, 2)
        dense = block.toarray() if issparse(block) else np.asarray(block)
        np.testing.assert_allclose(dense, expected)
    # An int64 seed holds 1000.
    wide = DenseMatrixSource(np.asarray([[100, 3]], dtype=np.int64))
    np.testing.assert_array_equal(
        BinaryTransformMatrixSource(wide, 1000, "*").read_cells(0, 2),
        [[100_000], [3_000]],
    )


def test_sparse_transpose_bind_and_cast_operations() -> None:
    values = np.asarray([[1, 0, 2], [0, 3, 4]], dtype=np.int16)
    matrix = csc_matrix(values)
    source = CscMatrixSource(
        matrix.data,
        matrix.indices,
        matrix.indptr,
        matrix.shape,
    )

    transposed = TransposeMatrixSource(source, tile_cells=1)
    np.testing.assert_array_equal(
        transposed.read_cells(0, 2).toarray(),
        values,
    )
    assert transposed.read_cells(1, 1).shape == (0, 3)

    feature_bound = FeatureBindMatrixSource([source, source])
    np.testing.assert_array_equal(
        feature_bound.read_cells(0, 3).toarray(),
        np.hstack([values.T, values.T]),
    )
    cell_bound = CellBindMatrixSource([source, source])
    np.testing.assert_array_equal(
        cell_bound.read_cells(0, 6).toarray(),
        np.vstack([values.T, values.T]),
    )
    assert cell_bound.read_cells(2, 2).shape == (0, 2)

    cast = DtypeMatrixSource(source, np.float32)
    cast_block = cast.read_cells(0, 3)
    assert cast_block.dtype == np.dtype(np.float32)
    np.testing.assert_array_equal(cast_block.toarray(), values.T)


def test_operation_registry_builds_structural_nodes() -> None:
    source = DenseMatrixSource(
        np.asarray([[1, 2], [3, 4]]),
        row_names=["f1", "f2"],
        column_names=["c1", "c2"],
    )
    subset = build_matrix_operation(
        {
            "operation": "subset",
            "className": "DelayedSubset",
            "featureIndices": [1],
            "cellIndices": [1, 0],
        },
        source=source,
        object_path="assays/RNA/counts",
    )
    np.testing.assert_array_equal(subset.read_cells(0, 2), [[4], [3]])

    renamed = build_matrix_operation(
        {
            "operation": "rename",
            "className": "DelayedSetDimnames",
            "rowNames": ["a", "b"],
            "columnNames": ["x", "y"],
        },
        source=source,
    )
    assert isinstance(renamed, RenamedMatrixSource)
    assert renamed.row_names == ("a", "b")

    assert renamed.column_names == ("x", "y")
    np.testing.assert_array_equal(renamed.read_cells(0, 2), [[1, 3], [2, 4]])

    cast = build_matrix_operation(
        {
            "operation": "dtype",
            "className": "ConvertMatrixType",
            "dtype": "float32",
        },
        source=source,
    )
    assert isinstance(cast, DtypeMatrixSource)
    assert cast.dtype == np.dtype(np.float32)
    cast_values = cast.read_cells(0, 2)
    assert cast_values.dtype == np.dtype(np.float32)
    np.testing.assert_array_equal(cast_values, [[1, 3], [2, 4]])

    bound = build_matrix_operation(
        {
            "operation": "feature_bind",
            "className": ["DelayedAbind", "DelayedMatrix"],
            "sources": [source, source],
        }
    )
    np.testing.assert_array_equal(
        bound.read_cells(0, 2),
        np.hstack([source.read_cells(0, 2), source.read_cells(0, 2)]),
    )

    transposed = build_matrix_operation(
        {
            "operation": "aperm",
            "className": "DelayedAperm",
            "permutation": [2, 1],
        },
        source=source,
    )
    np.testing.assert_array_equal(
        transposed.read_cells(0, 2),
        np.asarray([[1, 2], [3, 4]]),
    )

    mask = DenseMatrixSource(np.asarray([[1, 0], [0, 1]]))
    dropped = build_matrix_operation(
        {
            "operation": "mask",
            "className": "MatrixMask",
            "mask": mask,
            "keepNonzero": False,
        },
        source=source,
    )
    np.testing.assert_array_equal(dropped.read_cells(0, 2), [[0, 3], [2, 0]])


def test_plain_slot_mapping_factory_has_no_rds_parser_dependency(
    tmp_path: Path,
) -> None:
    dense = matrix_source_from_slots(
        {
            "class": ["matrix", "array"],
            "slots": {
                ".Data": [1, 3, 2, 4],
                "dim": [2, 2],
                "dimnames": [["f1", "f2"], ["c1", "c2"]],
            },
        },
        object_path="assays/RNA/counts",
    )
    np.testing.assert_array_equal(dense.read_cells(0, 2), [[1, 3], [2, 4]])

    sparse = csc_matrix(np.asarray([[1, 0], [0, 2]]))
    csc_source = matrix_source_from_slots(
        {
            "class": "dgCMatrix",
            "x": sparse.data,
            "i": sparse.indices,
            "p": sparse.indptr,
            "Dim": sparse.shape,
        }
    )
    np.testing.assert_array_equal(
        csc_source.read_cells(0, 2).toarray(), [[1, 0], [0, 2]]
    )
    wrapped = matrix_source_from_slots(
        {
            "class": ["Iterable_dgCMatrix_wrapper", "IterableMatrix"],
            "slots": {
                "mat": {
                    "class": "dgCMatrix",
                    "x": sparse.data,
                    "i": sparse.indices,
                    "p": sparse.indptr,
                    "Dim": sparse.shape,
                },
                "dim": sparse.shape,
                "transpose": False,
            },
        }
    )
    np.testing.assert_array_equal(wrapped.read_cells(0, 2).toarray(), [[1, 0], [0, 2]])

    sidecar = tmp_path / "counts.h5"
    with h5py.File(sidecar, mode="w") as handle:
        handle.create_dataset("counts", data=np.asarray([[1, 2], [3, 4]]))
    hdf5_spec = {
        "class": "HDF5ArraySeed",
        "filepath": "counts.h5",
        "name": "counts",
    }
    hdf5_source = matrix_source_from_slots(hdf5_spec, sidecar_root=tmp_path)
    np.testing.assert_array_equal(hdf5_source.read_cells(0, 2), [[1, 2], [3, 4]])
    with pytest.raises(UnsafeSidecarError, match="needs an anchor directory"):
        matrix_source_from_slots(hdf5_spec)


def test_factory_missing_structural_inputs_have_meaningful_paths() -> None:
    with pytest.raises(MatrixSourceError, match="missing one of.*seed"):
        matrix_source_from_slots(
            {
                "class": ["DelayedMatrix", "DelayedArray"],
                "slots": {},
            },
            object_path="assays/RNA/layers/counts",
        )
    with pytest.raises(MatrixSourceError, match="has no MatrixSource input"):
        build_matrix_operation(
            {
                "operation": "dtype",
                "className": "ConvertMatrixType",
                "dtype": "float32",
            },
            object_path="assays/RNA/layers/cast",
        )
    with pytest.raises(MatrixSourceError, match="has no dtype"):
        build_matrix_operation(
            {
                "operation": "dtype",
                "className": "ConvertMatrixType",
            },
            source=DenseMatrixSource(np.eye(2)),
            object_path="assays/RNA/layers/cast",
        )


def test_factory_executes_structural_delayedarray_nodes() -> None:
    leaf = {
        "class": ["matrix", "array"],
        "slots": {
            ".Data": [1, 2, 3, 4, 5, 6],
            "dim": [3, 2],
        },
    }
    delayed = {
        "class": ["DelayedMatrix", "DelayedArray"],
        "slots": {"seed": leaf},
    }
    source = matrix_source_from_slots(delayed, object_path="assays/RNA/counts")
    np.testing.assert_array_equal(
        source.read_cells(0, 2),
        [[1, 2, 3], [4, 5, 6]],
    )

    subset = matrix_source_from_slots(
        {
            "class": ["DelayedSubset", "DelayedUnaryOp"],
            "slots": {
                "seed": delayed,
                "index": [[3, 1], [2]],
            },
        },
        object_path="assays/RNA/subset",
    )
    np.testing.assert_array_equal(subset.read_cells(0, 1), [[6, 4]])

    transposed = matrix_source_from_slots(
        {
            "class": ["DelayedAperm", "DelayedUnaryOp"],
            "slots": {
                "seed": delayed,
                "perm": [2, 1],
            },
        },
        object_path="assays/RNA/aperm",
    )
    np.testing.assert_array_equal(
        transposed.read_cells(0, 3),
        [[1, 4], [2, 5], [3, 6]],
    )

    bound = matrix_source_from_slots(
        {
            "class": ["DelayedAbind", "DelayedNaryOp"],
            "slots": {
                "seeds": [delayed, delayed],
                "along": [2],
            },
        },
        object_path="assays/RNA/abind",
    )
    np.testing.assert_array_equal(
        bound.read_cells(0, 4),
        [[1, 2, 3], [4, 5, 6], [1, 2, 3], [4, 5, 6]],
    )

    assigned = matrix_source_from_slots(
        {
            "class": ["DelayedSubassign", "DelayedUnaryIsoOp"],
            "slots": {
                "seed": delayed,
                "Lindex": [[2], [1, 2]],
                "Rvalue": [9],
            },
        },
        object_path="assays/RNA/subassign",
    )
    np.testing.assert_array_equal(
        assigned.read_cells(0, 2),
        [[1, 9, 3], [4, 9, 6]],
    )

    # A replacement matrix of the one feature by the two cells it assigns.
    assigned_matrix = matrix_source_from_slots(
        {
            "class": ["DelayedSubassign", "DelayedUnaryIsoOp"],
            "slots": {
                "seed": delayed,
                "Lindex": [[2], [1, 2]],
                "Rvalue": DenseMatrixSource(np.asarray([[7, 8]])),
            },
        },
        object_path="assays/RNA/subassign",
    )
    np.testing.assert_array_equal(
        assigned_matrix.read_cells(0, 2),
        [[1, 7, 3], [4, 8, 6]],
    )


def test_factory_executes_allowlisted_delayedarray_primitives() -> None:
    source = DenseMatrixSource(np.asarray([[1, 2], [3, 4]], dtype=np.float64))
    right_added = matrix_source_from_slots(
        {
            "class": ["DelayedUnaryIsoOpWithArgs", "DelayedUnaryIsoOp"],
            "slots": {
                "seed": source,
                "OP": "+",
                "Largs": [],
                "Rargs": [2],
            },
        }
    )
    np.testing.assert_array_equal(right_added.read_cells(0, 2), [[3, 5], [4, 6]])

    left_subtracted = matrix_source_from_slots(
        {
            "class": ["DelayedUnaryIsoOpWithArgs", "DelayedUnaryIsoOp"],
            "slots": {
                "seed": source,
                "OP": "-",
                "Largs": [10],
                "Rargs": [],
            },
        }
    )
    np.testing.assert_array_equal(
        left_subtracted.read_cells(0, 2),
        [[9, 7], [8, 6]],
    )

    stacked = matrix_source_from_slots(
        {
            "class": ["DelayedUnaryIsoOpStack", "DelayedUnaryIsoOp"],
            "slots": {
                "seed": DenseMatrixSource(-np.square(np.asarray([[1, 2], [3, 4]]))),
                "OPS": ["abs", "sqrt"],
            },
        }
    )
    np.testing.assert_array_equal(stacked.read_cells(0, 2), [[1, 3], [2, 4]])

    nary = matrix_source_from_slots(
        {
            "class": ["DelayedNaryIsoOp", "DelayedNaryOp"],
            "slots": {
                "seeds": [source, source],
                "OP": "+",
                "Rargs": [1],
            },
        }
    )
    np.testing.assert_array_equal(nary.read_cells(0, 2), [[3, 7], [5, 9]])


def test_factory_resolves_nested_bpcells_operations_and_fragments(
    tmp_path: Path,
) -> None:
    nested = matrix_source_from_slots(
        {
            "class": ["MatrixSubset", "IterableMatrix"],
            "slots": {
                "matrix": {
                    "class": [
                        "TransformLog1p",
                        "TransformedMatrix",
                        "IterableMatrix",
                    ],
                    "slots": {
                        "matrix": {
                            "class": ["matrix", "array"],
                            "slots": {
                                ".Data": [1, 2, 3, 4, 5, 6],
                                "dim": [3, 2],
                            },
                        },
                        "dim": [3, 2],
                    },
                },
                "row_selection": [3, 1],
                "col_selection": [2],
                "zero_dims": [False, False],
                "dim": [2, 1],
                "dimnames": [["f3", "f1"], ["c2"]],
            },
        },
        object_path="assays/RNA/data",
    )
    np.testing.assert_allclose(nested.read_cells(0, 1), np.log1p([[6, 4]]))
    assert nested.row_names == ("f3", "f1")
    assert nested.column_names == ("c2",)

    fragment = matrix_source_from_slots(
        _peak_matrix_spec(
            _fragment_leaf_spec(
                tmp_path,
                backend="memory",
                packed=False,
                version=2,
            ),
            "fragments",
        ),
        object_path="assays/ATAC/counts",
        sidecar_root=tmp_path,
    )
    assert isinstance(fragment, RenamedMatrixSource)
    assert isinstance(fragment.source, FragmentDerivedMatrixSource)
    np.testing.assert_array_equal(
        fragment.read_cells(1, 3).toarray(),
        [
            [1, 0, 1, 2, 0],
            [0, 1, 1, 1, 1],
        ],
    )


@pytest.mark.parametrize("backend", ["MatrixDir", "MatrixH5"])
@pytest.mark.parametrize("values_shape", [(2, 3), (2, 2)])
def test_matrix_dir_transpose_flag_is_compared_with_stored_order(
    tmp_path: Path,
    values_shape: tuple[int, int],
    backend: str,
) -> None:
    values = np.arange(1, 1 + values_shape[0] * values_shape[1], dtype=np.uint32)
    values = values.reshape(values_shape)
    payload = _bpcells_payload(
        values,
        packed=True,
        version=2,
        storage_order="row",
    )
    if backend == "MatrixDir":
        _write_bpcells_directory(tmp_path / "row-matrix", payload, version=2)
        location: dict[str, Any] = {"dir": "row-matrix"}
    else:
        _write_bpcells_hdf5(tmp_path / "row-matrix.h5", payload, version=2)
        location = {"path": "row-matrix.h5", "group": "matrix"}

    source = matrix_source_from_slots(
        {
            "class": [backend, "IterableMatrix"],
            "slots": {
                **location,
                "dim": list(values.shape),
                "transpose": True,
            },
        },
        sidecar_root=tmp_path,
    )
    np.testing.assert_array_equal(source.read_cells(0, 2).toarray(), values.T[:2])

    # t() of an opened matrix flips only the flag and dim, so a square
    # matrix must still be transposed.
    transposed = matrix_source_from_slots(
        {
            "class": [backend, "IterableMatrix"],
            "slots": {
                **location,
                "dim": list(values.shape[::-1]),
                "transpose": False,
            },
        },
        sidecar_root=tmp_path,
    )
    np.testing.assert_array_equal(transposed.read_cells(0, 2).toarray(), values)


def test_unknown_registry_function_and_class_report_object_path() -> None:
    source = DenseMatrixSource(np.eye(2))
    with pytest.raises(UnsupportedMatrixOperation) as function_error:
        build_matrix_operation(
            {
                "operation": "unary",
                "className": "DelayedUnaryIsoOpStack",
                "function": "custom_package_function",
            },
            source=source,
            object_path="assays/RNA/layers/custom",
        )
    message = str(function_error.value)
    assert "assays/RNA/layers/custom" in message
    assert "custom_package_function" in message
    assert "DelayedUnaryIsoOpStack" in message

    with pytest.raises(UnsupportedMatrixOperation) as class_error:
        build_matrix_operation(
            {"operation": "subset", "className": "CustomSeed"},
            source=source,
            object_path="assays/RNA/counts",
        )
    message = str(class_error.value)
    assert "assays/RNA/counts" in message
    assert "CustomSeed" in message
    assert "subset" in message


def test_fragment_wrapper_reports_nested_custom_source_path() -> None:
    with pytest.raises(UnsupportedMatrixOperation) as error:
        matrix_source_from_slots(
            {
                "class": ["PeakMatrix", "IterableMatrix"],
                "slots": {
                    "fragments": {
                        "class": ["ShiftFragments", "IterableFragments"],
                        "slots": {
                            "fragments": {
                                "class": ["CustomFragments", "IterableFragments"],
                                "slots": {},
                            },
                            "shift_start": [4],
                            "shift_end": [-4],
                        },
                    },
                    "chr_id": [0],
                    "start": [0],
                    "end": [10],
                    "chr_levels": ["chr1"],
                    "mode": ["insertions"],
                    "transpose": True,
                    "dim": [1, 1],
                },
            },
            object_path="assays/ATAC/counts",
        )
    assert error.value.objectPath == "assays/ATAC/counts@fragments@fragments"
    assert error.value.className == "CustomFragments"
    assert error.value.reason == "unknown or custom fragment class"


def test_custom_fragment_graph_rejection_has_exact_object_path() -> None:
    with pytest.raises(UnsupportedMatrixOperation) as error:
        matrix_source_from_slots(
            {
                "class": ["PeakMatrix", "IterableMatrix"],
                "slots": {
                    "fragments": {
                        "class": ["CustomFragments", "IterableFragments"],
                        "slots": {"loader": "custom::open_fragments"},
                    },
                    "chr_id": [0],
                    "start": [0],
                    "end": [10],
                    "chr_levels": ["chr1"],
                    "mode": ["insertions"],
                    "transpose": True,
                    "dim": [1, 1],
                },
            },
            object_path="assays/ATAC/counts",
        )

    assert error.value.objectPath == "assays/ATAC/counts@fragments"
    assert error.value.className == "CustomFragments"
    assert error.value.reason == "unknown or custom fragment class"


@pytest.mark.parametrize("backend", ["memory", "directory", "hdf5"])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("version", [1, 2])
def test_fragment_leaves_and_all_formal_layouts_execute_through_factory(
    tmp_path: Path,
    backend: str,
    packed: bool,
    version: int,
) -> None:
    source = matrix_source_from_slots(
        _peak_matrix_spec(
            _fragment_leaf_spec(
                tmp_path,
                backend=backend,
                packed=packed,
                version=version,
            ),
            "overlaps",
        ),
        object_path="assays/ATAC/counts",
        sidecar_root=tmp_path,
    )

    assert source.shape == (5, 3)
    assert source.dtype == np.dtype(np.uint32)
    assert source.row_names == ("p0", "p_span", "p1", "p2", "p_chr2")
    assert source.column_names == ("c1", "c2", "c3")
    np.testing.assert_array_equal(
        source.read_cells(1, 3).toarray(),
        [
            [1, 1, 1, 2, 0],
            [0, 1, 1, 1, 1],
        ],
    )


def test_fragment_records_are_read_in_bounded_chromosome_blocks() -> None:
    count = 130
    cells = np.ones(count, dtype=np.int32)
    cells[0] = 0
    starts = np.arange(count, dtype=np.int32)
    ends = starts + 1
    tracked_cells = _TrackedVector(cells)
    tracked_starts = _TrackedVector(starts)
    tracked_ends = _TrackedVector(ends)
    source = matrix_source_from_slots(
        {
            "class": ["PeakMatrix", "IterableMatrix"],
            "slots": {
                "fragments": {
                    "class": ["UnpackedMemFragments", "IterableFragments"],
                    "slots": {
                        "version": ["unpacked-fragments-v2"],
                        "cell": tracked_cells,
                        "start": tracked_starts,
                        "end": tracked_ends,
                        "end_max": np.asarray([128, 130], dtype=np.int32),
                        "chr_ptr": np.asarray([0, count], dtype=np.float64),
                        "chr_names": ("chr1",),
                        "cell_names": ("c1", "c2"),
                    },
                },
                "chr_id": np.asarray([0], dtype=np.int32),
                "start": np.asarray([0], dtype=np.int32),
                "end": np.asarray([1], dtype=np.int32),
                "chr_levels": ("chr1",),
                "mode": ["insertions"],
                "transpose": True,
                "dim": (1, 2),
                "dimnames": (("p1",), ("c1", "c2")),
            },
        },
        limits=SourceLimits(maxBlockBytes=16_384),
    )

    np.testing.assert_array_equal(source.read_cells(0, 1).toarray(), [[2]])
    for tracked in (tracked_cells, tracked_starts, tracked_ends):
        assert len(tracked.reads) > 1
        assert all(
            read_start is not None
            and read_stop is not None
            and read_stop - read_start <= 128
            for read_start, read_stop in tracked.reads
        )


def test_fragment_end_max_matches_bpcells_at_aligned_chromosome_boundary() -> None:
    first_starts = np.arange(128, dtype=np.uint32)
    starts = np.concatenate((first_starts, np.asarray([0, 1], dtype=np.uint32)))
    ends = np.concatenate(
        (first_starts + np.uint32(1000), np.asarray([1, 2], dtype=np.uint32))
    )
    source = matrix_source_from_slots(
        {
            "class": ["PeakMatrix", "IterableMatrix"],
            "slots": {
                "fragments": {
                    "class": ["UnpackedMemFragments", "IterableFragments"],
                    "slots": {
                        "version": ["unpacked-fragments-v2"],
                        "cell": np.zeros(130, dtype=np.int32),
                        "start": starts.view(np.int32),
                        "end": ends.view(np.int32),
                        "end_max": np.asarray([1127, 1127], dtype=np.int32),
                        "chr_ptr": np.asarray(
                            [0, 128, 128, 130],
                            dtype=np.float64,
                        ),
                        "chr_names": ("chr1", "chr2"),
                        "cell_names": ("c1",),
                    },
                },
                "chr_id": np.asarray([1], dtype=np.int32),
                "start": np.asarray([0], dtype=np.int32),
                "end": np.asarray([2], dtype=np.int32),
                "chr_levels": ("chr1", "chr2"),
                "mode": ["insertions"],
                "transpose": True,
                "dim": (1, 1),
                "dimnames": (("p1",), ("c1",)),
            },
        }
    )

    np.testing.assert_array_equal(source.read_cells(0, 1).toarray(), [[4]])


@pytest.mark.parametrize(
    "mode,expected",
    [
        (
            "insertions",
            [
                [2, 0, 2, 3, 1],
                [1, 0, 1, 3, 0],
                [0, 1, 2, 2, 2],
            ],
        ),
        (
            "fragments",
            [
                [1, 0, 1, 2, 1],
                [1, 0, 1, 2, 0],
                [0, 1, 1, 1, 1],
            ],
        ),
        (
            "overlaps",
            [
                [1, 1, 1, 2, 1],
                [1, 1, 1, 2, 0],
                [0, 1, 1, 1, 1],
            ],
        ),
    ],
)
def test_peak_matrix_modes_match_bpcells_endpoint_semantics(
    tmp_path: Path,
    mode: str,
    expected: list[list[int]],
) -> None:
    source = matrix_source_from_slots(
        _peak_matrix_spec(
            _fragment_leaf_spec(
                tmp_path,
                backend="memory",
                packed=True,
                version=2,
            ),
            mode,
        ),
        sidecar_root=tmp_path,
    )
    np.testing.assert_array_equal(source.read_cells(0, 3).toarray(), expected)


@pytest.mark.parametrize(
    "mode,expected",
    [
        (
            "insertions",
            [
                [2, 2, 0, 1, 1],
                [1, 1, 2, 0, 0],
                [0, 2, 0, 2, 0],
            ],
        ),
        (
            # c1's [4, 12) on chr2 and c2's [5, 15) on chr1 have their two
            # insertions in neighboring tiles of one range, so both tiles count.
            "fragments",
            [
                [1, 1, 0, 1, 1],
                [1, 1, 1, 0, 0],
                [0, 1, 0, 1, 0],
            ],
        ),
    ],
)
def test_tile_matrix_modes_match_bpcells_duplicate_endpoint_handling(
    tmp_path: Path,
    mode: str,
    expected: list[list[int]],
) -> None:
    source = matrix_source_from_slots(
        _tile_matrix_spec(
            _fragment_leaf_spec(
                tmp_path,
                backend="memory",
                packed=False,
                version=1,
            ),
            mode,
        ),
        sidecar_root=tmp_path,
    )
    np.testing.assert_array_equal(source.read_cells(0, 3).toarray(), expected)


class _RecordFragments:
    """Fragments from (chromosome, cell, start, end) records, read in small blocks.

    Like BPCells, each chromosome lists its fragments in start order.
    """

    def __init__(
        self,
        records: Sequence[tuple[int, int, int, int]],
        chromosomes: Sequence[str],
        cells: Sequence[str],
        *,
        block_records: int = 4,
    ) -> None:
        ordered = sorted(records, key=lambda record: (record[0], record[2], record[3]))
        self.chromosomeNames = tuple(chromosomes)
        self.cellNames = tuple(cells)
        self.recordCount = len(ordered)
        self.residentBytes = 0
        self.metadataBytes = 0
        self.blockWorkingBytes = 1024
        self._records = [
            [record[1:] for record in ordered if record[0] == chromosome]
            for chromosome in range(len(chromosomes))
        ]
        self._blockRecords = block_records

    def iter_chromosome(self, chromosome_id: int) -> Any:
        from scarf._readers._seurat.fragments import FragmentBlock

        records = self._records[chromosome_id]
        for offset in range(0, len(records), self._blockRecords):
            block = np.asarray(
                records[offset : offset + self._blockRecords], dtype=np.uint32
            )
            yield FragmentBlock(block[:, 0], block[:, 1], block[:, 2])


def _tiles(
    ranges: Sequence[tuple[int, int, int, int]],
) -> list[tuple[int, int, int]]:
    """BPCells tiles: tile k of range [s, e) covers [s + k w, min(s + (k + 1) w, e))."""
    return [
        (chromosome, tile_start, min(tile_start + width, end))
        for chromosome, start, end, width in ranges
        for tile_start in range(start, end, width)
    ]


def _fragment_matrix(
    fragments: _RecordFragments,
    ranges: Sequence[tuple[int, int, int, int]],
    *,
    matrix_type: str,
    mode: str,
    transpose: bool,
) -> MatrixSource:
    regions = (
        [range_[:3] for range_ in ranges]
        if matrix_type == "TileMatrix"
        else _tiles(ranges)
    )
    specification: dict[str, Any] = {
        "operation": "fragment-derived",
        "matrixType": matrix_type,
        "fragments": fragments,
        "chrId": [region[0] for region in regions],
        "start": [region[1] for region in regions],
        "end": [region[2] for region in regions],
        "chrLevels": list(fragments.chromosomeNames),
        "mode": mode,
        "transpose": transpose,
    }
    if matrix_type == "TileMatrix":
        specification["tileWidths"] = [range_[3] for range_ in ranges]
    return build_matrix_operation(specification)


@pytest.mark.parametrize("matrix_type", ["PeakMatrix", "TileMatrix"])
def test_fragment_contributions_cover_every_cell(matrix_type: str) -> None:
    # One fragment of each cell, each in a block of its own, inside the one
    # peak or tile [0, 10).
    fragments = _RecordFragments(
        [(0, 0, 1, 4), (0, 1, 2, 5), (0, 2, 3, 6)],
        ["chr1"],
        ["a", "b", "c"],
        block_records=1,
    )
    source = _fragment_matrix(
        fragments,
        [(0, 0, 10, 10)],
        matrix_type=matrix_type,
        mode="fragments",
        transpose=True,
    )
    assert isinstance(source, FragmentDerivedMatrixSource)
    # Transposed, the cells are the rows.
    assert list(source._contributions()) == [(0, 0, 1), (1, 0, 1), (2, 0, 1)]
    np.testing.assert_array_equal(source.read_cells(0, 3).toarray(), [[1], [1], [1]])
    for row in range(3):
        np.testing.assert_array_equal(source.read_cells(row, row + 1).toarray(), [[1]])


@pytest.mark.parametrize("transpose", [True, False])
@pytest.mark.parametrize("mode", ["insertions", "fragments"])
def test_tile_matrix_counts_equal_peak_counts_over_its_tiles(
    mode: str,
    transpose: bool,
) -> None:
    # chr1 holds two ranges with a gap, the first ending in a partial tile.
    # chr2 has no range, and chr3 holds a range with a partial last tile next
    # to a one-base range.
    ranges = [(0, 0, 23, 5), (0, 30, 42, 4), (2, 3, 20, 7), (2, 20, 21, 3)]
    chromosomes = ("chr1", "chr2", "chr3")
    cells = tuple(f"c{index}" for index in range(5))
    rng = np.random.default_rng(0)
    records = []
    for _ in range(90):
        start = int(rng.integers(0, 48))
        records.append(
            (
                int(rng.integers(0, len(chromosomes))),
                int(rng.integers(0, len(cells))),
                start,
                start + int(rng.integers(1, 15)),
            )
        )
    fragments = _RecordFragments(records, chromosomes, cells)
    tiles = _tiles(ranges)
    # Each fragment inserts at start and end - 1. Insertions count every
    # insertion; fragments count each tile that holds at least one.
    expected = np.zeros((len(cells), len(tiles)), dtype=np.int64)
    for chromosome, cell, start, end in records:
        hits = [
            index
            for site in (start, end - 1)
            for index, (tile_chromosome, tile_start, tile_end) in enumerate(tiles)
            if tile_chromosome == chromosome and tile_start <= site < tile_end
        ]
        for index in hits if mode == "insertions" else set(hits):
            expected[cell, index] += 1
    if not transpose:
        # Untransposed, the tiles are the columns that windows select.
        expected = expected.T
    windows = [(0, expected.shape[0]), (1, 3), (2, expected.shape[0] - 1)]
    windows += [(index, index + 1) for index in range(expected.shape[0])]

    for matrix_type in ("TileMatrix", "PeakMatrix"):
        source = _fragment_matrix(
            fragments,
            ranges,
            matrix_type=matrix_type,
            mode=mode,
            transpose=transpose,
        )
        for start, stop in windows:
            np.testing.assert_array_equal(
                source.read_cells(start, stop).toarray(),
                expected[start:stop],
                err_msg=f"{matrix_type} window {start}:{stop}",
            )


def test_fragment_matrix_honors_native_storage_orientation(tmp_path: Path) -> None:
    source = matrix_source_from_slots(
        _peak_matrix_spec(
            _fragment_leaf_spec(
                tmp_path,
                backend="memory",
                packed=False,
                version=2,
            ),
            "fragments",
            transpose=False,
        ),
        sidecar_root=tmp_path,
    )

    assert source.shape == (3, 5)
    assert source.row_names == ("c1", "c2", "c3")
    assert source.column_names == ("p0", "p_span", "p1", "p2", "p_chr2")
    np.testing.assert_array_equal(
        source.read_cells(1, 4).toarray(),
        [
            [0, 0, 1],
            [1, 1, 1],
            [2, 2, 1],
        ],
    )


def test_fragment_metadata_is_validated_before_reads(tmp_path: Path) -> None:
    malformed = _fragment_leaf_spec(
        tmp_path,
        backend="memory",
        packed=False,
        version=2,
    )
    malformed["slots"]["end_max"] = np.asarray([29], dtype=np.int32)
    with pytest.raises(MatrixSourceError, match="end_max is inconsistent at block 0"):
        matrix_source_from_slots(
            _peak_matrix_spec(malformed, "insertions"),
            object_path="assays/ATAC/counts",
            sidecar_root=tmp_path,
        )

    unsorted = _fragment_leaf_spec(
        tmp_path,
        backend="memory",
        packed=False,
        version=2,
    )
    unsorted["slots"]["start"] = np.asarray(
        [0, 5, 10, 12, 20, 4, 1],
        dtype=np.int32,
    )
    with pytest.raises(MatrixSourceError, match="not sorted on chromosome 1"):
        matrix_source_from_slots(
            _peak_matrix_spec(unsorted, "insertions"), sidecar_root=tmp_path
        )

    mismatched_levels = _peak_matrix_spec(
        _fragment_leaf_spec(
            tmp_path,
            backend="memory",
            packed=False,
            version=2,
        ),
        "insertions",
    )
    mismatched_levels["slots"]["chr_levels"] = ("chr2", "chr1")
    with pytest.raises(MatrixSourceError, match="do not match the fragment source"):
        matrix_source_from_slots(mismatched_levels)

    invalid_cell = _fragment_leaf_spec(
        tmp_path,
        backend="memory",
        packed=False,
        version=2,
    )
    invalid_cell["slots"]["cell"] = np.asarray(
        [3, 0, 1, 0, 2, 2, 1],
        dtype=np.int32,
    )
    with pytest.raises(MatrixSourceError, match="cell ID is out of range at record 0"):
        matrix_source_from_slots(
            _peak_matrix_spec(invalid_cell, "insertions"), sidecar_root=tmp_path
        )

    invalid_coordinates = _fragment_leaf_spec(
        tmp_path,
        backend="memory",
        packed=False,
        version=2,
    )
    invalid_coordinates["slots"]["end"] = np.asarray(
        [3, 4, 7, 10, 10, 4, 12],
        dtype=np.int32,
    )
    with pytest.raises(MatrixSourceError, match="end precedes start at record 1"):
        matrix_source_from_slots(
            _peak_matrix_spec(invalid_coordinates, "insertions"), sidecar_root=tmp_path
        )

    invalid_pointers = _fragment_leaf_spec(
        tmp_path,
        backend="memory",
        packed=False,
        version=2,
    )
    invalid_pointers["slots"]["chr_ptr"] = np.asarray(
        [0, 4, 5, 7],
        dtype=np.float64,
    )
    with pytest.raises(MatrixSourceError, match="chromosome 1 starts at 5; expected 4"):
        matrix_source_from_slots(
            _peak_matrix_spec(invalid_pointers, "insertions"), sidecar_root=tmp_path
        )

    invalid_chromosome = _peak_matrix_spec(
        _fragment_leaf_spec(
            tmp_path,
            backend="memory",
            packed=False,
            version=2,
        ),
        "insertions",
    )
    invalid_chromosome["slots"]["chr_id"] = np.asarray(
        [0, 0, 0, 0, 2],
        dtype=np.int32,
    )
    with pytest.raises(MatrixSourceError, match="out-of-range chromosome ID"):
        matrix_source_from_slots(invalid_chromosome)

    invalid_dimensions = _peak_matrix_spec(
        _fragment_leaf_spec(
            tmp_path,
            backend="memory",
            packed=False,
            version=2,
        ),
        "insertions",
    )
    invalid_dimensions["slots"]["dim"] = (4, 3)
    with pytest.raises(MatrixSourceError, match="does not match derived shape"):
        matrix_source_from_slots(invalid_dimensions)

    invalid_compression = _fragment_leaf_spec(
        tmp_path,
        backend="directory",
        packed=False,
        version=2,
    )
    invalid_compression["slots"]["compressed"] = True
    with pytest.raises(MatrixSourceError, match="compressed slot.*disagrees"):
        matrix_source_from_slots(
            _peak_matrix_spec(invalid_compression, "insertions"), sidecar_root=tmp_path
        )


@pytest.mark.parametrize(
    "limits,match",
    [
        (SourceLimits(maxFeatures=4), "maxFeatures=4"),
        (SourceLimits(maxCells=2), "maxCells=2"),
        (SourceLimits(maxNnz=6), "maxNnz=6"),
        (SourceLimits(maxMetadataBytes=64), "maxMetadataBytes=64"),
        # Below four records of 128 bytes, the least block that decoding takes.
        (SourceLimits(maxBlockBytes=256), "maxBlockBytes=256"),
    ],
)
def test_fragment_sources_enforce_resource_limits_at_inspection(
    tmp_path: Path,
    limits: SourceLimits,
    match: str,
) -> None:
    with pytest.raises(ResourceLimitError, match=match):
        matrix_source_from_slots(
            _peak_matrix_spec(
                _fragment_leaf_spec(
                    tmp_path,
                    backend="memory",
                    packed=True,
                    version=2,
                ),
                "overlaps",
            ),
            limits=limits,
            sidecar_root=tmp_path,
        )


def test_fragment_output_enforces_nnz_limit(tmp_path: Path) -> None:
    source = matrix_source_from_slots(
        _peak_matrix_spec(
            _fragment_leaf_spec(
                tmp_path,
                backend="memory",
                packed=False,
                version=2,
            ),
            "overlaps",
        ),
        limits=SourceLimits(maxNnz=7),
        sidecar_root=tmp_path,
    )
    with pytest.raises(ResourceLimitError, match="maxNnz=7"):
        source.read_cells(0, 3)


def test_documented_fragment_wrappers_execute(tmp_path: Path) -> None:
    base = _fragment_leaf_spec(
        tmp_path,
        backend="memory",
        packed=False,
        version=2,
    )

    def wrap(class_name: str, **slots: Any):
        return fragment_source_from_slots(
            {
                "class": [class_name, "IterableFragments"],
                "slots": {"fragments": base, **slots},
            },
            sidecar_root=tmp_path,
        )

    shifted = wrap("ShiftFragments", shift_start=1, shift_end=2)
    first_original = next(
        fragment_source_from_slots(base, sidecar_root=tmp_path).iter_chromosome(0)
    )
    first_shifted = next(shifted.iter_chromosome(0))
    np.testing.assert_array_equal(first_shifted.starts, first_original.starts + 1)
    np.testing.assert_array_equal(first_shifted.ends, first_original.ends + 2)

    # The source holds chr1 fragments (cell, start, end) (0, 0, 10), (1, 5, 15),
    # (0, 10, 20), (2, 12, 18), (1, 20, 30) and chr2 (2, 1, 9), (0, 4, 12).
    # Both bounds are inclusive: only the length-10 fragments remain.
    length_selected = wrap("SelectLength", min_len=10, max_len=10)
    assert _fragment_records(length_selected) == [
        (0, 0, 0, 10),
        (0, 1, 5, 15),
        (0, 0, 10, 20),
        (0, 1, 20, 30),
    ]

    chromosome_by_name = wrap("ChrSelectName", chr_names=["chr2"])
    chromosome_by_index = wrap("ChrSelectIndex", chr_index_selection=[2])
    for selected in (chromosome_by_name, chromosome_by_index):
        assert selected.chromosomeNames == ("chr2",)
        assert _fragment_records(selected) == [(0, 2, 1, 9), (0, 0, 4, 12)]

    cells_by_name = wrap("CellSelectName", cell_names=["c3", "c1"])
    cells_by_index = wrap("CellSelectIndex", cell_index_selection=[3, 1])
    for selected in (cells_by_name, cells_by_index):
        assert selected.cellNames == ("c3", "c1")
        # c3 becomes cell 0, c1 cell 1, and c2's fragments are dropped.
        assert _fragment_records(selected) == [
            (0, 1, 0, 10),
            (0, 1, 10, 20),
            (0, 0, 12, 18),
            (1, 0, 1, 9),
            (1, 1, 4, 12),
        ]

    merged_cells = wrap(
        "CellMerge",
        group_ids=[0, 0, 1],
        group_names=["ab", "c"],
    )
    assert merged_cells.cellNames == ("ab", "c")
    assert [record[1] for record in _fragment_records(merged_cells)] == [
        0,
        0,
        0,
        1,
        0,
        1,
        0,
    ]

    renamed_chromosomes = wrap(
        "ChrRename",
        chr_names=["one", "two"],
    )
    renamed_cells = wrap(
        "CellRename",
        cell_names=["one", "two", "three"],
    )
    prefixed_cells = wrap("CellPrefix", prefix="sample_")
    assert renamed_chromosomes.chromosomeNames == ("one", "two")
    assert renamed_cells.cellNames == ("one", "two", "three")
    assert prefixed_cells.cellNames == ("sample_c1", "sample_c2", "sample_c3")

    selected_regions = wrap(
        "RegionSelect",
        chr_id=[0],
        start=[0],
        end=[10],
        chr_levels=["chr1", "chr2"],
        invert_selection=False,
    )
    # Only fragments overlapping [0, 10) on chr1 remain; chr2 has no region.
    assert _fragment_records(selected_regions) == [(0, 0, 0, 10), (0, 1, 5, 15)]

    merged = fragment_source_from_slots(
        {
            "class": ["MergeFragments", "IterableFragments"],
            "slots": {"fragments_list": [base, base]},
        },
        sidecar_root=tmp_path,
    )
    assert merged.chromosomeNames == ("chr1", "chr2")
    assert merged.cellNames == ("c1", "c2", "c3", "c1", "c2", "c3")
    # The second copy's cells are offset by three; fragments stay start-sorted.
    merged_records = _fragment_records(merged)
    assert sorted(merged_records) == sorted(
        _FRAGMENT_RECORDS
        + [
            (chromosome, cell + 3, start, end)
            for chromosome, cell, start, end in _FRAGMENT_RECORDS
        ]
    )
    for chromosome in (0, 1):
        starts = [record[2] for record in merged_records if record[0] == chromosome]
        assert starts == sorted(starts)


@pytest.mark.parametrize("class_name", ["FragmentsTsv", "IterableFragments"])
def test_unsupported_fragment_sources_are_typed_rejections(class_name: str) -> None:
    with pytest.raises(UnsupportedMatrixOperation) as error:
        fragment_source_from_slots(
            {
                "class": [class_name, "IterableFragments"],
                "slots": {},
            },
            object_path="assays/ATAC/counts@fragments",
        )
    assert error.value.objectPath == "assays/ATAC/counts@fragments"
    assert error.value.className == class_name
    assert error.value.operation == "fragment-source"


def test_an_unsupported_operation_without_a_reason_names_none() -> None:
    error = UnsupportedMatrixOperation("assays/RNA/counts", "scale", "DelayedMatrix")
    assert str(error) == (
        "Unsupported matrix operation at assays/RNA/counts: operation 'scale', "
        "class 'DelayedMatrix'"
    )
    assert error.reason is None


def test_fragment_wrappers_yield_only_blocks_that_hold_fragments() -> None:
    from scarf._readers._seurat.fragments import (
        CellMappedFragmentSource,
        MergedFragmentSource,
        ShiftedFragmentSource,
    )

    # chr2 holds no fragment; one fragment per block.
    fragments = _RecordFragments(
        [(0, 0, 1, 4), (0, 1, 2, 6), (0, 2, 5, 9)],
        ["chr1", "chr2"],
        ["a", "b", "c"],
        block_records=1,
    )
    shifted = ShiftedFragmentSource(fragments, 1, 2)
    assert list(shifted.iter_chromosome(1)) == []
    assert _fragment_records(shifted) == [(0, 0, 2, 6), (0, 1, 3, 8), (0, 2, 6, 11)]

    # Keeping a and c drops the block of b's fragment rather than yield it empty.
    selected = CellMappedFragmentSource(
        fragments, np.asarray([0, -1, 1], dtype=np.int64), ["a", "c"]
    )
    blocks = list(selected.iter_chromosome(0))
    assert [block.size for block in blocks] == [1, 1]
    assert _fragment_records(selected) == [(0, 0, 1, 4), (0, 1, 5, 9)]

    # The second source has no chr2, so chr2 merges the first source's alone.
    other = _RecordFragments([(0, 0, 3, 7)], ["chr1"], ["d"])
    with_chr2 = _RecordFragments([(1, 1, 2, 3)], ["chr1", "chr2"], ["e", "f"])
    merged = MergedFragmentSource([with_chr2, other])
    assert merged.chromosomeNames == ("chr1", "chr2")
    assert _fragment_records(merged) == [(0, 2, 3, 7), (1, 1, 2, 3)]


def test_untransposed_tile_contributions_place_each_fragment_in_its_tiles() -> None:
    # Tiles [0, 10) and [10, 20) of chr1. Each fragment inserts at its start
    # and end - 1: a in tile 0 alone, b in tiles 0 and 1, c in tile 1 alone.
    fragments = _RecordFragments(
        [(0, 0, 1, 4), (0, 1, 2, 15), (0, 2, 12, 18)], ["chr1"], ["a", "b", "c"]
    )
    source = _fragment_matrix(
        fragments,
        [(0, 0, 20, 10)],
        matrix_type="TileMatrix",
        mode="fragments",
        transpose=False,
    )
    assert isinstance(source, FragmentDerivedMatrixSource)
    # Untransposed, the tiles are the rows: tile 0 holds a and b, tile 1 b and c.
    assert list(source._contributions()) == [(0, 0, 1), (0, 1, 1), (1, 1, 1), (1, 2, 1)]
    np.testing.assert_array_equal(
        source.read_cells(0, 2).toarray(), [[1, 1, 0], [0, 1, 1]]
    )
    np.testing.assert_array_equal(source.read_cells(1, 2).toarray(), [[0, 1, 1]])


def test_rank_transform_matches_bpcells_zero_offset_and_ties() -> None:
    dense = DenseMatrixSource(
        np.array(
            [
                [0, -1, 2],
                [2, 0, 1],
                [2, 0, 0],
                [5, 3, 0],
            ],
            dtype=np.float64,
        )
    )
    ranked = RankMatrixSource(dense)
    np.testing.assert_array_equal(
        ranked.read_cells(0, 3),
        np.array(
            [
                [0, 1.5, 1.5, 3],
                [-1.5, 0, 0, 1.5],
                [2.5, 1.5, 0, 0],
            ],
            dtype=np.float64,
        ),
    )

    sparse = CscMatrixSource(
        np.array([2.0, -1.0, 2.0, 3.0]),
        np.array([1, 3, 2, 3]),
        np.array([0, 2, 4]),
        (4, 2),
    )
    sparse_ranked = RankMatrixSource(sparse)
    assert sparse_ranked.is_sparse
    np.testing.assert_array_equal(
        sparse_ranked.read_cells(0, 2).toarray(),
        np.array(
            [
                [0, 1.5, 0, -1.5],
                [0, 0, 1.5, 2.5],
            ],
            dtype=np.float64,
        ),
    )


def test_rank_transform_factory_and_nonlocal_axis_contract() -> None:
    source = DenseMatrixSource(np.eye(3))
    ranked = matrix_source_from_slots(
        {
            "class": "MatrixRankTransform",
            "matrix": source,
            "transpose": False,
            "dim": (3, 3),
        },
        object_path="assays/RNA/counts",
    )
    assert isinstance(ranked, RankMatrixSource)
    np.testing.assert_array_equal(ranked.read_cells(0, 3), np.eye(3) * 1.5)

    row_ranked = matrix_source_from_slots(
        {
            "class": "MatrixRankTransform",
            "matrix": source,
            "transpose": True,
        },
        object_path="assays/RNA/counts",
        limits=SourceLimits(tileCells=1),
    )
    np.testing.assert_array_equal(row_ranked.read_cells(1, 3), np.eye(3)[1:] * 1.5)


def test_row_rank_streams_dense_and_sparse_sources() -> None:
    dense = DenseMatrixSource(
        np.array(
            [
                [0, -1, 2],
                [2, 0, 1],
                [2, 0, 0],
                [5, 3, 0],
            ],
            dtype=np.float64,
        )
    )
    dense_ranked = RankMatrixSource(
        dense,
        axis="row",
        limits=SourceLimits(tileCells=1),
    )
    np.testing.assert_array_equal(
        dense_ranked.read_cells(1, 3),
        [[-1, 0, 0, 1], [1, 1, 0, 0]],
    )

    sparse = CscMatrixSource(
        np.array([2.0, -1.0, 2.0, 3.0]),
        np.array([1, 3, 2, 3]),
        np.array([0, 2, 4]),
        (4, 2),
    )
    sparse_ranked = RankMatrixSource(
        sparse,
        axis="row",
        limits=SourceLimits(tileCells=1),
    )
    np.testing.assert_array_equal(
        sparse_ranked.read_cells(0, 2).toarray(),
        [[0, 1, 0, 1], [0, 0, 1, 2]],
    )


def test_bpcells_parameterized_numeric_transforms_execute_through_factory() -> None:
    values = np.asarray([[1, 2, 3], [4, 5, 6]], dtype=np.float64)
    source = DenseMatrixSource(values)

    minimum = matrix_source_from_slots(
        {
            "class": ["TransformMinByRow", "TransformedMatrix"],
            "slots": {
                "matrix": source,
                "row_params": [[2, 5]],
                "dim": source.shape,
                "transpose": False,
            },
        }
    )
    np.testing.assert_array_equal(
        minimum.read_cells(0, 3),
        [[1, 4], [2, 5], [2, 5]],
    )
    column_minimum = matrix_source_from_slots(
        {
            "class": ["TransformMinByCol", "TransformedMatrix"],
            "slots": {
                "matrix": source,
                "col_params": [[2, 4, 10]],
                "dim": source.shape,
                "transpose": False,
            },
        }
    )
    np.testing.assert_array_equal(
        column_minimum.read_cells(0, 3),
        [[1, 2], [2, 4], [3, 6]],
    )

    active = np.ones((3, 2), dtype=bool)
    row_parameters = np.asarray([[2, 3], [1, 2]], dtype=np.float64)
    column_parameters = np.asarray(
        [[1, 10, 100], [0, 5, 10]],
        dtype=np.float64,
    )
    scaled = matrix_source_from_slots(
        {
            "class": ["TransformScaleShift", "TransformedMatrix"],
            "slots": {
                "matrix": source,
                "row_params": row_parameters,
                "col_params": column_parameters,
                "global_params": [0.5, -1],
                "active_transforms": active,
                "dim": source.shape,
                "transpose": False,
            },
        }
    )
    expected_scaled = values.T
    expected_scaled = (
        expected_scaled * row_parameters[0] * column_parameters[0, :, np.newaxis] * 0.5
        + row_parameters[1]
        + column_parameters[1, :, np.newaxis]
        - 1
    )
    np.testing.assert_array_equal(scaled.read_cells(0, 3), expected_scaled)

    theta_inverse = np.asarray([0.1, 0.2])
    gene_beta = np.asarray([0.5, 1.0])
    cell_reads = np.asarray([2.0, 3.0, 4.0])
    mu = cell_reads[:, np.newaxis] * gene_beta
    expected_pearson = (values.T - mu) / np.sqrt(mu + mu * mu * theta_inverse)
    for class_name in ("SCTransformPearson", "SCTransformPearsonSlow"):
        pearson = matrix_source_from_slots(
            {
                "class": [class_name, "TransformedMatrix"],
                "slots": {
                    "matrix": source,
                    "row_params": np.vstack([theta_inverse, gene_beta]),
                    "col_params": cell_reads[np.newaxis, :],
                    "global_params": [np.inf, -10, 10],
                    "dim": source.shape,
                    "transpose": False,
                },
            }
        )
        np.testing.assert_allclose(pearson.read_cells(0, 3), expected_pearson)
    for class_name in (
        "SCTransformPearsonTranspose",
        "SCTransformPearsonTransposeSlow",
    ):
        pearson = matrix_source_from_slots(
            {
                "class": [class_name, "TransformedMatrix"],
                "slots": {
                    "matrix": source,
                    "row_params": cell_reads[np.newaxis, :],
                    "col_params": np.vstack([theta_inverse, gene_beta]),
                    "global_params": [np.inf, -10, 10],
                    "dim": source.shape,
                    "transpose": True,
                },
            }
        )
        np.testing.assert_allclose(pearson.read_cells(0, 3), expected_pearson)

    feature_parameters = np.asarray([[1, 2], [3, 4]], dtype=np.float64)
    cell_parameters = np.asarray(
        [[1, 0, 2], [0, 1, 1]],
        dtype=np.float64,
    )
    residual = matrix_source_from_slots(
        {
            "class": ["TransformLinearResidual", "TransformedMatrix"],
            "slots": {
                "matrix": source,
                "row_params": feature_parameters,
                "col_params": cell_parameters,
                "dim": source.shape,
                "transpose": False,
            },
        }
    )
    np.testing.assert_array_equal(
        residual.read_cells(1, 3),
        values.T[1:3] - cell_parameters[:, 1:3].T @ feature_parameters,
    )

    rounded = matrix_source_from_slots(
        {
            "class": ["TransformRound", "TransformedMatrix"],
            "slots": {
                "matrix": DenseMatrixSource(np.asarray([[1.24, 1.26], [2.55, 2.54]])),
                "global_params": [1],
                "dim": (2, 2),
            },
        }
    )
    np.testing.assert_array_equal(
        rounded.read_cells(0, 2),
        [[1.2, 2.6], [1.3, 2.5]],
    )


def test_matrix_multiply_streams_output_cells_and_inner_tiles() -> None:
    left = DenseMatrixSource(
        np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32),
        row_names=("g1", "g2"),
        column_names=("k1", "k2", "k3"),
    )
    right = DenseMatrixSource(
        np.array([[7, 8], [9, 10], [11, 12]], dtype=np.float32),
        row_names=("k1", "k2", "k3"),
        column_names=("c1", "c2"),
    )
    source = MatrixMultiplySource(
        left,
        right=right,
        limits=SourceLimits(tileCells=2),
    )

    assert source.shape == (2, 2)
    assert source.row_names == ("g1", "g2")
    assert source.column_names == ("c1", "c2")
    np.testing.assert_array_equal(
        source.read_cells(0, 2),
        np.array([[58, 139], [64, 154]], dtype=np.float32),
    )
    np.testing.assert_array_equal(source.read_cells(1, 2), [[64, 154]])

    built = build_matrix_operation(
        {
            "operation": "multiply",
            "className": "MatrixMultiply",
            "right": right,
        },
        source=left,
    )
    assert isinstance(built, MatrixMultiplySource)
    np.testing.assert_array_equal(built.read_cells(0, 1), [[58, 139]])


def test_matrix_multiply_validates_contract_and_memory_limit() -> None:
    left = DenseMatrixSource(np.ones((3, 4), dtype=np.float64))
    right = DenseMatrixSource(np.ones((5, 2), dtype=np.float64))
    with pytest.raises(MatrixSourceError, match="inner dimensions"):
        MatrixMultiplySource(left, right=right)
    with pytest.raises(MatrixSourceError, match="requires a right operand"):
        MatrixMultiplySource(left)
    compatible_right = DenseMatrixSource(np.ones((4, 2), dtype=np.float64))
    assert MatrixMultiplySource(left, right=compatible_right, shape=(3, 2)).shape == (
        3,
        2,
    )
    with pytest.raises(
        MatrixSourceError,
        match=r"^matrix multiplication shape \(2, 3\) does not match inferred "
        r"shape \(3, 2\)$",
    ):
        MatrixMultiplySource(left, right=compatible_right, shape=(2, 3))

    compatible = DenseMatrixSource(np.ones((4, 2), dtype=np.float64))
    limited = MatrixMultiplySource(
        left,
        right=compatible,
        limits=SourceLimits(maxBlockBytes=64, tileCells=1),
    )
    with pytest.raises(ResourceLimitError, match="maxBlockBytes"):
        limited.read_cells(0, 2)


def test_bp128_reference_decode_crosses_blocks_and_supports_windows() -> None:
    values = np.asarray([(index * 17) % 257 for index in range(259)], dtype=np.uint32)
    data, indexes, offsets, _ = _encode_bp128(values, "plain")
    decoded = decode_bp128(
        data,
        indexes,
        values.size,
        index_offsets=offsets,
    )
    np.testing.assert_array_equal(decoded, values)
    np.testing.assert_array_equal(
        decode_bp128(
            data,
            indexes,
            values.size,
            index_offsets=offsets,
            start=121,
            stop=143,
        ),
        values[121:143],
    )

    positive = values + 1
    m1_data, m1_indexes, m1_offsets, _ = _encode_bp128(positive, "m1")
    np.testing.assert_array_equal(
        decode_bp128(
            m1_data,
            m1_indexes,
            positive.size,
            index_offsets=m1_offsets,
            transform="m1",
        ),
        positive,
    )

    d1_values = np.asarray(
        [100 + ((index * 13) % 31) for index in range(259)],
        dtype=np.uint32,
    )
    d1_data, d1_indexes, d1_offsets, starts = _encode_bp128(d1_values, "d1z")
    np.testing.assert_array_equal(
        decode_bp128(
            d1_data,
            d1_indexes,
            d1_values.size,
            index_offsets=d1_offsets,
            transform="d1z",
            starts=starts,
        ),
        d1_values,
    )


@pytest.mark.parametrize("bits", range(33))
def test_bp128_unpack_all_bit_widths(bits: int) -> None:
    from scarf._readers._seurat.bpcells import _unpack_bp128_block

    rng = np.random.default_rng(bits)
    values = rng.integers(0, 1 << bits, size=128, dtype=np.uint32)
    values[-1] = 0 if bits == 0 else (1 << bits) - 1
    np.testing.assert_array_equal(
        _unpack_bp128_block(_pack_bp128_block(values), bits), values
    )


@pytest.mark.parametrize("transform", ["plain", "m1", "d1", "d1z"])
def test_stored_bp128_batches_real_hdf5_reads(tmp_path, monkeypatch, transform):
    from scarf._readers._seurat.bpcells import _HDF5ArrayStore, _StoredBP128Array

    values = np.arange(128 * 40 + 17, dtype=np.uint32) + 1
    if transform == "d1z":
        values = values % 31 + 1
    data, indexes, offsets, starts = _encode_bp128(values, transform)
    path = tmp_path / "packed.h5"
    with h5py.File(path, "w") as handle:
        group = handle.create_group("matrix")
        group.attrs["version"] = "packed-uint-matrix-v2"
        for name, array in (
            ("data", data),
            ("idx", indexes),
            ("idx_offsets", offsets),
            ("starts", starts),
        ):
            group.create_dataset(f"value_{name}", data=array)
    limits = SourceLimits(compressedChunkNnz=128 * 16)
    store = _HDF5ArrayStore(path, "matrix", limits)
    reader = _StoredBP128Array(
        store, "value", values.size, transform, require_offsets=True, limits=limits
    )
    opened = []
    original = h5py.File

    def track_open(*args, **kwargs):
        opened.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(h5py, "File", track_open)
    np.testing.assert_array_equal(reader.read(7, values.size - 3), values[7:-3])
    assert len(opened) <= 18
    for offset, message in (
        (int(indexes[2]) + 4, "idx decreases"),
        (1, "invalid word count"),
    ):
        with h5py.File(path, "r+") as handle:
            handle["matrix/value_idx"][1] = offset
        with pytest.raises(MatrixSourceError, match=message):
            reader.read(0, 256)


def test_fragment_conversion_does_not_rescan_for_each_window(tmp_path, monkeypatch):
    source = matrix_source_from_slots(
        _peak_matrix_spec(
            _fragment_leaf_spec(tmp_path, backend="memory", packed=False, version=2),
            "overlaps",
        ),
        sidecar_root=tmp_path,
    )
    underlying = source
    while not isinstance(underlying, FragmentDerivedMatrixSource):
        underlying = underlying.source
    original = underlying._contributions
    scans = []

    def count_scan():
        scans.append("scan")
        yield from original()

    monkeypatch.setattr(underlying, "_contributions", count_scan)
    source.estimate_read_memory(0, 1)
    assert scans == []
    assert underlying._rowStore is None
    pieces = [source.read_cells(i, i + 1).toarray() for i in range(3)]
    np.testing.assert_array_equal(np.vstack(pieces), source.read_cells(0, 3).toarray())
    # The row store places each fragment's counts as it reads them once.
    assert scans == ["scan"]


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("subassignment", [False, True])
def test_transpose_streams_source_a_constant_number_of_times(sparse, subassignment):
    from scarf._readers._seurat.sources import release_temporary_storage

    values = (np.arange(12 * 40).reshape(12, 40) % 7).astype(np.uint16)
    reads = []

    class Dense(DenseMatrixSource):
        def read_cells(self, start, stop):
            reads.append((start, stop))
            return super().read_cells(start, stop)

    class Sparse(CscMatrixSource):
        def read_cells(self, start, stop):
            reads.append((start, stop))
            return super().read_cells(start, stop)

    if sparse:
        matrix = csc_matrix(values)
        upstream = Sparse(matrix.data, matrix.indices, matrix.indptr, matrix.shape)
    else:
        upstream = Dense(values)
    source = TransposeMatrixSource(upstream, tile_cells=7)
    source.estimate_read_memory(0, 1)
    assert reads == []
    assert source._rowStore is None
    assert source._transposeDirectory is None
    pieces = []
    for start in range(0, 12, 3):
        block = source.read_cells(start, start + 3)
        pieces.append(block.toarray() if sparse else block)
    np.testing.assert_array_equal(np.vstack(pieces), values)
    # Both transposes read each tile of source cells once.
    assert len(reads) == 6
    directory = Path(
        source._rowStore._directory.name if sparse else source._transposeDirectory.name
    )
    assert directory.exists()
    owner = (
        DelayedSubassignmentMatrixSource(
            DenseMatrixSource(np.zeros(source.shape, dtype=source.dtype)),
            [
                Subassignment(
                    np.arange(source.n_features), np.arange(source.n_cells), source
                )
            ],
        )
        if subassignment
        else source
    )
    release_temporary_storage(owner)
    assert not directory.exists()


@pytest.mark.parametrize("backend", ["hdf5", "bpcells"])
def test_sparse_memory_estimate_does_not_convert(tmp_path, backend):
    from scarf._readers._seurat.sources import release_temporary_storage

    values = np.arange(12 * 40, dtype=np.uint32).reshape(12, 40) % 7
    path = tmp_path / "counts.h5"
    if backend == "hdf5":
        with h5py.File(path, "w") as handle:
            _write_h5_sparse_group(handle, "X", values, "csr")
        source = HDF5CompressedMatrixSource(
            path,
            "X",
            physical_shape=values.shape,
            physical_layout="csr",
            physical_order="feature_by_cell",
        )
    else:
        payload = _bpcells_payload(values, packed=True, version=2, storage_order="row")
        _write_bpcells_hdf5(path, payload, version=2)
        source = BPCellsHDF5MatrixSource(path, group="matrix")
    estimate = source.estimate_read_memory(0, 1)
    assert source._rowStore is None
    np.testing.assert_array_equal(source.read_cells(0, 1).toarray(), values[:, :1].T)
    assert source.estimate_read_memory(0, 1).blockBytes < estimate.blockBytes
    release_temporary_storage(source)


def test_dense_transpose_preparation_refuses_a_small_budget_and_releases_its_tiles(
    tmp_path,
):
    from scarf._readers._seurat.sources import (
        prepare_matrix_sources,
        release_temporary_storage,
    )

    path = tmp_path / "counts.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset(
            "X", shape=(2048, 2048), dtype="float32", chunks=(256, 256), fillvalue=1
        )
    source = TransposeMatrixSource(HDF5DenseMatrixSource(path, "X"))
    source._tempDir = tmp_path
    estimate = source.estimate_read_memory(0, 1)
    assert source._transposeDirectory is None
    with pytest.raises(MemoryError, match="preparation exceeds mem_budget"):
        prepare_matrix_sources(source, max_bytes=4096)
    assert source._transposeDirectory is None
    result = source.read_cells(0, 1)
    np.testing.assert_array_equal(result, np.ones((1, 2048), dtype=np.float32))
    assert source.estimate_read_memory(0, 1).blockBytes < estimate.blockBytes
    directory = Path(source._transposeDirectory.name)
    assert directory.is_relative_to(tmp_path)
    release_temporary_storage(source)
    assert not directory.exists()


def test_dense_transpose_does_not_reserve_sparse_row_pointers(tmp_path):
    from scarf._readers._seurat.sources import release_temporary_storage

    path = tmp_path / "counts.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("X", shape=(1, 40), dtype="float32", fillvalue=1)
    source = TransposeMatrixSource(
        HDF5DenseMatrixSource(path, "X"), limits=SourceLimits(maxBlockBytes=1024)
    )
    try:
        assert source.estimate_read_memory(0, 1).blockBytes <= 1024
        np.testing.assert_array_equal(source.read_cells(0, 1), [[1]])
    finally:
        release_temporary_storage(source)


def test_dense_transpose_cleans_up_after_insufficient_disk_space(tmp_path, monkeypatch):
    from types import SimpleNamespace

    path = tmp_path / "counts.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("X", data=np.arange(12).reshape(3, 4))
    source = TransposeMatrixSource(HDF5DenseMatrixSource(path, "X"))
    source._tempDir = tmp_path
    monkeypatch.setattr("shutil.disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises(OSError, match="Dense transpose needs"):
        source.read_cells(0, 1)
    assert source._transposeDirectory is None
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    ("limits", "message"),
    [
        (SourceLimits(maxMetadataBytes=16), "row pointers exceed maxMetadataBytes"),
        (SourceLimits(maxNnz=1), "exceeds maxNnz"),
    ],
)
def test_sparse_transpose_enforces_conversion_limits_and_cleans_up(
    tmp_path, limits, message
):
    matrix = csc_matrix(np.ones((2, 3), dtype=np.uint16))
    source = TransposeMatrixSource(
        CscMatrixSource(matrix.data, matrix.indices, matrix.indptr, matrix.shape),
        limits=limits,
    )
    source._tempDir = tmp_path
    with pytest.raises(ResourceLimitError, match=message):
        source.read_cells(0, 1)
    assert source._rowStore is None
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("shape", [(0, 3), (3, 0)])
def test_dense_transpose_with_empty_axes_does_not_create_temporary_storage(
    tmp_path, shape
):
    from scarf._readers._seurat.sources import prepare_matrix_sources

    values = np.empty(shape, dtype=np.float32)
    source = TransposeMatrixSource(DenseMatrixSource(values))
    source._tempDir = tmp_path
    prepare_matrix_sources(source)
    np.testing.assert_array_equal(source.read_cells(0, source.n_cells), values)
    assert source._transposeDirectory is None
    assert list(tmp_path.iterdir()) == []


def test_source_preparation_restores_limits_when_resident_data_exhausts_budget():
    from scarf._readers._seurat.sources import prepare_matrix_sources

    source = DenseMatrixSource(np.ones((3, 4), dtype=np.float64))
    limits = source._limits
    with pytest.raises(MemoryError, match="preparation exceeds mem_budget"):
        prepare_matrix_sources(source, max_bytes=source.resident_bytes)
    assert source._limits is limits
    np.testing.assert_array_equal(source.read_cells(0, 4), np.ones((4, 3)))


def test_source_preparation_names_the_budget_of_a_row_that_its_limit_refuses(
    tmp_path,
):
    from scarf._readers._seurat.sources import (
        prepare_matrix_sources,
        release_temporary_storage,
    )

    # Two features of 50 cells: each cell of the transpose holds 50 values,
    # which its row conversion holds at once.
    matrix = csc_matrix(np.arange(1, 101, dtype=np.uint16).reshape(2, 50))

    def source() -> TransposeMatrixSource:
        transposed = TransposeMatrixSource(
            CscMatrixSource(matrix.data, matrix.indices, matrix.indptr, matrix.shape)
        )
        transposed._tempDir = tmp_path
        return transposed

    def refusal(max_bytes: int) -> MemoryBudgetError:
        refused = source()
        limits = refused._limits
        with pytest.raises(MemoryBudgetError) as raised:
            prepare_matrix_sources(refused, max_bytes=max_bytes)
        assert refused._rowStore is None
        assert refused._limits is limits
        assert list(tmp_path.iterdir()) == []
        return raised.value

    # The budget leaves room to prepare one cell, but the block limit it sets
    # refuses a row; the refusal names the whole budget that passes it.
    budget = source().resident_bytes + 2000
    refused = refusal(budget)
    assert refused.item == "one row of the Seurat row conversion"
    assert refused.budget_bytes == budget
    assert refused.needed_bytes > budget
    assert str(refused).startswith(
        "One row of the Seurat row conversion exceeds its memory"
    )
    assert f"It needs at least {refused.needed_bytes} bytes." in str(refused)

    prepared = source()
    try:
        prepare_matrix_sources(prepared, max_bytes=refused.needed_bytes)
        assert prepared._rowStore is not None
        np.testing.assert_array_equal(
            prepared.read_cells(0, 2).toarray(), matrix.toarray()
        )
    finally:
        release_temporary_storage(prepared)
    assert list(tmp_path.iterdir()) == []


def test_source_preparation_names_a_budget_beside_the_row_pointers_of_sources_converted_before(
    tmp_path,
):
    from scarf._readers._seurat.sources import (
        prepare_matrix_sources,
        release_temporary_storage,
    )

    # Two sparse transposes of 3 features of 2,000 cells bound as six cells
    # of 2,000 features: each converts its cells, and the second converts
    # beside the first's row pointers, 8 bytes a cell and one.
    matrix = csc_matrix(np.arange(6_000, dtype=np.float32).reshape(3, 2_000) % 4)

    def bound() -> CellBindMatrixSource:
        parts = []
        for _ in range(2):
            part = TransposeMatrixSource(
                CscMatrixSource(
                    matrix.data, matrix.indices, matrix.indptr, matrix.shape
                )
            )
            part._tempDir = tmp_path
            parts.append(part)
        return CellBindMatrixSource(parts)

    def at_budget(budget: int) -> None:
        source = bound()
        try:
            prepare_matrix_sources(source, max_bytes=budget)
            assert all(part._rowStore is not None for part in source.sources)
        finally:
            release_temporary_storage(source)

    # The first refusal gives a budget at which both convert: the check of
    # one cell of each counts the pointers that the first keeps for the
    # second, as the second's own check before it converts does. Preparing
    # runs within what an import leaves, which restates the refusal in terms
    # of its whole budget, so it names no budget of its own.
    budget = bound().resident_bytes + 1
    with pytest.raises(MemoryBudgetError) as refused:
        at_budget(budget)
    refusal = refused.value
    assert refusal.budget_bytes == budget
    assert refusal.needed_bytes > budget
    assert refusal.item == "preparing one cell of a Seurat source"
    assert refusal.setting is None
    assert str(refusal) == refusal.args[0]
    # A quarter more than the need is the budget that a refusal names before
    # it rounds it up to a whole MiB.
    at_budget(refusal.needed_bytes + refusal.needed_bytes // 4)
    assert list(tmp_path.iterdir()) == []


def test_shared_sparse_transpose_prepares_and_releases_one_row_store(tmp_path):
    from scarf._readers._seurat.sources import (
        prepare_matrix_sources,
        release_temporary_storage,
    )

    values = np.arange(12, dtype=np.uint32).reshape(3, 4)
    matrix = csc_matrix(values)
    transposed = TransposeMatrixSource(
        CscMatrixSource(matrix.data, matrix.indices, matrix.indptr, matrix.shape)
    )
    transposed._tempDir = tmp_path
    source = CellBindMatrixSource([transposed, transposed])
    try:
        prepare_matrix_sources(source)
        assert transposed._rowStore is not None
        assert len(list(tmp_path.iterdir())) == 1
        np.testing.assert_array_equal(
            source.read_cells(0, source.n_cells).toarray(), np.vstack((values, values))
        )
    finally:
        release_temporary_storage(source)
    assert transposed._rowStore is None
    assert list(tmp_path.iterdir()) == []


def test_dense_transpose_preserves_flat_column_major_values():
    values = np.arange(12, dtype=np.float64).reshape(3, 4)
    source = TransposeMatrixSource(
        DenseMatrixSource(values.ravel(order="F"), shape=values.shape)
    )
    np.testing.assert_array_equal(source.read_cells(1, 3), values[1:3])
    assert source._transposeDirectory is None


def test_dense_transpose_rejects_budget_smaller_than_one_source_column(tmp_path):
    path = tmp_path / "counts.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("X", data=np.ones((3, 4), dtype=np.uint16))
    source = TransposeMatrixSource(
        HDF5DenseMatrixSource(path, "X"), limits=SourceLimits(maxBlockBytes=1)
    )
    source._tempDir = tmp_path
    with pytest.raises(ResourceLimitError, match="Transpose source tile exceeds"):
        source.read_cells(0, 1)
    assert source._transposeDirectory is None
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("sparse", [False, True])
def test_source_preparation_fits_a_smaller_import_budget(tmp_path, sparse):
    from scarf._readers._seurat.sources import (
        prepare_matrix_sources,
        release_temporary_storage,
    )

    values = np.arange(512 * 512, dtype=np.float32).reshape(512, 512) % 7 + 1
    path = tmp_path / "counts.h5"
    with h5py.File(path, "w") as handle:
        if sparse:
            _write_h5_sparse_group(handle, "X", values, "csr")
        else:
            handle.create_dataset("X", data=values)
    source = (
        HDF5CompressedMatrixSource(
            path,
            "X",
            physical_shape=values.shape,
            physical_layout="csr",
            physical_order="feature_by_cell",
        )
        if sparse
        else TransposeMatrixSource(HDF5DenseMatrixSource(path, "X"))
    )
    budget = 2 * 1024 * 1024
    limits = source._limits
    assert source.estimate_read_memory(0, 1).blockBytes > budget
    try:
        prepare_matrix_sources(source, max_bytes=budget)
        assert source._limits is limits
        for start in range(0, source.n_cells, 64):
            stop = min(source.n_cells, start + 64)
            block = source.read_cells(start, stop)
            np.testing.assert_array_equal(
                block.toarray() if sparse else block, values[:, start:stop].T
            )
    finally:
        release_temporary_storage(source)


def _feature_major_sources(tmp_path: Path, values: NDArray[Any]) -> dict[str, Any]:
    """Sources of ``values`` that convert to cell rows: dense and sparse transposes, and a sparse group compressed by feature."""
    path = tmp_path / "counts.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("dense", data=values)
        _write_h5_sparse_group(handle, "sparse", values, "csr")
    matrix = csc_matrix(values)
    return {
        "dense": lambda **options: TransposeMatrixSource(
            HDF5DenseMatrixSource(path, "dense"), **options
        ),
        "sparse transpose": lambda **options: TransposeMatrixSource(
            CscMatrixSource(matrix.data, matrix.indices, matrix.indptr, matrix.shape),
            **options,
        ),
        "sparse": lambda **options: HDF5CompressedMatrixSource(
            path,
            "sparse",
            physical_shape=values.shape,
            physical_layout="csr",
            physical_order="feature_by_cell",
            **options,
        ),
    }


@pytest.mark.parametrize(
    ("kind", "block_bytes", "words"),
    [
        ("dense", 1_000, "Transpose source tile exceeds maxBlockBytes"),
        (
            "sparse",
            5_000,
            "One row of the Seurat row conversion exceeds its memory limit; "
            "maxBlockBytes={}",
        ),
    ],
)
def test_a_block_limit_of_the_source_limits_refuses_as_that_limit(
    tmp_path, kind, block_bytes, words
):
    from scarf._readers._seurat.sources import (
        prepare_matrix_sources,
        release_temporary_storage,
    )

    values = np.arange(40 * 30, dtype=np.float64).reshape(40, 30) % 5 + 1
    make = _feature_major_sources(tmp_path, values)[kind]

    def limit_error(
        block_bytes: int, max_bytes: int | None, applied: int
    ) -> ResourceLimitError:
        source = make(limits=SourceLimits(maxBlockBytes=block_bytes))
        try:
            with pytest.raises(ResourceLimitError) as raised:
                prepare_matrix_sources(source, max_bytes=max_bytes)
        finally:
            release_temporary_storage(source)
        assert not isinstance(raised.value, MemoryError), raised.value
        # The limit's own words, without bytes of another limit's terms.
        assert str(raised.value) == words.format(applied), raised.value
        return raised.value

    # A limit that the source's limits set refuses as that limit, without a
    # budget or with one that leaves more.
    limit_error(block_bytes, None, block_bytes)
    cause = limit_error(block_bytes, 1_000_000, block_bytes).__cause__
    assert isinstance(cause, MemoryBudgetError)
    limit = cause.needed_bytes
    # Its cause names the block limit that passes, the source's own setting,
    # rather than mem_budget, which did not set it.
    assert (cause.budget_bytes, cause.setting) == (block_bytes, "maxBlockBytes")
    assert re.search(r"\. Raise maxBlockBytes to at least \d+ MiB\.$", str(cause))
    assert "mem_budget" not in str(cause)
    # A budget that sets the limit below the source's one still refuses as a
    # limit when the block that passes it would pass the source's one.
    resident = make().resident_bytes
    limit_error(limit - 1, resident + limit - 2, limit - 2)


@pytest.mark.parametrize("backend", ["directory", "hdf5"])
@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("datatype", ["uint", "float", "double"])
@pytest.mark.parametrize("storage_order", ["col", "row"])
def test_bpcells_all_documented_matrix_leaves(
    tmp_path: Path,
    backend: str,
    version: int,
    packed: bool,
    datatype: str,
    storage_order: str,
) -> None:
    base = np.asarray(
        [[1, 0, 2, 0], [3, 4, 0, 5], [0, 6, 7, 8]],
        dtype={
            "uint": np.uint32,
            "float": np.float32,
            "double": np.float64,
        }[datatype],
    )
    if datatype != "uint":
        base = base / 2
    payload = _bpcells_payload(
        base,
        packed=packed,
        version=version,
        storage_order=storage_order,
    )
    source: MatrixSource
    if backend == "directory":
        path = tmp_path / "matrix"
        _write_bpcells_directory(path, payload, version=version)
        source = BPCellsDirectoryMatrixSource(path)
    else:
        path = tmp_path / "matrix.h5"
        _write_bpcells_hdf5(path, payload, version=version)
        source = BPCellsHDF5MatrixSource(path, group="matrix")

    assert source.shape == base.shape
    assert source.storageOrder == storage_order
    assert source.row_names == ("f0", "f1", "f2")
    assert source.column_names == ("c0", "c1", "c2", "c3")
    np.testing.assert_array_equal(source.read_cells(0, 4).toarray(), base.T)
    np.testing.assert_array_equal(source.read_cells(1, 3).toarray(), base[:, 1:3].T)


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("datatype", ["uint", "float", "double"])
@pytest.mark.parametrize("storage_order", ["col", "row"])
def test_bpcells_in_r_memory_leaves_execute_through_factory(
    version: int,
    packed: bool,
    datatype: str,
    storage_order: str,
) -> None:
    expected = np.asarray(
        [[1, 0, 2, 0], [3, 4, 0, 5], [0, 6, 7, 8]],
        dtype={
            "uint": np.uint32,
            "float": np.float32,
            "double": np.float64,
        }[datatype],
    )
    if datatype != "uint":
        expected = expected / 2
    payload = _bpcells_payload(
        expected,
        packed=packed,
        version=version,
        storage_order=storage_order,
    )
    source = matrix_source_from_slots(
        _memory_matrix_spec(
            payload,
            packed=packed,
            datatype=datatype,
            version=version,
        )
    )
    np.testing.assert_array_equal(source.read_cells(0, 4).toarray(), expected.T)


def test_bpcells_directory_validates_numeric_header(tmp_path: Path) -> None:
    directory = tmp_path / "broken"
    directory.mkdir()
    (directory / "version").write_text(
        "unpacked-uint-matrix-v1\n", encoding="utf-8", newline="\n"
    )
    (directory / "shape").write_bytes(b"NOTATYPE" + b"\x00" * 8)
    with pytest.raises(MatrixSourceError, match="unknown 8-byte header"):
        BPCellsDirectoryMatrixSource(directory)


def test_sidecar_sources_enforce_shape_and_nnz_limits(tmp_path: Path) -> None:
    values = np.asarray([[1, 2], [3, 4]], dtype=np.uint32)
    payload = _bpcells_payload(
        values,
        packed=False,
        version=2,
        storage_order="col",
    )
    directory = tmp_path / "limited-matrix"
    _write_bpcells_directory(directory, payload, version=2)
    with pytest.raises(ResourceLimitError, match="maxNnz=2"):
        BPCellsDirectoryMatrixSource(
            directory,
            limits=SourceLimits(maxNnz=2),
        )

    path = tmp_path / "limited-dense.h5"
    with h5py.File(path, mode="w") as handle:
        handle.create_dataset("counts", data=values.T)
    with pytest.raises(ResourceLimitError, match="maxFeatures=1"):
        HDF5DenseMatrixSource(
            path,
            "counts",
            limits=SourceLimits(maxFeatures=1),
        )

    metadata_path = tmp_path / "limited-metadata.h5"
    with h5py.File(metadata_path, mode="w") as handle:
        handle.attrs["large"] = "x" * 100
    with pytest.raises(ResourceLimitError, match="maxMetadataBytes=32"):
        validate_hdf5_file(
            metadata_path,
            limits=SourceLimits(maxMetadataBytes=32),
        )


def test_hdf5array_dense_orientation_and_metadata(tmp_path: Path) -> None:
    feature_by_cell = np.asarray([[1, 2, 3], [4, 5, 6]], dtype=np.int16)
    path = tmp_path / "dense.h5"
    with h5py.File(path, mode="w") as handle:
        handle.create_dataset("counts", data=feature_by_cell.T)
    source = HDF5DenseMatrixSource(
        path,
        "counts",
        row_names=["f1", "f2"],
        column_names=["c1", "c2", "c3"],
    )
    assert source.shape == (2, 3)
    assert source.row_names == ("f1", "f2")
    np.testing.assert_array_equal(source.read_cells(1, 3), [[2, 5], [3, 6]])


def test_hdf5_sources_reject_missing_nodes_and_nonnumeric_data(
    tmp_path: Path,
) -> None:
    path = tmp_path / "missing-structure.h5"
    with h5py.File(path, mode="w") as handle:
        counts = handle.create_group("counts")
        counts.attrs["shape"] = np.asarray([2, 2], dtype=np.int64)
        counts.attrs["encoding-type"] = "csr_matrix"
        handle.create_group("matrix")
        handle.create_dataset("labels", data=np.asarray([["a"]], dtype="S1"))

    with pytest.raises(MatrixSourceError, match="'/counts' is not a dataset"):
        HDF5DenseMatrixSource(path, "counts")
    with pytest.raises(MatrixSourceError, match="/counts/data is missing"):
        H5SparseMatrixSource(path, "counts")
    with pytest.raises(MatrixSourceError, match="H5AD matrix path '/X' is missing"):
        H5ADMatrixSource(path)
    with pytest.raises(MatrixSourceError, match="has no shape dataset"):
        TenXMatrixSource(path)
    with pytest.raises(TypeError, match="nonnumeric dtype"):
        HDF5DenseMatrixSource(path, "labels")


def test_reshaped_hdf5array_and_facade_execute_through_factory(
    tmp_path: Path,
) -> None:
    path = tmp_path / "reshaped.h5"
    physical = np.arange(12, dtype=np.int16).reshape(2, 3, 2)
    with h5py.File(path, mode="w") as handle:
        handle.create_dataset("counts", data=physical)

    seed = {
        "class": "ReshapedHDF5ArraySeed",
        "slots": {
            "filepath": path.name,
            "name": "counts",
            "reshaped_dim": [3, 4],
        },
    }
    source = matrix_source_from_slots(seed, sidecar_root=tmp_path)
    np.testing.assert_array_equal(
        source.read_cells(1, 3),
        physical.reshape(-1)[3:9].reshape(2, 3),
    )

    facade = matrix_source_from_slots(
        {
            "class": ["HDF5Matrix", "DelayedMatrix", "DelayedArray"],
            "slots": {
                "seed": seed,
                "dim": [3, 4],
            },
        },
        sidecar_root=tmp_path,
    )
    np.testing.assert_array_equal(
        facade.read_cells(0, 4),
        physical.reshape(-1).reshape(4, 3),
    )


@pytest.mark.parametrize("layout", ["csr", "csc"])
def test_h5_sparse_matrix_physical_transpose(
    layout: str,
    tmp_path: Path,
) -> None:
    logical = np.asarray([[1, 0, 2], [0, 3, 4]], dtype=np.float32)
    physical = logical.T
    path = tmp_path / f"sparse-{layout}.h5"
    with h5py.File(path, mode="w") as handle:
        _write_h5_sparse_group(handle, "counts", physical, layout)
    source = H5SparseMatrixSource(path, "counts")
    assert source.shape == logical.shape
    np.testing.assert_array_equal(source.read_cells(0, 3).toarray(), logical.T)


@pytest.mark.parametrize("layout", ["dense", "csr", "csc"])
def test_h5ad_dense_and_sparse_sources(layout: str, tmp_path: Path) -> None:
    logical = np.asarray([[1, 0, 2], [0, 3, 4]], dtype=np.float64)
    physical = logical.T
    path = tmp_path / f"matrix-{layout}.h5ad"
    with h5py.File(path, mode="w") as handle:
        if layout == "dense":
            handle.create_dataset("X", data=physical)
        else:
            _write_h5_sparse_group(handle, "X", physical, layout)
        _write_axis_names(handle, ["f1", "f2"], ["c1", "c2", "c3"])
    source = H5ADMatrixSource(path)
    assert source.row_names == ("f1", "f2")
    assert source.column_names == ("c1", "c2", "c3")
    np.testing.assert_array_equal(
        source.read_cells(0, 3).toarray()
        if source.is_sparse
        else source.read_cells(0, 3),
        logical.T,
    )


def test_h5ad_source_requires_an_encoding_and_a_recorded_index(
    tmp_path: Path,
) -> None:
    logical = np.asarray([[1, 0, 2], [0, 3, 4]], dtype=np.float64)
    unencoded = tmp_path / "unencoded.h5ad"
    with h5py.File(unencoded, mode="w") as handle:
        group = _write_h5_sparse_group(handle, "X", logical.T, "csr")
        del group.attrs["encoding-type"]
        _write_axis_names(handle, ["f1", "f2"], ["c1", "c2", "c3"])
    with pytest.raises(MatrixSourceError, match="has no CSR/CSC encoding"):
        H5ADMatrixSource(unencoded)

    unnamed = tmp_path / "unnamed.h5ad"
    with h5py.File(unnamed, mode="w") as handle:
        _write_h5_sparse_group(handle, "X", logical.T, "csc")
        _write_axis_names(handle, ["f1", "f2"], ["c1", "c2", "c3"])
        del handle["obs"].attrs["_index"]
        del handle["var"].attrs["_index"]
    source = H5ADMatrixSource(unnamed)
    assert source.row_names is None
    assert source.column_names is None
    np.testing.assert_array_equal(source.read_cells(0, 3).toarray(), logical.T)


def test_tenx_source_orientation_and_names(tmp_path: Path) -> None:
    logical = np.asarray([[1, 0, 2], [0, 3, 4]], dtype=np.uint32)
    matrix = csc_matrix(logical)
    path = tmp_path / "tenx.h5"
    with h5py.File(path, mode="w") as handle:
        group = handle.create_group("matrix")
        group.create_dataset("shape", data=np.asarray(logical.shape, dtype=np.uint64))
        group.create_dataset("data", data=matrix.data)
        group.create_dataset("indices", data=matrix.indices.astype(np.int64))
        group.create_dataset("indptr", data=matrix.indptr.astype(np.int64))
        group.create_dataset("barcodes", data=np.asarray(["c1", "c2", "c3"], dtype="S"))
        features = group.create_group("features")
        features.create_dataset("name", data=np.asarray(["f1", "f2"], dtype="S"))
    source = TenXMatrixSource(path)
    np.testing.assert_array_equal(source.read_cells(0, 3).toarray(), logical.T)
    assert source.row_names == ("f1", "f2")
    assert source.column_names == ("c1", "c2", "c3")
    for slots in (
        {"class": "TENxMatrixSeed", "filepath": path.name, "group": "matrix"},
        {"class": "10xMatrixH5", "path": path.name},
    ):
        seeded = matrix_source_from_slots(slots, sidecar_root=tmp_path)
        assert seeded.row_names == ("f1", "f2")
        np.testing.assert_array_equal(seeded.read_cells(1, 3).toarray(), logical.T[1:])

    grouped_shape = tmp_path / "grouped-shape.h5"
    with h5py.File(grouped_shape, mode="w") as handle:
        handle.create_group("matrix").create_group("shape")
    with pytest.raises(MatrixSourceError, match="^10x shape path must be a dataset$"):
        TenXMatrixSource(grouped_shape)


def test_sidecar_path_resolution_anchors_remaps_and_contains(
    tmp_path: Path,
) -> None:
    relative = tmp_path / "sidecar.h5"
    relative.write_bytes(b"h5")
    resolver = SidecarPathResolver(tmp_path)
    assert resolver.resolve("sidecar.h5", expect="file") == relative.resolve()

    outside = tmp_path.parent / "outside-sidecar.h5"
    outside.write_bytes(b"h5")
    with pytest.raises(UnsafeSidecarError, match="escapes allowed root"):
        resolver.resolve("../outside-sidecar.h5")
    with pytest.raises(UnsafeSidecarError, match="escapes allowed root"):
        resolver.resolve(r"..\outside-sidecar.h5")
    with pytest.raises(UnsafeSidecarError, match="no explicit prefix remap"):
        resolver.resolve(outside)

    remapped_root = tmp_path / "remapped"
    remapped_root.mkdir()
    remapped = remapped_root / "counts.h5"
    remapped.write_bytes(b"h5")
    remapping = SidecarPathResolver(
        tmp_path,
        absolute_prefix_remaps={"/original/data": remapped_root},
    )
    assert remapping.resolve("/original/data/counts.h5") == remapped.resolve()

    windows_remapping = SidecarPathResolver(
        tmp_path,
        absolute_prefix_remaps={r"C:\original\data": remapped_root},
    )
    assert (
        windows_remapping.resolve(r"C:\original\data\counts.h5") == remapped.resolve()
    )


def test_absolute_paths_take_the_remap_whose_prefix_holds_them(tmp_path: Path) -> None:
    nested_root = tmp_path / "nested"
    other_root = tmp_path / "other"
    for root in (nested_root, other_root):
        root.mkdir()
        (root / "counts.h5").write_bytes(b"h5")
    resolver = SidecarPathResolver(
        tmp_path,
        absolute_prefix_remaps={
            "/original/data/nested": nested_root,
            "/other": other_root,
        },
    )
    # The longer prefix is tried first and does not hold '/other/counts.h5'.
    assert resolver.resolve("/other/counts.h5") == (other_root / "counts.h5").resolve()
    assert (
        resolver.resolve("/original/data/nested/counts.h5")
        == (nested_root / "counts.h5").resolve()
    )
    with pytest.raises(UnsafeSidecarError, match="no explicit prefix remap"):
        resolver.resolve("/original/data/counts.h5")


def test_path_resolution_rejects_symlink_escape(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside-target.h5"
    outside.write_bytes(b"h5")
    link = tmp_path / "linked.h5"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are not available")
    with pytest.raises(UnsafeSidecarError, match="escapes allowed root"):
        SidecarPathResolver(tmp_path).resolve("linked.h5")


def test_path_resolution_rejects_nul_and_invalid_absolute_remaps(
    tmp_path: Path,
) -> None:

    with pytest.raises(UnsafeSidecarError, match="NUL character"):
        SidecarPathResolver(tmp_path).resolve("bad\x00name.h5")
    with pytest.raises(
        ValueError, match="absolute path remaps require absolute prefixes"
    ):
        SidecarPathResolver(
            tmp_path,
            absolute_prefix_remaps={"relative/prefix": tmp_path / "dest"},
        )
    with pytest.raises(
        ValueError, match="absolute path remaps require absolute prefixes"
    ):
        SidecarPathResolver(
            tmp_path,
            absolute_prefix_remaps={"/absolute/source": "relative/dest"},
        )


def test_hdf5_rejects_external_links_and_live_handles(tmp_path: Path) -> None:
    target = tmp_path / "target.h5"
    with h5py.File(target, mode="w") as handle:
        handle.create_dataset("data", data=np.arange(3))
    linked = tmp_path / "linked.h5"
    with h5py.File(linked, mode="w") as handle:
        handle["external"] = h5py.ExternalLink(str(target), "/data")

    with pytest.raises(UnsafeSidecarError, match="external link"):
        validate_hdf5_file(linked)

    with h5py.File(target, mode="r") as handle:
        with pytest.raises(UnsafeSidecarError, match="live HDF5 handles"):
            HDF5DenseMatrixSource(handle, "data")


def test_hdf5_rejects_external_storage_virtual_and_reference_data(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "external.raw"
    external = tmp_path / "external-storage.h5"
    with h5py.File(external, mode="w") as handle:
        handle.create_dataset(
            "data",
            shape=(2,),
            dtype=np.int32,
            external=[(str(raw), 0, h5py.h5f.UNLIMITED)],
        )
    with pytest.raises(UnsafeSidecarError, match="external storage"):
        validate_hdf5_file(external)

    source_path = tmp_path / "vds-source.h5"
    with h5py.File(source_path, mode="w") as handle:
        handle.create_dataset("data", data=np.arange(3))
    virtual_path = tmp_path / "virtual.h5"
    layout = h5py.VirtualLayout(shape=(3,), dtype=np.int64)
    layout[:] = h5py.VirtualSource(str(source_path), "data", shape=(3,))
    with h5py.File(virtual_path, mode="w") as handle:
        handle.create_virtual_dataset("data", layout)
    with pytest.raises(UnsafeSidecarError, match="virtual dataset"):
        validate_hdf5_file(virtual_path)

    references = tmp_path / "references.h5"
    with h5py.File(references, mode="w") as handle:
        target = handle.create_dataset("target", data=np.arange(1))
        dataset = handle.create_dataset("refs", shape=(1,), dtype=h5py.ref_dtype)
        dataset[0] = target.ref
    with pytest.raises(UnsafeSidecarError, match="reference dataset"):
        validate_hdf5_file(references)


def test_hdf5_accepts_an_optional_filter_that_this_library_lacks(
    tmp_path: Path,
) -> None:
    path = tmp_path / "optional-filter.h5"
    filter_id = 50_000
    assert not h5py.h5z.filter_avail(filter_id)
    with h5py.File(path, mode="w") as handle:
        space = h5py.h5s.create_simple((3,))
        properties = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        properties.set_chunk((3,))
        # HDF5 skips an optional filter it lacks, so the values are stored plain.
        properties.set_filter(filter_id, h5py.h5z.FLAG_OPTIONAL, ())
        created = h5py.h5d.create(
            handle.id, b"data", h5py.h5t.NATIVE_INT32, space, dcpl=properties
        )
        h5py.Dataset(created)[...] = np.asarray([1, 2, 3], dtype=np.int32)

    assert validate_hdf5_file(path) == path.resolve()
    with h5py.File(path, mode="r") as handle:
        np.testing.assert_array_equal(handle["data"][:], [1, 2, 3])


@pytest.mark.parametrize(
    "filter_state", ["decodable", "absent", "lookup-fails", "encode-only"]
)
def test_hdf5_rejects_a_required_filter_it_cannot_decode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    filter_state: str,
) -> None:
    path = tmp_path / "required-filter.h5"
    filter_id = h5py.h5z.FILTER_DEFLATE
    with h5py.File(path, mode="w") as handle:
        space = h5py.h5s.create_simple((1,))
        properties = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        properties.set_chunk((1,))
        # Flags 0 make the filter mandatory; h5py marks its own gzip optional.
        properties.set_filter(filter_id, 0, (1,))
        h5py.h5d.create(
            handle.id,
            b"data",
            h5py.h5t.NATIVE_INT32,
            space,
            dcpl=properties,
        )
    available = h5py.h5z.filter_avail
    information = h5py.h5z.get_filter_info

    def failing_lookup(candidate: int) -> int:
        if candidate == filter_id:
            raise RuntimeError("filter information is unavailable")
        return information(candidate)

    replacements: dict[str, tuple[str, Any]] = {
        "absent": (
            "filter_avail",
            lambda candidate: False if candidate == filter_id else available(candidate),
        ),
        "lookup-fails": ("get_filter_info", failing_lookup),
        "encode-only": (
            "get_filter_info",
            lambda candidate: (
                int(h5py.h5z.FILTER_CONFIG_ENCODE_ENABLED)
                if candidate == filter_id
                else information(candidate)
            ),
        ),
    }
    if filter_state == "decodable":
        assert validate_hdf5_file(path) == path.resolve()
        return
    monkeypatch.setattr(h5py.h5z, *replacements[filter_state])
    with pytest.raises(
        UnsafeSidecarError,
        match=r"^HDF5 dataset '/data' requires unavailable filter 1 \(deflate\)$",
    ):
        validate_hdf5_file(path)


def test_bp128_decode_validates_windows_metadata_and_numeric_range() -> None:
    empty = np.empty(0, dtype=np.uint32)
    zero_index = np.asarray([0, 0], dtype=np.uint32)
    np.testing.assert_array_equal(decode_bp128(empty, zero_index, 1), [0])
    assert decode_bp128(empty, zero_index, 1, start=0, stop=0).size == 0

    with pytest.raises(ValueError, match="count cannot be negative"):
        decode_bp128(empty, np.asarray([0], dtype=np.uint32), -1)
    with pytest.raises(IndexError, match=r"window \[-1, 0\)"):
        decode_bp128(empty, zero_index, 1, start=-1, stop=0)
    with pytest.raises(TypeError, match="idx must be a one-dimensional integer"):
        decode_bp128(empty, np.asarray([[0, 0]], dtype=np.uint32), 1)
    with pytest.raises(TypeError, match="idx_offsets must be"):
        decode_bp128(
            empty,
            zero_index,
            1,
            index_offsets=np.asarray([0.0, 2.0]),
        )
    with pytest.raises(MatrixSourceError, match="partition the complete idx"):
        decode_bp128(
            empty,
            zero_index,
            1,
            index_offsets=np.asarray([0, 1], dtype=np.uint64),
        )
    with pytest.raises(MatrixSourceError, match="idx must start at zero"):
        decode_bp128(
            np.zeros(4, dtype=np.uint32),
            np.asarray([1, 4], dtype=np.uint32),
            1,
        )
    with pytest.raises(MatrixSourceError, match="must be nondecreasing"):
        decode_bp128(
            empty,
            np.asarray([0, 4, 3], dtype=np.uint32),
            129,
        )
    with pytest.raises(MatrixSourceError, match="idx has length"):
        decode_bp128(empty, np.asarray([0], dtype=np.uint32), 1)
    with pytest.raises(TypeError, match="data must be a one-dimensional integer"):
        decode_bp128(np.empty((0, 1), dtype=np.uint32), zero_index, 1)
    with pytest.raises(MatrixSourceError, match="data has 0 words"):
        decode_bp128(
            empty,
            np.asarray([0, 4], dtype=np.uint32),
            1,
        )
    with pytest.raises(ValueError, match="unknown BP128 transform"):
        decode_bp128(empty, zero_index, 1, transform="delta")
    with pytest.raises(MatrixSourceError, match="requires starts"):
        decode_bp128(empty, zero_index, 1, transform="d1")
    with pytest.raises(MatrixSourceError, match="starts must have length 1"):
        decode_bp128(
            empty,
            zero_index,
            1,
            transform="d1",
            starts=np.asarray([0, 1], dtype=np.uint32),
        )
    with pytest.raises(MatrixSourceError, match="not divisible by four"):
        decode_bp128(
            np.zeros(1, dtype=np.uint32),
            np.asarray([0, 1], dtype=np.uint32),
            1,
        )
    with pytest.raises(MatrixSourceError, match="bit width 33"):
        decode_bp128(
            np.zeros(132, dtype=np.uint32),
            np.asarray([0, 132], dtype=np.uint32),
            1,
        )

    maximum_block = _pack_bp128_block(
        np.full(128, np.iinfo(np.uint32).max, dtype=np.uint32)
    )
    with pytest.raises(MatrixSourceError, match="m1 decode overflows"):
        decode_bp128(
            maximum_block,
            np.asarray([0, maximum_block.size], dtype=np.uint32),
            1,
            transform="m1",
        )

    delta_values = np.arange(10, 140, dtype=np.uint32)
    data, indexes, offsets, starts = _encode_bp128(delta_values, "d1")
    np.testing.assert_array_equal(
        decode_bp128(
            data,
            indexes,
            delta_values.size,
            index_offsets=offsets,
            transform="d1",
            starts=starts,
        ),
        delta_values,
    )
    wrapping_block = _pack_bp128_block(
        np.concatenate(
            (
                np.asarray([1], dtype=np.uint32),
                np.zeros(127, dtype=np.uint32),
            )
        )
    )
    np.testing.assert_array_equal(
        decode_bp128(
            wrapping_block,
            np.asarray([0, wrapping_block.size], dtype=np.uint32),
            1,
            transform="d1",
            starts=np.asarray([np.iinfo(np.uint32).max], dtype=np.uint32),
        ),
        [0],
    )
    negative_block = _pack_bp128_block(
        np.concatenate(
            (
                np.asarray([1], dtype=np.uint32),
                np.zeros(127, dtype=np.uint32),
            )
        )
    )
    with pytest.raises(MatrixSourceError, match="d1z decode leaves uint32 range"):
        decode_bp128(
            negative_block,
            np.asarray([0, negative_block.size], dtype=np.uint32),
            1,
            transform="d1z",
            starts=np.asarray([0], dtype=np.uint32),
        )


def test_bpcells_memory_recipes_validate_arrays_names_and_storage() -> None:
    values = np.asarray([[1, 0], [0, 2]], dtype=np.uint32)
    payload = _bpcells_payload(
        values,
        packed=False,
        version=2,
        storage_order="col",
    )
    arrays = {
        name: value
        for name, value in payload.items()
        if name not in {"version", "storage_order", "row_names", "col_names"}
    }

    with pytest.raises(MatrixSourceError, match="unsupported BPCells matrix format"):
        BPCellsMemoryMatrixSource(
            "unpacked-uint-matrix-v3",
            arrays,
            shape=values.shape,
            storage_order="col",
        )
    with pytest.raises(MatrixSourceError, match="storage order must be row or col"):
        BPCellsMemoryMatrixSource(
            payload["version"],
            arrays,
            shape=values.shape,
            storage_order="diagonal",
        )
    with pytest.raises(MatrixSourceError, match="missing arrays"):
        BPCellsMemoryMatrixSource(
            payload["version"],
            {},
            shape=values.shape,
            storage_order="col",
        )

    invalid_pointers = {
        **arrays,
        "idxptr": np.asarray([0.0, np.nan, 2.0]),
    }
    with pytest.raises(MatrixSourceError, match="contains invalid integer values"):
        BPCellsMemoryMatrixSource(
            payload["version"],
            invalid_pointers,
            shape=values.shape,
            storage_order="col",
        )
    invalid_indexes = {
        **arrays,
        "index": np.asarray(["zero", "one"]),
    }
    with pytest.raises(TypeError, match="must be numeric"):
        BPCellsMemoryMatrixSource(
            payload["version"],
            invalid_indexes,
            shape=values.shape,
            storage_order="col",
        )
    with pytest.raises(MatrixSourceError, match="not valid UTF-8"):
        BPCellsMemoryMatrixSource(
            payload["version"],
            arrays,
            shape=values.shape,
            storage_order="col",
            row_names=[b"\xff", b"f2"],
        )
    with pytest.raises(TypeError, match="must contain strings"):
        BPCellsMemoryMatrixSource(
            payload["version"],
            arrays,
            shape=values.shape,
            storage_order="col",
            row_names=[1, 2],
        )
    with pytest.raises(ResourceLimitError, match="maxMetadataBytes=12"):
        BPCellsMemoryMatrixSource(
            payload["version"],
            arrays,
            shape=values.shape,
            storage_order="col",
            row_names=["longer", "names"],
            limits=SourceLimits(maxMetadataBytes=12),
        )

    unnamed = BPCellsMemoryMatrixSource(
        payload["version"],
        arrays,
        shape=values.shape,
        storage_order="col",
        row_names=[],
    )
    assert unnamed.row_names is None
    with pytest.raises(MatrixSourceError, match="row_names has length 1"):
        BPCellsMemoryMatrixSource(
            payload["version"],
            arrays,
            shape=values.shape,
            storage_order="col",
            row_names=["only-one"],
        )

    float_values = np.asarray([[1.5]], dtype=np.float32)
    float_payload = _bpcells_payload(
        float_values,
        packed=False,
        version=2,
        storage_order="col",
    )
    float_arrays = {
        name: value
        for name, value in float_payload.items()
        if name not in {"version", "storage_order", "row_names", "col_names"}
    }
    malformed_float = BPCellsMemoryMatrixSource(
        float_payload["version"],
        float_arrays,
        shape=float_values.shape,
        storage_order="col",
        float_bit_arrays=frozenset({"val"}),
    )
    with pytest.raises(TypeError, match="floating-point bit patterns"):
        malformed_float.read_cells(0, 1)


def test_bpcells_directory_recipes_reject_malformed_local_layouts(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        BPCellsDirectoryMatrixSource(missing)

    regular_file = tmp_path / "matrix-file"
    regular_file.write_bytes(b"not-a-directory")
    with pytest.raises(UnsafeSidecarError, match="is not a directory"):
        BPCellsDirectoryMatrixSource(regular_file)

    repeated_version = tmp_path / "repeated-version"
    repeated_version.mkdir()
    (repeated_version / "version").write_text(
        "unpacked-uint-matrix-v2\nunpacked-uint-matrix-v2\n",
        encoding="utf-8",
        newline="\n",
    )
    with pytest.raises(MatrixSourceError, match="exactly one line"):
        BPCellsDirectoryMatrixSource(repeated_version)

    missing_shape = tmp_path / "missing-shape"
    missing_shape.mkdir()
    (missing_shape / "version").write_text(
        "unpacked-uint-matrix-v2\n", encoding="utf-8", newline="\n"
    )
    with pytest.raises(MatrixSourceError, match="numeric array 'shape' is missing"):
        BPCellsDirectoryMatrixSource(missing_shape)

    shape_directory = tmp_path / "shape-directory"
    shape_directory.mkdir()
    (shape_directory / "version").write_text(
        "unpacked-uint-matrix-v2\n", encoding="utf-8", newline="\n"
    )
    (shape_directory / "shape").mkdir()
    with pytest.raises(UnsafeSidecarError, match="'shape' is not a regular file"):
        BPCellsDirectoryMatrixSource(shape_directory)

    truncated_shape = tmp_path / "truncated-shape"
    truncated_shape.mkdir()
    (truncated_shape / "version").write_text(
        "unpacked-uint-matrix-v2\n", encoding="utf-8", newline="\n"
    )
    (truncated_shape / "shape").write_bytes(b"UINT32v1\x00")
    with pytest.raises(MatrixSourceError, match="truncated payload"):
        BPCellsDirectoryMatrixSource(truncated_shape)

    values = np.asarray([[1, 0], [0, 2]], dtype=np.uint32)
    payload = _bpcells_payload(
        values,
        packed=False,
        version=2,
        storage_order="col",
    )

    missing_order = tmp_path / "missing-order"
    _write_bpcells_directory(missing_order, payload, version=2)
    (missing_order / "storage_order").unlink()
    with pytest.raises(
        MatrixSourceError, match="text array 'storage_order' is missing"
    ):
        BPCellsDirectoryMatrixSource(missing_order)

    order_directory = tmp_path / "order-directory"
    _write_bpcells_directory(order_directory, payload, version=2)
    (order_directory / "storage_order").unlink()
    (order_directory / "storage_order").mkdir()
    with pytest.raises(
        UnsafeSidecarError, match="'storage_order' is not a regular file"
    ):
        BPCellsDirectoryMatrixSource(order_directory)

    oversized_order = tmp_path / "oversized-order"
    _write_bpcells_directory(oversized_order, payload, version=2)
    (oversized_order / "storage_order").write_text(
        "x" * 100, encoding="utf-8", newline="\n"
    )
    with pytest.raises(ResourceLimitError, match="maxMetadataBytes=40"):
        BPCellsDirectoryMatrixSource(
            oversized_order,
            limits=SourceLimits(maxMetadataBytes=40),
        )

    invalid_utf8 = tmp_path / "invalid-utf8"
    _write_bpcells_directory(invalid_utf8, payload, version=2)
    (invalid_utf8 / "storage_order").write_bytes(b"\xff")
    with pytest.raises(MatrixSourceError, match="not valid UTF-8"):
        BPCellsDirectoryMatrixSource(invalid_utf8)


def test_hdf5_dense_reshape_delegation_and_handle_ownership(
    tmp_path: Path,
) -> None:
    path = tmp_path / "dense-recipes.h5"
    physical = np.arange(12, dtype=np.int16).reshape(2, 3, 2)
    with h5py.File(path, mode="w") as handle:
        handle.create_dataset("matrix", data=np.arange(6).reshape(2, 3))
        handle.create_dataset("vector", data=np.arange(3))
        handle.create_dataset("physical", data=physical)
        handle.create_dataset("scalar", data=np.asarray(1))
        handle.create_dataset("labels", data=np.asarray(["a", "b"], dtype="S"))
        handle.create_dataset("wrong-size", data=np.arange(5))
        handle.create_group("group")

    open_files_before = h5py.h5f.get_obj_count(
        h5py.h5f.OBJ_ALL,
        h5py.h5f.OBJ_FILE,
    )
    dense = HDF5DenseMatrixSource(
        path,
        "matrix",
        dtype=np.float32,
        as_sparse=True,
    )
    assert dense.shape == (3, 2)
    assert dense.read_cells(0, 2).dtype == np.dtype(np.float32)
    np.testing.assert_array_equal(
        dense.read_cells(0, 2).toarray(),
        [[0, 1, 2], [3, 4, 5]],
    )

    reshaped = ReshapedHDF5ArrayMatrixSource(
        path,
        "physical",
        (3, 4),
        dtype=np.float32,
        as_sparse=True,
    )
    np.testing.assert_array_equal(
        reshaped.read_cells(1, 3).toarray(),
        physical.reshape(-1)[3:9].reshape(2, 3),
    )
    assert (
        h5py.h5f.get_obj_count(h5py.h5f.OBJ_ALL, h5py.h5f.OBJ_FILE) == open_files_before
    )

    with pytest.raises(MatrixSourceError, match="'/missing' is missing"):
        HDF5DenseMatrixSource(path, "missing")
    with pytest.raises(MatrixSourceError, match="must be two-dimensional"):
        HDF5DenseMatrixSource(path, "vector")
    with pytest.raises(MatrixSourceError, match="cannot be reshaped from a scalar"):
        ReshapedHDF5ArrayMatrixSource(path, "scalar", (1, 1))
    with pytest.raises(TypeError, match="nonnumeric dtype"):
        ReshapedHDF5ArrayMatrixSource(path, "labels", (1, 2))
    with pytest.raises(MatrixSourceError, match="reshaped matrix requires 6"):
        ReshapedHDF5ArrayMatrixSource(path, "wrong-size", (2, 3))
    with pytest.raises(MatrixSourceError, match="'/missing' is missing"):
        ReshapedHDF5ArrayMatrixSource(path, "missing", (1, 1))
    with pytest.raises(MatrixSourceError, match="'/group' is not a dataset"):
        ReshapedHDF5ArrayMatrixSource(path, "group", (1, 1))

    h5ad_path = tmp_path / "delegating.h5ad"
    logical = np.asarray([[1, 0, 2], [0, 3, 4]], dtype=np.float64)
    with h5py.File(h5ad_path, mode="w") as handle:
        handle.create_dataset("X", data=logical.T)
        _write_axis_names(handle, ["f1", "f2"], ["c1", "c2", "c3"])
    delegated = H5ADMatrixSource(h5ad_path)
    direct = HDF5DenseMatrixSource(
        h5ad_path, "X", row_names=["f1", "f2"], column_names=["c1", "c2", "c3"]
    )
    assert delegated.shape == (2, 3)
    assert delegated.dtype == np.dtype(np.float64)
    assert delegated.row_names == ("f1", "f2")
    assert delegated.column_names == ("c1", "c2", "c3")
    assert delegated.is_sparse is False
    assert delegated.zero_preserving is True
    # The facade reports exactly what the dense dataset source it wraps does.
    assert delegated.resident_bytes == direct.resident_bytes == 50
    assert delegated.estimate_read_memory(0, 2) == direct.estimate_read_memory(0, 2)
    np.testing.assert_array_equal(delegated.read_cells(0, 3), logical.T)


def test_hdf5_compressed_sources_validate_structure_and_infer_layout(
    tmp_path: Path,
) -> None:
    valid_path = tmp_path / "valid-sparse.h5"
    with h5py.File(valid_path, mode="w") as handle:
        _write_h5_sparse_group(
            handle,
            "matrix",
            np.asarray([[1, 0], [0, 2]]),
            "csr",
        )

    with pytest.raises(MatrixSourceError, match="physical_layout"):
        HDF5CompressedMatrixSource(
            valid_path,
            "matrix",
            physical_shape=(2, 2),
            physical_layout="coo",
            physical_order="cell_by_feature",
        )
    with pytest.raises(MatrixSourceError, match="physical_order"):
        HDF5CompressedMatrixSource(
            valid_path,
            "matrix",
            physical_shape=(2, 2),
            physical_layout="csr",
            physical_order="row-major",
        )
    with pytest.raises(MatrixSourceError, match="shape must have length two"):
        HDF5CompressedMatrixSource(
            valid_path,
            "matrix",
            physical_shape=(2,),
            physical_layout="csr",
            physical_order="cell_by_feature",
        )
    with pytest.raises(MatrixSourceError, match="shape cannot be negative"):
        HDF5CompressedMatrixSource(
            valid_path,
            "matrix",
            physical_shape=(-1, 2),
            physical_layout="csr",
            physical_order="cell_by_feature",
        )

    def write_arrays(
        name: str,
        data: Any,
        indices: Any,
        indptr: Any,
    ) -> Path:
        target = tmp_path / f"{name}.h5"
        with h5py.File(target, mode="w") as handle:
            group = handle.create_group("matrix")
            group.create_dataset("data", data=data)
            group.create_dataset("indices", data=indices)
            group.create_dataset("indptr", data=indptr)
        return target

    malformed_cases = (
        (
            "two-dimensional",
            np.asarray([[1]]),
            np.asarray([0]),
            np.asarray([0, 1, 1]),
            MatrixSourceError,
            "one-dimensional",
            SourceLimits(),
        ),
        (
            "text-data",
            np.asarray(["x"], dtype="S"),
            np.asarray([0]),
            np.asarray([0, 1, 1]),
            TypeError,
            "numeric dtype",
            SourceLimits(),
        ),
        (
            "float-indices",
            np.asarray([1]),
            np.asarray([0.0]),
            np.asarray([0, 1, 1]),
            TypeError,
            "indices must contain integers",
            SourceLimits(),
        ),
        (
            "float-indptr",
            np.asarray([1]),
            np.asarray([0]),
            np.asarray([0.0, 1.0, 1.0]),
            TypeError,
            "indptr must contain integers",
            SourceLimits(),
        ),
        (
            "wrong-indptr-shape",
            np.asarray([], dtype=np.int64),
            np.asarray([], dtype=np.int64),
            np.asarray([0, 0]),
            MatrixSourceError,
            "indptr has shape",
            SourceLimits(),
        ),
        (
            "decreasing-indptr",
            np.asarray([1]),
            np.asarray([0]),
            np.asarray([0, 1, 0]),
            MatrixSourceError,
            "must be nondecreasing",
            SourceLimits(),
        ),
        (
            "nonzero-start",
            np.asarray([1]),
            np.asarray([0]),
            np.asarray([1, 1, 1]),
            MatrixSourceError,
            "must start at zero",
            SourceLimits(),
        ),
        (
            "nnz-limit",
            np.asarray([1, 2]),
            np.asarray([0, 1]),
            np.asarray([0, 1, 2]),
            ResourceLimitError,
            "maxNnz=1",
            SourceLimits(maxNnz=1),
        ),
        (
            "length-mismatch",
            np.asarray([], dtype=np.int64),
            np.asarray([], dtype=np.int64),
            np.asarray([0, 1, 1]),
            MatrixSourceError,
            "lengths are inconsistent",
            SourceLimits(),
        ),
        (
            "index-out-of-range",
            np.asarray([1]),
            np.asarray([2]),
            np.asarray([0, 1, 1]),
            MatrixSourceError,
            "out-of-range value",
            SourceLimits(),
        ),
    )
    for (
        name,
        data,
        indices,
        indptr,
        error_type,
        match,
        limits,
    ) in malformed_cases:
        malformed_path = write_arrays(name, data, indices, indptr)
        with pytest.raises(error_type, match=match):
            HDF5CompressedMatrixSource(
                malformed_path,
                "matrix",
                physical_shape=(2, 2),
                physical_layout="csr",
                physical_order="cell_by_feature",
                limits=limits,
            )

    def write_inferred(
        name: str,
        shape: tuple[int, int],
        data: Sequence[int],
        indices: Sequence[int],
        indptr: Sequence[int],
    ) -> Path:
        target = tmp_path / f"{name}.h5"
        with h5py.File(target, mode="w") as handle:
            group = handle.create_group("matrix")
            group.attrs["shape"] = shape
            group.create_dataset("data", data=np.asarray(data))
            group.create_dataset("indices", data=np.asarray(indices))
            group.create_dataset("indptr", data=np.asarray(indptr))
        return target

    csr_path = write_inferred(
        "inferred-csr",
        (3, 2),
        [1, 2],
        [0, 1],
        [0, 1, 1, 2],
    )
    # Four pointers for three stored rows: the rows are cells (CSR).
    inferred_csr = H5SparseMatrixSource(csr_path, "matrix")
    assert inferred_csr.shape == (2, 3)
    np.testing.assert_array_equal(
        inferred_csr.read_cells(0, 3).toarray(), [[1, 0], [0, 0], [0, 2]]
    )

    csc_path = write_inferred(
        "inferred-csc",
        (3, 2),
        [1, 2],
        [0, 0],
        [0, 1, 2],
    )
    # Three pointers for two stored columns: the columns are features (CSC).
    inferred_csc = H5SparseMatrixSource(csc_path, "matrix")
    assert inferred_csc.read_cells(1, 1).shape == (0, 2)
    np.testing.assert_array_equal(
        inferred_csc.read_cells(0, 3).toarray(), [[1, 2], [0, 0], [0, 0]]
    )

    ambiguous_path = write_inferred(
        "ambiguous",
        (3, 2),
        [],
        [],
        [0, 0],
    )
    with pytest.raises(MatrixSourceError, match="cannot infer"):
        H5SparseMatrixSource(ambiguous_path, "matrix")
    with pytest.raises(MatrixSourceError, match="logical shape must have length two"):
        H5SparseMatrixSource(csr_path, "matrix", shape=(2,))
    with pytest.raises(MatrixSourceError, match="stored shape.*conflicts"):
        H5SparseMatrixSource(csr_path, "matrix", shape=(2, 2))
    with pytest.raises(MatrixSourceError, match="sparse_layout must describe"):
        H5SparseMatrixSource(csr_path, "matrix", sparse_layout="coo")
    # A logical CSR layout over cells is stored physically as CSC.
    explicitly_csc = H5SparseMatrixSource(csc_path, "matrix", sparse_layout="csr")
    assert explicitly_csc.shape == (2, 3)
    np.testing.assert_array_equal(
        explicitly_csc.read_cells(0, 3).toarray(), [[1, 2], [0, 0], [0, 0]]
    )


def test_paths_validate_local_resolution_hdf5_names_and_shapes(
    tmp_path: Path,
) -> None:
    class BytesPath:
        def __fspath__(self) -> bytes:
            return b"bytes-path"

    with pytest.raises(TypeError, match="paths must be text"):
        SidecarPathResolver(BytesPath())

    resolver = SidecarPathResolver(tmp_path)
    with pytest.raises(UnsafeSidecarError, match="drive-relative"):
        resolver.resolve(r"C:relative\counts.h5")
    with pytest.raises(FileNotFoundError):
        resolver.resolve("future.h5")

    directory = tmp_path / "directory"
    directory.mkdir()
    regular_file = tmp_path / "regular.h5"
    regular_file.write_bytes(b"data")
    with pytest.raises(UnsafeSidecarError, match="not a regular file"):
        resolver.resolve("directory", expect="file")
    with pytest.raises(UnsafeSidecarError, match="not a directory"):
        resolver.resolve("regular.h5", expect="directory")
    with pytest.raises(ValueError, match="expect must be"):
        resolver.resolve("regular.h5", expect="socket")

    with pytest.raises(TypeError, match="must be a filesystem path"):
        require_filesystem_path(object())
    with pytest.raises(FileNotFoundError):
        require_filesystem_path(tmp_path / "absent.h5")
    with pytest.raises(UnsafeSidecarError, match="not a regular file"):
        require_filesystem_path(directory)

    mismatched_remap = SidecarPathResolver(
        tmp_path,
        absolute_prefix_remaps={r"C:\source": tmp_path},
    )
    with pytest.raises(UnsafeSidecarError, match="no explicit prefix remap"):
        mismatched_remap.resolve("/source/counts.h5")

    invalid_hdf5 = tmp_path / "invalid.h5"
    invalid_hdf5.write_bytes(b"plain text")
    with pytest.raises(MatrixSourceError, match="cannot open HDF5 sidecar"):
        validate_hdf5_file(invalid_hdf5)

    metadata_path = tmp_path / "metadata.h5"
    with h5py.File(metadata_path, mode="w") as handle:
        handle.create_group("name-group")
        handle.create_dataset("wrong-shape", data=np.asarray([["a"]], dtype="S"))
        handle.create_dataset("numbers", data=np.asarray([1]))
        handle.create_dataset("invalid-utf8", data=np.asarray([b"\xff"], dtype="S1"))
        handle.create_dataset("nul", data=np.asarray([b"a\x00b"], dtype="S3"))
        handle.create_dataset("fixed-long", data=np.asarray([b"a"], dtype="S64"))
        string_dtype = h5py.string_dtype("utf-8")
        handle.create_dataset(
            "variable-long",
            data=np.asarray(["x" * 64], dtype=string_dtype),
        )
        target = handle.create_dataset("target", data=np.asarray([1]))
        references = handle.create_dataset(
            "references", shape=(1,), dtype=h5py.ref_dtype
        )
        references[0] = target.ref

    with h5py.File(metadata_path, mode="r") as handle:
        assert read_hdf5_names(handle, None, 1) is None
        assert read_hdf5_names(handle, "missing", 1) is None
        with pytest.raises(
            MatrixSourceError, match="names dataset '/missing' is missing"
        ):
            read_hdf5_names(handle, "missing", 1, required=True)
        with pytest.raises(MatrixSourceError, match="is not a dataset"):
            read_hdf5_names(handle, "name-group", 1)
        with pytest.raises(MatrixSourceError, match="has shape"):
            read_hdf5_names(handle, "wrong-shape", 1)
        with pytest.raises(MatrixSourceError, match="must contain strings"):
            read_hdf5_names(handle, "numbers", 1)
        with pytest.raises(MatrixSourceError, match="not valid UTF-8"):
            read_hdf5_names(handle, "invalid-utf8", 1)
        with pytest.raises(MatrixSourceError, match="contains NUL"):
            read_hdf5_names(handle, "nul", 1)
        with pytest.raises(ResourceLimitError, match="maxMetadataBytes=32"):
            read_hdf5_names(
                handle,
                "fixed-long",
                1,
                limits=SourceLimits(maxMetadataBytes=32),
            )
        with pytest.raises(ResourceLimitError, match="maxMetadataBytes=32"):
            read_hdf5_names(
                handle,
                "variable-long",
                1,
                limits=SourceLimits(maxMetadataBytes=32),
            )
        with pytest.raises(UnsafeSidecarError, match="reference names"):
            read_hdf5_names(handle, "references", 1)
        with pytest.raises(MatrixSourceError, match="group '/missing' is missing"):
            require_hdf5_group(handle, "missing")
        with pytest.raises(MatrixSourceError, match="is not a group"):
            require_hdf5_group(handle, "target")
        group = require_hdf5_group(handle, "name-group")
        with pytest.raises(MatrixSourceError, match="/required is missing"):
            require_hdf5_datasets(group, ["required"])

    with pytest.raises(MatrixSourceError, match="must contain two integers"):
        read_hdf5_shape(np.asarray([1]), "/shape")
    with pytest.raises(TypeError, match="must contain integers"):
        read_hdf5_shape(np.asarray([1.0, 2.0]), "/shape")
    with pytest.raises(MatrixSourceError, match="cannot contain negative values"):
        read_hdf5_shape(np.asarray([-1, 2]), "/shape")

    reference_attribute = tmp_path / "reference-attribute.h5"
    with h5py.File(reference_attribute, mode="w") as handle:
        target = handle.create_dataset("target", data=np.asarray([1]))
        handle.attrs["reference"] = target.ref
    with pytest.raises(UnsafeSidecarError, match="references are rejected"):
        validate_hdf5_file(reference_attribute)

    cyclic_links = tmp_path / "cyclic-links.h5"
    with h5py.File(cyclic_links, mode="w") as handle:
        group = handle.create_group("group")
        group["self"] = group
        handle["soft"] = h5py.SoftLink("/group")
    assert validate_hdf5_file(cyclic_links) == cyclic_links.resolve()


def test_operations_validate_recipes_and_execute_sparse_local_paths() -> None:
    values = np.asarray([[1, 0, 3], [0, 4, 2]], dtype=np.float64)
    matrix = csc_matrix(values)
    sparse = CscMatrixSource(
        matrix.data,
        matrix.indices,
        matrix.indptr,
        matrix.shape,
        row_names=["f1", "f2"],
        column_names=["c1", "c2", "c3"],
    )

    rounded = UnaryTransformMatrixSource(sparse, "round")
    np.testing.assert_array_equal(rounded.read_cells(0, 3).toarray(), values.T)
    with pytest.raises(UnsupportedMatrixOperation, match="custom functions"):
        UnaryTransformMatrixSource(sparse, object())  # type: ignore[arg-type]
    with pytest.raises(UnsupportedMatrixOperation, match="unknown unary function"):
        UnaryTransformMatrixSource(sparse, "custom")
    with pytest.raises(UnsupportedMatrixOperation, match="custom functions"):
        BinaryTransformMatrixSource(sparse, 1, object())  # type: ignore[arg-type]
    with pytest.raises(UnsupportedMatrixOperation, match="unknown binary function"):
        BinaryTransformMatrixSource(sparse, 1, "custom")

    class _ObjectSource:
        """A custom source whose object dtype no kernel can produce numbers from."""

        shape = (1, 1)
        dtype = np.dtype(object)
        row_names = None
        column_names = None
        is_sparse = False
        zero_preserving = True
        resident_bytes = 0

        def estimate_read_memory(self, start: int, stop: int) -> MemoryEstimate:
            return MemoryEstimate()

        def read_cells(self, start: int, stop: int) -> NDArray[Any]:
            return np.zeros((stop - start, 1), dtype=object)

    with pytest.raises(
        TypeError, match="^operation produces unsupported dtype object$"
    ):
        UnaryTransformMatrixSource(_ObjectSource(), "abs")  # type: ignore[arg-type]

    conflicting_rows = DenseMatrixSource(
        values,
        row_names=["other", "rows"],
        column_names=["c1", "c2", "c3"],
    )
    with pytest.raises(MatrixSourceError, match="row names conflict"):
        BinaryTransformMatrixSource(sparse, conflicting_rows, "add")
    conflicting_columns = DenseMatrixSource(
        values,
        row_names=["f1", "f2"],
        column_names=["x", "y", "z"],
    )
    with pytest.raises(MatrixSourceError, match="column names conflict"):
        BinaryTransformMatrixSource(sparse, conflicting_columns, "add")
    explicit_dtype = BinaryTransformMatrixSource(
        sparse,
        2,
        "multiply",
        dtype=np.float32,
    )
    assert explicit_dtype.dtype == np.dtype(np.float32)
    doubled = explicit_dtype.read_cells(0, 3)
    assert doubled.dtype == np.dtype(np.float32)
    np.testing.assert_array_equal(doubled.toarray(), values.T * 2)

    mask = DenseMatrixSource(np.asarray([[1, 0, 1], [0, 1, 0]], dtype=bool))
    inverted = MaskMatrixSource(sparse, mask, keep_nonzero=False)
    np.testing.assert_array_equal(
        inverted.read_cells(0, 3).toarray(),
        [[0, 0], [0, 0], [0, 2]],
    )
    with pytest.raises(MatrixSourceError, match="mask shape"):
        MaskMatrixSource(sparse, DenseMatrixSource(np.ones((1, 1))))
    with pytest.raises(TypeError, match="fill_value"):
        MaskMatrixSource(sparse, mask, fill_value=[1])  # type: ignore[arg-type]

    feature_minimum = AxisMinimumMatrixSource(
        sparse,
        [2, 3],
        axis="feature",
    )
    np.testing.assert_array_equal(
        feature_minimum.read_cells(0, 3).toarray(),
        np.minimum(values.T, np.asarray([2, 3])),
    )
    cell_minimum = AxisMinimumMatrixSource(
        sparse,
        [1, 2, 3],
        axis="cell",
    )
    np.testing.assert_array_equal(
        cell_minimum.read_cells(0, 3).toarray(),
        np.minimum(values.T, np.asarray([1, 2, 3])[:, np.newaxis]),
    )
    with pytest.raises(MatrixSourceError, match="minimum axis"):
        AxisMinimumMatrixSource(sparse, [1, 2], axis="row")
    with pytest.raises(MatrixSourceError, match="has length 1"):
        AxisMinimumMatrixSource(sparse, [1], axis="feature")
    with pytest.raises(ResourceLimitError, match="maxMetadataBytes=8"):
        AxisMinimumMatrixSource(
            sparse,
            [1, 2],
            axis="feature",
            limits=SourceLimits(maxMetadataBytes=8),
        )
    with pytest.raises(MatrixSourceError, match="finite and positive"):
        AxisMinimumMatrixSource(sparse, [1, 0], axis="feature")

    scaled = ScaleShiftMatrixSource(
        sparse,
        feature_scale=[2, 3],
        cell_scale=[1, 2, 4],
        global_scale=0.5,
    )
    assert scaled.is_sparse
    np.testing.assert_array_equal(
        scaled.read_cells(0, 3).toarray(),
        values.T * np.asarray([2, 3]) * 0.5 * np.asarray([1, 2, 4])[:, np.newaxis],
    )


def test_a_sparse_source_scaled_by_its_features_alone_reads_sparse() -> None:
    values = np.asarray([[1, 0, 2], [0, 3, 4]], dtype=np.float64)
    matrix = csc_matrix(values)
    source = CscMatrixSource(matrix.data, matrix.indices, matrix.indptr, values.shape)
    scaled = ScaleShiftMatrixSource(source, feature_scale=[2, 5])
    assert scaled.is_sparse
    block = scaled.read_cells(0, 3)
    assert issparse(block)
    # Cells by features, each feature scaled by its own factor.
    np.testing.assert_array_equal(block.toarray(), [[2, 0], [0, 15], [4, 20]])


def test_a_dense_mask_keeps_or_drops_the_values_where_it_is_nonzero() -> None:
    source = DenseMatrixSource(np.asarray([[1, 2, 3], [4, 5, 6]], dtype=np.float64))
    mask = DenseMatrixSource(np.asarray([[1, 0, 1], [0, 1, 0]], dtype=bool))
    kept = MaskMatrixSource(source, mask, fill_value=-1)
    dropped = MaskMatrixSource(source, mask, fill_value=-1, keep_nonzero=False)
    assert not kept.is_sparse
    np.testing.assert_array_equal(kept.read_cells(0, 3), [[1, -1], [-1, 5], [3, -1]])
    np.testing.assert_array_equal(dropped.read_cells(0, 3), [[-1, 4], [2, -1], [-1, 6]])


def test_subassignment_residual_and_rank_validation_paths() -> None:
    source = DenseMatrixSource(np.arange(6, dtype=np.float64).reshape(2, 3))

    with pytest.raises(TypeError, match="requires feature indexes"):
        Subassignment([], [], None)  # type: ignore[arg-type]
    assignment = Subassignment(featureIndices=[0], cellIndices=[1], value=9)
    assert assignment.featureIndices == [0]
    assert assignment.cellIndices == [1]

    with pytest.raises(ValueError, match="at least one assignment"):
        DelayedSubassignmentMatrixSource(source, [])
    with pytest.raises(TypeError, match="cannot be callable"):
        DelayedSubassignmentMatrixSource(
            source,
            [Subassignment([0], [0], lambda: 1)],
        )
    with pytest.raises(MatrixSourceError, match="source has shape"):
        DelayedSubassignmentMatrixSource(
            source,
            [Subassignment([0, 1], [0], DenseMatrixSource(np.ones((1, 1))))],
        )
    with pytest.raises(MatrixSourceError, match="array has shape"):
        DelayedSubassignmentMatrixSource(
            source,
            [Subassignment([0, 1], [0], np.ones((1, 2)))],
        )

    # NumPy 1.26 makes Python integers int32 on Windows, and the estimate
    # below counts the replacement's bytes.
    replacement = DenseMatrixSource(np.asarray([[9, 8], [7, 6]], dtype=np.int64))
    assigned = DelayedSubassignmentMatrixSource(
        source,
        [
            Subassignment([0, 1], [0, 2], replacement),
            Subassignment(np.asarray([], dtype=np.int64), [1], 5),
        ],
    )
    # Three float64 cells of two features (48 bytes) plus the replacement read.
    assert assigned.estimate_read_memory(0, 3) == MemoryEstimate(120, 160, 48)
    np.testing.assert_array_equal(
        assigned.read_cells(0, 3),
        [[9, 7], [1, 4], [8, 6]],
    )
    np.testing.assert_array_equal(assigned.read_cells(1, 2), [[1, 4]])

    with pytest.raises(MatrixSourceError, match="three values"):
        PearsonResidualMatrixSource(
            source,
            theta_inverse=[0.1, 0.2],
            gene_beta=[1, 1],
            cell_read_counts=[1, 1, 1],
            global_parameters=[1, -1],
        )
    with pytest.raises(MatrixSourceError, match="clip bounds are reversed"):
        PearsonResidualMatrixSource(
            source,
            theta_inverse=[0.1, 0.2],
            gene_beta=[1, 1],
            cell_read_counts=[1, 1, 1],
            global_parameters=[1, 2, -2],
        )
    with pytest.raises(MatrixSourceError, match="do not match"):
        LinearResidualMatrixSource(
            source,
            feature_parameters=np.ones((1, 1)),
            cell_parameters=np.ones((1, 3)),
        )
    with pytest.raises(ResourceLimitError, match="maxMetadataBytes=16"):
        LinearResidualMatrixSource(
            source,
            feature_parameters=np.ones((1, 2)),
            cell_parameters=np.ones((1, 3)),
            limits=SourceLimits(maxMetadataBytes=16),
        )

    with pytest.raises(MatrixSourceError, match="rank axis"):
        RankMatrixSource(source, axis="feature")
    with pytest.raises(MatrixSourceError, match="non-finite"):
        RankMatrixSource(DenseMatrixSource(np.asarray([[np.inf]]))).read_cells(0, 1)

    dense_scan = DenseMatrixSource(np.asarray([[1.0, np.inf]]))
    row_ranked = RankMatrixSource(
        dense_scan,
        axis="row",
        limits=SourceLimits(tileCells=1),
    )
    # The infinite value sits in the scanned tile, then in the target block.
    for start, stop in ((0, 1), (1, 2)):
        with pytest.raises(
            MatrixSourceError, match="^rank input contains non-finite values$"
        ):
            row_ranked.read_cells(start, stop)

    from scarf._readers._seurat.operations import _rank_values

    # -1 ranks first, the two implicit zeros share rank 2.5, and 2 ranks fourth;
    # ranks are shifted so zeros stay zero.
    np.testing.assert_array_equal(_rank_values(np.asarray([2.0, -1.0]), 4), [1.5, -1.5])
    for values in (np.zeros((2, 2)), np.zeros(4)):
        with pytest.raises(
            MatrixSourceError, match="^rank input has an invalid shape$"
        ):
            _rank_values(values, 3)

    sparse_values = csc_matrix(np.asarray([[1.0, np.inf]]))
    sparse_scan = CscMatrixSource(
        sparse_values.data,
        sparse_values.indices,
        sparse_values.indptr,
        sparse_values.shape,
    )
    with pytest.raises(MatrixSourceError, match="non-finite"):
        RankMatrixSource(
            sparse_scan,
            axis="row",
            limits=SourceLimits(tileCells=1),
        ).read_cells(0, 1)


def test_operation_registry_rejects_malformed_recipes() -> None:
    source = DenseMatrixSource(np.eye(2))
    with pytest.raises(TypeError, match="specification must be a mapping"):
        build_matrix_operation(1)  # type: ignore[arg-type]
    with pytest.raises(UnsupportedMatrixOperation, match="custom functions"):
        build_matrix_operation({"operation": 1}, source=source)
    with pytest.raises(UnsupportedMatrixOperation, match="unknown operation"):
        build_matrix_operation({"operation": "custom"}, source=source)
    with pytest.raises(UnsupportedMatrixOperation, match="empty class vector"):
        build_matrix_operation(
            {"operation": "subset", "className": []},
            source=source,
        )
    with pytest.raises(UnsupportedMatrixOperation, match="unknown or custom class"):
        build_matrix_operation(
            {"operation": "subset", "className": 3},
            source=source,
        )
    for synthetic in ("DtypeMatrix", "RowBindMatrix", "SubassignmentMatrix"):
        with pytest.raises(UnsupportedMatrixOperation, match="unknown or custom"):
            build_matrix_operation(
                {"operation": "subset", "className": synthetic},
                source=source,
            )
    with pytest.raises(MatrixSourceError, match="requires a source sequence"):
        build_matrix_operation(
            {"operation": "feature_bind", "className": "RowBindMatrices"},
        )
    with pytest.raises(TypeError, match="bind sources"):
        build_matrix_operation(
            {
                "operation": "feature_bind",
                "className": "RowBindMatrices",
                "sources": [source, object()],
            },
        )
    assert (
        build_matrix_operation(
            {
                "operation": "aperm",
                "className": "DelayedAperm",
                "permutation": [1, 2],
            },
            source=source,
        )
        is source
    )
    with pytest.raises(UnsupportedMatrixOperation, match="permutation"):
        build_matrix_operation(
            {
                "operation": "aperm",
                "className": "DelayedAperm",
                "permutation": [3, 1],
            },
            source=source,
        )
    with pytest.raises(MatrixSourceError, match="has no right operand"):
        build_matrix_operation(
            {"operation": "binary", "className": "MatrixAddition"},
            source=source,
        )
    with pytest.raises(MatrixSourceError, match="has no MatrixSource mask"):
        build_matrix_operation(
            {"operation": "mask", "className": "MatrixMask"},
            source=source,
        )
    with pytest.raises(MatrixSourceError, match="requires assignments"):
        build_matrix_operation(
            {"operation": "subassignment", "className": "DelayedSubassign"},
            source=source,
        )

    complete = Subassignment([0], [0], 1)
    built = build_matrix_operation(
        {
            "operation": "subassignment",
            "className": "DelayedSubassign",
            "assignments": [complete],
        },
        source=source,
    )
    np.testing.assert_array_equal(built.read_cells(0, 1), [[1, 0]])
    with pytest.raises(TypeError, match="must be Subassignment values"):
        build_matrix_operation(
            {
                "operation": "subassignment",
                "className": "DelayedSubassign",
                "assignments": [{"featureIndices": [0], "cellIndices": [0]}],
            },
            source=source,
        )
    with pytest.raises(UnsupportedMatrixOperation, match="unknown operation"):
        build_matrix_operation({"operation": "rbind"}, source=source)
    with pytest.raises(TypeError, match="right operand"):
        build_matrix_operation(
            {
                "operation": "multiply",
                "className": "MatrixMultiply",
                "right": 2,
            },
            source=source,
        )


def test_core_sources_validate_names_shapes_indexes_and_bind_contracts() -> None:
    with pytest.raises(ValueError, match="maxFeatures must be positive"):
        SourceLimits(maxFeatures=0)

    values = np.asarray([[1, 2], [3, 4]])
    with pytest.raises(TypeError, match="row names must be a sequence"):
        DenseMatrixSource(values, row_names="rows")
    with pytest.raises(MatrixSourceError, match="not valid UTF-8"):
        DenseMatrixSource(values, row_names=[b"\xff", b"f2"])
    with pytest.raises(TypeError, match="must contain strings"):
        DenseMatrixSource(values, row_names=[1, 2])
    with pytest.raises(MatrixSourceError, match="NUL"):
        DenseMatrixSource(values, row_names=["bad\x00name", "f2"])
    with pytest.raises(ResourceLimitError, match="maxMetadataBytes=12"):
        DenseMatrixSource(
            values,
            row_names=["longer", "names"],
            limits=SourceLimits(maxMetadataBytes=12),
        )
    with pytest.raises(MatrixSourceError, match="length 1"):
        DenseMatrixSource(values, row_names=["f1"])
    with pytest.raises(MatrixSourceError, match="shape is required"):
        DenseMatrixSource(np.arange(4))
    with pytest.raises(MatrixSourceError, match="flat dense source has 3 values"):
        DenseMatrixSource(np.arange(3), shape=(2, 2))
    with pytest.raises(MatrixSourceError, match="does not match"):
        DenseMatrixSource(values, shape=(1, 4))
    with pytest.raises(MatrixSourceError, match="one or two-dimensional"):
        DenseMatrixSource(np.zeros((1, 1, 1)))

    matrix = csc_matrix(values)
    with pytest.raises(MatrixSourceError, match="unsupported Matrix class"):
        CscMatrixSource(
            matrix.data,
            matrix.indices,
            matrix.indptr,
            matrix.shape,
            class_name="custom",
        )
    with pytest.raises(MatrixSourceError, match="p slot has shape"):
        CscMatrixSource([1], [0], [0, 1], (2, 2))
    with pytest.raises(MatrixSourceError, match="i slot must be one-dimensional"):
        CscMatrixSource([1], np.asarray([[0]]), [0, 1], (2, 1))
    with pytest.raises(MatrixSourceError, match="x slot has shape"):
        CscMatrixSource([1, 2], [0], [0, 1], (2, 1))
    with pytest.raises(TypeError, match="p slot must contain integers"):
        CscMatrixSource([1], [0], [0.0, 1.0], (2, 1))
    with pytest.raises(MatrixSourceError, match="must start at zero"):
        CscMatrixSource([1], [0], [1, 1], (2, 1))
    with pytest.raises(MatrixSourceError, match="i slot has length"):
        CscMatrixSource([], [0], [0, 0], (2, 1))
    with pytest.raises(TypeError, match="i slot must contain integers"):
        CscMatrixSource([1], [0.0], [0, 1], (2, 1))

    dense = DenseMatrixSource(
        values,
        row_names=["f1", "f2"],
        column_names=["c1", "c2"],
    )
    with pytest.raises(MatrixSourceError, match="indexes must be one-dimensional"):
        MappedMatrixSource(dense, feature_indices=[[0]])
    with pytest.raises(TypeError, match="indexes must contain integers"):
        MappedMatrixSource(dense, cell_indices=[0.0])
    with pytest.raises(IndexError, match="out-of-range"):
        MappedMatrixSource(dense, cell_indices=[2])
    passthrough = MappedMatrixSource(dense)
    np.testing.assert_array_equal(passthrough.read_cells(0, 2), values.T)
    empty = MappedMatrixSource(
        dense,
        cell_indices=np.asarray([], dtype=np.int64),
    )
    assert empty.read_cells(0, 0).shape == (0, 2)

    sparse_mapped = MappedMatrixSource(
        CscMatrixSource(
            matrix.data,
            matrix.indices,
            matrix.indptr,
            matrix.shape,
        ),
        feature_indices=[1, 0],
    )
    np.testing.assert_array_equal(
        sparse_mapped.read_cells(0, 2).toarray(),
        values.T[:, [1, 0]],
    )
    with pytest.raises(ValueError, match="tile_cells must be positive"):
        TransposeMatrixSource(dense, tile_cells=0)

    with pytest.raises(ValueError, match="feature bind requires"):
        FeatureBindMatrixSource([])
    with pytest.raises(MatrixSourceError, match="equal cell counts"):
        FeatureBindMatrixSource([dense, DenseMatrixSource(np.ones((1, 1)))])
    with pytest.raises(MatrixSourceError, match="column names conflict"):
        FeatureBindMatrixSource(
            [
                dense,
                DenseMatrixSource(
                    np.ones((1, 2)),
                    row_names=["f3"],
                    column_names=["x", "y"],
                ),
            ]
        )
    with pytest.raises(ValueError, match="cell bind requires"):
        CellBindMatrixSource([])
    with pytest.raises(MatrixSourceError, match="equal feature counts"):
        CellBindMatrixSource([dense, DenseMatrixSource(np.ones((1, 1)))])
    with pytest.raises(MatrixSourceError, match="row names conflict"):
        CellBindMatrixSource(
            [
                dense,
                DenseMatrixSource(
                    np.ones((2, 1)),
                    row_names=["x", "y"],
                    column_names=["c3"],
                ),
            ]
        )


def test_layer_placements_validate_mappings_and_names() -> None:
    source = DenseMatrixSource(
        np.asarray([[1]]),
        row_names=["f1"],
        column_names=["c1"],
    )
    placement = LayerPlacement(source, featureIndices=[0], cellIndices=[0])
    assert placement.featureIndices == [0]
    assert placement.cellIndices == [0]

    with pytest.raises(ValueError, match="at least one layer"):
        LayerStitchMatrixSource([], row_names=[], column_names=[])
    with pytest.raises(MatrixSourceError, match="indexes are required"):
        LayerStitchMatrixSource(
            [DenseMatrixSource(np.asarray([[1]]))],
            row_names=["f1"],
            column_names=["c1"],
        )
    with pytest.raises(MatrixSourceError, match="global feature names must be unique"):
        LayerStitchMatrixSource(
            [source],
            row_names=["f1", "f1"],
            column_names=["c1"],
        )
    with pytest.raises(MatrixSourceError, match="is absent from the global axis"):
        LayerStitchMatrixSource(
            [source],
            row_names=["other"],
            column_names=["c1"],
        )
    with pytest.raises(MatrixSourceError, match="maps 2 features"):
        LayerStitchMatrixSource(
            [LayerPlacement(source, [0, 1], [0])],
            row_names=["f1", "f2"],
            column_names=["c1"],
        )
    with pytest.raises(MatrixSourceError, match="maps 2 cells"):
        LayerStitchMatrixSource(
            [LayerPlacement(source, [0], [0, 1])],
            row_names=["f1"],
            column_names=["c1", "c2"],
        )

    two_features = DenseMatrixSource(np.asarray([[1], [2]]))
    with pytest.raises(MatrixSourceError, match="repeats a global feature"):
        LayerStitchMatrixSource(
            [LayerPlacement(two_features, [0, 0], [0])],
            row_names=["f1"],
            column_names=["c1"],
        )
    two_cells = DenseMatrixSource(np.asarray([[1, 2]]))
    with pytest.raises(MatrixSourceError, match="repeats a global cell"):
        LayerStitchMatrixSource(
            [LayerPlacement(two_cells, [0], [0, 0])],
            row_names=["f1"],
            column_names=["c1"],
        )
    # Explicit placements are positional; stale source names do not override them.
    placed = LayerStitchMatrixSource(
        [LayerPlacement(source, [0], [0])],
        row_names=["other"],
        column_names=["renamed"],
    )
    assert placed.row_names == ("other",)
    assert placed.column_names == ("renamed",)
    np.testing.assert_array_equal(placed.read_cells(0, 1).toarray(), [[1]])


def _dense_block(block: Any) -> NDArray[Any]:
    return block.toarray() if issparse(block) else np.asarray(block)


def test_layer_stitch_estimate_is_sparse_per_run_and_excludes_resident_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    n_features, n_cells = 7_000, 1_200
    max_block_bytes = 160 * 1024
    matrix = csc_matrix(
        (np.ones(n_cells), (np.arange(n_cells) % n_features, np.arange(n_cells))),
        shape=(n_features, n_cells),
    )
    cell_names = [f"sample-barcode-{index:010d}" for index in range(n_cells)]
    feature_names = [f"g{index}" for index in range(n_features)]

    def stitch(
        leaf_names: list[str] | None,
    ) -> tuple[CscMatrixSource, LayerStitchMatrixSource]:
        leaf = CscMatrixSource(
            matrix.data,
            matrix.indices,
            matrix.indptr,
            matrix.shape,
            column_names=leaf_names,
        )
        stitched = LayerStitchMatrixSource(
            [
                LayerPlacement(
                    leaf,
                    featureIndices=np.arange(n_features),
                    cellIndices=np.arange(n_cells),
                )
            ],
            row_names=feature_names,
            column_names=cell_names,
            limits=SourceLimits(maxBlockBytes=max_block_bytes),
        )
        return leaf, stitched

    named_leaf, named = stitch(cell_names)
    _, unnamed = stitch(None)
    estimate = named.estimate_read_memory(0, 1_000)
    assert estimate.outputBytes < 1_000 * n_features * named.dtype.itemsize // 100
    assert estimate.blockBytes == unnamed.estimate_read_memory(0, 1_000).blockBytes
    # The names and indexes alone exceed the block limit, so the read below is
    # admitted only because resident bytes are not part of a block.
    assert named.resident_bytes > max_block_bytes > estimate.blockBytes
    block = named.read_cells(0, 1_000)
    assert block.nnz == 1_000
    np.testing.assert_array_equal(block.indices, np.arange(1_000))

    calls: list[tuple[int, int]] = []
    original = named_leaf.estimate_read_memory

    def counted(start: int, stop: int) -> MemoryEstimate:
        calls.append((start, stop))
        return original(start, stop)

    monkeypatch.setattr(named_leaf, "estimate_read_memory", counted)
    named.estimate_read_memory(0, 1_000)
    assert calls == [(0, 1_000)]


def test_peak_matrix_over_merged_fragments_counts_every_source() -> None:
    def memory_fragments(
        cells: list[int], starts: list[int], ends: list[int], names: list[str]
    ) -> dict[str, Any]:
        return {
            "class": ["UnpackedMemFragments", "IterableFragments"],
            "slots": {
                "version": "unpacked-fragments-v1",
                "chr_ptr": np.asarray([0, len(starts)], dtype=np.uint32),
                "end_max": np.asarray([max(ends)], dtype=np.uint32),
                "cell": np.asarray(cells, dtype=np.uint32),
                "start": np.asarray(starts, dtype=np.uint32),
                "end": np.asarray(ends, dtype=np.uint32),
                "chr_names": ["chr1"],
                "cell_names": names,
            },
        }

    merged = {
        "class": ["MergeFragments", "IterableFragments"],
        "slots": {
            "fragments_list": [
                memory_fragments([0, 0], [10, 1000], [20, 1010], ["a1"]),
                memory_fragments([0], [10], [20], ["b1"]),
            ]
        },
    }
    source = matrix_source_from_slots(
        {
            "class": ["PeakMatrix", "IterableMatrix"],
            "slots": {
                "fragments": merged,
                "chr_id": np.asarray([0, 0], dtype=np.uint32),
                "start": np.asarray([5, 995], dtype=np.uint32),
                "end": np.asarray([30, 1020], dtype=np.uint32),
                "chr_levels": ["chr1"],
                "mode": "fragments",
                "transpose": True,
                "dim": [2, 2],
            },
        }
    )
    # The second source's fragment falls in a peak the first source already
    # passed; a start-ordered merge must still count it.
    np.testing.assert_array_equal(
        _dense_block(source.read_cells(0, 2)), [[1, 1], [1, 0]]
    )


def test_transposed_bpcells_nodes_use_storage_orientation(tmp_path: Path) -> None:
    logical = np.asarray([[1, 0, 2, 0], [0, 3, 0, 4], [5, 0, 6, 0]], dtype=np.uint32)
    _write_bpcells_directory(
        tmp_path / "x",
        _bpcells_payload(logical, packed=False, version=2, storage_order="row"),
        version=2,
    )
    leaf = {
        "class": ["MatrixDir", "IterableMatrix"],
        "slots": {"dir": "x", "dim": [3.0, 4.0], "transpose": True},
    }
    # x[c(1, 3), 1:3] on a transposed matrix stores the cell selection first.
    subset = matrix_source_from_slots(
        {
            "class": ["MatrixSubset", "IterableMatrix"],
            "slots": {
                "matrix": leaf,
                "row_selection": [1, 2, 3],
                "col_selection": [1, 3],
                "zero_dims": [False, False],
                "dim": [2.0, 3.0],
                "transpose": True,
            },
        },
        sidecar_root=tmp_path,
    )
    np.testing.assert_array_equal(
        _dense_block(subset.read_cells(0, 3)).T,
        logical[np.ix_([0, 2], [0, 1, 2])],
    )

    # cbind(x, x) of transposed matrices is stored as a transposed row bind.
    bound = matrix_source_from_slots(
        {
            "class": ["RowBindMatrices", "IterableMatrix"],
            "slots": {
                "matrix_list": [leaf, leaf],
                "dim": [3.0, 8.0],
                "transpose": True,
            },
        },
        sidecar_root=tmp_path,
    )
    np.testing.assert_array_equal(
        _dense_block(bound.read_cells(0, 8)).T,
        np.hstack([logical, logical]),
    )

    def transposed_memory(values: NDArray[Any]) -> dict[str, Any]:
        return _memory_matrix_spec(
            _bpcells_payload(values, packed=False, version=2, storage_order="row"),
            packed=False,
            datatype="uint",
            version=2,
        )

    x = np.asarray([[1, 2, 0], [0, 1, 3]], dtype=np.uint32)
    y = np.asarray([[1, 0, 2, 0], [2, 1, 0, 1], [0, 4, 1, 0]], dtype=np.uint32)
    # x %*% y with transposed operands is stored as MatrixMultiply(left = y, right = x).
    product = matrix_source_from_slots(
        {
            "class": ["MatrixMultiply", "IterableMatrix"],
            "slots": {
                "left": transposed_memory(y),
                "right": transposed_memory(x),
                "dim": [2.0, 4.0],
                "transpose": True,
            },
        }
    )
    assert product.shape == (2, 4)
    np.testing.assert_array_equal(
        _dense_block(product.read_cells(0, 4)).T,
        x.astype(np.float64) @ y,
    )


def test_sparse_transforms_apply_kernels_before_casting() -> None:
    def dgc(values: NDArray[Any]) -> dict[str, Any]:
        matrix = csc_matrix(values)
        return {
            "class": ["dgCMatrix"],
            "slots": {
                "x": matrix.data,
                "i": matrix.indices,
                "p": matrix.indptr,
                "Dim": list(values.shape),
            },
        }

    values = np.asarray([[1.0, 3.0], [2.0, 4.0]])
    binarized = matrix_source_from_slots(
        {
            "class": ["TransformBinarize", "TransformedMatrix"],
            "slots": {"matrix": dgc(values), "global_params": [2.0, 1.0]},
        }
    )
    assert binarized.is_sparse
    np.testing.assert_array_equal(
        _dense_block(binarized.read_cells(0, 2)), (values > 2).T
    )

    missing = np.asarray([[np.nan, 3.0], [2.0, 0.0]])
    is_missing = matrix_source_from_slots(
        {
            "class": ["DelayedUnaryIsoOpStack", "DelayedUnaryIsoOp"],
            "slots": {"seed": dgc(missing), "OPS": ["is.na"]},
        }
    )
    assert is_missing.is_sparse
    np.testing.assert_array_equal(
        _dense_block(is_missing.read_cells(0, 2)), np.isnan(missing).T
    )


@pytest.mark.parametrize(
    ("invert", "expected"),
    [
        (False, [(150, 250), (300, 350)]),
        (True, [(100, 200)]),
    ],
)
def test_region_select_uses_half_open_overlaps(
    invert: bool,
    expected: list[tuple[int, int]],
) -> None:
    fragments = {
        "class": ["UnpackedMemFragments", "IterableFragments"],
        "slots": {
            "version": "unpacked-fragments-v1",
            "chr_ptr": np.asarray([0, 3], dtype=np.uint32),
            "end_max": np.asarray([350], dtype=np.uint32),
            "cell": np.asarray([0, 1, 2], dtype=np.uint32),
            "start": np.asarray([100, 150, 300], dtype=np.uint32),
            "end": np.asarray([200, 250, 350], dtype=np.uint32),
            "chr_names": ["chr1"],
            "cell_names": ["a", "b", "c"],
        },
    }
    selected = fragment_source_from_slots(
        {
            "class": ["RegionSelect", "IterableFragments"],
            "slots": {
                "fragments": fragments,
                "chr_id": np.asarray([0, 0], dtype=np.uint32),
                "start": np.asarray([340, 200], dtype=np.uint32),
                "end": np.asarray([400, 300], dtype=np.uint32),
                "chr_levels": ["chr1"],
                "invert_selection": invert,
            },
        }
    )
    kept = [
        (int(start), int(end))
        for block in selected.iter_chromosome(0)
        for start, end in zip(block.starts, block.ends, strict=True)
    ]
    # Fragments ending at 200 or starting at 300 only touch [200, 300).
    assert kept == expected


class _OversizedVector:
    """A serialized vector whose declared length must be rejected before reading."""

    def __len__(self) -> int:
        return 2_000_000_000

    def read_block(self, start: int, stop: int) -> NDArray[Any]:
        raise AssertionError("an oversized slot was read before its length check")


@pytest.mark.parametrize(
    ("slot", "message"),
    [
        ("transpose", r"^transpose at \$ must contain one logical value$"),
        ("Dim", r"^dim slot at \$ must contain two integers$"),
        (
            "row_selection",
            r"^vector at row_selection at \$ has 2000000000 values; at most "
            r"33554432 are allowed$",
        ),
    ],
)
def test_oversized_slots_are_rejected_before_they_are_read(
    slot: str, message: str
) -> None:
    matrix = csc_matrix(np.asarray([[1.0, 0.0], [0.0, 2.0]]))
    slots: dict[str, Any] = {
        "x": matrix.data,
        "i": matrix.indices,
        "p": matrix.indptr,
        "Dim": [2, 2],
    }
    specification: dict[str, Any] = {"class": ["dgCMatrix"], "slots": slots}
    if slot == "row_selection":
        specification = {
            "class": ["MatrixSubset", "IterableMatrix"],
            "slots": {
                "matrix": specification,
                "row_selection": _OversizedVector(),
                "dim": [2, 2],
            },
        }
    else:
        slots[slot] = _OversizedVector()
    with pytest.raises(MatrixSourceError, match=message):
        matrix_source_from_slots(specification)


def _packed_uint_arrays(
    values: NDArray[Any],
) -> tuple[str, dict[str, Any]]:
    payload = _bpcells_payload(values, packed=True, version=2, storage_order="col")
    arrays = {
        name: value
        for name, value in payload.items()
        if name not in {"version", "storage_order", "row_names", "col_names"}
    }
    return payload["version"], arrays


def test_bpcells_packed_index_metadata_is_validated(tmp_path: Path) -> None:
    values = np.asarray([[1, 0, 2, 0], [3, 4, 0, 5], [0, 6, 7, 8]], dtype=np.uint32)
    version, arrays = _packed_uint_arrays(values)

    def memory(
        replaced: dict[str, Any],
        limits: SourceLimits = SourceLimits(),
    ) -> BPCellsMemoryMatrixSource:
        return BPCellsMemoryMatrixSource(
            version,
            {**arrays, **replaced},
            shape=values.shape,
            storage_order="col",
            limits=limits,
        )

    np.testing.assert_array_equal(memory({}).read_cells(0, 4).toarray(), values.T)
    starts_late = arrays["index_idx"].copy()
    starts_late[0] = 4
    cases: list[tuple[dict[str, Any], SourceLimits, type[Exception], str]] = [
        (
            {},
            SourceLimits(maxMetadataBytes=12),
            ResourceLimitError,
            "^BPCells index_idx_offsets exceeds metadata limit$",
        ),
        (
            {"index_idx_offsets": np.asarray([0, 1], dtype=np.uint64)},
            SourceLimits(),
            MatrixSourceError,
            "^BPCells index_idx_offsets does not partition idx$",
        ),
        (
            {"index_idx": starts_late},
            SourceLimits(),
            MatrixSourceError,
            "^BPCells index_idx must start at zero$",
        ),
        (
            {"index_data": arrays["index_data"][:-4]},
            SourceLimits(),
            MatrixSourceError,
            "^BPCells index_idx ends at 12; data has length 8$",
        ),
        # A second idx segment adds 2**32 to every later word offset.
        (
            {"index_idx_offsets": np.asarray([0, 1, 2], dtype=np.uint64)},
            SourceLimits(),
            MatrixSourceError,
            f"^BPCells index_idx ends at {12 + 2**32}; data has length 12$",
        ),
    ]
    for replaced, limits, error_type, message in cases:
        with pytest.raises(error_type, match=message):
            memory(replaced, limits)

    payload = _bpcells_payload(values, packed=True, version=2, storage_order="col")
    # A version 1 writer omits idx_offsets, which a version 2 matrix requires.
    _write_bpcells_directory(tmp_path / "no-offsets", payload, version=1)
    with pytest.raises(
        MatrixSourceError, match="^BPCells packed v2 array 'index' has no idx_offsets$"
    ):
        BPCellsDirectoryMatrixSource(tmp_path / "no-offsets")


def test_bp128_index_offsets_expand_later_segments_past_32_bits() -> None:
    # Segment two holds idx[2:3], so its word offset 8 expands to 8 + 2**32.
    with pytest.raises(
        MatrixSourceError,
        match=f"^BP128 data has 8 words; idx ends at {8 + 2**32}$",
    ):
        decode_bp128(
            np.zeros(8, dtype=np.uint32),
            np.asarray([0, 4, 8], dtype=np.uint32),
            256,
            index_offsets=np.asarray([0, 2, 3], dtype=np.uint64),
        )


def test_bpcells_directories_reject_escapes_and_malformed_arrays(
    tmp_path: Path,
) -> None:
    values = np.asarray([[1, 0, 2, 0], [3, 4, 0, 5], [0, 6, 7, 8]], dtype=np.uint32)
    payload = _bpcells_payload(values, packed=False, version=2, storage_order="col")

    def directory(name: str) -> Path:
        path = tmp_path / name
        _write_bpcells_directory(path, payload, version=2)
        return path

    unnamed = directory("empty-names")
    (unnamed / "row_names").write_text("", encoding="utf-8", newline="\n")
    source = BPCellsDirectoryMatrixSource(unnamed)
    assert source.row_names is None
    assert source.column_names == ("c0", "c1", "c2", "c3")
    np.testing.assert_array_equal(source.read_cells(0, 4).toarray(), values.T)

    escaping = directory("escaping")
    outside = tmp_path / "outside-names"
    outside.write_text("x\ny\nz\n", encoding="utf-8", newline="\n")
    (escaping / "row_names").unlink()
    try:
        (escaping / "row_names").symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are not available")
    with pytest.raises(
        UnsafeSidecarError, match="^BPCells array 'row_names' escapes its directory$"
    ):
        BPCellsDirectoryMatrixSource(escaping)

    cases = (
        (
            "version",
            lambda path: (path / "version").write_text(
                "packed-uint-matrix-v3\n", encoding="utf-8", newline="\n"
            ),
            "^unsupported BPCells matrix format 'packed-uint-matrix-v3'$",
        ),
        (
            "storage-order",
            lambda path: (path / "storage_order").write_text(
                "diagonal\n", encoding="utf-8", newline="\n"
            ),
            "^BPCells storage_order must contain exactly 'row' or 'col'$",
        ),
        (
            "shape-dtype",
            lambda path: _write_numeric_file(
                path, "shape", np.asarray([3, 4], dtype=np.uint64)
            ),
            "^BPCells array 'shape' has dtype uint64; expected uint32$",
        ),
        (
            "shape-length",
            lambda path: _write_numeric_file(
                path, "shape", np.asarray([3, 4, 1], dtype=np.uint32)
            ),
            "^BPCells array 'shape' has length 3; expected 2$",
        ),
    )
    for name, corrupt, message in cases:
        path = directory(name)
        corrupt(path)
        with pytest.raises(MatrixSourceError, match=message):
            BPCellsDirectoryMatrixSource(path)


def test_bpcells_hdf5_groups_require_a_text_version_and_arrays(
    tmp_path: Path,
) -> None:
    values = np.asarray([[1, 0], [0, 2]], dtype=np.uint32)
    payload = _bpcells_payload(values, packed=False, version=2, storage_order="col")
    string_dtype = h5py.string_dtype("utf-8")

    def two_dimensional(group: h5py.Group, name: str, dtype: Any = None) -> None:
        data = group[name][()]
        del group[name]
        group.create_dataset(
            name, data=np.asarray([data, data] if dtype is None else [[data]], dtype)
        )

    cases: tuple[tuple[str, Any, type[Exception], str], ...] = (
        (
            "no-version",
            lambda group: group.attrs.__delitem__("version"),
            MatrixSourceError,
            "^BPCells HDF5 group '/matrix' has no version attribute$",
        ),
        (
            "vector-version",
            lambda group: group.attrs.__setitem__(
                "version", np.asarray(["a", "b"], dtype=string_dtype)
            ),
            MatrixSourceError,
            "^BPCells HDF5 version attribute must be scalar$",
        ),
        (
            "integer-version",
            lambda group: group.attrs.__setitem__("version", 3),
            MatrixSourceError,
            "^BPCells HDF5 version attribute must be text$",
        ),
        (
            "no-pointers",
            lambda group: group.__delitem__("idxptr"),
            MatrixSourceError,
            "^BPCells HDF5 numeric array 'idxptr' is missing$",
        ),
        (
            "matrix-pointers",
            lambda group: two_dimensional(group, "idxptr"),
            TypeError,
            "^BPCells HDF5 numeric array 'idxptr' must be numeric and one-dimensional$",
        ),
        (
            "no-storage-order",
            lambda group: group.__delitem__("storage_order"),
            MatrixSourceError,
            "^BPCells HDF5 text array 'storage_order' is missing$",
        ),
        (
            "matrix-storage-order",
            lambda group: two_dimensional(group, "storage_order", string_dtype),
            MatrixSourceError,
            "BPCells HDF5 text array 'storage_order'\" must be scalar or 1D$",
        ),
    )
    for name, corrupt, error_type, message in cases:
        path = tmp_path / f"{name}.h5"
        _write_bpcells_hdf5(path, payload, version=2)
        with h5py.File(path, "r+") as handle:
            corrupt(handle["matrix"])
        with pytest.raises(error_type, match=message):
            BPCellsHDF5MatrixSource(path, group="matrix")


def test_bpcells_array_stores_validate_names_and_windows(tmp_path: Path) -> None:
    from scarf._readers._seurat.bpcells import (
        _DirectoryArrayStore,
        _HDF5ArrayStore,
        _MemoryArrayStore,
        _StoredBP128Array,
        _unpack_bp128_block,
    )

    # Callers validate these inputs first; the stores still reject them.
    memory = _MemoryArrayStore(
        "unpacked-uint-matrix-v2",
        {"values": np.arange(3, dtype=np.uint32)},
        {"values": np.dtype(np.uint32)},
        float_bit_arrays=frozenset(),
        text={"names": None},
        limits=SourceLimits(),
    )
    with pytest.raises(MatrixSourceError, match="^BPCells memory array 'absent'"):
        memory.numeric_info("absent")
    with pytest.raises(IndexError, match=r"window \[2, 4\) is outside \[0, 3\)$"):
        memory.read_numeric("values", 2, 4)
    with pytest.raises(MatrixSourceError, match="memory text array 'names' is missing"):
        memory.read_text("names")

    values = np.asarray([[1, 0], [0, 2]], dtype=np.uint32)
    payload = _bpcells_payload(values, packed=False, version=2, storage_order="col")
    _write_bpcells_directory(tmp_path / "matrix", payload, version=2)
    directory = _DirectoryArrayStore(tmp_path / "matrix", SourceLimits())
    for name in ("nested/shape", "", ".", ".."):
        with pytest.raises(UnsafeSidecarError, match="^invalid BPCells array name"):
            directory.has(name)
    with pytest.raises(IndexError, match=r"window \[1, 3\) is outside \[0, 2\)$"):
        directory.read_numeric("shape", 1, 3)
    _write_bpcells_hdf5(tmp_path / "matrix.h5", payload, version=2)
    hdf5 = _HDF5ArrayStore(tmp_path / "matrix.h5", "matrix", SourceLimits())
    with pytest.raises(IndexError, match=r"window \[0, 3\) is outside \[0, 2\)$"):
        hdf5.read_numeric("shape", 0, 3)

    packed_values = np.arange(1, 140, dtype=np.uint32)
    data, indexes, offsets, _ = _encode_bp128(packed_values, "plain")
    packed = _MemoryArrayStore(
        "packed-uint-matrix-v2",
        {"value_data": data, "value_idx": indexes, "value_idx_offsets": offsets},
        {
            "value_data": np.dtype(np.uint32),
            "value_idx": np.dtype(np.uint32),
            "value_idx_offsets": np.dtype(np.uint64),
        },
        float_bit_arrays=frozenset(),
        text={},
        limits=SourceLimits(),
    )
    reader = _StoredBP128Array(
        packed,
        "value",
        packed_values.size,
        "plain",
        require_offsets=True,
        limits=SourceLimits(),
    )
    np.testing.assert_array_equal(reader.read(126, 131), packed_values[126:131])
    assert reader.read(5, 5).size == 0
    with pytest.raises(IndexError, match=r"window \[0, 140\) is outside \[0, 139\)$"):
        reader.read(0, 140)
    with pytest.raises(
        MatrixSourceError, match="^BP128 block has 3 words; expected 4$"
    ):
        _unpack_bp128_block(np.zeros(3, dtype=np.uint32), 1)


def test_h5_sparse_groups_find_shape_metadata_or_fail(tmp_path: Path) -> None:
    logical = np.asarray([[1, 0, 2], [0, 3, 4]], dtype=np.float32)
    physical = csr_matrix(logical.T)
    path = tmp_path / "sparse.h5"
    with h5py.File(path, mode="w") as handle:
        for name, attributes, datasets in (
            ("shape-dataset", {}, {"shape": logical.T.shape}),
            ("h5sparse-shape", {"h5sparse_shape": logical.T.shape}, {}),
            ("dim-dataset", {}, {"dim": logical.T.shape}),
            ("no-shape", {}, {}),
        ):
            group = handle.create_group(name)
            group.attrs.update(attributes)
            for dataset, shape in datasets.items():
                group.create_dataset(dataset, data=np.asarray(shape))
            group.create_dataset("data", data=physical.data)
            group.create_dataset("indices", data=physical.indices.astype(np.int64))
            group.create_dataset("indptr", data=physical.indptr.astype(np.int64))
        unpointed = handle.create_group("no-indptr")
        unpointed.create_dataset("data", data=physical.data)

    for name in ("shape-dataset", "h5sparse-shape", "dim-dataset"):
        source = H5SparseMatrixSource(path, name)
        assert source.shape == logical.shape
        np.testing.assert_array_equal(source.read_cells(0, 3).toarray(), logical.T)
    with pytest.raises(
        MatrixSourceError, match="^HDF5 sparse group '/no-shape' has no shape metadata$"
    ):
        H5SparseMatrixSource(path, "no-shape")
    with pytest.raises(
        MatrixSourceError, match="^HDF5 sparse group '/no-indptr' has no indptr$"
    ):
        H5SparseMatrixSource(path, "no-indptr", shape=logical.shape)


def test_h5ad_sources_reject_ambiguous_paths_and_unusable_nodes(
    tmp_path: Path,
) -> None:
    cases = (
        (
            "vector",
            lambda handle: handle.create_dataset("X", data=np.arange(3.0)),
            "^H5AD dense matrix '/X' must be two-dimensional$",
        ),
        (
            "unshaped",
            lambda handle: handle.create_group("X").attrs.__setitem__(
                "encoding-type", "csr_matrix"
            ),
            "^H5AD sparse matrix '/X' has no shape metadata$",
        ),
        (
            # Assigning a dtype commits a named datatype, neither group nor dataset.
            "datatype",
            lambda handle: handle.__setitem__("X", np.dtype("f4")),
            "^H5AD matrix path '/X' has an unsupported node type$",
        ),
    )
    for name, write, message in cases:
        path = tmp_path / f"{name}.h5ad"
        with h5py.File(path, mode="w") as handle:
            write(handle)
        with pytest.raises(MatrixSourceError, match=message):
            H5ADMatrixSource(path)
    with pytest.raises(ValueError, match="^provide layer or matrix_path, not both$"):
        H5ADMatrixSource(tmp_path / "vector.h5ad", layer="counts", matrix_path="X")


def test_hdf5_validation_inspects_nested_dtypes_and_attribute_payloads(
    tmp_path: Path,
) -> None:
    accepted = tmp_path / "nested-numbers.h5"
    with h5py.File(accepted, mode="w") as handle:
        handle.create_dataset(
            "pairs", data=np.zeros(2, dtype=[("count", "i4"), ("score", "f8")])
        )
        handle.create_dataset("triples", shape=(2,), dtype=np.dtype(("i4", (3,))))
    assert validate_hdf5_file(accepted) == accepted.resolve()

    compound_reference = tmp_path / "compound-reference.h5"
    with h5py.File(compound_reference, mode="w") as handle:
        handle.create_dataset(
            "rows", shape=(1,), dtype=[("count", "i4"), ("target", h5py.ref_dtype)]
        )
    with pytest.raises(UnsafeSidecarError, match="reference dataset '/rows'"):
        validate_hdf5_file(compound_reference)

    reference_attribute = tmp_path / "reference-array-attribute.h5"
    with h5py.File(reference_attribute, mode="w") as handle:
        target = handle.create_dataset("target", data=np.arange(2))
        handle.attrs.create(
            "refs",
            data=np.asarray([target.ref, target.ref], dtype=h5py.ref_dtype),
            dtype=h5py.ref_dtype,
        )
    with pytest.raises(
        UnsafeSidecarError, match="^HDF5 reference dtype is rejected at /@refs$"
    ):
        validate_hdf5_file(reference_attribute)

    # Two 10-byte strings store 20 bytes; the check also counts their 20 text
    # bytes, so 40 bytes is the smallest budget that admits them.
    bytes_attribute = tmp_path / "bytes-attribute.h5"
    with h5py.File(bytes_attribute, mode="w") as handle:
        handle.attrs["a"] = np.asarray([b"x" * 10] * 2, dtype="S10")
    assert (
        validate_hdf5_file(bytes_attribute, limits=SourceLimits(maxMetadataBytes=40))
        == bytes_attribute.resolve()
    )
    with pytest.raises(
        ResourceLimitError, match="^HDF5 attribute /@a exceeds maxMetadataBytes=39$"
    ):
        validate_hdf5_file(bytes_attribute, limits=SourceLimits(maxMetadataBytes=39))

    numeric_attribute = tmp_path / "numeric-attribute.h5"
    with h5py.File(numeric_attribute, mode="w") as handle:
        handle.attrs["values"] = np.zeros(10)
    with pytest.raises(
        ResourceLimitError, match="^HDF5 attributes exceed maxMetadataBytes=32$"
    ):
        validate_hdf5_file(numeric_attribute, limits=SourceLimits(maxMetadataBytes=32))

    long_name = tmp_path / "long-name.h5"
    with h5py.File(long_name, mode="w") as handle:
        handle.create_dataset("x" * 40, data=np.arange(1))
    with pytest.raises(
        ResourceLimitError, match="^HDF5 object metadata exceeds maxMetadataBytes=32$"
    ):
        validate_hdf5_file(long_name, limits=SourceLimits(maxMetadataBytes=32))

    group_data = tmp_path / "group-data.h5"
    with h5py.File(group_data, mode="w") as handle:
        group = handle.create_group("matrix")
        group.create_group("data")
        group.create_dataset("indices", data=np.arange(1))
        group.create_dataset("indptr", data=np.arange(2))
    with pytest.raises(
        MatrixSourceError, match="^HDF5 path /matrix/data is not a dataset$"
    ):
        HDF5CompressedMatrixSource(
            group_data,
            "matrix",
            physical_shape=(1, 1),
            physical_layout="csr",
            physical_order="cell_by_feature",
        )


def _memory_fragments(**replaced: Any) -> dict[str, Any]:
    """Seven unpacked fragments of three cells on chr1 (five) and chr2 (two)."""
    slots: dict[str, Any] = {
        "version": ["unpacked-fragments-v2"],
        "cell": np.asarray([0, 1, 0, 2, 1, 2, 0], dtype=np.int32),
        "start": np.asarray([0, 5, 10, 12, 20, 1, 4], dtype=np.int32),
        "end": np.asarray([10, 15, 20, 18, 30, 9, 12], dtype=np.int32),
        "end_max": np.asarray([30], dtype=np.int32),
        "chr_ptr": np.asarray([0, 5, 5, 7], dtype=np.float64),
        "chr_names": ["chr1", "chr2"],
        "cell_names": ["c1", "c2", "c3"],
    }
    slots.update(replaced)
    return {"class": ["UnpackedMemFragments", "IterableFragments"], "slots": slots}


def _fragment_records(source: Any) -> list[tuple[int, int, int, int]]:
    return [
        (chromosome, int(cell), int(start), int(end))
        for chromosome in range(len(source.chromosomeNames))
        for block in source.iter_chromosome(chromosome)
        for cell, start, end in zip(
            block.cellIds, block.starts, block.ends, strict=True
        )
    ]


_FRAGMENT_RECORDS = [
    (0, 0, 0, 10),
    (0, 1, 5, 15),
    (0, 0, 10, 20),
    (0, 2, 12, 18),
    (0, 1, 20, 30),
    (1, 2, 1, 9),
    (1, 0, 4, 12),
]


def test_memory_fragment_arrays_are_coerced_to_unsigned_integers() -> None:
    # Pointers are uint64 in version 2; int64 R doubles and integers convert.
    for pointers in (
        np.asarray([0, 5, 5, 7], dtype=np.int64),
        np.asarray([0, 5, 5, 7], dtype=np.float64),
    ):
        source = fragment_source_from_slots(_memory_fragments(chr_ptr=pointers))
        assert _fragment_records(source) == _FRAGMENT_RECORDS
    wide_cells = np.asarray([0, 1, 0, 2, 1, 2, 0], dtype=np.int64)
    source = fragment_source_from_slots(_memory_fragments(cell=wide_cells))
    assert _fragment_records(source) == _FRAGMENT_RECORDS

    cases: tuple[tuple[dict[str, Any], type[Exception], str], ...] = (
        (
            {"chr_ptr": np.asarray([0, -5, 5, 7], dtype=np.int64)},
            MatrixSourceError,
            r"^array at \$@chr_ptr contains a negative value$",
        ),
        (
            {"cell": np.asarray([0, 1, 0, 2, 1, 2, -1], dtype=np.int64)},
            MatrixSourceError,
            r"^array at \$@cell contains a negative value$",
        ),
        (
            {"cell": np.asarray([0, 1, 0, 2, 1, 2, 2**33], dtype=np.int64)},
            MatrixSourceError,
            r"^array at \$@cell exceeds uint32$",
        ),
        (
            {"chr_ptr": np.asarray([0, 5.5, 5.5, 7])},
            MatrixSourceError,
            r"^array at \$@chr_ptr must contain finite unsigned integers$",
        ),
        (
            {
                "version": ["unpacked-fragments-v1"],
                "chr_ptr": np.asarray([0, 5, 5, 2.0**33]),
            },
            MatrixSourceError,
            r"^array at \$@chr_ptr cannot be represented exactly as uint32$",
        ),
        (
            {"cell": np.asarray(["c1"] * 7)},
            TypeError,
            r"^array at \$@cell must contain numeric integers$",
        ),
    )
    for replaced, error_type, message in cases:
        with pytest.raises(error_type, match=message):
            fragment_source_from_slots(_memory_fragments(**replaced))


def test_fragment_pointers_and_required_arrays_are_validated() -> None:
    cases: tuple[tuple[dict[str, Any], SourceLimits, type[Exception], str], ...] = (
        (
            {"chr_ptr": np.asarray([0, 5, 5], dtype=np.float64)},
            SourceLimits(),
            MatrixSourceError,
            "^BPCells chr_ptr must contain start/end pairs$",
        ),
        (
            {},
            SourceLimits(maxMetadataBytes=16),
            ResourceLimitError,
            "^BPCells chr_ptr exceeds maxMetadataBytes=16$",
        ),
        (
            {"chr_ptr": np.asarray([0, 5, 5, 3], dtype=np.float64)},
            SourceLimits(),
            MatrixSourceError,
            "^BPCells chr_ptr chromosome 1 has decreasing bounds$",
        ),
        # With one record per block, unsorted starts span two blocks.
        (
            {
                "start": np.asarray([5, 0, 10, 12, 20, 1, 4], dtype=np.int32),
                "end": np.asarray([15, 10, 20, 18, 30, 9, 12], dtype=np.int32),
            },
            SourceLimits(compressedChunkNnz=1),
            MatrixSourceError,
            "^fragment starts are not sorted on chromosome 0$",
        ),
    )
    for replaced, limits, error_type, message in cases:
        with pytest.raises(error_type, match=message):
            fragment_source_from_slots(_memory_fragments(**replaced), limits=limits)

    for missing, message in (
        ("end_max", "^BPCells numeric array 'end_max' is missing$"),
        ("chr_names", "^BPCells text array 'chr_names' is missing$"),
    ):
        specification = _memory_fragments()
        del specification["slots"][missing]
        with pytest.raises(MatrixSourceError, match=message):
            fragment_source_from_slots(specification)


def test_packed_fragment_ends_must_fit_uint32() -> None:
    def packed(lengths: list[int]) -> dict[str, Any]:
        slots: dict[str, Any] = {
            "version": ["packed-fragments-v1"],
            "chr_ptr": np.asarray([0, 2], dtype=np.float64),
            "end_max": np.asarray([2**32 - 1], dtype=np.uint32).view(np.int32),
            "chr_names": ["chr1"],
            "cell_names": ["c1"],
        }
        for name, values, transform in (
            ("cell", [0, 0], "plain"),
            ("start", [2**32 - 20, 2**32 - 5], "d1"),
            ("end", lengths, "plain"),
        ):
            data, indexes, _, starts = _encode_bp128(values, transform)
            slots[f"{name}_data"] = data.view(np.int32)
            slots[f"{name}_idx"] = indexes.view(np.int32)
            if name == "start":
                slots["start_starts"] = starts.view(np.int32)
        return {"class": ["PackedMemFragments", "IterableFragments"], "slots": slots}

    # Ends are stored as lengths; the last fragment may end exactly at 2**32 - 1.
    fitting = fragment_source_from_slots(packed([10, 4]))
    assert _fragment_records(fitting) == [
        (0, 0, 2**32 - 20, 2**32 - 10),
        (0, 0, 2**32 - 5, 2**32 - 1),
    ]
    with pytest.raises(
        MatrixSourceError, match="^packed fragment end coordinate overflows uint32$"
    ):
        fragment_source_from_slots(packed([10, 5]))


def test_fragment_stores_and_wrappers_guard_their_inputs() -> None:
    from scarf._readers._seurat.fragments import (
        CellMappedFragmentSource,
        FragmentBlock,
        MergedFragmentSource,
        StoredFragmentSource,
        _MemoryArrayStore,
        _memory_dtypes,
    )

    slots = _memory_fragments()["slots"]
    version = "unpacked-fragments-v2"
    # The factory only asks the store for numeric arrays in bounded windows.
    store = _MemoryArrayStore(
        slots, version, _memory_dtypes(version), SourceLimits(), "$"
    )
    with pytest.raises(MatrixSourceError, match="^BPCells array 'chr_names' is not"):
        store.numeric_info("chr_names")
    with pytest.raises(IndexError, match=r"window \[5, 9\) is outside \[0, 7\)$"):
        store.read_numeric("cell", 5, 9)
    custom = _MemoryArrayStore(slots, "custom-fragments-v9", {}, SourceLimits(), "$")
    with pytest.raises(
        MatrixSourceError, match="^unsupported BPCells fragment format 'custom-"
    ):
        StoredFragmentSource(custom, object_path="$", class_name="Custom")

    base = fragment_source_from_slots(_memory_fragments())
    with pytest.raises(MatrixSourceError, match="cell mapping has an invalid length$"):
        CellMappedFragmentSource(base, np.zeros(2, dtype=np.int64), ["merged"])

    def block(cells: list[int]) -> Any:
        values = np.asarray(cells, dtype=np.uint32)
        return FragmentBlock(values, values, values + 1)

    shifted = MergedFragmentSource._offset_cells(block([0, 1]), 2**32 - 2)
    np.testing.assert_array_equal(shifted.cellIds, [2**32 - 2, 2**32 - 1])
    with pytest.raises(MatrixSourceError, match="cell IDs overflow uint32$"):
        MergedFragmentSource._offset_cells(block([0, 1]), 2**32 - 1)


def test_fragment_directories_read_their_names_and_validate_slots(
    tmp_path: Path,
) -> None:
    payload = _fragment_payload(packed=False, version=2)
    _write_fragment_directory(tmp_path / "fragments", payload, version=2)
    _write_fragment_directory(
        tmp_path / "future", {**payload, "version": "packed-fragments-v7"}, version=2
    )
    source = fragment_source_from_slots(
        {
            "class": ["FragmentsDir", "IterableFragments"],
            "slots": {"dir": "fragments", "compressed": False},
        },
        sidecar_root=tmp_path,
    )
    # Without override slots, the names come from the directory itself.
    assert source.chromosomeNames == ("chr1", "chr2")
    assert source.cellNames == ("c1", "c2", "c3")
    assert _fragment_records(source) == _FRAGMENT_RECORDS

    cases: tuple[tuple[dict[str, Any], Path | None, type[Exception], str], ...] = (
        (
            {"dir": "fragments", "compressed": False},
            None,
            UnsafeSidecarError,
            r"^sidecar path at \$@dir needs an anchor directory$",
        ),
        (
            {"dir": "future", "compressed": True},
            tmp_path,
            MatrixSourceError,
            "^unsupported BPCells fragment format 'packed-fragments-v7'$",
        ),
        (
            {"dir": "fragments"},
            tmp_path,
            MatrixSourceError,
            r"^fragment source at \$ has no compressed slot$",
        ),
    )
    for slots, root, error_type, message in cases:
        with pytest.raises(error_type, match=message):
            fragment_source_from_slots(
                {"class": ["FragmentsDir", "IterableFragments"], "slots": slots},
                sidecar_root=root,
            )


def test_fragment_read_wraps_coordinate_overflow() -> None:
    from scarf._readers._seurat.fragments import ShiftedFragmentSource
    from scarf._readers._seurat.sources import release_temporary_storage

    base = fragment_source_from_slots(_memory_fragments())
    source = build_matrix_operation(
        {
            "operation": "fragment-derived",
            "matrixType": "PeakMatrix",
            "fragments": ShiftedFragmentSource(base, 2**63, 0),
            "chrId": [0],
            "start": [0],
            "end": [10],
            "chrLevels": list(base.chromosomeNames),
            "mode": "insertions",
        }
    )
    try:
        with pytest.raises(
            MatrixSourceError, match="^fragment-derived count overflows uint32$"
        ) as caught:
            source.read_cells(0, 1)
        assert isinstance(caught.value.__cause__, OverflowError)
    finally:
        release_temporary_storage(source)


def test_fragment_derived_builder_validates_its_specification() -> None:
    base = fragment_source_from_slots(_memory_fragments())

    def build(**replaced: Any) -> MatrixSource:
        specification: dict[str, Any] = {
            "operation": "fragment-derived",
            "matrixType": "PeakMatrix",
            "fragments": base,
            "chrId": [0],
            "start": [0],
            "end": [10],
            "chrLevels": ["chr1", "chr2"],
            "mode": "insertions",
        }
        specification.update(replaced)
        return build_matrix_operation(specification)

    # Peak [0, 10) holds both endpoints of c1's first fragment and c2's start.
    np.testing.assert_array_equal(build().read_cells(0, 3).toarray(), [[2], [1], [0]])
    cases: tuple[tuple[dict[str, Any], type[Exception], str], ...] = (
        (
            {"fragments": 5},
            TypeError,
            r"^fragment input at \$@fragments is not a FragmentSource$",
        ),
        (
            {"start": None, "mode": None},
            MatrixSourceError,
            r"^PeakMatrix at \$ is missing starts, mode$",
        ),
        (
            {"matrixType": None, "chrLevels": None},
            MatrixSourceError,
            r"^fragment matrix at \$ is missing chromosome_levels$",
        ),
        (
            {"matrixType": "GeneMatrix"},
            UnsupportedMatrixOperation,
            "unknown fragment-derived matrix class",
        ),
        (
            {"tileWidths": [5]},
            MatrixSourceError,
            "^PeakMatrix cannot contain tile widths$",
        ),
        # Two whole chromosomes of one-base tiles need 2**32 + 9 features.
        (
            {
                "matrixType": "TileMatrix",
                "chrId": [0, 1],
                "start": [0, 0],
                "end": [2**32 - 1, 10],
                "tileWidths": [1, 1],
            },
            ResourceLimitError,
            r"^TileMatrix at \$ exceeds uint32 feature capacity$",
        ),
        # Exactly 2**32 - 1 tiles fit uint32 and then meet the feature limit.
        (
            {
                "matrixType": "TileMatrix",
                "chrId": [0, 1],
                "start": [0, 0],
                "end": [2**32 - 11, 10],
                "tileWidths": [1, 1],
            },
            ResourceLimitError,
            f"^feature count {2**32 - 1} exceeds maxFeatures=",
        ),
    )
    for replaced, error_type, message in cases:
        with pytest.raises(error_type, match=message):
            build(**replaced)
    with pytest.raises(TypeError, match="is not a FragmentSource$"):
        FragmentDerivedMatrixSource(
            object(),  # type: ignore[arg-type]
            matrix_type="PeakMatrix",
            chromosome_ids=[0],
            starts=[0],
            ends=[1],
            chromosome_levels=["chr1"],
            mode="insertions",
        )
    limits = SourceLimits(maxMetadataBytes=base.residentBytes + 10)
    with pytest.raises(
        ResourceLimitError,
        match=f"^fragment-derived metadata exceeds maxMetadataBytes={limits.maxMetadataBytes}$",
    ):
        build_matrix_operation(
            {
                "operation": "fragment-derived",
                "matrixType": "PeakMatrix",
                "fragments": base,
                "chrId": [0],
                "start": [0],
                "end": [10],
                "chrLevels": ["chr1", "chr2"],
                "mode": "insertions",
            },
            limits=limits,
        )


def test_peak_counts_ignore_empty_fragment_blocks() -> None:
    from scarf._readers._seurat.fragments import FragmentBlock

    base = fragment_source_from_slots(_memory_fragments())

    class _Gappy:
        """A custom source that yields an empty block before every block."""

        chromosomeNames = base.chromosomeNames
        cellNames = base.cellNames
        recordCount = base.recordCount
        residentBytes = base.residentBytes
        metadataBytes = base.metadataBytes
        blockWorkingBytes = base.blockWorkingBytes

        def iter_chromosome(self, chromosome_id: int) -> Any:
            empty = np.empty(0, dtype=np.uint32)
            for block in base.iter_chromosome(chromosome_id):
                yield FragmentBlock(empty, empty, empty)
                yield block

    assert isinstance(_Gappy(), FragmentSource)
    for mode in ("insertions", "overlaps"):
        counts = [
            build_matrix_operation(
                {
                    "operation": "fragment-derived",
                    "matrixType": "PeakMatrix",
                    "fragments": fragments,
                    "chrId": [0, 0, 1],
                    "start": [0, 11, 0],
                    "end": [10, 14, 10],
                    "chrLevels": ["chr1", "chr2"],
                    "mode": mode,
                }
            )
            .read_cells(0, 3)
            .toarray()
            for fragments in (base, _Gappy())
        ]
        np.testing.assert_array_equal(counts[1], counts[0])
    np.testing.assert_array_equal(counts[0], [[1, 1, 1], [1, 1, 0], [0, 1, 1]])


def test_fragment_matrix_without_cells_prepares_no_storage(tmp_path: Path) -> None:
    from scarf._readers._seurat.sources import prepare_matrix_sources

    empty = np.zeros(0, dtype=np.int32)
    fragments = fragment_source_from_slots(
        _memory_fragments(
            cell=empty,
            start=empty,
            end=empty,
            end_max=empty,
            chr_ptr=np.asarray([0, 0], dtype=np.float64),
            chr_names=["chr1"],
            cell_names=[],
        )
    )
    source = build_matrix_operation(
        {
            "operation": "fragment-derived",
            "matrixType": "PeakMatrix",
            "fragments": fragments,
            "chrId": [0],
            "start": [0],
            "end": [10],
            "chrLevels": ["chr1"],
            "mode": "insertions",
        }
    )
    source._tempDir = tmp_path
    assert source.shape == (1, 0)
    prepare_matrix_sources(source)
    assert source._rowStore is None
    assert list(tmp_path.iterdir()) == []
    assert source.read_cells(0, 0).shape == (0, 1)


# A mapping where the factory reads a vector raises MatrixSourceError at the
# node's path, never a KeyError from slicing the mapping. Vector reads share the
# check that test_seurat_values.py tests; dimnames are checked where they enter.
_SLOT_VALUES = np.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])


def _dense_slots(*, names: bool = False) -> dict[str, Any]:
    slots: dict[str, Any] = {
        ".Data": _SLOT_VALUES.reshape(-1, order="F").tolist(),
        "dim": list(_SLOT_VALUES.shape),
    }
    if names:
        slots["dimnames"] = [["f0", "f1"], ["c0", "c1", "c2"]]
    return slots


def _dense(*, names: bool = False) -> dict[str, Any]:
    return {"class": ["matrix", "array"], "slots": _dense_slots(names=names)}


def _node(classes: str | list[str], **slots: Any) -> dict[str, Any]:
    return {"class": classes, "slots": slots}


_DELAYED = _node(["DelayedMatrix", "DelayedArray"], seed=_dense(names=True))

_MAPPING_VALUES: dict[str, tuple[dict[str, Any], str]] = {
    "dimnames_row_axis": (
        _node(
            "DelayedMatrix",
            seed={
                "class": "matrix",
                "slots": {**_dense_slots(), "dimnames": [{"f0": 1}, None]},
            },
        ),
        "row names in dimnames at assays/RNA/counts@seed must be a vector, "
        "not a mapping",
    ),
    "rename_column_axis": (
        _node(
            ["RenameDims", "IterableMatrix"],
            matrix=_dense(),
            dimnames=[["x", "y"], {"p": 1}],
            transpose=False,
        ),
        "column names in dimnames at assays/RNA/counts must be a vector, not a mapping",
    ),
    "subset_index": (
        _node("DelayedSubset", seed=_DELAYED, index=[{"rows": 1}, None]),
        "vector at index[[1]] at assays/RNA/counts is a mapping, not a vector",
    ),
}


@pytest.mark.parametrize("case", sorted(_MAPPING_VALUES))
def test_mapping_values_raise_matrix_source_errors(case: str) -> None:
    spec, message = _MAPPING_VALUES[case]
    with pytest.raises(MatrixSourceError, match=re.escape(message)):
        matrix_source_from_slots(spec, object_path="assays/RNA/counts")


def _blockwise_bp128(
    data: NDArray[Any],
    indexes: NDArray[Any],
    count: int,
    *,
    transform: str = "plain",
    starts: NDArray[Any] | None = None,
    start: int = 0,
    stop: int | None = None,
) -> NDArray[np.uint32]:
    """Decode one block at a time, as BP128 decoding did before bulk decoding."""
    from scarf._readers._seurat.bpcells import _unpack_bp128_block

    stop = count if stop is None else stop
    expanded = np.asarray(indexes).astype(np.uint64)
    packed = np.asarray(data)
    blocks: list[NDArray[np.uint32]] = []
    for block in range(start // 128, (stop - 1) // 128 + 1):
        word_start, word_stop = int(expanded[block]), int(expanded[block + 1])
        if (word_stop - word_start) % 4:
            raise MatrixSourceError("not divisible by four")
        values = _unpack_bp128_block(
            packed[word_start:word_stop], (word_stop - word_start) // 4
        )
        if transform == "m1":
            widened = values.astype(np.uint64) + 1
            if np.any(widened > np.iinfo(np.uint32).max):
                raise MatrixSourceError("BP128 m1 decode overflows uint32")
            values = widened.astype(np.uint32)
        elif transform == "d1":
            assert starts is not None
            unsigned = np.cumsum(values.astype(np.uint64), dtype=np.uint64)
            unsigned += np.uint64(int(starts[block]))
            values = (unsigned & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        elif transform == "d1z":
            assert starts is not None
            encoded = values.astype(np.uint64)
            deltas = (encoded >> np.uint64(1)).astype(np.int64) ^ -(
                (encoded & np.uint64(1)).astype(np.int64)
            )
            decoded = np.cumsum(deltas, dtype=np.int64)
            decoded += int(starts[block])
            if np.any(decoded < 0) or np.any(decoded > np.iinfo(np.uint32).max):
                raise MatrixSourceError("BP128 d1z decode leaves uint32 range")
            values = decoded.astype(np.uint32)
        blocks.append(values)
    local_start = start - (start // 128) * 128
    return np.concatenate(blocks)[local_start : local_start + stop - start]


def _bp128_stream(n_values: int, transform: str, seed: int) -> NDArray[np.uint32]:
    """Return values whose blocks span every bit width, including zero."""
    rng = np.random.default_rng(seed)
    widths = rng.integers(0, 33, size=-(-n_values // 128))
    widths[::7] = 0
    if transform == "d1z":
        widths = np.minimum(widths, 20)
    high = np.left_shift(np.uint64(1), widths.astype(np.uint64)) - np.uint64(1)
    values = (
        rng.integers(0, 2**63, size=(widths.size, 128), dtype=np.uint64)
        % (high[:, None] + np.uint64(1))
    ).astype(np.uint32)
    if transform == "m1":
        values = np.minimum(values, np.iinfo(np.uint32).max - 1) + 1
    elif transform == "d1z":
        # Starts far from zero keep every signed delta inside uint32.
        values = values + np.uint32(2**31)
        values[:, 0] = np.uint32(2**31)
    return values.reshape(-1)[:n_values]


@pytest.mark.parametrize("transform", ["plain", "m1", "d1", "d1z"])
@pytest.mark.parametrize("n_values", [1, 127, 128, 129, 70_000, 140_001])
def test_bulk_bp128_decode_matches_block_by_block(transform, n_values) -> None:
    values = _bp128_stream(n_values, transform, seed=n_values)
    data, indexes, offsets, starts = _encode_bp128(values, transform)
    if transform not in {"d1", "d1z"}:
        starts = None
    rng = np.random.default_rng(n_values + 1)
    windows = [(0, n_values)] + [
        tuple(sorted(rng.integers(0, n_values + 1, size=2))) for _ in range(6)
    ]
    for start, stop in windows:
        if start == stop:
            continue
        decoded = decode_bp128(
            data,
            indexes,
            n_values,
            index_offsets=offsets,
            transform=transform,
            starts=starts,
            start=start,
            stop=stop,
        )
        expected = _blockwise_bp128(
            data,
            indexes,
            n_values,
            transform=transform,
            starts=starts,
            start=start,
            stop=stop,
        )
        assert decoded.dtype == np.uint32
        np.testing.assert_array_equal(decoded, expected)
        if transform != "d1":
            np.testing.assert_array_equal(decoded, values[start:stop])


def test_bulk_bp128_d1_wraps_modulo_32_bits_like_block_by_block() -> None:
    # Fragment starts restart at a chromosome boundary inside one block.
    values = np.r_[
        np.arange(2**32 - 200, 2**32 - 100, dtype=np.uint64),
        np.arange(0, 156, dtype=np.uint64),
    ].astype(np.uint32)
    data, indexes, offsets, starts = _encode_bp128(values, "d1")
    for start_dtype in (np.uint32, np.uint64, np.int64):
        block_starts = starts.astype(start_dtype)
        decoded = decode_bp128(
            data, indexes, values.size, transform="d1", starts=block_starts
        )
        np.testing.assert_array_equal(decoded, values)
        np.testing.assert_array_equal(
            decoded,
            _blockwise_bp128(
                data, indexes, values.size, transform="d1", starts=block_starts
            ),
        )


@pytest.mark.parametrize(
    ("transform", "starts", "message"),
    [
        # A negative d1 start, and a d1z start past int64, fail as NumPy 2
        # fails to convert them. NumPy 1.26 would wrap the first into uint64
        # and add the second as float64.
        (
            "d1",
            np.asarray([0, -1], dtype=np.int64),
            "Python integer -1 out of bounds for uint64",
        ),
        (
            "d1z",
            np.asarray([0, 2**63], dtype=np.uint64),
            "Python integer 9223372036854775808 out of bounds for int64",
        ),
    ],
)
def test_bulk_bp128_decode_leaves_unaddable_starts_to_block_by_block(
    transform, starts, message
) -> None:
    # Zero deltas decode the first block to its start, zero, so the second
    # block's start is the first value that cannot be added.
    values = np.zeros(256, dtype=np.uint32)
    data, indexes, _offsets, _starts = _encode_bp128(values, "plain")

    with pytest.raises(OverflowError) as refused:
        decode_bp128(data, indexes, 256, transform=transform, starts=starts)
    assert str(refused.value) == message
    # A window of the second block alone fails the same way, and the first
    # block, whose start can be added, still decodes.
    with pytest.raises(OverflowError, match=f"^{message}$"):
        decode_bp128(data, indexes, 256, transform=transform, starts=starts, start=128)
    np.testing.assert_array_equal(
        decode_bp128(data, indexes, 256, transform=transform, starts=starts, stop=128),
        np.zeros(128, dtype=np.uint32),
    )


@pytest.mark.parametrize(
    ("transform", "start", "message"),
    [
        # The largest start that each transform converts is added, so the
        # decode goes on to the failure after it: the malformed second block,
        # or a sum that leaves uint32.
        ("d1", 2**64 - 1, "block 1 word count 3 is not divisible by four"),
        ("d1z", 2**32 - 1, "block 1 word count 3 is not divisible by four"),
        ("d1z", 2**63 - 1, "d1z decode leaves uint32 range"),
    ],
)
def test_bp128_block_by_block_decode_adds_the_largest_starts(
    transform, start, message
) -> None:
    # A malformed second block sends the window to the block by block decoder.
    block, block_indexes, _offsets, _starts = _encode_bp128(
        np.zeros(128, dtype=np.uint32), "plain"
    )
    data = np.r_[block, np.zeros(3, dtype=np.uint32)]
    indexes = np.r_[block_indexes, data.size].astype(np.uint32)
    starts = np.asarray([start, 0], dtype=np.uint64)

    with pytest.raises(MatrixSourceError, match=f"{message}$"):
        decode_bp128(data, indexes, 256, transform=transform, starts=starts)
    if start != 2**63 - 1:
        # The first block alone decodes to its start: d1 keeps the low 32
        # bits of the sum, as unsigned deltas wrap.
        np.testing.assert_array_equal(
            decode_bp128(
                data, indexes, 256, transform=transform, starts=starts, stop=128
            ),
            np.full(128, 2**32 - 1, dtype=np.uint32),
        )


@pytest.mark.parametrize("shape", [(-1, 2), (2, 2**32), (2**40, 1)])
def test_bpcells_memory_matrix_refuses_a_dimension_outside_uint32(shape) -> None:
    # NumPy 2 refuses to store such a Python integer as uint32. NumPy 1.26
    # would wrap it: 2**32 features would read as none.
    outside = shape[0] if not 0 <= shape[0] < 2**32 else shape[1]
    with pytest.raises(
        OverflowError, match=f"^Python integer {outside} out of bounds for uint32$"
    ):
        BPCellsMemoryMatrixSource(
            "unpacked-uint-matrix-v2",
            {
                "idxptr": np.zeros(2, dtype=np.uint64),
                "index": np.zeros(0, dtype=np.uint32),
                "val": np.zeros(0, dtype=np.uint32),
            },
            shape=shape,
            storage_order="col",
        )


def test_bp128_decode_reports_the_first_failing_block() -> None:
    # Block zero overflows m1 and block one is malformed: block zero fails.
    maximum_block = _pack_bp128_block(
        np.full(128, np.iinfo(np.uint32).max, dtype=np.uint32)
    )
    data = np.r_[maximum_block, np.zeros(3, dtype=np.uint32)]
    indexes = np.asarray([0, maximum_block.size, data.size], dtype=np.uint32)

    with pytest.raises(MatrixSourceError, match="m1 decode overflows"):
        decode_bp128(data, indexes, 256, transform="m1")
    with pytest.raises(MatrixSourceError, match="not divisible by four"):
        decode_bp128(data, indexes, 256, transform="m1", start=128)


@pytest.mark.parametrize("transform", ["plain", "m1", "d1", "d1z"])
def test_block_by_block_bp128_decode_matches_the_bulk_decode(monkeypatch, transform):
    import scarf._readers._seurat.bpcells as bpcells_module

    # Only windows that cannot decode in bulk take the block-by-block path,
    # and each of those fails at some block; here every window takes it.
    values = _bp128_stream(1000, transform, seed=7)
    data, indexes, offsets, starts = _encode_bp128(values, transform)
    if transform not in {"d1", "d1z"}:
        starts = None
    windows = [(0, 1000), (121, 143), (127, 513), (999, 1000)]
    bulk = [
        decode_bp128(
            data,
            indexes,
            1000,
            index_offsets=offsets,
            transform=transform,
            starts=starts,
            start=start,
            stop=stop,
        )
        for start, stop in windows
    ]
    monkeypatch.setattr(bpcells_module, "_decodes_in_bulk", lambda *_args: False)
    for (start, stop), expected in zip(windows, bulk, strict=True):
        decoded = decode_bp128(
            data,
            indexes,
            1000,
            index_offsets=offsets,
            transform=transform,
            starts=starts,
            start=start,
            stop=stop,
        )
        assert decoded.dtype == np.uint32
        np.testing.assert_array_equal(decoded, expected)
        if transform != "d1":
            np.testing.assert_array_equal(decoded, values[start:stop])

    # A d1z start that takes a value below zero fails as in bulk.
    negative = _pack_bp128_block(np.r_[np.uint32(1), np.zeros(127, dtype=np.uint32)])
    with pytest.raises(
        MatrixSourceError, match="^BP128 d1z decode leaves uint32 range$"
    ):
        decode_bp128(
            negative,
            np.asarray([0, negative.size], dtype=np.uint32),
            1,
            transform="d1z",
            starts=np.asarray([0], dtype=np.uint32),
        )


def test_bpcells_indexes_are_validated_at_the_first_read_of_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scarf._readers._seurat.bpcells as bpcells_module

    values = np.asarray([[1, 0, 2, 0], [3, 4, 0, 5], [0, 6, 7, 8]], dtype=np.uint32)
    payload = _bpcells_payload(values, packed=True, version=2, storage_order="col")
    arrays = {
        name: value
        for name, value in payload.items()
        if name not in {"version", "storage_order", "row_names", "col_names"}
    }
    # Feature index 3 lies outside the three features of the matrix.
    _, rows, _ = _matrix_arrays(values, "col")
    rows[-1] = 3
    (
        arrays["index_data"],
        arrays["index_idx"],
        arrays["index_idx_offsets"],
        arrays["index_starts"],
    ) = _encode_bp128(rows, "d1z")
    decoded: list[tuple[int, int]] = []
    original_decode = bpcells_module.decode_bp128

    def counted_decode(*args: Any, **kwargs: Any) -> NDArray[np.uint32]:
        decoded.append((kwargs["start"], kwargs["stop"]))
        return original_decode(*args, **kwargs)

    monkeypatch.setattr(bpcells_module, "decode_bp128", counted_decode)

    def memory(index_arrays: dict[str, Any]) -> BPCellsMemoryMatrixSource:
        return BPCellsMemoryMatrixSource(
            payload["version"],
            {**arrays, **index_arrays},
            shape=values.shape,
            storage_order="col",
        )

    corrupt = memory({})
    # Opening a matrix decodes no stored entry.
    assert decoded == []
    with pytest.raises(
        MatrixSourceError, match="BPCells index contains an out-of-range"
    ):
        corrupt.read_cells(0, 1)
    with pytest.raises(
        MatrixSourceError, match="BPCells index contains an out-of-range"
    ):
        corrupt.read_cells(0, 4)

    valid = memory(
        dict(
            zip(
                ("index_data", "index_idx", "index_idx_offsets", "index_starts"),
                _encode_bp128(_matrix_arrays(values, "col")[1], "d1z"),
                strict=True,
            )
        )
    )
    decoded.clear()
    np.testing.assert_array_equal(valid.read_cells(1, 3).toarray(), values.T[1:3])
    # The first read checks every index once; later reads decode only theirs.
    checked = decoded.copy()
    np.testing.assert_array_equal(valid.read_cells(0, 4).toarray(), values.T)
    assert decoded[len(checked) :] == [(0, 8), (0, 8)]


# Edge paths of the matrix sources, from the tests of the H5AD reader's and
# the sources' validation paths.


def test_matrix_source_bases_are_abstract() -> None:
    with pytest.raises(TypeError, match="abstract"):
        BaseMatrixSource((1, 1), np.float32, is_sparse=False)


def test_source_preparation_reaches_sources_inside_subassignments(tmp_path) -> None:
    values = np.arange(12, dtype=np.float64).reshape(3, 4)
    replacement = csc_matrix(np.array([[7.0, 0.0], [9.0, 8.0]]))
    transposed = TransposeMatrixSource(
        CscMatrixSource(
            replacement.data, replacement.indices, replacement.indptr, (2, 2)
        )
    )
    transposed._tempDir = tmp_path
    source = DelayedSubassignmentMatrixSource(
        DenseMatrixSource(values),
        [Subassignment([0], [0], -1.0), Subassignment([1, 2], [2, 3], transposed)],
    )
    expected = values.T.copy()
    expected[0, 0] = -1.0
    expected[np.ix_([2, 3], [1, 2])] = replacement.toarray()
    try:
        # A scalar assignment holds no source; the sparse transpose inside the
        # other assignment is converted once into temporary row storage.
        prepare_matrix_sources(source)
        assert len(list(tmp_path.iterdir())) == 1
        np.testing.assert_array_equal(source.read_cells(0, 4), expected)
    finally:
        release_temporary_storage(source)
    assert list(tmp_path.iterdir()) == []


def test_transpose_of_an_in_memory_dense_matrix_needs_no_storage(tmp_path) -> None:
    values = np.arange(6, dtype=np.float32).reshape(2, 3)
    source = TransposeMatrixSource(DenseMatrixSource(values))
    source._tempDir = tmp_path
    prepare_matrix_sources(source)
    assert list(tmp_path.iterdir()) == []
    np.testing.assert_array_equal(source.read_cells(0, 2), values)


def test_dense_source_requires_an_array_with_a_shape_or_length() -> None:
    with pytest.raises(TypeError, match="must expose shape or len"):
        DenseMatrixSource(object())


class _MatrixLike:
    """A two-dimensional array-like whose column slices can misbehave."""

    dtype = np.dtype(np.float64)
    shape = (2, 3)

    def __init__(self, block: np.ndarray | None) -> None:
        self._block = block

    def __getitem__(self, key: Any) -> np.ndarray:
        if self._block is None:
            raise TypeError("no two-dimensional indexing")
        return self._block


def test_dense_source_requires_bounded_column_slices() -> None:
    with pytest.raises(MatrixSourceError, match="does not support bounded column"):
        DenseMatrixSource(_MatrixLike(None)).read_cells(0, 2)
    with pytest.raises(
        MatrixSourceError, match=r"dense block has shape \(2, 1\); expected \(2, 2\)"
    ):
        DenseMatrixSource(_MatrixLike(np.ones((2, 1)))).read_cells(0, 2)


def test_csc_pointers_are_checked_across_chunk_boundaries() -> None:
    limits = SourceLimits(compressedChunkNnz=2)
    source = CscMatrixSource([1, 2, 3], [0, 0, 0], [0, 1, 2, 3], (1, 3), limits=limits)
    np.testing.assert_array_equal(source.read_cells(0, 3).toarray(), [[1], [2], [3]])
    with pytest.raises(MatrixSourceError, match="p slot must be nondecreasing"):
        CscMatrixSource([1, 1, 1], [0, 0, 0], [0, 2, 1, 3], (1, 3), limits=limits)


def test_row_and_column_names_share_the_metadata_budget() -> None:
    # Each axis needs 18 bytes, one UTF-8 byte and an 8-byte reference per name.
    limits = SourceLimits(maxMetadataBytes=20)
    values = np.ones((2, 2))
    named = DenseMatrixSource(values, row_names=["a", "b"], limits=limits)
    assert named.row_names == ("a", "b")
    assert named.resident_bytes == 2 * 2 * 8 + 18
    with pytest.raises(ResourceLimitError, match="names exceed maxMetadataBytes=20"):
        DenseMatrixSource(
            values, row_names=["a", "b"], column_names=["c", "d"], limits=limits
        )


def test_layer_stitching_reads_unsorted_and_empty_layers() -> None:
    backwards = DenseMatrixSource(
        np.array([[1, 2, 3]]), row_names=["f1"], column_names=["c3", "c2", "c1"]
    )
    zeros = DenseMatrixSource(
        np.zeros((1, 3)), row_names=["f2"], column_names=["c1", "c2", "c3"]
    )
    stitched = LayerStitchMatrixSource(
        [backwards, zeros], row_names=["f1", "f2"], column_names=["c1", "c2", "c3"]
    )
    np.testing.assert_array_equal(
        stitched.read_cells(0, 3).toarray(), [[3, 0], [2, 0], [1, 0]]
    )
    np.testing.assert_array_equal(stitched.read_cells(1, 3).toarray(), [[2, 0], [1, 0]])


def test_renamed_source_counts_its_names_and_its_child() -> None:
    child = DenseMatrixSource(np.ones((2, 3)))
    renamed = RenamedMatrixSource(child, row_names=["f1", "f2"], column_names=None)
    assert renamed.row_names == ("f1", "f2")
    assert renamed.resident_bytes == child.resident_bytes + 2 * (2 + 8)
    np.testing.assert_array_equal(renamed.read_cells(0, 3), np.ones((3, 2)))
