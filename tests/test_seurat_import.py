"""A Seurat object imports into a store that holds what the object held.

Each object is serialized here as R serializes it, with the wire builder of
``test_seurat_reader``, from counts and columns that the test writes down.
``SeuratToZarr`` imports the object, and the store is compared with those
values: counts, ids, columns and dtypes. The tests also open the Seurat v5
object in ``tests/data``, which the tests did not write, and compare its
counts with the totals that Seurat stored for each cell.
"""

import bz2
import gzip
import lzma
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import zarr
import zstandard
from scipy.sparse import csc_matrix, csr_matrix
from tests.test_seurat_partial_import import (
    _classed,
    _dimreduc,
    _legacy,
    _real_bytes,
    _sct_object,
)
from tests.test_seurat_reader import (
    _FRAGMENT_COUNTS,
    _raw_char,
    _seurat_document,
    _Wire,
    _write_fragment_matrix_fixture,
)

import scarf
import scarf._readers.seurat as seurat_module
import scarf.writers as writers_module
from scarf._readers._rds import R_INT_NA, RdsClosedError, RType
from scarf._readers._seurat import ResourceLimitError, SourceLimits
from scarf._readers._sparse import SparseRowStore
from scarf._readers.seurat import SeuratImportError

V5_FIXTURE = Path(__file__).resolve().parent / "data" / "seurat_assay5_synthetic.rds"
# R's NA_real_: a NaN whose low word is 1954.
NA_REAL = bytes.fromhex("7ff00000000007a2")

CELLS = [f"AAAC{index:02d}-1" for index in range(11)]
GENES = ["GAPDH", "ACTB", "CD3E", "LYZ", "NKG7"]
# Counts of 11 cells (rows) and 5 genes, as the store holds them. The last
# gene has no count in the first batch of 8 cells.
COUNTS = np.array(
    [
        [3, 0, 1, 0, 0],
        [0, 0, 7, 2, 0],
        [1, 1, 0, 0, 0],
        [0, 5, 0, 0, 0],
        [0, 0, 0, 9, 0],
        [2, 0, 4, 0, 0],
        [0, 0, 0, 0, 0],
        [6, 1, 1, 1, 0],
        [0, 0, 2, 0, 8],
        [4, 0, 0, 0, 1],
        [0, 3, 0, 5, 12],
    ],
    dtype=np.int64,
)
UMAP = np.array([[0.5 * row, -1.25 * row + 3] for row in range(11)])
PLAIN_KINDS = set("Ubiuf")


def dgc(
    wire: _Wire,
    counts: np.ndarray,
    features: list[str] | None = None,
    cells: list[str] | None = None,
) -> bytes:
    """Serialize cells x features counts as the dgCMatrix that Seurat keeps.

    A dgCMatrix holds features x cells values as doubles, cell by cell.
    """
    matrix = csc_matrix(np.asarray(counts, dtype=np.float64).T)
    slots = [
        ("i", wire.integer_vector(matrix.indices.tolist())),
        ("p", wire.integer_vector(matrix.indptr.tolist())),
        ("Dim", wire.integer_vector(list(matrix.shape))),
    ]
    if features is not None:
        slots.append(("Dimnames", wire.dimnames(features, cells)))
    slots += [
        ("x", wire.real_vector(matrix.data.tolist())),
        ("factors", wire.vector([])),
        ("class", wire.string_vector(["dgCMatrix"])),
    ]
    return wire.s4(slots)


def dense(
    wire: _Wire,
    counts: np.ndarray,
    features: list[str] | None = None,
    cells: list[str] | None = None,
) -> bytes:
    """Serialize cells x features counts as an R integer matrix of features x cells."""
    values = np.asarray(counts).T
    return wire.matrix(
        values.flatten(order="F").tolist(), values.shape, rows=features, columns=cells
    )


def assay5(
    wire: _Wire,
    layers: dict[str, tuple[bytes, list[str]]],
    features: list[str],
    cells: list[str],
    feature_columns: list[tuple[str, bytes]] | None = None,
) -> bytes:
    """Serialize a Seurat v5 assay whose layers each hold some of its cells.

    ``layers`` maps a layer name to its matrix and to the cells of its
    columns. Every layer holds every feature.
    """
    names = list(layers)
    cell_map = [int(cell in layers[name][1]) for name in names for cell in cells]
    return wire.s4(
        [
            ("layers", wire.vector([node for node, _ in layers.values()], names=names)),
            ("cells", wire.logmap(cell_map, cells, names)),
            (
                "features",
                wire.logmap([1] * len(features) * len(names), features, names),
            ),
            ("meta.data", wire.data_frame(feature_columns or [], len(features))),
            ("class", wire.string_vector(["Assay5"])),
        ]
    )


def seurat_object(
    wire: _Wire,
    assays: dict[str, bytes],
    cells: list[str] = CELLS,
    *,
    metadata: list[tuple[str, bytes]] | None = None,
    active: str | None = None,
    identity: bytes | None = None,
    reductions: dict[str, bytes] | None = None,
) -> bytes:
    """Serialize a Seurat object of the given assays, columns and reductions."""
    if metadata is None:
        metadata = [("orig.ident", wire.string_vector(["s1"] * len(cells)))]
    reductions = reductions or {}
    return wire.document(
        wire.s4(
            [
                ("assays", wire.vector(list(assays.values()), names=list(assays))),
                ("meta.data", wire.data_frame(metadata, cells)),
                ("active.assay", wire.string_vector([active or next(iter(assays))])),
                (
                    "active.ident",
                    wire.factor([1] * len(cells), ["all"], names=cells)
                    if identity is None
                    else identity,
                ),
                (
                    "reductions",
                    wire.vector(list(reductions.values()), names=list(reductions)),
                ),
                ("class", wire.string_vector(["Seurat"])),
            ]
        )
    )


def rna_assay(wire: _Wire, counts: np.ndarray = COUNTS, **options) -> bytes:
    """A Seurat v3 or v4 assay with sparse counts of ``GENES`` in ``CELLS``."""
    cells = options.pop("cells", CELLS)
    features = options.pop("features", GENES)
    return _legacy(
        wire, counts=dgc(wire, counts, features, cells), features=features, **options
    )


def write_rds(path: Path, payload: bytes) -> Path:
    path.write_bytes(payload)
    return path


def import_seurat(
    rds_path: Path,
    zarr_path: Path,
    *,
    chunk_size: tuple[int, int] = (8, 4),
    batch_size: int | None = None,
    workspace: str | None = None,
    **reader_options,
) -> zarr.Group:
    """Import an RDS file with ``SeuratToZarr`` and return the store, opened to read."""
    reader = scarf.SeuratReader(rds_path, **reader_options)
    scarf.SeuratToZarr(
        reader, zarr_loc=str(zarr_path), workspace=workspace, chunk_size=chunk_size
    ).dump(batch_size=batch_size)
    return zarr.open(str(zarr_path), mode="r")


def store_arrays(store: zarr.Group) -> dict[str, tuple]:
    """Return the dtype, chunks and values of every array of a store, by path."""
    arrays = {}

    def visit(name: str, node) -> None:
        if isinstance(node, zarr.Array):
            arrays[name] = (node.dtype.str, node.chunks, node[:].tolist())

    store.visititems(visit)
    return arrays


def assert_plain_dtypes(store: zarr.Group) -> None:
    """Every array uses a dtype kind that Scarf 0.32.1 reads, without an object codec."""
    arrays = {}

    def visit(name: str, node) -> None:
        if isinstance(node, zarr.Array):
            arrays[name] = (node.dtype.kind, node.filters)

    store.visititems(visit)
    assert arrays
    assert {name: found for name, found in arrays.items() if found[1] is not None} == {}
    assert {kind for kind, _ in arrays.values()} <= PLAIN_KINDS, arrays


def columns_of(group: zarr.Group) -> dict[str, np.ndarray]:
    return {name: group[name][:] for name in group.array_keys()}


def full_object(wire: _Wire) -> bytes:
    """A Seurat v4 object with every kind of metadata column, a UMAP and identities."""
    metadata = [
        ("sequenced", wire.logical_vector([1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0])),
        (
            "doublet",
            wire.logical_vector([0, 1, R_INT_NA, 0, 0, 1, 0, 0, R_INT_NA, 0, 1]),
        ),
        ("lane", wire.integer_vector([1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6])),
        (
            "passage",
            wire.integer_vector([4, R_INT_NA, 4, 5, 5, 5, R_INT_NA, 7, 7, 7, 9]),
        ),
        (
            "score",
            _real_bytes(
                wire,
                [struct.pack(">d", 0.25 * row) for row in range(9)]
                + [NA_REAL, struct.pack(">d", float("nan"))],
                [],
            ),
        ),
        (
            "donor",
            wire.string_vector(
                [
                    "d1",
                    "d2",
                    None,
                    "d1",
                    "donor-three",
                    "d2",
                    "",
                    "d1",
                    None,
                    "d2",
                    "d1",
                ]
            ),
        ),
        (
            "cell_type",
            wire.factor(
                [1, 2, 3, R_INT_NA, 1, 1, 2, 3, 3, R_INT_NA, 2], ["B", "T", "NK cell"]
            ),
        ),
    ]
    # Idents are named by cell and stored here in reverse order of the cells.
    identity = wire.factor(
        [2, 1, 1, R_INT_NA, 2, 2, 1, 1, 2, 1, 2],
        ["rest", "stim"],
        names=CELLS[::-1],
    )
    feature_columns = wire.data_frame(
        [
            ("vst.mean", wire.real_vector([1.5, 0.9, 1.4, 1.5, 1.9])),
            ("vst.variable", wire.logical_vector([1, 0, 0, 1, 1])),
        ],
        GENES,
    )
    umap = _dimreduc(
        wire,
        values=UMAP.flatten(order="F").tolist(),
        rows=CELLS,
        columns=["UMAP_1", "UMAP_2"],
        key="UMAP_",
    )
    return seurat_object(
        wire,
        {"RNA": rna_assay(wire, meta_features=feature_columns)},
        metadata=metadata,
        identity=identity,
        reductions={"umap": umap},
    )


FULL_CELL_COLUMNS = {
    "sequenced": np.array([1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0], dtype=bool),
    "doublet": np.array([0, 1, np.nan, 0, 0, 1, 0, 0, np.nan, 0, 1]),
    "lane": np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6], dtype=np.int32),
    "passage": np.array([4, np.nan, 4, 5, 5, 5, np.nan, 7, 7, 7, 9]),
    "score": np.array([0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, np.nan, np.nan]),
    "donor": np.array(
        ["d1", "d2", "nan", "d1", "donor-three", "d2", "", "d1", "nan", "d2", "d1"]
    ),
    "cell_type": np.array(
        ["B", "T", "NK cell", "nan", "B", "B", "T", "NK cell", "NK cell", "nan", "T"]
    ),
    "active.ident": np.array(
        ["stim", "rest", "stim", "rest", "rest", "stim", "stim", "nan", "rest", "rest"]
        + ["stim"]
    ),
    "umap1": UMAP[:, 0],
    "umap2": UMAP[:, 1],
}


def test_a_v4_object_imports_its_counts_ids_columns_and_dtypes(
    tmp_path, load_datastore, scarf_warnings
):
    path = write_rds(tmp_path / "full.rds", full_object(_Wire()))
    store = import_seurat(path, tmp_path / "full.zarr")

    counts = store["RNA/counts"]
    assert (counts.dtype, counts.shape, counts.chunks) == (np.uint32, (11, 5), (8, 4))
    np.testing.assert_array_equal(counts[:], COUNTS)

    cell_columns = columns_of(store["cellData"])
    assert set(cell_columns) == {"I", "ids", "names", *FULL_CELL_COLUMNS}
    assert cell_columns["ids"].tolist() == CELLS
    assert cell_columns["names"].tolist() == CELLS
    assert cell_columns["I"].dtype == bool and cell_columns["I"].all()
    for name, expected in FULL_CELL_COLUMNS.items():
        assert cell_columns[name].dtype.kind == expected.dtype.kind, name
        np.testing.assert_array_equal(cell_columns[name], expected, err_msg=name)
    assert cell_columns["lane"].dtype == np.int32
    assert cell_columns["doublet"].dtype == np.float64

    feature_columns = columns_of(store["RNA/featureData"])
    assert set(feature_columns) == {"I", "ids", "names", "vst.mean", "vst.variable"}
    assert feature_columns["ids"].tolist() == GENES
    assert feature_columns["names"].tolist() == GENES
    np.testing.assert_array_equal(
        feature_columns["vst.mean"], [1.5, 0.9, 1.4, 1.5, 1.9]
    )
    assert feature_columns["vst.variable"].dtype == bool
    assert feature_columns["vst.variable"].tolist() == [True, False, False, True, True]
    assert_plain_dtypes(store)
    assert scarf_warnings == []

    ds = load_datastore(tmp_path / "full.zarr")
    assert ds.assay_names == ["RNA"]
    np.testing.assert_array_equal(ds.RNA.rawData.compute(), COUNTS)
    np.testing.assert_array_equal(ds.cells.fetch_all("RNA_nCounts"), COUNTS.sum(axis=1))
    np.testing.assert_array_equal(
        ds.cells.fetch_all("RNA_nFeatures"), (COUNTS > 0).sum(axis=1)
    )
    for name, expected in FULL_CELL_COLUMNS.items():
        np.testing.assert_array_equal(ds.cells.fetch_all(name), expected, err_msg=name)
    assert ds.RNA.feats.fetch_all("ids").tolist() == GENES
    np.testing.assert_array_equal(ds.RNA.feats.fetch_all("nCells"), (COUNTS > 0).sum(0))


def test_a_v5_assay_stitches_its_count_layers_into_the_cells_of_the_object(
    tmp_path, load_datastore
):
    wire = _Wire()
    # The two layers hold the cells at even and at odd positions.
    even, odd = CELLS[0::2], CELLS[1::2]
    assay = assay5(
        wire,
        {
            "counts.batch1": (dgc(wire, COUNTS[0::2]), even),
            "counts.batch2": (dense(wire, COUNTS[1::2]), odd),
        },
        GENES,
        CELLS,
        feature_columns=[("symbol", wire.string_vector(["a", "b", "c", "d", "e"]))],
    )
    path = write_rds(tmp_path / "v5.rds", seurat_object(wire, {"RNA": assay}))
    store = import_seurat(path, tmp_path / "v5.zarr", chunk_size=(4, 3))

    assert store["RNA/counts"].dtype == np.uint32
    np.testing.assert_array_equal(store["RNA/counts"][:], COUNTS)
    assert store["cellData/ids"][:].tolist() == CELLS
    assert store["RNA/featureData/ids"][:].tolist() == GENES
    assert store["RNA/featureData/symbol"][:].tolist() == ["a", "b", "c", "d", "e"]
    assert_plain_dtypes(store)
    ds = load_datastore(tmp_path / "v5.zarr")
    np.testing.assert_array_equal(ds.cells.fetch_all("RNA_nCounts"), COUNTS.sum(axis=1))


def test_an_sct_assay_imports_beside_the_assay_of_raw_counts(tmp_path, load_datastore):
    path = write_rds(tmp_path / "sct.rds", _sct_object(_Wire()))
    store = import_seurat(path, tmp_path / "sct.zarr")

    # R stores a matrix feature by feature within a cell: 0 1 | 2 3 | 0 1.
    np.testing.assert_array_equal(store["RNA/counts"][:], [[0, 1], [2, 3], [0, 1]])
    np.testing.assert_array_equal(store["SCT/counts"][:], [[2, 2], [2, 2], [2, 2]])
    assert store["SCT/counts"].dtype == np.uint32
    assert store["SCT/featureData/ids"][:].tolist() == ["g1", "g2"]
    ds = load_datastore(tmp_path / "sct.zarr", default_assay="SCT")
    assert ds.assay_names == ["RNA", "SCT"]
    np.testing.assert_array_equal(ds.cells.fetch_all("SCT_nCounts"), [4, 4, 4])
    np.testing.assert_array_equal(ds.cells.fetch_all("RNA_nCounts"), [1, 5, 1])


PROTEINS = ["CD3", "CD19", "IgG1"]
ADT_CELLS = [CELLS[7], CELLS[2], CELLS[5], CELLS[1]]
# Protein counts of the four ADT cells, in the order of ADT_CELLS.
ADT_COUNTS = np.array([[10, 0, 1], [0, 20, 2], [30, 0, 0], [0, 0, 44]])


def rna_and_adt_object(wire: _Wire) -> bytes:
    adt = assay5(
        wire, {"counts": (dense(wire, ADT_COUNTS), ADT_CELLS)}, PROTEINS, ADT_CELLS
    )
    return seurat_object(wire, {"RNA": rna_assay(wire), "ADT": adt})


def test_an_assay_of_some_cells_stores_zero_counts_for_the_other_cells(
    tmp_path, load_datastore, scarf_warnings
):
    path = write_rds(tmp_path / "cite.rds", rna_and_adt_object(_Wire()))
    store = import_seurat(path, tmp_path / "cite.zarr")

    expected = np.zeros((11, 3), dtype=np.int64)
    expected[[7, 2, 5, 1]] = ADT_COUNTS
    np.testing.assert_array_equal(store["ADT/counts"][:], expected)
    np.testing.assert_array_equal(store["RNA/counts"][:], COUNTS)
    assert store["ADT/counts"].shape == (11, 3)
    assert store["ADT/featureData/ids"][:].tolist() == PROTEINS
    assert store["RNA/featureData/ids"][:].tolist() == GENES
    assert [m for m in scarf_warnings if "ADT" in m] == [
        (
            "The Seurat assay 'ADT' holds 4 of the 11 cells of the object. The other "
            "7 cells are stored with zero counts in this assay."
        )
    ]
    assert not [m for m in scarf_warnings if "'RNA'" in m]
    assert_plain_dtypes(store)

    ds = load_datastore(tmp_path / "cite.zarr", default_assay="RNA")
    assert ds.assay_names == ["ADT", "RNA"]
    np.testing.assert_array_equal(ds.cells.fetch_all("ADT_nCounts"), expected.sum(1))
    np.testing.assert_array_equal(ds.ADT.rawData.compute(), expected)


def test_the_assays_argument_of_the_reader_selects_the_assays(tmp_path):
    path = write_rds(tmp_path / "cite.rds", rna_and_adt_object(_Wire()))
    store = import_seurat(path, tmp_path / "adt.zarr", assays=["ADT"])
    assert sorted(store.group_keys()) == ["ADT", "cellData"]
    assert store["cellData/ids"][:].tolist() == CELLS


def test_a_reduction_of_some_cells_holds_nan_for_the_other_cells(tmp_path):
    wire = _Wire()
    sketch = _dimreduc(
        wire,
        rows=[CELLS[9], CELLS[0], CELLS[4]],
        values=[1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
        columns=["PC_1", "PC_2"],
    )
    path = write_rds(
        tmp_path / "sketch.rds",
        seurat_object(
            wire, {"RNA": rna_assay(wire)}, reductions={"pca.sketch": sketch}
        ),
    )
    store = import_seurat(path, tmp_path / "sketch.zarr")

    first = np.full(11, np.nan)
    first[[9, 0, 4]] = [1.0, 2.0, 3.0]
    second = np.full(11, np.nan)
    second[[9, 0, 4]] = [10.0, 20.0, 30.0]
    np.testing.assert_array_equal(store["cellData/pca.sketch1"][:], first)
    np.testing.assert_array_equal(store["cellData/pca.sketch2"][:], second)
    assert store["cellData/pca.sketch1"].dtype == np.float64


def test_a_reduction_of_integers_holds_nan_for_a_missing_coordinate(tmp_path):
    wire = _Wire()
    # Pixel positions, as an integer matrix of 11 cells and 2 dimensions.
    rows = list(range(0, 110, 10))
    columns = [5, 6, R_INT_NA, 8, 9, 10, 11, 12, 13, 14, 15]
    spatial = wire.s4(
        [
            (
                "cell.embeddings",
                wire.matrix(
                    rows + columns, (11, 2), rows=CELLS, columns=["x_1", "x_2"]
                ),
            ),
            ("feature.loadings", wire.matrix([], (0, 0), real=True)),
            ("assay.used", wire.string_vector(["RNA"])),
            ("global", wire.logical_vector([1])),
            ("stdev", wire.real_vector([])),
            ("key", wire.string_vector(["x_"])),
            ("class", wire.string_vector(["DimReduc"])),
        ]
    )
    path = write_rds(
        tmp_path / "spatial.rds",
        seurat_object(wire, {"RNA": rna_assay(wire)}, reductions={"spatial": spatial}),
    )
    store = import_seurat(path, tmp_path / "spatial.zarr")

    assert store["cellData/spatial1"].dtype == np.float64
    assert store["cellData/spatial1"][:].tolist() == [float(row) for row in rows]
    np.testing.assert_array_equal(
        store["cellData/spatial2"][:], [5, 6, np.nan, 8, 9, 10, 11, 12, 13, 14, 15]
    )


def test_the_reductions_and_cell_metadata_arguments_select_the_cell_columns(tmp_path):
    path = write_rds(tmp_path / "full.rds", full_object(_Wire()))
    store = import_seurat(
        path, tmp_path / "some.zarr", reductions=[], cell_metadata=["donor", "lane"]
    )
    scarf_columns = {"I", "ids", "names"}
    assert set(store["cellData"].array_keys()) == scarf_columns | {
        "donor",
        "lane",
        "active.ident",
    }
    store = import_seurat(
        path,
        tmp_path / "other.zarr",
        reductions=["umap"],
        cell_metadata={"exclude": ["donor", "lane", "score", "passage"]},
    )
    assert set(store["cellData"].array_keys()) == scarf_columns | {
        "sequenced",
        "doublet",
        "cell_type",
        "active.ident",
        "umap1",
        "umap2",
    }
    np.testing.assert_array_equal(store["cellData/umap2"][:], UMAP[:, 1])


def test_ids_and_columns_longer_than_one_block_are_read_whole(tmp_path, monkeypatch):
    payload = full_object(_Wire())
    whole = import_seurat(
        write_rds(tmp_path / "full.rds", payload), tmp_path / "a.zarr"
    )
    # The reader takes ids and columns 65,536 values at a time.
    monkeypatch.setattr(seurat_module, "_VECTOR_BLOCK_SIZE", 4)
    blocks = import_seurat(tmp_path / "full.rds", tmp_path / "b.zarr")
    np.testing.assert_equal(store_arrays(blocks), store_arrays(whole))
    assert blocks["cellData/ids"][:].tolist() == CELLS
    for name, expected in FULL_CELL_COLUMNS.items():
        np.testing.assert_array_equal(blocks["cellData"][name][:], expected, name)


@pytest.mark.parametrize(
    "compress",
    [
        gzip.compress,
        bz2.compress,
        lzma.compress,
        zstandard.ZstdCompressor().compress,
    ],
    ids=["gzip", "bzip2", "xz", "zstd"],
)
def test_a_compressed_file_gives_the_store_of_the_plain_file(tmp_path, compress):
    payload = full_object(_Wire())
    plain = import_seurat(
        write_rds(tmp_path / "plain.rds", payload), tmp_path / "a.zarr"
    )
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    packed = import_seurat(
        write_rds(tmp_path / "packed.rds", compress(payload)),
        tmp_path / "b.zarr",
        temp_dir=scratch,
    )
    arrays = store_arrays(packed)
    assert len(arrays) == 19
    np.testing.assert_equal(arrays, store_arrays(plain))
    np.testing.assert_array_equal(packed["RNA/counts"][:], COUNTS)
    # The decompressed copy of the file is removed when the import is done.
    assert list(scratch.iterdir()) == []


def test_the_seurat_v5_object_of_readseurat_imports_end_to_end(
    tmp_path, load_datastore
):
    store = import_seurat(V5_FIXTURE, tmp_path / "v5.zarr", chunk_size=(1000, 1000))

    counts = store["RNA/counts"]
    assert (counts.shape, counts.dtype) == ((300, 500), np.uint32)
    values = counts[:]
    cells = store["cellData"]
    # Seurat stored the total count and the number of detected genes of each cell.
    np.testing.assert_array_equal(values.sum(axis=1), cells["nCount_RNA"][:])
    np.testing.assert_array_equal((values > 0).sum(axis=1), cells["nFeature_RNA"][:])
    assert cells["nFeature_RNA"].dtype == np.int32
    assert values[11:13].sum(axis=1).tolist() == [1_448, 1_415]
    assert cells["ids"][:3].tolist() == ["Cell1", "Cell2", "Cell3"]
    assert store["RNA/featureData/ids"][:3].tolist() == ["Gene1", "Gene2", "Gene3"]
    assert len(set(cells["ids"][:].tolist())) == 300
    assert len(set(store["RNA/featureData/ids"][:].tolist())) == 500
    assert {f"pca{n}" for n in range(1, 21)} | {"umap1", "umap2"} <= set(
        cells.array_keys()
    )
    assert "pca21" not in cells and "umap3" not in cells
    assert np.isfinite(cells["umap1"][:]).all() and np.isfinite(cells["pca20"][:]).all()
    # The identities are the clusters, as after FindClusters.
    assert cells["active.ident"].dtype.kind == "U"
    assert cells["active.ident"][:3].tolist() == ["1", "0", "2"]
    np.testing.assert_array_equal(cells["active.ident"][:], cells["seurat_clusters"][:])
    assert store["RNA/featureData/vf_vst_counts_variable"].dtype == bool
    assert_plain_dtypes(store)

    ds = load_datastore(tmp_path / "v5.zarr")
    np.testing.assert_array_equal(
        ds.cells.fetch_all("RNA_nCounts"), ds.cells.fetch_all("nCount_RNA")
    )
    for column in ds.cells.columns:
        assert ds.cells.fetch_all(column).shape == (300,)


def test_a_workspace_holds_the_tables_and_the_root_holds_the_counts(
    tmp_path, load_datastore
):
    path = write_rds(tmp_path / "cite.rds", rna_and_adt_object(_Wire()))
    cache = zarr.LRUStoreCache(zarr.DirectoryStore(str(tmp_path / "ws.zarr")), None)
    reader = scarf.SeuratReader(path)
    scarf.SeuratToZarr(reader, zarr_loc=cache, workspace="w1", chunk_size=(8, 4)).dump(
        batch_size=1000
    )

    store = zarr.open(str(tmp_path / "ws.zarr"), mode="r")
    assert sorted(store.group_keys()) == ["matrices", "w1"]
    assert sorted(store["w1"].group_keys()) == ["ADT", "RNA", "cellData"]
    assert sorted(store["matrices"].group_keys()) == ["ADT", "RNA"]
    np.testing.assert_array_equal(store["matrices/RNA/counts"][:], COUNTS)
    assert store["w1/RNA/featureData/ids"][:].tolist() == GENES
    assert store["w1/cellData/ids"][:].tolist() == CELLS
    assert "counts" not in store["w1/RNA"]
    ds = load_datastore(tmp_path / "ws.zarr", workspace="w1", default_assay="RNA")
    np.testing.assert_array_equal(ds.RNA.rawData.compute(), COUNTS)


@pytest.mark.parametrize("batch_size", [1, 3, 8, 11, 500])
def test_the_batch_size_does_not_change_the_store(tmp_path, batch_size):
    path = write_rds(tmp_path / "cite.rds", rna_and_adt_object(_Wire()))
    default = import_seurat(path, tmp_path / "default.zarr", chunk_size=(4, 2))
    batched = import_seurat(
        path, tmp_path / "batched.zarr", chunk_size=(4, 2), batch_size=batch_size
    )
    np.testing.assert_equal(store_arrays(batched), store_arrays(default))
    np.testing.assert_array_equal(batched["RNA/counts"][:], COUNTS)


def test_dump_writes_one_row_chunk_at_a_time_by_default(tmp_path, monkeypatch):
    path = write_rds(
        tmp_path / "rna.rds", seurat_object(_Wire(), {"RNA": rna_assay(_Wire())})
    )
    reader = scarf.SeuratReader(path)
    writer = scarf.SeuratToZarr(reader, str(tmp_path / "rna.zarr"), chunk_size=(4, 2))
    heights = []
    consume = reader.consume

    def recorded(assay, batch_size, dtype):
        for block in consume(assay, batch_size, dtype):
            heights.append(block.shape[0])
            yield block

    monkeypatch.setattr(reader, "consume", recorded)
    writer.dump()
    assert heights == [4, 4, 3]


def count_reads(reader, assay: str, monkeypatch) -> list[tuple[int, int]]:
    """Record the windows of cells that are read from the counts of an assay."""
    counts = reader.get_assay(assay).counts
    read_cells = counts.read_cells
    windows = []

    def recorded(start, stop):
        windows.append((start, stop))
        return read_cells(start, stop)

    monkeypatch.setattr(counts, "read_cells", recorded)
    return windows


def test_an_import_reads_the_counts_twice(tmp_path, monkeypatch):
    path = write_rds(
        tmp_path / "rna.rds", seurat_object(_Wire(), {"RNA": rna_assay(_Wire())})
    )
    reader = scarf.SeuratReader(path)
    windows = count_reads(reader, "RNA", monkeypatch)

    writer = scarf.SeuratToZarr(reader, str(tmp_path / "rna.zarr"), chunk_size=(4, 2))
    # Construction finds the dtype of the counts in one pass.
    assert windows == [(0, 4), (4, 8), (8, 11)]
    assert writer.countDtypes == {"RNA": np.dtype(np.uint32)}
    # The reader remembers the dtype, so asking again reads nothing.
    assert reader.count_dtype("RNA", batch_size=1) == np.dtype(np.uint32)
    assert len(windows) == 3
    writer.dump(batch_size=6)
    assert windows == [(0, 4), (4, 8), (8, 11), (0, 6), (6, 11)]


def test_counts_that_are_converted_to_cells_are_converted_once(tmp_path, monkeypatch):
    path = _write_fragment_matrix_fixture(tmp_path / "fragments.rds")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    conversions = []
    from_entries = SparseRowStore.from_entries

    def recorded(*args, **kwargs):
        conversions.append(kwargs["temp_dir"])
        return from_entries(*args, **kwargs)

    monkeypatch.setattr(SparseRowStore, "from_entries", recorded)
    reader = scarf.SeuratReader(path, temp_dir=scratch)
    writer = scarf.SeuratToZarr(reader, str(tmp_path / "atac.zarr"), chunk_size=(2, 2))
    assert conversions == [scratch]
    # The converted cells stay on disk between the two passes.
    assert len(list(scratch.glob("scarf-sparse-*"))) == 1
    writer.dump()

    assert conversions == [scratch]
    assert list(scratch.iterdir()) == []
    store = zarr.open(str(tmp_path / "atac.zarr"), mode="r")
    np.testing.assert_array_equal(store["ATAC/counts"][:], _FRAGMENT_COUNTS)
    assert store["ATAC/counts"].dtype == np.uint32


def float_assay_object(values: list[list[float]]) -> bytes:
    """An object of three cells and two genes with the given counts."""
    wire = _Wire()
    cells, genes = ["c1", "c2", "c3"], ["g1", "g2"]
    counts = dgc(wire, np.asarray(values, dtype=np.float64), genes, cells)
    return seurat_object(
        wire, {"RNA": _legacy(wire, counts=counts, features=genes)}, cells
    )


@pytest.mark.parametrize(
    ("values", "dtype"),
    [
        ([[0, 1], [2, 0], [4_294_967_295, 3]], np.uint32),
        ([[0, 0], [0, 0], [0, 0]], np.uint32),
        ([[0.5, 1], [2, 0], [0, 1.25]], np.float32),
        ([[-1, 1], [2, 0], [0, 3]], np.float32),
        ([[4_294_967_296, 1], [2, 0], [0, 3]], np.float32),
        ([[0.1, 1], [2, 0], [0, 3]], np.float64),
        ([[4_294_967_297, 1], [2, 0], [0, 3]], np.float64),
        ([[1e300, 1], [2, 0], [0, 3]], np.float64),
    ],
    ids=[
        "whole numbers up to the largest uint32",
        "no counts",
        "fractions that float32 holds",
        "a negative whole number",
        "a whole number past uint32 that float32 holds",
        "a fraction that float32 rounds",
        "a whole number past uint32 that float32 rounds",
        "a number past the range of float32",
    ],
)
def test_counts_are_stored_in_the_dtype_that_holds_them_exactly(
    tmp_path, values, dtype
):
    path = write_rds(tmp_path / "counts.rds", float_assay_object(values))
    with scarf.SeuratReader(path) as reader:
        assert reader.count_dtype() == np.dtype(dtype)
        assert reader.count_dtype("RNA", batch_size=1) == np.dtype(dtype)
    store = import_seurat(path, tmp_path / "counts.zarr")
    assert store["RNA/counts"].dtype == np.dtype(dtype)
    # Each value is the one that R held as a double, not a rounded one.
    assert (
        store["RNA/counts"][:].tolist() == np.asarray(values, dtype=np.float64).tolist()
    )


@pytest.mark.parametrize(
    ("values", "dtype"),
    [
        ([[0, 1], [2, 0], [2_147_483_647, 3]], np.uint32),
        ([[-1, 1], [2, 0], [0, 16_777_216]], np.float32),
        ([[-1, 1], [2, 0], [0, 16_777_217]], np.float64),
    ],
    ids=[
        "whole numbers up to the largest R integer",
        "a negative number beside integers that float32 holds",
        "a negative number beside an integer that float32 rounds",
    ],
)
def test_integer_counts_are_stored_in_the_dtype_that_holds_them_exactly(
    tmp_path, values, dtype
):
    wire = _Wire()
    cells, genes = ["c1", "c2", "c3"], ["g1", "g2"]
    counts = dense(wire, np.asarray(values), genes, cells)
    payload = seurat_object(
        wire, {"RNA": _legacy(wire, counts=counts, features=genes)}, cells
    )
    store = import_seurat(
        write_rds(tmp_path / "ints.rds", payload), tmp_path / "i.zarr"
    )
    assert store["RNA/counts"].dtype == np.dtype(dtype)
    assert store["RNA/counts"][:].tolist() == values


def test_integers_that_no_stored_dtype_holds_exactly_are_refused(tmp_path, monkeypatch):
    path = write_rds(
        tmp_path / "wide.rds", float_assay_object([[1, 0], [0, 2], [3, 0]])
    )
    reader = scarf.SeuratReader(path)
    counts = reader.get_assay("RNA").counts
    # A matrix kept in an HDF5 file beside the object can hold 64-bit integers.
    block = csr_matrix(np.array([[2**53 + 1, -1]], dtype=np.int64))
    monkeypatch.setattr(counts, "read_cells", lambda start, stop: block)
    with pytest.raises(ValueError, match="hold integers beyond 2[*][*]53"):
        scarf.SeuratToZarr(reader, zarr_loc=str(tmp_path / "wide.zarr"))
    assert not (tmp_path / "wide.zarr").exists()


def test_unsigned_64_bit_counts_within_the_range_of_uint32_are_stored_as_uint32(
    tmp_path, monkeypatch
):
    path = write_rds(
        tmp_path / "wide.rds", float_assay_object([[1, 0], [0, 2], [3, 0]])
    )
    with scarf.SeuratReader(path) as reader:
        counts = reader.get_assay("RNA").counts
        block = csr_matrix(np.array([[4_294_967_295, 7]], dtype=np.uint64))
        monkeypatch.setattr(counts, "read_cells", lambda start, stop: block)
        assert reader.count_dtype("RNA", batch_size=3) == np.dtype(np.uint32)


def repeated_coordinates_object() -> bytes:
    """Counts whose first cell holds g1 twice, and whose second cell holds a stored zero."""
    wire = _Wire()
    counts = wire.s4(
        [
            ("i", wire.integer_vector([0, 0, 1, 1, 0, 1])),
            ("p", wire.integer_vector([0, 2, 3, 6])),
            ("Dim", wire.integer_vector([2, 3])),
            ("Dimnames", wire.dimnames(["g1", "g2"], ["c1", "c2", "c3"])),
            ("x", wire.real_vector([0.5, 0.5, 0.0, 3.0, 2.0, 4.0])),
            ("factors", wire.vector([])),
            ("class", wire.string_vector(["dgCMatrix"])),
        ]
    )
    return seurat_object(
        wire,
        {"RNA": _legacy(wire, counts=counts, features=["g1", "g2"])},
        ["c1", "c2", "c3"],
    )


def test_counts_at_repeated_coordinates_are_summed_before_the_dtype_is_chosen(
    tmp_path,
):
    path = write_rds(tmp_path / "repeats.rds", repeated_coordinates_object())
    with scarf.SeuratReader(path) as reader:
        # 0.5 + 0.5 is a whole number, and the third cell holds g2 as 3 + 4.
        assert reader.count_dtype() == np.dtype(np.uint32)
        blocks = list(reader.consume(batch_size=2))
        assert [block.shape for block in blocks] == [(2, 2), (1, 2)]
        assert [block.dtype for block in blocks] == [np.uint32, np.uint32]
        # Neither the repeat nor the stored zero stays a stored value.
        assert [block.nnz for block in blocks] == [1, 2]
        np.testing.assert_array_equal(blocks[0].toarray(), [[1, 0], [0, 0]])
        np.testing.assert_array_equal(blocks[1].toarray(), [[2, 7]])
    store = import_seurat(path, tmp_path / "repeats.zarr")
    np.testing.assert_array_equal(store["RNA/counts"][:], [[1, 0], [0, 0], [2, 7]])


def test_consume_casts_to_a_given_dtype_and_refuses_a_count_it_cannot_hold(tmp_path):
    path = write_rds(
        tmp_path / "half.rds", float_assay_object([[0.5, 1], [2, 0], [0, 300]])
    )
    with scarf.SeuratReader(path) as reader:
        blocks = list(reader.consume("RNA", 3, dtype="float64"))
        assert blocks[0].dtype == np.float64
        np.testing.assert_array_equal(blocks[0].toarray(), [[0.5, 1], [2, 0], [0, 300]])
        # A fraction is not truncated into an integer dtype.
        with pytest.raises(OverflowError, match="cannot be represented"):
            list(reader.consume("RNA", 3, dtype="uint32"))
    path = write_rds(
        tmp_path / "wide.rds", float_assay_object([[1, 1], [2, 0], [0, 300]])
    )
    with scarf.SeuratReader(path) as reader:
        blocks = reader.consume("RNA", 2, dtype="uint8")
        np.testing.assert_array_equal(next(blocks).toarray(), [[1, 1], [2, 0]])
        # Nor does 300 wrap in a dtype that holds up to 255.
        with pytest.raises(OverflowError, match="exceed the destination dtype"):
            next(blocks)


@pytest.mark.parametrize(
    ("batch_size", "error"),
    [
        (0, ValueError),
        (-3, ValueError),
        (2.5, TypeError),
        (True, TypeError),
        ("4", TypeError),
    ],
)
def test_a_batch_size_that_is_not_a_positive_integer_is_refused(
    tmp_path, batch_size, error
):
    path = write_rds(
        tmp_path / "rna.rds", seurat_object(_Wire(), {"RNA": rna_assay(_Wire())})
    )
    with scarf.SeuratReader(path) as reader:
        with pytest.raises(error, match="batch_size"):
            reader.consume("RNA", batch_size)
        with pytest.raises(error, match="batch_size"):
            reader.count_dtype("RNA", batch_size)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    packed = write_rds(tmp_path / "rna.rds.gz", gzip.compress(path.read_bytes()))
    reader = scarf.SeuratReader(packed, temp_dir=scratch)
    writer = scarf.SeuratToZarr(reader, str(tmp_path / "rna.zarr"))
    with pytest.raises(error, match="batch_size"):
        writer.dump(batch_size=batch_size)
    # A failed dump closes the reader and removes its scratch files.
    with pytest.raises(RdsClosedError):
        reader.cell_ids()
    assert list(scratch.iterdir()) == []


def test_the_reader_methods_describe_the_object_in_the_terms_of_a_store(tmp_path):
    path = write_rds(tmp_path / "cite.rds", rna_and_adt_object(_Wire()))
    with scarf.SeuratReader(path) as reader:
        assert reader.nCells == 11
        assert reader.cell_ids().tolist() == CELLS
        assert reader.cell_ids().dtype.kind == "U"
        assert reader.assay_names() == ["RNA", "ADT"]
        assert reader.n_features() == 5 and reader.n_features("ADT") == 3
        assert reader.feat_ids().tolist() == GENES
        assert reader.feat_ids("ADT").tolist() == PROTEINS
        assert reader.feat_names("ADT").tolist() == PROTEINS
        assert reader.cell_membership().all()
        members = reader.cell_membership("ADT")
        assert members.dtype == bool
        assert np.flatnonzero(members).tolist() == [1, 2, 5, 7]
        assert [name for name, _ in reader.get_cell_columns()] == [
            "orig.ident",
            "active.ident",
        ]
        assert list(reader.get_feat_columns("ADT")) == []
    # The assays are listed in the order of the object, whatever order selects them.
    with scarf.SeuratReader(path, assays=["ADT", "RNA"]) as reader:
        assert reader.assay_names() == ["RNA", "ADT"]


def test_columns_named_like_the_columns_of_scarf_are_stored_under_another_name(
    tmp_path, load_datastore, scarf_warnings
):
    wire = _Wire()
    metadata = [
        ("ids", wire.string_vector([f"old{row}" for row in range(11)])),
        ("RNA_nCounts", wire.real_vector([float(-row) for row in range(11)])),
        ("nCount_RNA", wire.real_vector([float(row) for row in range(11)])),
    ]
    feature_columns = wire.data_frame(
        [("nCells", wire.integer_vector([9, 8, 7, 6, 5]))], GENES
    )
    path = write_rds(
        tmp_path / "reserved.rds",
        seurat_object(
            wire,
            {"RNA": rna_assay(wire, meta_features=feature_columns)},
            metadata=metadata,
        ),
    )
    store = import_seurat(path, tmp_path / "reserved.zarr")

    cells = store["cellData"]
    assert cells["ids"][:].tolist() == CELLS
    assert cells["ids_imported"][:].tolist() == [f"old{row}" for row in range(11)]
    assert cells["RNA_nCounts_imported"][:].tolist() == [float(-r) for r in range(11)]
    assert "RNA_nCounts" not in cells
    assert cells["nCount_RNA"][:].tolist() == [float(row) for row in range(11)]
    assert store["RNA/featureData/nCells_imported"][:].tolist() == [9, 8, 7, 6, 5]
    for name, table in (
        ("ids", "cell"),
        ("RNA_nCounts", "cell"),
        ("nCells", "feature"),
    ):
        assert (
            f"The imported {table} column '{name}' is stored as '{name}_imported', "
            f"because Scarf writes its own '{name}' column."
        ) in scarf_warnings
    ds = load_datastore(tmp_path / "reserved.zarr")
    np.testing.assert_array_equal(ds.cells.fetch_all("RNA_nCounts"), COUNTS.sum(axis=1))
    np.testing.assert_array_equal(ds.RNA.feats.fetch_all("nCells"), (COUNTS > 0).sum(0))


def test_a_reduction_column_named_like_a_metadata_column_is_stored_beside_it(
    tmp_path, scarf_warnings
):
    wire = _Wire()
    umap = _dimreduc(
        wire, values=UMAP.flatten(order="F").tolist(), rows=CELLS, key="UMAP_"
    )
    path = write_rds(
        tmp_path / "clash.rds",
        seurat_object(
            wire,
            {"RNA": rna_assay(wire)},
            metadata=[("umap1", wire.string_vector(["mine"] * 11))],
            reductions={"umap": umap},
        ),
    )
    store = import_seurat(path, tmp_path / "clash.zarr")

    assert store["cellData/umap1"][:].tolist() == ["mine"] * 11
    np.testing.assert_array_equal(store["cellData/umap1_imported"][:], UMAP[:, 0])
    np.testing.assert_array_equal(store["cellData/umap2"][:], UMAP[:, 1])
    assert scarf_warnings == [
        (
            "The imported cell column 'umap1' is stored as 'umap1_imported', because "
            "another imported column is stored as 'umap1'."
        )
    ]


def test_a_column_whose_name_is_a_path_is_stored_as_one_array(
    tmp_path, load_datastore, scarf_warnings
):
    wire = _Wire()
    metadata = [
        ("CD4/CD8", wire.real_vector([0.5] * 11)),
        ("CD4_CD8", wire.real_vector([2.0] * 11)),
        ("lab\\run", wire.integer_vector([7] * 11)),
        ("RNA/nCounts", wire.integer_vector([3] * 11)),
        ("..", wire.integer_vector([5] * 11)),
    ]
    path = write_rds(
        tmp_path / "slash.rds",
        seurat_object(wire, {"RNA": rna_assay(wire)}, metadata=metadata),
    )
    store = import_seurat(path, tmp_path / "slash.zarr")

    cells = store["cellData"]
    assert list(cells.group_keys()) == []
    assert cells["CD4_CD8"][:].tolist() == [2.0] * 11
    assert cells["CD4_CD8_imported"][:].tolist() == [0.5] * 11
    assert cells["lab_run"][:].tolist() == [7] * 11
    # RNA_nCounts is a column that Scarf computes when the store is opened.
    assert "RNA_nCounts" not in cells
    assert cells["RNA_nCounts_imported"][:].tolist() == [3] * 11
    # A name of dots is a step of a path, not the name of an array.
    assert cells["__"][:].tolist() == [5] * 11
    assert scarf_warnings == [
        (
            f"The imported cell column '{name}' is stored as '{stored}', because "
            f"'{name}' does not name one array of a store."
        )
        for name, stored in (
            ("CD4/CD8", "CD4_CD8_imported"),
            ("lab\\run", "lab_run"),
            ("RNA/nCounts", "RNA_nCounts_imported"),
            ("..", "__"),
        )
    ]
    ds = load_datastore(tmp_path / "slash.zarr")
    assert ds.cells.fetch_all("lab_run").tolist() == [7] * 11
    np.testing.assert_array_equal(ds.cells.fetch_all("RNA_nCounts"), COUNTS.sum(axis=1))


def raw_strings(wire: _Wire, values: list[tuple[bytes | None, int]]) -> bytes:
    """A character vector of raw bytes, each with its encoding flags."""
    return (
        wire.integer(wire.flags(RType.STRING))
        + wire.integer(len(values))
        + b"".join(_raw_char(wire, raw, gp=gp) for raw, gp in values)
    )


def test_text_that_is_not_utf8_is_stored_with_replacement_characters(
    tmp_path, load_datastore, scarf_warnings
):
    wire = _Wire()
    latin1 = "café".encode("latin-1")
    # Flag 2 marks bytes that R does not decode, flag 8 UTF-8 and 4 Latin-1.
    site = raw_strings(
        wire,
        [
            (latin1, 0),
            ("café".encode(), 8),
            (latin1, 4),
            (b"ok", 0),
            (b"\xff\xfe", 2),
            ("naïve".encode(), 2),
            (None, 0),
            (b"bar \xe2\x82", 8),
            (b"plain", 0),
            (b"", 0),
            (b"last", 0),
        ],
    )
    path = write_rds(
        tmp_path / "bytes.rds",
        seurat_object(
            wire,
            {"RNA": rna_assay(wire)},
            metadata=[("site", site), ("fine", wire.string_vector(["é"] * 11))],
        ),
    )
    store = import_seurat(path, tmp_path / "bytes.zarr")

    assert store["cellData/site"][:].tolist() == [
        "caf\ufffd",
        "café",
        "café",
        "ok",
        "\ufffd\ufffd",
        "naïve",
        "nan",
        "bar \ufffd\ufffd",
        "plain",
        "",
        "last",
    ]
    assert store["cellData/fine"][:].tolist() == ["é"] * 11
    assert scarf_warnings == [
        (
            "The cell metadata column 'site' holds text that is not valid UTF-8 in "
            "3 of its 11 values. Each byte that cannot be decoded is stored as "
            "U+FFFD, the replacement character."
        )
    ]
    ds = load_datastore(tmp_path / "bytes.zarr")
    assert ds.cells.fetch_all("site")[0] == "caf\ufffd"


def integer64(wire: _Wire, values: list[int]) -> bytes:
    """A bit64 integer64 vector, which keeps 64-bit integers in the bytes of doubles."""
    return _real_bytes(
        wire,
        [struct.pack(">q", value) for value in values],
        [("class", wire.string_vector(["integer64"]))],
    )


def test_64_bit_integers_are_stored_exactly_unless_values_are_missing(
    tmp_path, scarf_warnings
):
    wire = _Wire()
    cells = ["c1", "c2", "c3"]
    missing = -(2**63)
    metadata = [
        ("whole", integer64(wire, [2**53 + 1, -5, 2**62])),
        ("small_gaps", integer64(wire, [2**53, missing, -7])),
        ("large_gaps", integer64(wire, [2**53 + 1, missing, -7])),
    ]
    counts = dgc(wire, [[1, 0], [0, 2], [3, 0]], ["g1", "g2"], cells)
    path = write_rds(
        tmp_path / "int64.rds",
        seurat_object(
            wire,
            {"RNA": _legacy(wire, counts=counts, features=["g1", "g2"])},
            cells,
            metadata=metadata,
        ),
    )
    store = import_seurat(path, tmp_path / "int64.zarr")

    cells_table = store["cellData"]
    assert cells_table["whole"].dtype == np.int64
    assert cells_table["whole"][:].tolist() == [2**53 + 1, -5, 2**62]
    assert cells_table["small_gaps"].dtype == np.float64
    np.testing.assert_array_equal(cells_table["small_gaps"][:], [2.0**53, np.nan, -7])
    assert cells_table["large_gaps"].dtype == np.float64
    np.testing.assert_array_equal(cells_table["large_gaps"][:], [2.0**53, np.nan, -7])
    assert scarf_warnings == [
        (
            "The cell metadata column 'large_gaps' holds 64-bit integers beyond "
            "2**53 beside missing values. The column is stored as float64, which "
            "rounds those integers."
        )
    ]
    assert_plain_dtypes(store)


def test_dates_are_stored_as_iso_text_and_undecodable_columns_are_left_out(
    tmp_path, scarf_warnings
):
    wire = _Wire()
    cells = ["c1", "c2", "c3"]
    metadata = [
        ("day", _classed(wire, RType.REAL, [19_000.0, float("nan"), 0.0], ["Date"])),
        (
            "stamp",
            _classed(wire, RType.REAL, [0.0, 1.5, float("nan")], ["POSIXct", "POSIXt"]),
        ),
        ("nested", wire.vector([wire.integer_vector([1])] * 3)),
        ("kept", wire.string_vector(["a", "b", "c"])),
    ]
    counts = dgc(wire, [[1, 0], [0, 2], [3, 0]], ["g1", "g2"], cells)
    path = write_rds(
        tmp_path / "dates.rds",
        seurat_object(
            wire,
            {"RNA": _legacy(wire, counts=counts, features=["g1", "g2"])},
            cells,
            metadata=metadata,
        ),
    )
    store = import_seurat(path, tmp_path / "dates.zarr")

    cells_table = store["cellData"]
    assert cells_table["day"][:].tolist() == ["2022-01-08", "nan", "1970-01-01"]
    assert cells_table["stamp"][:].tolist() == [
        "1970-01-01T00:00:00Z",
        "1970-01-01T00:00:01.500000Z",
        "nan",
    ]
    assert cells_table["kept"][:].tolist() == ["a", "b", "c"]
    assert "nested" not in cells_table
    assert scarf_warnings == [
        (
            "Cell metadata column 'nested' is not imported: metadata column uses "
            "unsupported R type VECTOR"
        )
    ]


def unimportable_assay(wire: _Wire) -> bytes:
    return wire.s4([("class", wire.string_vector(["Custom"]))])


def test_an_assay_that_cannot_be_imported_is_left_out_with_a_warning(
    tmp_path, scarf_warnings
):
    wire = _Wire()
    payload = seurat_object(
        wire, {"integrated": unimportable_assay(wire), "RNA": rna_assay(wire)}
    )
    path = write_rds(tmp_path / "integrated.rds", payload)
    store = import_seurat(path, tmp_path / "integrated.zarr")

    assert sorted(store.group_keys()) == ["RNA", "cellData"]
    np.testing.assert_array_equal(store["RNA/counts"][:], COUNTS)
    assert len(scarf_warnings) == 2
    assert scarf_warnings[0].startswith(
        "The Seurat assay 'integrated' is not imported: "
    )
    assert scarf_warnings[1] == (
        "The active assay 'integrated' of the Seurat object is not imported. Open "
        "the store with one of ['RNA'] as `default_assay`."
    )


def test_a_named_assay_that_cannot_be_imported_stops_the_import(tmp_path):
    wire = _Wire()
    payload = seurat_object(
        wire, {"RNA": rna_assay(wire), "integrated": unimportable_assay(wire)}
    )
    path = write_rds(tmp_path / "integrated.rds.gz", gzip.compress(payload))
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    # A store that is already at the destination is left as it is.
    kept = zarr.open(str(tmp_path / "kept.zarr"), mode="w")
    kept.create_dataset("marker", data=np.arange(3))

    reader = scarf.SeuratReader(path, assays=["RNA", "integrated"], temp_dir=scratch)
    assert list(scratch.iterdir()) != []
    with pytest.raises(SeuratImportError) as refused:
        scarf.SeuratToZarr(reader, zarr_loc=str(tmp_path / "kept.zarr"))
    assert refused.value.objectPath == "assays/integrated"
    with pytest.raises(RdsClosedError):
        reader.cell_ids()
    assert list(scratch.iterdir()) == []
    assert zarr.open(str(tmp_path / "kept.zarr"), mode="r")["marker"][:].tolist() == [
        0,
        1,
        2,
    ]


def test_an_object_without_an_importable_assay_is_refused(tmp_path, scarf_warnings):
    wire = _Wire()
    path = write_rds(
        tmp_path / "none.rds",
        seurat_object(wire, {"integrated": unimportable_assay(wire)}),
    )
    reader = scarf.SeuratReader(path)
    with pytest.raises(ValueError, match="None of the selected assays"):
        scarf.SeuratToZarr(reader, zarr_loc=str(tmp_path / "none.zarr"))
    assert not (tmp_path / "none.zarr").exists()
    assert (
        len(scarf_warnings) == 1 and "'integrated' is not imported" in scarf_warnings[0]
    )


@pytest.mark.parametrize("name", ["RNA/spliced", "RNA\\spliced", "cellData"])
def test_an_assay_whose_name_cannot_name_a_group_is_refused(tmp_path, name):
    wire = _Wire()
    path = write_rds(
        tmp_path / "named.rds",
        seurat_object(wire, {"RNA": rna_assay(wire), name: rna_assay(wire)}),
    )
    reader = scarf.SeuratReader(path)
    with pytest.raises(ValueError, match="cannot be stored under its name"):
        scarf.SeuratToZarr(reader, zarr_loc=str(tmp_path / "named.zarr"))
    assert not (tmp_path / "named.zarr").exists()
    # The other assays import when the reader selects them.
    store = import_seurat(path, tmp_path / "named.zarr", assays=["RNA"])
    np.testing.assert_array_equal(store["RNA/counts"][:], COUNTS)


def test_an_identity_or_reduction_that_cannot_be_imported_is_left_out(
    tmp_path, scarf_warnings
):
    wire = _Wire()
    payload = seurat_object(
        wire,
        {"RNA": rna_assay(wire)},
        # Idents must be a factor, and a reduction a DimReduc.
        identity=wire.integer_vector([1] * 11),
        reductions={
            "broken": wire.s4([("class", wire.string_vector(["Other"]))]),
            "pca": _dimreduc(wire, rows=CELLS),
        },
    )
    path = write_rds(tmp_path / "partial.rds", payload)
    store = import_seurat(path, tmp_path / "partial.zarr")

    assert set(store["cellData"].array_keys()) == {
        "I",
        "ids",
        "names",
        "orig.ident",
        "pca1",
        "pca2",
    }
    assert scarf_warnings == [
        (
            "The active identity of the cells (Idents) is not imported: "
            "active.ident must be a factor."
        ),
        (
            "Reduction 'broken' is not imported: reduction does not expose "
            "DimReduc capabilities."
        ),
    ]
    # A reduction that the reader names must be importable.
    reader = scarf.SeuratReader(path, reductions=["broken"])
    with pytest.raises(SeuratImportError) as refused:
        scarf.SeuratToZarr(reader, zarr_loc=str(tmp_path / "named.zarr"))
    assert refused.value.code == "unsupported_reduction_class"
    assert not (tmp_path / "named.zarr").exists()
    with pytest.raises(RdsClosedError):
        reader.cell_ids()


def test_a_failed_write_closes_the_reader_and_removes_its_scratch_files(
    tmp_path, monkeypatch
):
    payload = gzip.compress(seurat_object(_Wire(), {"RNA": rna_assay(_Wire())}))
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    reader = scarf.SeuratReader(
        write_rds(tmp_path / "rna.rds", payload), temp_dir=scratch
    )
    writer = scarf.SeuratToZarr(reader, zarr_loc=str(tmp_path / "rna.zarr"))
    assert list(scratch.iterdir()) != []

    def failing_writer(store, data_stream, n_cells, batch_size):
        next(data_stream)
        raise OSError("disk full")

    monkeypatch.setattr(writers_module, "sparse_writer", failing_writer)
    with pytest.raises(OSError, match="disk full"):
        writer.dump()
    with pytest.raises(RdsClosedError):
        reader.cell_ids()
    assert list(scratch.iterdir()) == []


def test_a_reader_opened_in_a_with_block_may_be_closed_again(tmp_path):
    path = write_rds(
        tmp_path / "rna.rds", seurat_object(_Wire(), {"RNA": rna_assay(_Wire())})
    )
    with scarf.SeuratReader(path) as reader:
        scarf.SeuratToZarr(reader, zarr_loc=str(tmp_path / "rna.zarr")).dump()
        # dump closed the reader, and leaving the block closes it once more.
        with pytest.raises(RdsClosedError):
            reader.cell_ids()
    store = zarr.open(str(tmp_path / "rna.zarr"), mode="r")
    np.testing.assert_array_equal(store["RNA/counts"][:], COUNTS)


def test_a_write_that_misses_cells_is_reported_and_closes_the_reader(
    tmp_path, monkeypatch
):
    path = write_rds(
        tmp_path / "rna.rds", seurat_object(_Wire(), {"RNA": rna_assay(_Wire())})
    )
    reader = scarf.SeuratReader(path)
    writer = scarf.SeuratToZarr(reader, zarr_loc=str(tmp_path / "rna.zarr"))
    monkeypatch.setattr(writers_module, "sparse_writer", lambda **written: 10)
    with pytest.raises(AssertionError, match="bug in SeuratToZarr"):
        writer.dump()
    with pytest.raises(RdsClosedError):
        reader.cell_ids()


def test_batches_that_outlive_their_reader_close_without_an_error(tmp_path):
    path = write_rds(
        tmp_path / "rna.rds", seurat_object(_Wire(), {"RNA": rna_assay(_Wire())})
    )
    reader = scarf.SeuratReader(path)
    blocks = reader.consume("RNA", 4)
    np.testing.assert_array_equal(next(blocks).toarray(), COUNTS[:4])
    reader.close()
    # The batches have no rows to drop in a reader that is closed.
    blocks.close()
    with pytest.raises(StopIteration):
        next(blocks)


def test_a_path_in_place_of_a_reader_is_refused(tmp_path):
    path = write_rds(
        tmp_path / "rna.rds", seurat_object(_Wire(), {"RNA": rna_assay(_Wire())})
    )
    with pytest.raises(
        TypeError, match="reader must be a SeuratReader object, not str"
    ):
        scarf.SeuratToZarr(str(path), zarr_loc=str(tmp_path / "rna.zarr"))
    assert not (tmp_path / "rna.zarr").exists()


def test_a_block_limit_refusal_names_the_limit_of_the_reader(tmp_path):
    path = write_rds(
        tmp_path / "rna.rds", seurat_object(_Wire(), {"RNA": rna_assay(_Wire())})
    )
    reader = scarf.SeuratReader(path, matrix_limits=SourceLimits(maxBlockBytes=8))
    with pytest.raises(ResourceLimitError) as refused:
        scarf.SeuratToZarr(reader, zarr_loc=str(tmp_path / "rna.zarr"))
    # SourceLimits is what a Scarf user can change, and mem_budget is not.
    assert "maxBlockBytes=8" in str(refused.value)
    assert "mem_budget" not in str(refused.value)
    assert not (tmp_path / "rna.zarr").exists()


def test_a_file_that_holds_no_seurat_object_is_refused(tmp_path):
    payload = _seurat_document(_Wire(), classes=("SingleCellExperiment",))
    path = write_rds(tmp_path / "sce.rds", payload)
    with pytest.raises(SeuratImportError, match="not a Seurat object") as refused:
        scarf.SeuratReader(path)
    assert refused.value.code == "not_seurat"
    assert refused.value.context == {"classNames": ("SingleCellExperiment",)}
    with pytest.raises(SeuratImportError, match="not a Seurat object"):
        scarf.inspect_seurat(path)


def test_inspection_reports_the_object_without_importing_it(tmp_path):
    path = write_rds(tmp_path / "cite.rds", rna_and_adt_object(_Wire()))
    inspection = scarf.inspect_seurat(path)
    assert isinstance(inspection, scarf.SeuratInspectResult)
    assert (inspection.nCells, inspection.activeAssay) == (11, "RNA")
    assert [
        (item.name, item.importable, item.dimensions) for item in inspection.assays
    ] == [
        ("RNA", True, (5, 11)),
        ("ADT", True, (3, 11)),
    ]
    assert inspection.compression == "none"


def test_the_seurat_names_are_public():
    assert scarf.SeuratReader is scarf.readers.SeuratReader
    assert scarf.inspect_seurat is scarf.readers.inspect_seurat
    assert scarf.SeuratInspectResult is scarf.readers.SeuratInspectResult
    assert scarf.SeuratToZarr is scarf.writers.SeuratToZarr
    for name in ("SeuratReader", "inspect_seurat", "SeuratInspectResult"):
        assert name in scarf.readers.__all__
    assert "SeuratToZarr" in scarf.writers.__all__
    # The limits stay private: the docstring of the reader says where they are.
    assert not hasattr(scarf, "RdsLimits") and not hasattr(scarf, "SourceLimits")
    assert "scarf._readers._rds" in scarf.SeuratReader.__doc__
    assert "scarf._readers._seurat" in scarf.SeuratReader.__doc__


def test_importing_scarf_does_not_import_zstandard():
    code = (
        "import sys, scarf; "
        "assert scarf.SeuratReader.__module__ == 'scarf._readers.seurat'; "
        "sys.exit(int('zstandard' in sys.modules))"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
