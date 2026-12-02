"""Small 10x inputs written for the tests of the Cell Ranger readers, and what
an import of them stored."""

import gzip
import hashlib
from pathlib import Path

import h5py
import numpy as np
import zarr

import scarf

DATASETS = Path(__file__).resolve().parents[1] / "scarf" / "tests" / "datasets"
BANNER = "%%MatrixMarket matrix coordinate integer general\n"
GENE = "Gene Expression"
ANTIBODY = "Antibody Capture"


def write_text(path: Path, text: str) -> None:
    """Write text as UTF-8 with the line ends it holds, gzip-compressed when
    the name of the file ends in .gz."""
    data = text.encode("utf-8")
    path.write_bytes(
        gzip.compress(data, mtime=0) if path.name.endswith(".gz") else data
    )


def matrix_text(
    entries, n_rows: int, n_columns: int, field: str = "integer", banner: bool = True
) -> str:
    """Return a Matrix Market file of entries given as (row, column, value),
    counted from 1, in the order given."""
    head = BANNER.replace("integer", field) + "% written for a test\n" if banner else ""
    lines = "".join(f"{row} {column} {value}\n" for row, column, value in entries)
    return f"{head}{n_rows} {n_columns} {len(entries)}\n{lines}"


def write_mex(
    folder: Path,
    entries,
    *,
    n_features: int = 3,
    n_cells: int = 3,
    matrix_name: str = "matrix.mtx",
    features_name: str = "genes.tsv",
    barcodes_name: str = "barcodes.tsv",
    feature_types: list[str] | None = None,
    field: str = "integer",
) -> Path:
    """Write a matrix of features by barcodes with its two tables.

    The features are f0, f1, ... with the names g0, g1, ... and the barcodes
    c0, c1, ...; ``entries`` are (feature, barcode, count), counted from 1.
    """
    folder.mkdir(parents=True, exist_ok=True)
    write_text(
        folder / matrix_name, matrix_text(entries, n_features, n_cells, field=field)
    )
    types = feature_types or [GENE] * n_features
    write_text(
        folder / features_name,
        "".join(f"f{index}\tg{index}\t{types[index]}\n" for index in range(n_features)),
    )
    write_text(
        folder / barcodes_name, "".join(f"c{index}\n" for index in range(n_cells))
    )
    return folder


def entries_of(counts: np.ndarray, order: str = "cell") -> list[tuple[int, int, int]]:
    """Return the entries of a matrix of cells by features, counted from 1.

    ``order`` is ``"cell"`` for entries sorted by barcode and then feature,
    as Cell Ranger 3 writes them, ``"feature"`` for entries sorted by feature
    and then barcode, and ``"descending"`` for barcodes in order with the
    features of each from last to first, as Cell Ranger 2 writes them.
    """
    cells, features = np.nonzero(counts)
    entries = [
        (int(feature) + 1, int(cell) + 1, int(counts[cell, feature]))
        for cell, feature in zip(cells, features, strict=True)
    ]
    if order == "feature":
        return sorted(entries, key=lambda entry: (entry[0], entry[1]))
    if order == "descending":
        return sorted(entries, key=lambda entry: (entry[1], -entry[0]))
    assert order == "cell"
    return entries


def read_dense(reader, batch_size: int = 2, lines_in_mem: int = 3, **options):
    """Return every cell that a reader yields, as one dense array."""
    batches = [
        batch.toarray() for batch in reader.consume(batch_size, lines_in_mem, **options)
    ]
    if not batches:
        return np.zeros((0, reader.nFeatures), dtype=np.uint32)
    return np.vstack(batches)


def import_store(reader, zarr_path: Path, **dump_options) -> zarr.Group:
    """Import a reader with CrToZarr and open the store that was written."""
    scarf.CrToZarr(reader, str(zarr_path)).dump(**dump_options)
    return zarr.open(str(zarr_path), mode="r")


def store_content(root: zarr.Group) -> dict:
    """Return the cell ids and, for each assay, the feature ids, the feature
    names and the counts of a store without a workspace."""
    return {
        "cells": [str(x) for x in root["cellData/ids"][:]],
        "assays": {
            name: {
                "ids": [str(x) for x in root[f"{name}/featureData/ids"][:]],
                "names": [str(x) for x in root[f"{name}/featureData/names"][:]],
                "counts": root[f"{name}/counts"][:].tolist(),
            }
            for name in sorted(root.group_keys())
            if name != "cellData"
        },
    }


def text_digest(values) -> str:
    """Return a digest of values as text, one to a line."""
    text = "\n".join(str(value) for value in values)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def array_digest(values: np.ndarray) -> str:
    """Return a digest of the bytes of an array."""
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()[:16]


def write_10x_h5(
    path: Path,
    counts: np.ndarray,
    *,
    barcodes=None,
    feature_ids=None,
    feature_names=None,
    feature_types=None,
    genome: str = "GRCh38",
    layout: str = "v3",
) -> Path:
    """Write a 10x HDF5 file of a matrix of cells by features.

    ``layout`` is ``"v3"`` for the layout of Cell Ranger 3 and later, with
    the group ``matrix`` and its ``features``, or ``"v2"`` for the layout of
    Cell Ranger 2, with one group named by the genome. Barcodes and feature
    values are bytes, or text that is written as UTF-8.
    """
    n_cells, n_features = counts.shape
    if barcodes is None:
        barcodes = [f"c{index}" for index in range(n_cells)]
    if feature_ids is None:
        feature_ids = [f"f{index}" for index in range(n_features)]
    if feature_names is None:
        feature_names = [f"g{index}" for index in range(n_features)]
    if feature_types is None:
        feature_types = [GENE] * n_features

    def as_bytes(values) -> np.ndarray:
        return np.array(
            [v if isinstance(v, bytes) else str(v).encode("utf-8") for v in values],
            dtype="S",
        )

    indptr = np.concatenate(([0], np.cumsum(np.count_nonzero(counts, axis=1))))
    cells, features = np.nonzero(counts)
    with h5py.File(path, "w") as h5:
        group = h5.create_group("matrix" if layout == "v3" else genome)
        group.create_dataset("barcodes", data=as_bytes(barcodes))
        group.create_dataset("data", data=counts[cells, features].astype(np.int32))
        group.create_dataset("indices", data=features.astype(np.int64))
        group.create_dataset("indptr", data=indptr.astype(np.int64))
        group.create_dataset("shape", data=np.array([n_features, n_cells]))
        if layout == "v3":
            table = group.create_group("features")
            table.create_dataset("id", data=as_bytes(feature_ids))
            table.create_dataset("name", data=as_bytes(feature_names))
            table.create_dataset("feature_type", data=as_bytes(feature_types))
            table.create_dataset("genome", data=as_bytes([genome] * n_features))
        else:
            group.create_dataset("genes", data=as_bytes(feature_ids))
            group.create_dataset("gene_names", data=as_bytes(feature_names))
    return path
