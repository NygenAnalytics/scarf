"""Matrix Market directories that the reader of 0.33.0 reads and 0.32 did not.

The entries of a matrix may come in any order, a barcode may hold no entry,
and a coordinate may repeat. The expected counts are the ones each test wrote
into its files, or the ones that scipy reads from the same file.
"""

import gc
import gzip
import os
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
import scipy.io
from tests.matrix_market_files import (
    ANTIBODY,
    BANNER,
    GENE,
    entries_of,
    import_store,
    matrix_text,
    read_dense,
    store_content,
    write_mex,
    write_text,
)
from scipy.sparse import csr_matrix

import scarf
import scarf._readers.mtx as mtx_module

ENTRIES = [(1, 1, 5), (3, 1, 2), (2, 2, 4), (1, 3, 1), (3, 3, 9)]
COUNTS = [[5, 0, 2], [0, 4, 0], [1, 0, 9]]


@pytest.fixture
def temporary(tmp_path, monkeypatch) -> Path:
    """The temporary directory of the system, moved below the test's folder."""
    folder = tmp_path / "temporary"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    return folder


def layout_counts() -> np.ndarray:
    """Thirty cells by twelve features. Cell 12 holds no count, cell 5 has a
    total of 1,200 and every other cell one above 1,500."""
    rng = np.random.default_rng(7)
    values = rng.integers(0, 6, size=(30, 12)) * (rng.random((30, 12)) < 0.5)
    values[:, 0] += 1600
    values[5] = 0
    values[5, [2, 11]] = [200, 1000]
    values[9, 3] = 300
    values[12] = 0
    return values


def layout_entries(values: np.ndarray, layout: str) -> list[tuple[int, int, int]]:
    """Return the entries of ``values`` in the order that ``layout`` names.

    ``shuffled`` lists them in a random order, and ``shuffledDuplicates``
    also splits each count above one into two entries, mostly far apart.
    """
    if layout in ("cell", "feature", "descending"):
        return entries_of(values, layout)
    entries = entries_of(values)
    if layout == "shuffledDuplicates":
        entries = [
            part
            for feature, cell, count in entries
            for part in (
                [(feature, cell, count - count // 2), (feature, cell, count // 2)]
                if count > 1
                else [(feature, cell, count)]
            )
        ]
    order = np.random.default_rng(11).permutation(len(entries))
    return [entries[index] for index in order]


LAYOUT_TYPES = [GENE] * 10 + [ANTIBODY] * 2


@pytest.mark.parametrize("is_filtered", [True, False], ids=["every barcode", "cutoff"])
@pytest.mark.parametrize(
    ("layout", "grouped_by_cell"),
    [
        ("cell", True),
        ("descending", True),
        ("feature", False),
        ("shuffled", False),
        ("shuffledDuplicates", False),
    ],
)
def test_every_order_of_the_entries_gives_the_counts_of_the_matrix(
    tmp_path, temporary, layout, grouped_by_cell, is_filtered
) -> None:
    values = layout_counts()
    write_mex(
        tmp_path / "mex",
        layout_entries(values, layout),
        n_features=12,
        n_cells=30,
        feature_types=LAYOUT_TYPES,
    )
    reader = scarf.CrDirReader(
        str(tmp_path / "mex"), is_filtered=is_filtered, filtering_cutoff=1500
    )
    kept = np.arange(30) if is_filtered else np.flatnonzero(values.sum(axis=1) > 1500)
    assert len(kept) == (30 if is_filtered else 28)
    assert reader.nCells == len(kept)
    assert reader.cell_names() == [f"c{index}" for index in kept]
    assert list(reader.validBarcodeIdx) == [index + 1 for index in kept]
    assert reader._engine.cellMajor is grouped_by_cell
    # Seven lines at a time, so that the entries of a cell span chunks.
    for batch_size in (4, 7, 30, 100):
        batches = list(reader.consume(batch_size, lines_in_mem=7))
        assert [batch.shape[0] for batch in batches] == [
            min(batch_size, len(kept) - start)
            for start in range(0, len(kept), batch_size)
        ]
        assert all(batch.shape[1] == 12 for batch in batches)
        assert all(batch.dtype == np.uint32 for batch in batches)
        np.testing.assert_array_equal(
            np.vstack([batch.toarray() for batch in batches]), values[kept]
        )
        # No coordinate repeats in a batch.
        assert sum(batch.nnz for batch in batches) == np.count_nonzero(values[kept])
    assert not os.listdir(temporary)

    root = import_store(reader, tmp_path / "imported.zarr", batch_size=8)
    np.testing.assert_array_equal(root["RNA/counts"][:], values[kept, :10])
    np.testing.assert_array_equal(root["ADT/counts"][:], values[kept, 10:])
    assert [str(x) for x in root["cellData/ids"][:]] == [f"c{i}" for i in kept]
    assert not os.listdir(temporary)


@pytest.mark.parametrize(
    ("layout", "grouped_by_cell"),
    [("cell", True), ("descending", True), ("feature", False), ("shuffled", False)],
)
def test_scan_finds_the_order_and_the_totals_across_its_chunks(
    tmp_path, monkeypatch, scarf_warnings, layout, grouped_by_cell
) -> None:
    # Every layout spans many chunks of the scan, which reads two lines at a time.
    monkeypatch.setattr(mtx_module, "_SCAN_LINES", 2)
    values = layout_counts()
    entries = layout_entries(values, layout)
    # One value that is no count, in the second chunk.
    feature, cell, count = entries[3]
    entries[3] = (feature, cell, count + 0.5)
    write_mex(tmp_path, entries, n_features=12, n_cells=30, field="real")
    reader = scarf.CrDirReader(str(tmp_path), is_filtered=False, filtering_cutoff=1500)
    assert reader._engine.cellMajor is grouped_by_cell
    kept = np.flatnonzero(values.sum(axis=1) > 1500)
    assert reader.cell_names() == [f"c{index}" for index in kept]
    np.testing.assert_array_equal(read_dense(reader, batch_size=9), values[kept])
    (warning,) = scarf_warnings
    assert f"such as {count + 0.5}" in warning


@pytest.mark.parametrize(
    "empty", [[0], [1], [2], [0, 1], [1, 2], [0, 2], [0, 1, 2]], ids=str
)
def test_barcode_without_entries_is_a_cell_without_counts(tmp_path, empty) -> None:
    counts = np.array(COUNTS)
    counts[empty] = 0
    write_mex(tmp_path, entries_of(counts))
    reader = scarf.CrDirReader(str(tmp_path))
    assert reader.nCells == 3
    assert reader.cell_names() == ["c0", "c1", "c2"]
    assert read_dense(reader, batch_size=1).tolist() == counts.tolist()
    assert read_dense(reader, batch_size=2).tolist() == counts.tolist()
    content = store_content(import_store(reader, tmp_path / "imported.zarr"))
    assert content["cells"] == ["c0", "c1", "c2"]
    assert content["assays"]["RNA"]["counts"] == counts.tolist()


def test_matrix_that_scipy_writes_is_read(tmp_path, temporary) -> None:
    rng = np.random.default_rng(3)
    cells_by_features = rng.integers(0, 4, size=(40, 9)) * (rng.random((40, 9)) < 0.4)
    cells_by_features[17] = 0
    for name, matrix in (
        # A CSR matrix of features by cells is written sorted by feature,
        # with integer values.
        ("by_feature", csr_matrix(cells_by_features.T)),
        # Counts held as floats are written as real values such as 3.0e+00.
        ("real", csr_matrix(cells_by_features.T.astype(np.float64))),
    ):
        folder = write_mex(tmp_path / name, [], n_features=9, n_cells=40)
        scipy.io.mmwrite(str(folder / "matrix.mtx"), matrix)
        written = scipy.io.mmread(str(folder / "matrix.mtx")).toarray()
        reader = scarf.CrDirReader(str(folder))
        assert reader._engine.cellMajor is False
        dense = read_dense(reader, batch_size=16, lines_in_mem=50)
        np.testing.assert_array_equal(dense, written.T)
        np.testing.assert_array_equal(dense, cells_by_features)
        assert dense.dtype == np.uint32
    assert not os.listdir(temporary)


@pytest.mark.parametrize(
    "entries",
    [
        # Two entries of feature 1 in barcode 1, one after the other.
        [(1, 1, 5), (1, 1, 7), (3, 1, 2), (2, 2, 4), (1, 3, 1), (3, 3, 9)],
        # The same two entries with another feature between them.
        [(1, 1, 5), (3, 1, 2), (1, 1, 7), (2, 2, 4), (1, 3, 1), (3, 3, 9)],
        # The same two entries with other barcodes between them.
        [(1, 1, 5), (2, 2, 4), (1, 3, 1), (3, 3, 9), (3, 1, 2), (1, 1, 7)],
        # Three entries of one coordinate, sorted by feature.
        [(1, 1, 5), (1, 1, 3), (1, 1, 4), (1, 3, 1), (2, 2, 4), (3, 1, 2), (3, 3, 9)],
    ],
    ids=["adjacent", "within the barcode", "across barcodes", "sorted by feature"],
)
def test_entries_that_repeat_a_coordinate_are_summed(tmp_path, entries) -> None:
    write_mex(tmp_path, entries)
    for options in ({}, {"is_filtered": False, "filtering_cutoff": 13}):
        reader = scarf.CrDirReader(str(tmp_path), **options)
        expected = [[12, 0, 2], [0, 4, 0], [1, 0, 9]]
        if options:
            # The total of the first barcode, 14, counts both entries.
            assert reader.cell_names() == ["c0"]
            expected = expected[:1]
        for lines_in_mem in (1, 2, 100):
            batches = list(reader.consume(2, lines_in_mem=lines_in_mem))
            assert np.vstack([b.toarray() for b in batches]).tolist() == expected
            assert sum(b.nnz for b in batches) == np.count_nonzero(expected)
    content = store_content(import_store(reader, tmp_path / "imported.zarr"))
    assert content["assays"]["RNA"]["counts"] == [[12, 0, 2]]


def test_values_are_cast_to_the_dtype_that_is_asked_for(tmp_path) -> None:
    write_mex(
        tmp_path,
        [(3, 1, 2.5), (1, 1, 5.25), (1, 2, 1.5), (1, 1, 1.5), (2, 3, 300)],
        field="real",
    )
    reader = scarf.CrDirReader(str(tmp_path))
    # Sorted into rows, the values keep their fractions and their sums.
    assert reader._engine.cellMajor is False
    assert read_dense(reader, dtype=np.float64).tolist() == [
        [6.75, 0, 2.5],
        [1.5, 0, 0],
        [0, 300, 0],
    ]
    assert read_dense(reader).tolist() == [[6, 0, 2], [1, 0, 0], [0, 300, 0]]
    assert read_dense(reader, dtype=np.uint8).tolist() == [
        [6, 0, 2],
        [1, 0, 0],
        [0, 44, 0],
    ]
    for dtype in (np.uint8, np.uint16, np.int64, np.float32):
        assert all(batch.dtype == dtype for batch in reader.consume(2, dtype=dtype))


def test_reading_scans_the_file_once_and_reads_it_once_for_each_pass(
    tmp_path, temporary, monkeypatch
) -> None:
    reads: list[int] = []
    entries_of_file = mtx_module.matrix_market_entries

    def counted(header, chunk_rows, **options):
        reads.append(chunk_rows)
        return entries_of_file(header, chunk_rows, **options)

    monkeypatch.setattr(mtx_module, "matrix_market_entries", counted)
    for name, entries in (("by_cell", ENTRIES), ("by_feature", sorted(ENTRIES))):
        reads.clear()
        reader = scarf.CrDirReader(str(write_mex(tmp_path / name, entries)))
        assert reads == [1_000_000]
        assert read_dense(reader, lines_in_mem=4).tolist() == COUNTS
        assert read_dense(reader, lines_in_mem=5).tolist() == COUNTS
        assert reads == [1_000_000, 4, 5]


def test_rows_are_sorted_in_temporary_files_only_for_entries_out_of_order(
    tmp_path, temporary
) -> None:
    sorted_by_cell = scarf.CrDirReader(str(write_mex(tmp_path / "by_cell", ENTRIES)))
    source = sorted_by_cell.consume(1)
    assert next(source).toarray().tolist() == [COUNTS[0]]
    assert not os.listdir(temporary)
    assert sorted_by_cell._engine.temporaryDiskBytes == 0
    source.close()

    by_feature = scarf.CrDirReader(
        str(write_mex(tmp_path / "by_feature", sorted(ENTRIES)))
    )
    assert not os.listdir(temporary)
    source = by_feature.consume(1)
    assert next(source).toarray().tolist() == [COUNTS[0]]
    (folder,) = os.listdir(temporary)
    assert folder.startswith("scarf-mtx-rows-")
    assert sorted(os.listdir(temporary / folder)) == ["data.bin", "indices.bin"]
    # Five counts below 256 as uint8, each with an int32 feature.
    assert by_feature._engine.temporaryDiskBytes == 5 * (1 + 4)
    assert os.path.getsize(temporary / folder / "data.bin") == 5
    assert os.path.getsize(temporary / folder / "indices.bin") == 5 * 4
    assert [batch.toarray().tolist() for batch in source] == [[COUNTS[1]], [COUNTS[2]]]
    assert not os.listdir(temporary)


def test_temporary_rows_are_removed_when_reading_stops_early(
    tmp_path, temporary
) -> None:
    write_mex(tmp_path / "mex", sorted(ENTRIES))
    reader = scarf.CrDirReader(str(tmp_path / "mex"))

    # The caller closes the batches.
    source = reader.consume(1)
    next(source)
    assert os.listdir(temporary)
    source.close()
    assert not os.listdir(temporary)

    # The caller closes the reader.
    source = reader.consume(1)
    next(source)
    assert os.listdir(temporary)
    reader.close()
    assert not os.listdir(temporary)
    source.close()

    # The caller drops the batches and the reader.
    source = reader.consume(1)
    next(source)
    assert os.listdir(temporary)
    del source, reader
    gc.collect()
    assert not os.listdir(temporary)

    # The reader reads the matrix again after each of them.
    reader = scarf.CrDirReader(str(tmp_path / "mex"))
    next(reader.consume(1))
    assert read_dense(reader).tolist() == COUNTS


def test_rows_of_an_engine_that_was_never_released_are_unmapped_and_removed(
    tmp_path, temporary, monkeypatch
) -> None:
    write_mex(tmp_path / "mex", sorted(ENTRIES))
    reader = scarf.CrDirReader(str(tmp_path / "mex"))
    reader._engine._prepare_rows(10)
    maps = [
        array._mmap
        for array in (reader._engine._rowData, reader._engine._rowIndices)
        if getattr(array, "_mmap", None) is not None
    ]
    assert len(maps) == 2
    assert os.listdir(temporary)
    remove = shutil.rmtree

    def windows_rmtree(path, *args, **kwargs):
        # Windows refuses to remove a file that is still memory-mapped.
        if any(not mapping.closed for mapping in maps):
            raise PermissionError(13, "The file is still mapped", str(path))
        return remove(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", windows_rmtree)
    del reader
    gc.collect()
    assert all(mapping.closed for mapping in maps)
    assert not os.listdir(temporary)


@pytest.mark.parametrize("mapped_files_stay", [True, False])
@pytest.mark.parametrize("order", ["cell", "feature"])
def test_objects_are_collected_only_where_mapped_rows_cannot_be_removed(
    tmp_path, temporary, monkeypatch, order, mapped_files_stay
) -> None:
    from types import SimpleNamespace

    collections: list[None] = []
    monkeypatch.setattr(
        mtx_module, "gc", SimpleNamespace(collect=lambda: collections.append(None))
    )
    monkeypatch.setattr(mtx_module, "_MAPPED_FILES_STAY", mapped_files_stay)
    folder = write_mex(tmp_path / "mex", entries_of(np.array(COUNTS), order))
    reader = scarf.CrDirReader(str(folder))
    assert read_dense(reader).tolist() == COUNTS
    reader.close()
    assert not os.listdir(temporary)
    # A full collection walks every object of the process. Only rows sorted
    # into mapped files need one, where such files cannot be removed.
    assert len(collections) == (1 if mapped_files_stay and order == "feature" else 0)


def test_rows_removed_while_they_are_read_end_the_batches_with_an_error(
    tmp_path, temporary
) -> None:
    reader = scarf.CrDirReader(str(write_mex(tmp_path / "mex", sorted(ENTRIES))))
    first, second = reader.consume(1), reader.consume(1)
    assert next(first).toarray().tolist() == [COUNTS[0]]
    # A second loop reads the rows that the first one sorted.
    assert next(second).toarray().tolist() == [COUNTS[0]]
    assert len(os.listdir(temporary)) == 1
    assert [batch.toarray().tolist() for batch in first] == [[COUNTS[1]], [COUNTS[2]]]
    assert not os.listdir(temporary)
    with pytest.raises(
        RuntimeError,
        match="temporary rows of .*matrix.mtx were removed while they were read",
    ):
        next(second)

    source = reader.consume(1)
    next(source)
    reader.close()
    with pytest.raises(RuntimeError, match="were removed while they were read"):
        next(source)
    assert read_dense(reader).tolist() == COUNTS


def test_matrix_out_of_order_without_a_kept_entry_holds_no_cells(
    tmp_path, temporary
) -> None:
    # No barcode has a total above the cutoff, so no row is sorted.
    reader = scarf.CrDirReader(
        str(write_mex(tmp_path / "mex", sorted(ENTRIES))),
        is_filtered=False,
        filtering_cutoff=20,
    )
    assert reader._engine.cellMajor is False
    assert reader.nCells == 0
    assert reader.cell_names() == []
    assert list(reader.consume(1)) == []
    assert reader._engine.temporaryDiskBytes == 0
    assert not os.listdir(temporary)


def test_temporary_rows_that_cannot_be_removed_are_named_in_a_warning(
    tmp_path, temporary, monkeypatch, scarf_warnings
) -> None:
    reader = scarf.CrDirReader(str(write_mex(tmp_path / "mex", sorted(ENTRIES))))
    monkeypatch.setattr(shutil, "rmtree", lambda path, **options: None)
    assert read_dense(reader).tolist() == COUNTS
    (folder,) = os.listdir(temporary)
    (warning,) = scarf_warnings
    assert warning == (
        f"The temporary rows in {temporary / folder} could not be removed"
    )


def test_rows_that_fail_to_sort_leave_no_temporary_file(
    tmp_path, temporary, monkeypatch
) -> None:
    write_mex(tmp_path / "mex", sorted(ENTRIES))
    reader = scarf.CrDirReader(str(tmp_path / "mex"))

    def interrupted(self, *args):
        raise KeyboardInterrupt

    monkeypatch.setattr(mtx_module.MtxEngine, "_sort_rows", interrupted)
    with pytest.raises(KeyboardInterrupt):
        next(reader.consume(1))
    assert not os.listdir(temporary)


def test_sorting_rows_needs_room_in_the_temporary_directory(
    tmp_path, temporary, monkeypatch
) -> None:
    write_mex(tmp_path / "mex", sorted(ENTRIES))
    reader = scarf.CrDirReader(str(tmp_path / "mex"))
    usage = shutil.disk_usage(temporary)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage._replace(free=24))
    with pytest.raises(
        OSError, match="needs 25 temporary bytes, but 24 bytes are free"
    ):
        next(reader.consume(1))
    assert not os.listdir(temporary)


@pytest.mark.parametrize(
    ("entries", "changed", "options"),
    [
        # Sorted by barcode, then with the last barcode first.
        (
            ENTRIES,
            [(1, 3, 1), (3, 3, 9), (1, 1, 5), (3, 1, 2), (2, 2, 4)],
            {},
        ),
        (
            ENTRIES,
            [(1, 1, 5), (3, 1, 2), (1, 3, 1), (2, 2, 4), (3, 3, 9)],
            {},
        ),
        # Sorted by feature, then with an entry of barcode 3 in barcode 1.
        (
            sorted(ENTRIES),
            [(1, 1, 5), (1, 1, 1), (2, 2, 4), (3, 1, 2), (3, 3, 9)],
            {},
        ),
        # Sorted by feature, then with a count above every total of the scan.
        (
            sorted(ENTRIES),
            [(1, 1, 5), (1, 3, 1), (2, 2, 400), (3, 1, 2), (3, 3, 9)],
            {},
        ),
        # Barcodes 1 and 3 are kept, then an entry of barcode 1 is in barcode 2.
        (
            sorted(ENTRIES),
            [(1, 2, 5), (1, 3, 1), (2, 2, 4), (3, 1, 2), (3, 3, 9)],
            {"is_filtered": False, "filtering_cutoff": 4},
        ),
    ],
    ids=["order", "order across chunks", "barcode", "count", "fewer entries"],
)
def test_matrix_that_changes_after_the_scan_is_refused(
    tmp_path, temporary, entries, changed, options
) -> None:
    folder = write_mex(tmp_path / "mex", entries)
    reader = scarf.CrDirReader(str(folder), **options)
    # The same number of entries, in another order, of other barcodes or of
    # other counts.
    write_text(folder / "matrix.mtx", matrix_text(changed, 3, 3))
    with pytest.raises(RuntimeError, match="matrix.mtx differ from the ones that"):
        read_dense(reader, lines_in_mem=2)
    assert not os.listdir(temporary)


def test_tables_are_gzip_by_their_first_bytes(tmp_path) -> None:
    folder = write_mex(tmp_path, ENTRIES)
    barcodes = (folder / "barcodes.tsv").read_bytes()
    (folder / "barcodes.tsv").write_bytes(gzip.compress(barcodes, mtime=0))
    matrix = (folder / "matrix.mtx").read_bytes()
    (folder / "matrix.mtx").write_bytes(gzip.compress(matrix, mtime=0))
    # A plain table whose name ends in .gz.
    (folder / "features.tsv.gz").write_bytes((folder / "genes.tsv").read_bytes())
    reader = scarf.CrDirReader(str(folder))
    assert reader.grpNames["feature_ids"] == ("features.tsv.gz", 0)
    assert reader.cell_names() == ["c0", "c1", "c2"]
    assert reader.feature_names() == ["g0", "g1", "g2"]
    assert read_dense(reader).tolist() == COUNTS


def test_entries_are_separated_by_any_white_space_or_by_the_separator(
    tmp_path, scarf_warnings
) -> None:
    folder = write_mex(tmp_path / "tabs", ENTRIES)
    text = matrix_text(ENTRIES, 3, 3)
    head, body = text.split("3 3 5\n")
    write_text(folder / "matrix.mtx", head + "3 3 5\n" + body.replace(" ", " \t "))
    assert read_dense(scarf.CrDirReader(str(folder))).tolist() == COUNTS

    folder = write_mex(tmp_path / "commas", sorted(ENTRIES))
    body = "".join(f"{f},{c},{v}\n" for f, c, v in sorted(ENTRIES))
    for sizes in ("3,3,5", "3 3 5"):
        write_text(folder / "matrix.mtx", head + sizes + "\n" + body)
        reader = scarf.CrDirReader(str(folder), mtx_separator=",")
        assert reader.sep == ","
        assert read_dense(reader).tolist() == COUNTS
    assert scarf_warnings == []


def test_peak_table_names_each_peak_by_its_place(tmp_path) -> None:
    folder = write_mex(tmp_path, ENTRIES, features_name="peaks.bed")
    write_text(
        folder / "peaks.bed", "chr1\t10109\t10357\nchr1\t180730\t181630\n\nchrX\t5\t9\n"
    )
    reader = scarf.CrDirReader(str(folder))
    peaks = ["chr1:10109-10357", "chr1:180730-181630", "chrX:5-9"]
    assert reader.feature_ids() == peaks
    assert reader.feature_names() == peaks
    assert reader.feature_types() == ["Peaks"] * 3
    assert list(reader.assayFeats.columns) == ["ATAC"]
    assert store_content(import_store(reader, tmp_path / "imported.zarr")) == {
        "cells": ["c0", "c1", "c2"],
        "assays": {"ATAC": {"ids": peaks, "names": peaks, "counts": COUNTS}},
    }


@pytest.mark.parametrize(
    ("table", "message"),
    [
        (
            "chr1\t10109\t10357\nchr1\t180730\nchr2\t1\t2\n",
            (
                r"a chromosome, a start and an end in each row, but row 2 of "
                r"'.*peaks.bed.gz' holds 'chr1\\t180730'"
            ),
        ),
        (
            "chr1\tstart\t10357\nchr1\t180730\t181630\nchr2\t1\t2\n",
            r"must be whole numbers, but row 1 of '.*peaks.bed.gz' holds",
        ),
    ],
)
def test_peak_table_whose_row_is_no_peak_is_refused(tmp_path, table, message) -> None:
    folder = write_mex(tmp_path, ENTRIES, features_name="peaks.bed.gz")
    write_text(folder / "peaks.bed.gz", table)
    with pytest.raises(ValueError, match=message):
        scarf.CrDirReader(str(folder))


def write_parse(
    folder: Path,
    *,
    matrix_name: str = "DGE.mtx.gz",
    genes_name: str = "genes.csv",
    cells_name: str = "cell_metadata.csv",
    entries=((1, 1, 1), (1, 2, 2), (2, 1, 3), (3, 2, 1), (3, 2, 4)),
    genes: str = 'gene_id,gene_name,genome\nENSG1,Gene 1,hg38\nENSG2,"Gene, 2",hg38\n',
    cells: str = "bc_wells,sample,tscp_count\n01_01_01,A,1\n01_01_02,A,2\n01_02_01,B,3\n",
) -> Path:
    """Write the files of Parse Biosciences: a matrix of three cells by two
    genes, whose rows are the cells, with a table of genes and one of cells."""
    folder.mkdir(parents=True, exist_ok=True)
    write_text(folder / matrix_name, matrix_text(list(entries), 3, 2))
    write_text(folder / genes_name, genes)
    write_text(folder / cells_name, cells)
    return folder


@pytest.mark.parametrize(
    ("matrix_name", "genes_name", "cells_name"),
    [
        ("DGE.mtx.gz", "genes.csv", "cell_metadata.csv"),
        ("DGE.mtx", "all_genes.csv", "cell_metadata.csv"),
        ("count_matrix.mtx", "all_genes.csv", "cell_metadata.csv"),
        ("count_matrix.mtx.gz", "all_genes.csv.gz", "cell_metadata.csv.gz"),
    ],
)
def test_files_of_parse_biosciences_are_found_and_read(
    tmp_path, matrix_name, genes_name, cells_name
) -> None:
    folder = write_parse(
        tmp_path, matrix_name=matrix_name, genes_name=genes_name, cells_name=cells_name
    )
    write_text(folder / "process.log", "done\n")
    reader = scarf.CrDirReader(str(folder))
    assert reader.matFn == str(folder) + "/" + matrix_name
    assert reader.cell_names() == ["01_01_01", "01_01_02", "01_02_01"]
    assert reader.feature_ids() == ["ENSG1", "ENSG2"]
    assert reader.feature_names() == ["Gene 1", "Gene, 2"]
    assert reader.feature_types() == [GENE, GENE]
    assert reader.grpNames == {
        "feature_ids": (genes_name, "gene_id"),
        "feature_names": (genes_name, "gene_name"),
        "feature_types": (genes_name, None),
        "cell_names": (cells_name, "bc_wells"),
    }
    header = reader.read_header()
    assert header.iloc[0].tolist() == [2, 3, 5]
    # The rows of the matrix are the cells, and cell 3 holds gene 2 twice.
    assert store_content(import_store(reader, tmp_path / "imported.zarr")) == {
        "cells": ["01_01_01", "01_01_02", "01_02_01"],
        "assays": {
            "RNA": {
                "ids": ["ENSG1", "ENSG2"],
                "names": ["Gene 1", "Gene, 2"],
                "counts": [[1, 2], [3, 0], [0, 5]],
            }
        },
    }


def test_parse_matrix_in_any_order_and_genes_without_names(tmp_path, temporary) -> None:
    folder = write_parse(
        tmp_path,
        entries=((3, 2, 4), (1, 2, 2), (2, 1, 3), (1, 1, 1), (3, 2, 1)),
        genes="feature_id\nENSG1\nENSG2\n",
        cells="sample,bc_index\nA,cell-0\nA,cell-1\n\nB,cell-2\n",
    )
    reader = scarf.CrDirReader(str(folder))
    assert reader._engine.cellMajor is False
    assert reader.cell_names() == ["cell-0", "cell-1", "cell-2"]
    assert reader.feature_ids() == ["ENSG1", "ENSG2"]
    # Without a column of names the ids are the names.
    assert reader.feature_names() == ["ENSG1", "ENSG2"]
    assert read_dense(reader).tolist() == [[1, 2], [3, 0], [0, 5]]
    assert not os.listdir(temporary)


def test_square_parse_matrix_is_read_with_cells_as_rows(tmp_path) -> None:
    folder = tmp_path / "parse"
    folder.mkdir()
    write_text(folder / "count_matrix.mtx", matrix_text([(1, 2, 7), (2, 1, 3)], 2, 2))
    write_text(folder / "all_genes.csv", "gene_id,gene_name\nE1,G1\nE2,G2\n")
    write_text(folder / "cell_metadata.csv", "bc_wells\nw1\nw2\n")
    # Row 1 is cell w1, which holds 7 of gene 2.
    assert read_dense(scarf.CrDirReader(str(folder))).tolist() == [[0, 7], [3, 0]]


def test_parse_cell_table_names_its_ids_in_one_column(tmp_path) -> None:
    both = "bc_wells,bc_index,sample\nw1,i1,A\nw2,i2,A\nw3,i3,B\n"
    folder = write_parse(tmp_path / "both", cells=both)
    with pytest.raises(
        ValueError,
        match=r"'bc_wells' or 'bc_index', but '.*cell_metadata.csv' holds both; "
        "name the column with the argument cell_id_key of MtxReader",
    ):
        scarf.CrDirReader(str(folder))
    paths = [str(folder / n) for n in ("DGE.mtx.gz", "genes.csv", "cell_metadata.csv")]
    reader = scarf.MtxReader(*paths, cell_id_key="bc_index")
    assert reader.cell_names() == ["i1", "i2", "i3"]
    assert reader.grpNames["cell_names"] == ("cell_metadata.csv", "bc_index")
    assert read_dense(reader).tolist() == [[1, 2], [3, 0], [0, 5]]
    assert scarf.MtxReader(*paths, cell_id_key="sample").cell_names() == ["A", "A", "B"]
    with pytest.raises(
        ValueError,
        match=r"holds no column 'barcode' for the cell IDs; its columns are "
        "bc_wells, bc_index, sample",
    ):
        scarf.MtxReader(*paths, cell_id_key="barcode")

    neither = write_parse(tmp_path / "neither", cells="cell,sample\nw1,A\nw2,A\nw3,B\n")
    with pytest.raises(ValueError, match="cell_metadata.csv' holds neither"):
        scarf.CrDirReader(str(neither))


@pytest.mark.parametrize(
    ("genes", "cells", "message"),
    [
        (
            "symbol,genome\nG1,hg38\nG2,hg38\n",
            None,
            (
                r"gene IDs in one of the columns gene_id, feature_id, id, gene, but "
                r"'.*genes.csv' holds the columns symbol, genome"
            ),
        ),
        ("", None, r"'.*genes.csv' holds no header that names its columns"),
        (
            None,
            "sample,bc_wells\nA,w1\nB\nA,w3\n",
            r"Row 2 of '.*cell_metadata.csv' holds 1 fields, fewer than its header",
        ),
        (
            None,
            b"bc_wells,sample\nw1,A\nw\xff2,A\nw3,B\n",
            (
                r"Barcodes must be UTF-8 text; row 2 of the column 'bc_wells' of "
                r"'.*cell_metadata.csv' holds b'w\\xff2'"
            ),
        ),
        (
            None,
            b"bc_wells,sample\nw1,A\nw2,\xe9\nw3,B\n",
            (
                r"The tables of a Matrix Market matrix must be UTF-8 text; row 2 of "
                r"the column 'sample' of '.*cell_metadata.csv' holds b'\\xe9'"
            ),
        ),
        (
            None,
            b"bc_wells,s\xe9\nw1,A\nw2,A\nw3,B\n",
            (
                r"must be UTF-8 text; the header of '.*cell_metadata.csv' holds "
                r"b's\\xe9'"
            ),
        ),
    ],
    ids=["no id column", "no header", "short row", "id", "other column", "header"],
)
def test_parse_table_that_cannot_be_read_is_refused(
    tmp_path, genes, cells, message
) -> None:
    folder = write_parse(tmp_path)
    if genes is not None:
        write_text(folder / "genes.csv", genes)
    if cells is not None:
        (folder / "cell_metadata.csv").write_bytes(
            cells if isinstance(cells, bytes) else cells.encode()
        )
    with pytest.raises(ValueError, match=message):
        scarf.CrDirReader(str(folder))


def test_parse_tables_that_are_missing_or_damaged_are_refused(tmp_path) -> None:
    lone = tmp_path / "lone"
    lone.mkdir()
    write_text(lone / "DGE.mtx", matrix_text([(1, 1, 1)], 3, 2))
    write_text(lone / "all_genes.csv", "gene_id\nE1\nE2\n")
    with pytest.raises(IOError, match="No count matrix with its tables"):
        scarf.CrDirReader(str(lone))

    folder = write_parse(tmp_path / "cut", cells_name="cell_metadata.csv.gz")
    data = (folder / "cell_metadata.csv.gz").read_bytes()
    (folder / "cell_metadata.csv.gz").write_bytes(data[:20])
    with pytest.raises(
        ValueError, match="cell_metadata.csv.gz' is cut short or corrupt"
    ):
        scarf.CrDirReader(str(folder))

    # The csv module refuses a field of more than 131,072 characters.
    folder = write_parse(
        tmp_path / "long", genes="gene_id\nE1\n" + "E" * 200_000 + "\n"
    )
    with pytest.raises(
        ValueError, match="genes.csv' could not be read as a comma-separated table"
    ):
        scarf.CrDirReader(str(folder))


def test_refusal_of_text_names_the_table_when_no_field_holds_the_bytes(
    tmp_path,
) -> None:
    table = tmp_path / "genes.tsv"
    write_text(table, "f0\tg0\n")
    refusal = mtx_module._text_refusal(
        str(table), "'genes.tsv'", {}, "The tables", sep="\t", header=False
    )
    assert isinstance(refusal, ValueError)
    assert str(refusal) == "The tables must be UTF-8 text, but 'genes.tsv' is not"


def test_matrix_under_a_prefix_is_found_when_cell_ranger_names_are_absent(
    tmp_path,
) -> None:
    folder = write_mex(
        tmp_path / "geo",
        ENTRIES,
        matrix_name="GSM1_Matrix.mtx.gz",
        features_name="GSM1_features.tsv.gz",
        barcodes_name="gsm1_barcodes.tsv.gz",
    )
    # A matrix without its tables and a subdirectory with a whole one are
    # not matrices of this directory.
    write_text(folder / "GSM2_matrix.mtx", matrix_text([(1, 1, 8)], 3, 3))
    write_mex(folder / "nested", [(1, 1, 8)])
    reader = scarf.CrDirReader(str(folder))
    assert reader.matFn == str(folder) + "/GSM1_Matrix.mtx.gz"
    assert reader.grpNames["feature_ids"] == ("GSM1_features.tsv.gz", 0)
    assert reader.grpNames["cell_names"] == ("gsm1_barcodes.tsv.gz", 0)
    assert read_dense(reader).tolist() == COUNTS

    # The names of Cell Ranger are read first when the directory holds both.
    write_mex(folder, [(1, 1, 8), (2, 2, 1), (3, 3, 1)])
    reader = scarf.CrDirReader(str(folder))
    assert reader.matFn == str(folder) + "/matrix.mtx"
    assert read_dense(reader).tolist() == [[8, 0, 0], [0, 1, 0], [0, 0, 1]]


def test_files_that_macos_writes_beside_a_matrix_are_not_matrices(tmp_path) -> None:
    folder = write_mex(
        tmp_path / "geo",
        ENTRIES,
        matrix_name="GSM1_matrix.mtx",
        features_name="GSM1_features.tsv",
        barcodes_name="GSM1_barcodes.tsv",
    )
    write_parse(tmp_path / "parse")
    # The resource fork of each file that macOS copies to a ZIP archive.
    fork = b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X        "
    for directory, names in (
        (folder, ("GSM1_matrix.mtx", "GSM1_features.tsv", "GSM1_barcodes.tsv")),
        (tmp_path / "parse", ("DGE.mtx.gz", "genes.csv", "cell_metadata.csv")),
    ):
        for name in names:
            (directory / f"._{name}").write_bytes(fork)
    reader = scarf.CrDirReader(str(folder))
    assert reader.matFn == str(folder) + "/GSM1_matrix.mtx"
    assert read_dense(reader).tolist() == COUNTS
    parse = scarf.CrDirReader(str(tmp_path / "parse"))
    assert parse.matFn == str(tmp_path / "parse") + "/DGE.mtx.gz"
    assert read_dense(parse).tolist() == [[1, 2], [3, 0], [0, 5]]


@pytest.mark.parametrize(
    "matrix_name", ["count_matrix.mtx", "DGE.mtx.gz", "matrix.mtx"]
)
def test_named_tables_decide_the_layout_whatever_the_name_of_the_matrix(
    tmp_path, matrix_name
) -> None:
    # Tables of 10x Genomics beside a matrix that Parse Biosciences would name.
    tenx = write_mex(tmp_path / "tenx", ENTRIES, matrix_name=matrix_name)
    reader = scarf.MtxReader(
        tenx / matrix_name, tenx / "genes.tsv", tenx / "barcodes.tsv"
    )
    assert reader.cell_names() == ["c0", "c1", "c2"]
    assert reader.feature_names() == ["g0", "g1", "g2"]
    assert read_dense(reader).tolist() == COUNTS

    # Tables of Parse Biosciences under other names, beside any matrix.
    parse = write_parse(
        tmp_path / "parse",
        matrix_name=matrix_name,
        genes_name="rows.csv",
        cells_name="columns.txt",
    )
    reader = scarf.MtxReader(
        parse / matrix_name, parse / "rows.csv", parse / "columns.txt"
    )
    assert reader.cell_names() == ["01_01_01", "01_01_02", "01_02_01"]
    assert reader.feature_names() == ["Gene 1", "Gene, 2"]
    # The rows of a Parse matrix are its cells.
    assert read_dense(reader).tolist() == [[1, 2], [3, 0], [0, 5]]


def test_a_table_of_parse_beside_one_of_10x_is_refused(tmp_path) -> None:
    folder = write_mex(tmp_path, ENTRIES, matrix_name="count_matrix.mtx")
    write_text(folder / "genes.csv", "gene_id,gene_name\nf0,g0\nf1,g1\nf2,g2\n")
    write_text(folder / "cells.csv", "bc_wells,sample\nc0,A\nc1,A\nc2,B\n")
    matrix = folder / "count_matrix.mtx"
    for features, cells, parse_table in (
        ("genes.csv", "barcodes.tsv", "genes.csv"),
        ("genes.tsv", "cells.csv", "cells.csv"),
    ):
        with pytest.raises(
            ValueError,
            match=(
                rf"'.*{parse_table}' names its columns as a table of Parse "
                "Biosciences, but '.*' does not"
            ),
        ):
            scarf.MtxReader(matrix, folder / features, folder / cells)
    # A tab-separated table whose first ID is a Parse column name is no Parse
    # table, as it names no columns.
    write_text(folder / "genes.tsv", f"gene_id\tg0\t{GENE}\nf1\tg1\t{GENE}\nf2\n")
    reader = scarf.MtxReader(matrix, folder / "genes.tsv", folder / "barcodes.tsv")
    assert reader.feature_ids() == ["gene_id", "f1", "f2"]


def test_directory_must_hold_one_matrix_with_its_tables(tmp_path) -> None:
    folder = write_mex(
        tmp_path / "two",
        ENTRIES,
        matrix_name="a_matrix.mtx",
        features_name="a_genes.tsv",
        barcodes_name="a_barcodes.tsv",
    )
    write_mex(
        folder,
        ENTRIES,
        matrix_name="b_matrix.mtx",
        features_name="b_peaks.bed",
        barcodes_name="b_barcodes.tsv",
    )
    with pytest.raises(
        ValueError,
        match=r"holds 2 matrices with their tables: a_matrix.mtx, b_matrix.mtx. "
        "Read one of them with MtxReader",
    ):
        scarf.CrDirReader(str(folder))

    lone = tmp_path / "lone"
    lone.mkdir()
    write_text(lone / "matrix.mtx", matrix_text(ENTRIES, 3, 3))
    write_text(lone / "barcodes.tsv", "c0\nc1\nc2\n")
    for missing in (str(lone), str(tmp_path / "absent")):
        with pytest.raises(
            IOError, match="No count matrix with its tables of features and barcodes"
        ):
            scarf.CrDirReader(missing)


def test_matrix_whose_rows_are_the_barcodes_is_read_by_its_dimensions(
    tmp_path, scarf_warnings
) -> None:
    # Two cells by three features, written with the cells as rows.
    counts = np.array([[5, 0, 2], [0, 4, 1]])
    folder = write_mex(tmp_path, [], n_features=3, n_cells=2)
    cells, features = np.nonzero(counts)
    write_text(
        folder / "matrix.mtx",
        matrix_text(
            [
                (int(c) + 1, int(f) + 1, int(counts[c, f]))
                for c, f in zip(cells, features)
            ],
            2,
            3,
        ),
    )
    for options, kept in (
        ({}, [0, 1]),
        ({"is_filtered": False, "filtering_cutoff": 5}, [0]),
    ):
        scarf_warnings.clear()
        reader = scarf.CrDirReader(str(folder), **options)
        assert reader.read_header().iloc[0].tolist() == [3, 2, 4]
        assert read_dense(reader).tolist() == counts[kept].tolist()
        assert reader.cell_names() == [f"c{index}" for index in kept]
        # 0.32 read the rows of every matrix as features.
        (warning,) = scarf_warnings
        assert "matrix.mtx declares 2 rows and 3 columns, which are the 2 " in warning
        assert warning.endswith(
            "The rows are read as barcodes and the columns as features."
        )


def test_named_files_are_read_wherever_they_are(tmp_path) -> None:
    folder = write_mex(
        tmp_path / "files",
        entries_of(np.array(COUNTS), "feature"),
        matrix_name="counts.mtx.gz",
        features_name="rows.tsv",
        barcodes_name="columns.tsv.gz",
        feature_types=[GENE, GENE, GENE],
    )
    reader = scarf.MtxReader(
        folder / "counts.mtx.gz",
        folder / "rows.tsv",
        str(folder / "columns.tsv.gz"),
        is_filtered=False,
        filtering_cutoff=4,
    )
    assert isinstance(reader, scarf.CrReader)
    assert reader.matFn == str(folder / "counts.mtx.gz")
    assert reader.cell_names() == ["c0", "c2"]
    assert list(reader.validBarcodeIdx) == [1, 3]
    assert reader.grpNames["feature_ids"] == ("rows.tsv", 0)
    assert store_content(import_store(reader, tmp_path / "imported.zarr")) == {
        "cells": ["c0", "c2"],
        "assays": {
            "RNA": {
                "ids": ["f0", "f1", "f2"],
                "names": ["g0", "g1", "g2"],
                "counts": [COUNTS[0], COUNTS[2]],
            }
        },
    }
    assert issubclass(scarf.CrDirReader, scarf.MtxReader)

    with pytest.raises(FileNotFoundError, match="absent.tsv' is not a file"):
        scarf.MtxReader(
            folder / "counts.mtx.gz", folder / "absent.tsv", folder / "columns.tsv.gz"
        )
    # Named tables must list what the matrix declares.
    write_text(folder / "rows.tsv", "f0\nf1\n")
    with pytest.raises(
        ValueError,
        match=r"counts.mtx.gz declares 3 rows and 3 columns, but '.*rows.tsv' "
        r"lists 2 features and '.*columns.tsv.gz' lists 3 barcodes",
    ):
        scarf.MtxReader(
            folder / "counts.mtx.gz", folder / "rows.tsv", folder / "columns.tsv.gz"
        )


def test_several_assays_of_a_matrix_sorted_by_feature_are_renamed_and_stored(
    tmp_path, temporary
) -> None:
    counts = np.array(
        [
            [3, 0, 1, 0, 20, 0, 7],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 2, 0, 5, 0, 30, 0],
            [1, 1, 1, 1, 10, 10, 2],
        ]
    )
    types = [GENE, GENE, "Custom", "Custom", ANTIBODY, ANTIBODY, ANTIBODY]
    write_mex(
        tmp_path / "mex",
        entries_of(counts, "feature"),
        n_features=7,
        n_cells=4,
        features_name="features.tsv.gz",
        feature_types=types,
    )
    reader = scarf.CrDirReader(str(tmp_path / "mex"))
    assert list(reader.assayFeats.columns) == ["RNA", "ASSAY2", "ADT"]
    reader.rename_assays({"ASSAY2": "CRISPR", "ADT": "HTO"})
    assert reader.feature_ids("CRISPR") == ["f2", "f3"]
    assert reader.feature_names("HTO") == ["g4", "g5", "g6"]
    content = store_content(
        import_store(reader, tmp_path / "imported.zarr", batch_size=3)
    )
    assert content["cells"] == ["c0", "c1", "c2", "c3"]
    assert {name: assay["counts"] for name, assay in content["assays"].items()} == {
        "RNA": counts[:, :2].tolist(),
        "CRISPR": counts[:, 2:4].tolist(),
        "HTO": counts[:, 4:].tolist(),
    }
    assert not os.listdir(temporary)


def entry_file(body: str, sizes: str = "3 3 5", banner: str = BANNER) -> str:
    return f"{banner}{sizes}\n{body}"


BODY = "1 1 5\n3 1 2\n2 2 4\n1 3 1\n3 3 9\n"


# Matrices that are not what they declare: the matrix, and what a reader of
# named files says when it refuses it.
NOT_AS_DECLARED = {
    "fewer entries than declared": (
        entry_file(BODY, sizes="3 3 7"),
        "header declares 7 entries, but 5 were read from .*matrix.mtx",
    ),
    "more entries than declared": (
        entry_file(BODY, sizes="3 3 3"),
        "header declares 3 entries, but 5 were read from .*matrix.mtx",
    ),
    "feature outside": (
        entry_file(BODY.replace("3 1 2", "4 1 2")),
        "coordinate of .*matrix.mtx is outside the declared dimensions, 3 by 3",
    ),
    "barcode outside": (
        entry_file(BODY.replace("3 3 9", "3 4 9")),
        "coordinate of .*matrix.mtx is outside the declared dimensions, 3 by 3",
    ),
    "feature 0": (
        entry_file(BODY.replace("1 1 5", "0 1 5")),
        "coordinate of .*matrix.mtx is outside the declared dimensions, 3 by 3",
    ),
    "barcode 0": (
        entry_file(BODY.replace("1 1 5", "1 0 5")),
        "coordinate of .*matrix.mtx is outside the declared dimensions, 3 by 3",
    ),
    "four fields": (
        entry_file(BODY.replace("2 2 4", "2 2 4 1")),
        "holds 3 fields, its row, column and value, but (entry 3|line 6) of",
    ),
    "two fields": (
        entry_file(BODY.replace("2 2 4", "2 2")),
        "a row, a column and a number, but entry 3 of .*matrix.mtx holds no number",
    ),
    # The last line of a file that was cut within it.
    "last line cut after its barcode": (
        entry_file(BODY[: -len(" 9\n")]),
        "a row, a column and a number, but entry 5 of .*matrix.mtx holds no number",
    ),
    "last line cut after its feature": (
        entry_file(BODY[: -len(" 3 9\n")]),
        "Could not parse Matrix Market coordinates of .*matrix.mtx",
    ),
    "not a number": (
        entry_file(BODY.replace("1 3 1", "1 3 NaN")),
        "a row, a column and a number, but entry 4 of .*matrix.mtx holds no number",
    ),
    "text for a coordinate": (
        entry_file(BODY.replace("2 2 4", "two 2 4")),
        "Could not parse Matrix Market coordinates of .*matrix.mtx",
    ),
    "pattern": (
        entry_file(
            "1 1\n3 1\n2 2\n1 3\n3 3\n", banner=BANNER.replace("integer", "pattern")
        ),
        "must use integer or real coordinate values, but .* holds 'pattern' values",
    ),
    "complex": (
        entry_file(BODY, banner=BANNER.replace("integer", "complex")),
        "coordinate values, but .* holds 'complex' values",
    ),
    "array": (
        "%%MatrixMarket matrix array integer general\n3 3\n1\n2\n3\n",
        "must use coordinate matrix format",
    ),
    "dimensions of text": (
        entry_file(BODY, sizes="three 3 5"),
        "dimensions line must contain three integers",
    ),
    "no dimensions": (
        BANNER,
        "dimensions line must contain three integers, but .* ends before",
    ),
    "negative dimensions": (
        entry_file(BODY, sizes="3 -3 5"),
        "dimensions cannot be negative",
    ),
    # A file without a banner, whose first entry is read as its dimensions.
    "no dimensions and no banner": (
        BODY,
        "matrix.mtx declares 1 rows and 1 columns, but .* lists 3 features",
    ),
}


@pytest.mark.parametrize("case", list(NOT_AS_DECLARED))
@pytest.mark.parametrize("is_filtered", [True, False], ids=["every barcode", "cutoff"])
def test_named_matrix_that_is_not_what_it_declares_is_refused(
    tmp_path, case, is_filtered
) -> None:
    matrix, message = NOT_AS_DECLARED[case]
    folder = write_mex(
        tmp_path, ENTRIES, matrix_name="counts.mtx", features_name="rows.tsv"
    )
    write_text(folder / "matrix.mtx", matrix)
    with pytest.raises(ValueError, match=message):
        scarf.MtxReader(
            folder / "matrix.mtx",
            folder / "rows.tsv",
            folder / "barcodes.tsv",
            is_filtered=is_filtered,
            filtering_cutoff=0,
        )


@pytest.mark.parametrize(
    ("case", "message"),
    [
        (
            "feature outside",
            (
                r"An entry of .*matrix.mtx names feature 4 of barcode 1, but the table "
                "of features lists 3 features"
            ),
        ),
        (
            "feature 0",
            (
                r"An entry of .*matrix.mtx names feature 0 of barcode 1, but the table "
                "of features lists 3 features"
            ),
        ),
        ("four fields", None),
        ("text for a coordinate", None),
        ("complex", None),
        ("array", None),
        ("dimensions of text", None),
        ("no dimensions", None),
        ("negative dimensions", None),
    ],
)
@pytest.mark.parametrize("is_filtered", [True, False], ids=["every barcode", "cutoff"])
def test_cell_ranger_matrix_that_0_32_could_not_read_is_refused(
    tmp_path, case, message, is_filtered
) -> None:
    matrix, named = NOT_AS_DECLARED[case]
    folder = write_mex(tmp_path, ENTRIES)
    write_text(folder / "matrix.mtx", matrix)
    with pytest.raises(ValueError, match=message or named):
        scarf.CrDirReader(str(folder), is_filtered=is_filtered, filtering_cutoff=0)


@pytest.mark.parametrize(
    "matrix",
    [entry_file(""), entry_file("% the entries were left out\n")],
    ids=["no line after the dimensions", "a comment after the dimensions"],
)
@pytest.mark.parametrize("is_filtered", [True, False], ids=["every barcode", "cutoff"])
def test_cell_ranger_matrix_that_declares_entries_and_holds_none_is_refused(
    tmp_path, matrix, is_filtered
) -> None:
    # Scarf 0.32.5 failed on such a file with an IndexError.
    folder = write_mex(tmp_path, ENTRIES)
    write_text(folder / "matrix.mtx", matrix)
    with pytest.raises(
        ValueError, match=r"matrix.mtx declares 5 entries, but holds none, so"
    ):
        scarf.CrDirReader(str(folder), is_filtered=is_filtered, filtering_cutoff=0)


@pytest.mark.parametrize(
    "banner",
    [BANNER, BANNER.replace("general", "symmetric")],
    ids=["banner", "banner that 0.32 ignored"],
)
def test_sizes_written_as_whole_floats_are_read_by_both_readers(
    tmp_path, banner
) -> None:
    folder = write_mex(tmp_path, ENTRIES)
    write_text(
        folder / "matrix.mtx", entry_file(BODY, sizes="3e+00 3.0 5e0", banner=banner)
    )
    assert read_dense(scarf.CrDirReader(str(folder))).tolist() == COUNTS
    if banner == BANNER:
        named = scarf.MtxReader(
            folder / "matrix.mtx", folder / "genes.tsv", folder / "barcodes.tsv"
        )
        assert read_dense(named).tolist() == COUNTS


@pytest.mark.parametrize(
    ("sizes", "message"),
    [
        ("3.5 3 5", "must contain three integers, but .* has '3.5 3 5'"),
        ("3 3 5.25", "must contain three integers, but .* has '3 3 5.25'"),
        ("3 -3.0 5", "dimensions cannot be negative"),
    ],
)
def test_sizes_that_are_no_whole_numbers_of_at_least_0_are_refused(
    tmp_path, sizes, message
) -> None:
    # Scarf 0.32.5 read only the number of entries of the dimensions line,
    # for its progress bar, so it imported such files.
    folder = write_mex(tmp_path, ENTRIES)
    write_text(folder / "matrix.mtx", entry_file(BODY, sizes=sizes))
    with pytest.raises(ValueError, match=message):
        scarf.CrDirReader(str(folder))
    with pytest.raises(ValueError, match=message):
        scarf.MtxReader(
            folder / "matrix.mtx", folder / "genes.tsv", folder / "barcodes.tsv"
        )


def test_cell_ranger_matrix_that_declares_no_entries_holds_cells_without_counts(
    tmp_path,
) -> None:
    folder = write_mex(tmp_path, ENTRIES)
    write_text(folder / "matrix.mtx", entry_file("", sizes="3 3 0"))
    reader = scarf.CrDirReader(str(folder))
    assert reader.cell_names() == ["c0", "c1", "c2"]
    assert read_dense(reader).tolist() == [[0, 0, 0]] * 3
    # Above a cutoff no cell is read, as a barcode without entries never is.
    above = scarf.CrDirReader(str(folder), is_filtered=False, filtering_cutoff=0)
    assert above.nCells == 0


def test_feature_outside_the_table_is_refused_in_a_barcode_that_is_read(
    tmp_path, scarf_warnings, monkeypatch
) -> None:
    # Feature 9 is in an entry of barcode 2, whose total is 4.
    folder = write_mex(tmp_path, ENTRIES)
    write_text(folder / "matrix.mtx", entry_file(BODY.replace("2 2 4", "9 2 4")))
    for options in ({}, {"is_filtered": False, "filtering_cutoff": 3}):
        with pytest.raises(
            ValueError,
            match="names feature 9 of barcode 2, but the table of features lists 3",
        ):
            scarf.CrDirReader(str(folder), **options)
    # Above a cutoff of 4 the barcode is not read, and neither is its entry.
    reader = scarf.CrDirReader(str(folder), is_filtered=False, filtering_cutoff=4)
    assert reader.cell_names() == ["c0", "c2"]
    assert read_dense(reader).tolist() == [COUNTS[0], COUNTS[2]]
    assert scarf_warnings == []

    # Two such entries of the barcode, which the scan reads in two chunks.
    monkeypatch.setattr(mtx_module, "_SCAN_LINES", 2)
    write_text(
        folder / "matrix.mtx",
        entry_file("1 1 5\n3 1 2\n9 2 3\n1 3 1\n3 3 9\n8 2 1\n", sizes="3 3 6"),
    )
    reader = scarf.CrDirReader(str(folder), is_filtered=False, filtering_cutoff=4)
    assert read_dense(reader).tolist() == [COUNTS[0], COUNTS[2]]
    with pytest.raises(ValueError, match="names feature 8 of barcode 2, but"):
        scarf.CrDirReader(str(folder), is_filtered=False, filtering_cutoff=3)

    # A table that lists fewer features than the matrix declares.
    write_text(folder / "matrix.mtx", entry_file(BODY))
    write_text(folder / "genes.tsv", "f0\tg0\tx\nf1\tg1\tx\n")
    with pytest.raises(
        ValueError,
        match="names feature 3 of barcode 1, but the table of features lists 2",
    ):
        scarf.CrDirReader(str(folder))


# What a matrix under the names of Cell Ranger stores when it is not what it
# declares, and what the reader says. Each case holds the matrix, the counts
# of every barcode, the barcodes above a total of 0 and the warning.
ONE_UNLISTED = (
    r"matrix.mtx holds 1 entry of barcodes outside the 3 barcodes that the table "
    r"lists, up to barcode {}\. No such entry is read\.$"
)
ONE_WITHOUT_NUMBER = (
    r"matrix.mtx holds 1 entry without a number for a value\. No count is stored "
    r"for such an entry\.$"
)
READ_ON = {
    "fewer entries than declared": (
        entry_file(BODY, sizes="3 3 7"),
        COUNTS,
        [0, 1, 2],
        (
            r"matrix.mtx declares 7 entries, but holds 5\. The entries that it holds "
            r"are read\.$"
        ),
    ),
    "more entries than declared": (
        entry_file(BODY, sizes="3 3 3"),
        COUNTS,
        [0, 1, 2],
        (
            r"matrix.mtx declares 3 entries, but holds 5\. The entries that it holds "
            r"are read\.$"
        ),
    ),
    # A file that was cut after its third entry.
    "cut after a line": (
        entry_file("1 1 5\n3 1 2\n2 2 4\n"),
        [[5, 0, 2], [0, 4, 0], [0, 0, 0]],
        [0, 1],
        r"matrix.mtx declares 5 entries, but holds 3\.",
    ),
    "barcode beyond the matrix": (
        entry_file(BODY.replace("3 3 9", "3 4 9")),
        [[5, 0, 2], [0, 4, 0], [1, 0, 0]],
        [0, 1, 2],
        ONE_UNLISTED.format(4),
    ),
    "barcode 0": (
        entry_file(BODY.replace("1 1 5", "1 0 5")),
        [[0, 0, 2], [0, 4, 0], [1, 0, 9]],
        [0, 1, 2],
        ONE_UNLISTED.format(0),
    ),
    "barcodes beyond the matrix": (
        entry_file(BODY.replace("3 1 2", "3 7 2").replace("3 3 9", "8 12 9")),
        [[5, 0, 0], [0, 4, 0], [1, 0, 0]],
        [0, 1, 2],
        (
            r"matrix.mtx holds 2 entries of barcodes outside the 3 barcodes that the "
            r"table lists, up to barcode 12\. No such entry is read\.$"
        ),
    ),
    "entry without a value": (
        entry_file(BODY.replace("2 2 4", "2 2")),
        [[5, 0, 2], [0, 0, 0], [1, 0, 9]],
        [0, 2],
        ONE_WITHOUT_NUMBER,
    ),
    "value that is not a number": (
        entry_file(BODY.replace("3 1 2", "3 1 nan")),
        [[5, 0, 0], [0, 4, 0], [1, 0, 9]],
        [0, 1, 2],
        ONE_WITHOUT_NUMBER,
    ),
    "entries without a value": (
        entry_file(BODY.replace("3 1 2", "3 1").replace("1 3 1", "1 3 NaN")),
        [[5, 0, 0], [0, 4, 0], [0, 0, 9]],
        [0, 1, 2],
        r"matrix.mtx holds 2 entries without a number for a value\.",
    ),
    # The last line of a file that was cut within it.
    "last line cut after its barcode": (
        entry_file(BODY[: -len(" 9\n")]),
        [[5, 0, 2], [0, 4, 0], [1, 0, 0]],
        [0, 1, 2],
        ONE_WITHOUT_NUMBER,
    ),
    "last line cut after its feature": (
        entry_file(BODY[: -len(" 3 9\n")]),
        [[5, 0, 2], [0, 4, 0], [1, 0, 0]],
        [0, 1, 2],
        ONE_WITHOUT_NUMBER,
    ),
    "pattern": (
        entry_file(
            "1 1\n3 1\n2 2\n1 3\n3 3\n", banner=BANNER.replace("integer", "pattern")
        ),
        [[1, 0, 1], [0, 1, 0], [1, 0, 1]],
        [0, 1, 2],
        (
            r"matrix.mtx declares a pattern matrix, whose entries hold no value\. "
            r"Each entry without a value is read as a count of 1\.$"
        ),
    ),
    "pattern sorted by feature": (
        entry_file(
            "1 1\n1 3\n2 2\n3 1\n3 3\n", banner=BANNER.replace("integer", "pattern")
        ),
        [[1, 0, 1], [0, 1, 0], [1, 0, 1]],
        [0, 1, 2],
        r"matrix.mtx declares a pattern matrix",
    ),
    "pattern with a value in one entry": (
        entry_file(
            "1 1\n3 1 6\n2 2\n1 3\n3 3\n", banner=BANNER.replace("integer", "pattern")
        ),
        [[1, 0, 6], [0, 1, 0], [1, 0, 1]],
        [0, 1, 2],
        r"matrix.mtx declares a pattern matrix",
    ),
}


@pytest.mark.parametrize("case", list(READ_ON))
def test_cell_ranger_matrix_that_is_not_what_it_declares_is_read_with_a_warning(
    tmp_path, scarf_warnings, case
) -> None:
    import re

    matrix, counts, above_zero, said = READ_ON[case]
    folder = write_mex(tmp_path, ENTRIES)
    write_text(folder / "matrix.mtx", matrix)
    for options, kept in (
        ({}, [0, 1, 2]),
        ({"is_filtered": False, "filtering_cutoff": 0}, above_zero),
    ):
        scarf_warnings.clear()
        reader = scarf.CrDirReader(str(folder), **options)
        (warning,) = scarf_warnings
        assert re.search(said, warning)
        assert reader.cell_names() == [f"c{index}" for index in kept]
        expected = [counts[index] for index in kept]
        for lines_in_mem in (2, 100):
            assert read_dense(reader, lines_in_mem=lines_in_mem).tolist() == expected
        content = store_content(import_store(reader, tmp_path / f"{len(kept)}.zarr"))
        assert content["cells"] == [f"c{index}" for index in kept]
        assert content["assays"]["RNA"]["counts"] == expected
        # Reading the matrix again says nothing more.
        assert len(scarf_warnings) == 1


def test_everything_that_a_matrix_is_read_on_from_is_named_once(
    tmp_path, scarf_warnings, monkeypatch
) -> None:
    # Two lines at a time, so that each finding spans chunks of the scan.
    monkeypatch.setattr(mtx_module, "_SCAN_LINES", 2)
    body = "1 1 5\n3 1\n2 9 4\n2 2 4\n3 2 nan\n2 6 1\n1 3 1\n3 3 9\n1 0 2\n3 3\n2 7 7\n"
    folder = write_mex(tmp_path, ENTRIES)
    write_text(folder / "matrix.mtx", entry_file(body, sizes="3 3 20"))
    reader = scarf.CrDirReader(str(folder))
    assert [warning.split("matrix.mtx", 1)[1] for warning in scarf_warnings] == [
        " declares 20 entries, but holds 11. The entries that it holds are read.",
        (
            " holds 3 entries without a number for a value. No count is stored for "
            "such an entry."
        ),
        (
            " holds 4 entries of barcodes outside the 3 barcodes that the table lists, "
            "up to barcode 9. No such entry is read."
        ),
    ]
    assert read_dense(reader).tolist() == [[5, 0, 0], [0, 4, 0], [1, 0, 9]]


def test_matrix_read_by_its_dimensions_leaves_out_what_the_tables_do_not_list(
    tmp_path, scarf_warnings
) -> None:
    # Two barcodes by three features, written with the barcodes as rows. One
    # entry names a third barcode and one line holds a barcode alone.
    folder = write_mex(tmp_path, [], n_features=3, n_cells=2)
    write_text(
        folder / "matrix.mtx",
        entry_file("1 1 5\n1 3 2\n2 2 4\n3 1 8\n2", sizes="2 3 5"),
    )
    reader = scarf.CrDirReader(str(folder))
    assert read_dense(reader).tolist() == [[5, 0, 2], [0, 4, 0]]
    assert len(scarf_warnings) == 3
    assert (
        "The rows are read as barcodes and the columns as features."
        in (scarf_warnings[0])
    )
    assert "holds 1 entry without a number for a value" in scarf_warnings[1]
    assert (
        "outside the 2 barcodes that the table lists, up to barcode 3"
        in (scarf_warnings[2])
    )


def test_matrix_under_other_names_that_is_not_what_it_declares_is_refused(
    tmp_path,
) -> None:
    # The same matrices are read with a warning under the names of Cell Ranger.
    for case in ("fewer entries than declared", "barcode outside", "two fields"):
        matrix, message = NOT_AS_DECLARED[case]
        folder = write_mex(
            tmp_path / case.replace(" ", "_"),
            ENTRIES,
            matrix_name="GSM1_matrix.mtx",
            features_name="GSM1_features.tsv",
            barcodes_name="GSM1_barcodes.tsv",
        )
        write_text(folder / "GSM1_matrix.mtx", matrix)
        with pytest.raises(ValueError, match=message):
            scarf.CrDirReader(str(folder))

    folder = write_parse(tmp_path / "parse", matrix_name="DGE.mtx")
    text = (folder / "DGE.mtx").read_text(encoding="utf-8")
    write_text(folder / "DGE.mtx", text.replace("integer", "pattern"))
    with pytest.raises(ValueError, match="holds 'pattern' values"):
        scarf.CrDirReader(str(folder))
    write_text(folder / "DGE.mtx", text.replace("2 1 3\n", "2 1\n"))
    with pytest.raises(ValueError, match="entry 3 of .*DGE.mtx holds no number"):
        scarf.CrDirReader(str(folder))


def test_compressed_matrix_or_table_cut_short_is_refused(
    tmp_path, scarf_warnings
) -> None:
    entries = [(feature, cell, 1) for cell in range(1, 201) for feature in range(1, 51)]
    folder = write_mex(
        tmp_path, entries, n_features=50, n_cells=200, matrix_name="matrix.mtx.gz"
    )
    data = (folder / "matrix.mtx.gz").read_bytes()
    (folder / "matrix.mtx.gz").write_bytes(data[: len(data) // 2])
    with pytest.raises(ValueError, match="matrix.mtx.gz is cut short or corrupt"):
        scarf.CrDirReader(str(folder))
    (folder / "matrix.mtx.gz").write_bytes(data[:10])
    with pytest.raises(ValueError, match="matrix.mtx.gz is cut short or corrupt"):
        scarf.CrDirReader(str(folder))
    assert scarf_warnings == []

    # The text of the matrix, cut at the end of a line and compressed whole,
    # holds fewer entries than it declares: 100 full barcodes of 200.
    text = gzip.decompress(data).decode()
    write_text(folder / "matrix.mtx.gz", text[: text.index("50 100 1\n") + 9])
    reader = scarf.CrDirReader(str(folder))
    assert read_dense(reader, batch_size=64, lines_in_mem=999).tolist() == (
        [[1] * 50] * 100 + [[0] * 50] * 100
    )
    (warning,) = scarf_warnings
    assert warning.endswith(
        "matrix.mtx.gz declares 10,000 entries, but holds 5,000. The entries that "
        "it holds are read."
    )

    (folder / "barcodes.tsv").write_bytes(gzip.compress(b"c0\n" * 200)[:20])
    with pytest.raises(ValueError, match="barcodes.tsv' is cut short or corrupt"):
        scarf.CrDirReader(str(folder))


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        (
            "barcodes.tsv",
            b"c0\nc\xe9\nc2\n",
            (
                r"Barcodes must be UTF-8 text; row 2 of column 1 of '.*barcodes.tsv' "
                r"holds b'c\\xe9'"
            ),
        ),
        (
            "genes.tsv",
            b"f0\tg0\tGene Expression\nf1\tg\xe9\tGene Expression\n\xfff2\tg2\tx\n",
            (
                r"Feature names must be UTF-8 text; row 2 of column 2 of '.*genes.tsv' "
                r"holds b'g\\xe9'"
            ),
        ),
        (
            "genes.tsv",
            b"f0\tg0\tGene Expression\n\xfff1\tg1\tGene Expression\nf2\tg2\tx\n",
            r"Feature IDs must be UTF-8 text; row 2 of column 1 of '.*genes.tsv'",
        ),
        (
            "genes.tsv",
            b"f0\tg0\tGene Expression\tx\nf1\tg1\tGene Expression\t\xe9\nf2\tg2\tx\ty\n",
            (
                r"The tables of a Matrix Market matrix must be UTF-8 text; row 2 of "
                r"column 4 of '.*genes.tsv' holds b'\\xe9'"
            ),
        ),
        (
            "genes.tsv",
            gzip.compress(b"f0\tg0\nf1\t\xe9\nf2\tg2\n", mtime=0),
            r"Feature names must be UTF-8 text; row 2 of column 2 of '.*genes.tsv'",
        ),
    ],
    ids=["barcode", "feature name", "feature id", "fourth column", "compressed"],
)
def test_table_that_is_not_utf8_text_is_refused_by_file_row_and_column(
    tmp_path, name, data, message
) -> None:
    folder = write_mex(tmp_path, ENTRIES)
    (folder / name).write_bytes(data)
    with pytest.raises(ValueError, match=message) as refusal:
        scarf.CrDirReader(str(folder))
    assert not isinstance(refusal.value, UnicodeDecodeError)


def test_matrix_that_is_no_text_is_refused_by_name(tmp_path) -> None:
    folder = write_mex(tmp_path, ENTRIES)
    (folder / "matrix.mtx").write_bytes(b"\xff\xfe\x00 not text")
    with pytest.raises(ValueError, match="matrix.mtx is not a text file that Scarf"):
        scarf.CrDirReader(str(folder))


def test_values_that_are_not_counts_are_read_with_one_warning(
    tmp_path, scarf_warnings
) -> None:
    for name, body, held in (
        ("fraction", BODY.replace("3 1 2", "3 1 2.5"), "2.5"),
        (
            "negative",
            BODY.replace("1 1 5", "1 1 -5").replace("3 3 9", "3 3 0.5"),
            "-5.0",
        ),
        ("infinite", BODY.replace("2 2 4", "2 2 inf"), "inf"),
    ):
        folder = write_mex(tmp_path / name, ENTRIES)
        write_text(folder / "matrix.mtx", entry_file(body))
        scarf_warnings.clear()
        reader = scarf.CrDirReader(str(folder))
        assert len(scarf_warnings) == 1
        assert (
            f"matrix.mtx holds values that are not counts, such as {held}"
            in (scarf_warnings[0])
        )
        assert "cast to the dtype that the matrix is read in" in scarf_warnings[0]
        list(reader.consume(3))
        assert len(scarf_warnings) == 1
    # Counts written as real values are counts.
    folder = write_mex(tmp_path / "real", ENTRIES)
    write_text(folder / "matrix.mtx", entry_file(BODY.replace("3 1 2", "3 1 2.0e0")))
    scarf_warnings.clear()
    assert read_dense(scarf.CrDirReader(str(folder))).tolist() == COUNTS
    assert scarf_warnings == []


@pytest.mark.parametrize(
    ("banner", "said"),
    [
        ("", "must use coordinate matrix format, but .* begins '3 3 5'"),
        ("% counts\n", "must use coordinate matrix format, but .* begins '% counts'"),
        (
            BANNER.replace("general", "symmetric"),
            "must use general symmetry, but .* is 'symmetric'",
        ),
        (
            BANNER.replace("integer", "double"),
            (
                "must use integer, real or pattern coordinate values, but .* holds "
                "'double' values"
            ),
        ),
    ],
    ids=["no banner", "comment", "symmetric", "double"],
)
def test_banner_that_0_32_ignored_is_read_with_a_warning(
    tmp_path, scarf_warnings, banner, said
) -> None:
    import re

    folder = write_mex(tmp_path, ENTRIES)
    write_text(folder / "matrix.mtx", entry_file(BODY, banner=banner))
    reader = scarf.CrDirReader(str(folder))
    assert read_dense(reader).tolist() == COUNTS
    (warning,) = scarf_warnings
    assert re.search(said, warning)
    assert warning.endswith(
        "Each entry of the file is read as a row, a column and a value, and no "
        "entry is added for symmetry."
    )


@pytest.mark.parametrize(
    ("features", "barcodes", "sizes", "expected", "said"),
    [
        (
            4,
            3,
            "3 3 5",
            [row + [0] for row in COUNTS],
            "lists 4 features and .* lists 3 barcodes",
        ),
        (3, 3, "7 9 5", COUNTS, "declares 7 rows and 9 columns, but"),
    ],
    ids=["more features", "larger matrix"],
)
def test_tables_that_list_other_numbers_than_the_matrix_are_read_with_a_warning(
    tmp_path, scarf_warnings, features, barcodes, sizes, expected, said
) -> None:
    import re

    folder = write_mex(tmp_path, ENTRIES, n_features=features, n_cells=barcodes)
    write_text(folder / "matrix.mtx", entry_file(BODY, sizes=sizes))
    reader = scarf.CrDirReader(str(folder))
    assert (reader.nFeatures, reader.nCells) == (features, barcodes)
    assert read_dense(reader).tolist() == expected
    (warning,) = scarf_warnings
    assert re.search(said, warning)
    assert warning.endswith(
        "The rows are read as the listed features and the columns as the "
        "listed barcodes, in the order of the tables."
    )


# Tables of more barcodes than the matrix declares, and the barcodes that
# Scarf 0.32.5 stored above a cutoff of 0.
LONGER_BARCODE_TABLES = {
    "a header line": ("barcode\nc0\nc1\nc2\n", ["barcode", "c0", "c1"]),
    "a header line and a blank last line": (
        "barcode\nc0\nc1\nc2\n\n",
        ["barcode", "c0", "c1"],
    ),
    "a barcode past the matrix": ("c0\nc1\nc2\nc3\n", ["c0", "c1", "c2"]),
    "a barcode after a blank line": ("c0\nc1\nc2\n\nc3\n", ["c0", "c1", "c2"]),
}


@pytest.mark.parametrize("case", list(LONGER_BARCODE_TABLES))
def test_table_of_more_barcodes_than_the_matrix_declares_is_refused_for_every_barcode(
    tmp_path, case
) -> None:
    # Scarf 0.32.5 refused such a table when it read every barcode: "All
    # cells might not have been successfully written".
    barcodes, _ = LONGER_BARCODE_TABLES[case]
    folder = write_mex(tmp_path, ENTRIES)
    write_text(folder / "barcodes.tsv", barcodes)
    listed = len(barcodes.splitlines())
    with pytest.raises(
        ValueError,
        match=(
            rf"barcodes.tsv' lists {listed} barcodes, but .*matrix.mtx declares 3\. "
            "The table may hold a header line, which would shift every barcode"
        ),
    ):
        scarf.CrDirReader(str(folder))


@pytest.mark.parametrize("case", list(LONGER_BARCODE_TABLES))
def test_table_of_more_barcodes_than_the_matrix_declares_is_read_above_a_cutoff(
    tmp_path, scarf_warnings, case
) -> None:
    # Scarf 0.32.5 read such a table above a cutoff: a barcode past the
    # matrix has no counts, and a header line shifts every barcode by one.
    barcodes, stored = LONGER_BARCODE_TABLES[case]
    folder = write_mex(tmp_path, ENTRIES)
    write_text(folder / "barcodes.tsv", barcodes)
    reader = scarf.CrDirReader(str(folder), is_filtered=False, filtering_cutoff=0)
    assert reader.cell_names() == stored
    assert read_dense(reader).tolist() == COUNTS
    # A blank barcode in the table has a warning of its own.
    (warning,) = [w for w in scarf_warnings if "blank" not in w]
    listed = len(barcodes.splitlines())
    assert re.search(
        rf"matrix.mtx declares 3 rows and 3 columns, but .*genes.tsv' lists 3 "
        rf"features and .*barcodes.tsv' lists {listed} barcodes\. ",
        warning,
    )
    assert warning.endswith(
        "barcodes.tsv' may hold a header line, in which case every cell ID is "
        "shifted by one."
    )


@pytest.mark.parametrize("is_filtered", [True, False], ids=["every barcode", "cutoff"])
def test_barcodes_of_a_matrix_whose_rows_are_barcodes_are_held_against_its_rows(
    tmp_path, is_filtered
) -> None:
    # Three barcodes by two features: the rows of the matrix are its barcodes.
    write_text(
        tmp_path / "matrix.mtx", entry_file("1 1 5\n3 1 2\n2 2 4\n3 2 9\n", "3 2 4")
    )
    write_text(tmp_path / "genes.tsv", f"f0\tg0\t{GENE}\nf1\tg1\t{GENE}\n")
    write_text(tmp_path / "barcodes.tsv", "c0\nc1\nc2\n\n")
    reader = scarf.CrDirReader(
        str(tmp_path), is_filtered=is_filtered, filtering_cutoff=0
    )
    assert reader.cell_names() == ["c0", "c1", "c2"]
    # Entries (barcode, feature, count): (1, 1, 5), (3, 1, 2), (2, 2, 4), (3, 2, 9).
    assert read_dense(reader).tolist() == [[5, 0], [0, 4], [2, 9]]
    if is_filtered:
        # Above a cutoff the table is read as Scarf 0.32.5 read it, with a
        # warning.
        write_text(tmp_path / "barcodes.tsv", "barcode\nc0\nc1\nc2\n")
        with pytest.raises(
            ValueError,
            match=r"barcodes.tsv' lists 4 barcodes, but .*matrix.mtx declares 3",
        ):
            scarf.CrDirReader(str(tmp_path))


@pytest.mark.parametrize(
    "barcodes", ["c0\nc1\nc2\n\n", "c0\nc1\nc2\n\n\t\n"], ids=["one", "two"]
)
def test_blank_lines_past_the_barcodes_of_the_matrix_are_left_out(
    tmp_path, scarf_warnings, barcodes
) -> None:
    # Scarf 0.32.5 refused such a table when it read every barcode: "All
    # cells might not have been successfully written".
    folder = write_mex(tmp_path, ENTRIES)
    write_text(folder / "barcodes.tsv", barcodes)
    reader = scarf.CrDirReader(str(folder))
    assert reader.nCells == 3
    root = import_store(reader, tmp_path / "imported.zarr")
    assert store_content(root) == {
        "cells": ["c0", "c1", "c2"],
        "assays": {
            "RNA": {
                "ids": ["f0", "f1", "f2"],
                "names": ["g0", "g1", "g2"],
                "counts": COUNTS,
            }
        },
    }
    assert scarf_warnings == []
    # A reader of named files holds the tables to the matrix as they are.
    with pytest.raises(ValueError, match=r"lists 3 features and .* lists \d barcodes"):
        scarf.MtxReader(
            folder / "matrix.mtx", folder / "genes.tsv", folder / "barcodes.tsv"
        )


def test_directory_of_cell_ranger_is_read_without_a_warning(
    tmp_path, scarf_warnings
) -> None:
    folder = write_mex(
        tmp_path,
        ENTRIES,
        matrix_name="matrix.mtx.gz",
        features_name="features.tsv.gz",
        barcodes_name="barcodes.tsv.gz",
    )
    for options in ({}, {"is_filtered": False, "filtering_cutoff": 0}):
        reader = scarf.CrDirReader(str(folder), **options)
        import_store(reader, tmp_path / "imported.zarr")
    assert scarf_warnings == []


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ((0,), "batch_size must be a number of cells of at least 1, not 0"),
        ((-2,), "batch_size must be a number of cells of at least 1, not -2"),
        ((2, 0), "lines_in_mem must be a number of lines of at least 1, not 0"),
    ],
)
def test_batches_and_lines_must_be_at_least_one(tmp_path, arguments, message) -> None:
    reader = scarf.CrDirReader(str(write_mex(tmp_path, ENTRIES)))
    with pytest.raises(ValueError, match=message):
        reader.consume(*arguments)
    # A number that numpy holds is a number.
    assert [b.shape[0] for b in reader.consume(np.int64(2), np.float64(3.0))] == [2, 1]
