"""The checks of the barcodes and feature values that the Cell Ranger readers read.

Text that is not UTF-8 raises a ValueError that names where it is. A blank
ID and a barcode that repeats are named in a warning and read as the file
holds them: tests/test_cellranger_readers_unchanged.py pins the stores that
an import of such files writes.
"""

import h5py
import numpy as np
import pytest
import zarr
from tests.matrix_market_files import (
    import_store,
    store_content,
    write_10x_h5,
    write_mex,
    write_text,
)

import scarf
from scarf._readers._support.arguments import quoted_value

COUNTS = np.array([[5, 0, 2], [0, 4, 0], [1, 0, 9]])
ENTRIES = [(1, 1, 5), (3, 1, 2), (2, 2, 4), (1, 3, 1), (3, 3, 9)]
STORED = "An import stores them as they are."
SHARED = "An import stores them as they are, so several cells have the same ID."


def read_h5(path, **options) -> scarf.CrH5Reader:
    """Create a reader and close its file, which the warnings do not need."""
    reader = scarf.CrH5Reader(str(path), **options)
    reader.close()
    return reader


@pytest.mark.parametrize(
    ("layout", "argument", "label", "dataset"),
    [
        ("v3", "barcodes", "barcodes", "matrix/barcodes"),
        ("v3", "feature_ids", "feature IDs", "matrix/features/id"),
        ("v3", "feature_names", "feature names", "matrix/features/name"),
        ("v3", "feature_types", "feature types", "matrix/features/feature_type"),
        ("v2", "barcodes", "barcodes", "GRCh38/barcodes"),
        ("v2", "feature_ids", "feature IDs", "GRCh38/genes"),
        ("v2", "feature_names", "feature names", "GRCh38/gene_names"),
    ],
)
def test_h5_text_that_is_not_utf8_is_refused_by_dataset_and_row(
    tmp_path, layout, argument, label, dataset
) -> None:
    # The second value is Latin-1: 0xE9 starts no character of UTF-8 here.
    values = {argument: ["x0", b"x\xe9", "x2"]}
    path = write_10x_h5(tmp_path / "counts.h5", COUNTS, layout=layout, **values)
    with pytest.raises(ValueError) as refusal:
        scarf.CrH5Reader(str(path))
    assert not isinstance(refusal.value, UnicodeDecodeError)
    assert str(refusal.value) == (
        f"Cell Ranger {label} must be UTF-8 text; row 2 of the dataset "
        f"{dataset!r} of {quoted_value(str(path))} holds b'x\\xe9'"
    )
    # The reader that was not created left the file closed.
    with h5py.File(path, "r+") as h5:
        assert list(h5) == ["matrix" if layout == "v3" else "GRCh38"]


@pytest.mark.parametrize("layout", ["v3", "v2"])
def test_h5_file_without_findings_is_read_without_a_warning(
    tmp_path, scarf_warnings, layout
) -> None:
    path = write_10x_h5(tmp_path / "counts.h5", COUNTS, layout=layout)
    for options in ({}, {"is_filtered": False, "filtering_cutoff": 4}):
        reader = scarf.CrH5Reader(str(path), **options)
        try:
            import_store(reader, tmp_path / "imported.zarr")
        finally:
            reader.close()
    assert scarf_warnings == []


@pytest.mark.parametrize(
    ("layout", "ids_dataset", "barcodes_dataset"),
    [
        ("v3", "matrix/features/id", "matrix/barcodes"),
        ("v2", "GRCh38/genes", "GRCh38/barcodes"),
    ],
)
def test_h5_ids_that_are_blank_or_repeat_are_named_in_a_warning(
    tmp_path, scarf_warnings, layout, ids_dataset, barcodes_dataset
) -> None:
    def place(dataset: str, path) -> str:
        return f"the dataset {dataset!r} of {quoted_value(str(path))}"

    path = write_10x_h5(
        tmp_path / "ids.h5", COUNTS, layout=layout, feature_ids=["", "f1", "  "]
    )
    read_h5(path)
    assert scarf_warnings == [
        (
            "Cell Ranger feature IDs must contain non-empty values; rows 1 and 3 of "
            f"{place(ids_dataset, path)} are missing or blank. {STORED}"
        )
    ]

    scarf_warnings.clear()
    path = write_10x_h5(
        tmp_path / "blank.h5", COUNTS, layout=layout, barcodes=["c0", "", "c2"]
    )
    read_h5(path)
    assert scarf_warnings == [
        (
            "Cell Ranger barcodes must contain non-empty values; row 2 of "
            f"{place(barcodes_dataset, path)} is missing or blank. {STORED}"
        )
    ]

    scarf_warnings.clear()
    path = write_10x_h5(
        tmp_path / "repeats.h5", COUNTS, layout=layout, barcodes=["c2", "c0", "c2"]
    )
    reader = scarf.CrH5Reader(str(path))
    try:
        assert scarf_warnings == [
            (
                "Cell Ranger barcodes must be unique, but "
                f"{place(barcodes_dataset, path)} repeats 1 of them, such as 'c2'. "
                f"{SHARED}"
            )
        ]
        # The import stores the barcodes of the file.
        content = store_content(import_store(reader, tmp_path / "imported.zarr"))
    finally:
        reader.close()
    assert content["cells"] == ["c2", "c0", "c2"]
    assert content["assays"]["RNA"]["counts"] == COUNTS.tolist()


def test_h5_barcodes_repeat_only_among_the_ones_that_are_read(
    tmp_path, scarf_warnings
) -> None:
    # The totals are 7, 4 and 10. The second barcode repeats the first and
    # is not read above a cutoff of 4, and the blank fourth one is not either.
    counts = np.vstack([COUNTS, [[1, 0, 0]]])
    path = write_10x_h5(
        tmp_path / "counts.h5", counts, barcodes=["c0", "c0", "c2", " "]
    )
    reader = scarf.CrH5Reader(str(path), is_filtered=False, filtering_cutoff=4)
    try:
        assert reader.cell_names() == ["c0", "c2"]
    finally:
        reader.close()
    assert len(scarf_warnings) == 1
    assert "must contain non-empty values; row 4 of the dataset" in scarf_warnings[0]

    scarf_warnings.clear()
    read_h5(path)
    assert len(scarf_warnings) == 2
    assert "repeats 1 of them, such as 'c0'" in scarf_warnings[1]


def test_h5_text_of_variable_length_is_read_and_checked(
    tmp_path, scarf_warnings
) -> None:
    path = write_10x_h5(tmp_path / "counts.h5", COUNTS)
    with h5py.File(path, "r+") as h5:
        for name, values in (
            ("matrix/barcodes", ["c0", "細胞", "c0"]),
            ("matrix/features/id", ["f0", "f1", ""]),
        ):
            del h5[name]
            h5.create_dataset(name, data=values, dtype=h5py.string_dtype())
    reader = scarf.CrH5Reader(str(path))
    try:
        assert reader.cell_names() == ["c0", "細胞", "c0"]
        assert reader.feature_ids() == ["f0", "f1", ""]
        assert all(type(value) is str for value in reader.feature_ids())
    finally:
        reader.close()
    assert len(scarf_warnings) == 2
    assert "; row 3 of the dataset 'matrix/features/id'" in scarf_warnings[0]
    assert "repeats 1 of them, such as 'c0'" in scarf_warnings[1]


def test_many_blank_ids_are_named_by_their_first_rows(tmp_path, scarf_warnings) -> None:
    counts = np.zeros((2, 9), dtype=np.int64)
    counts[:, 0] = 3
    path = write_10x_h5(tmp_path / "counts.h5", counts, feature_ids=["f0"] + [""] * 8)
    read_h5(path)
    (warning,) = scarf_warnings
    assert "; rows 2, 3, 4, 5, 6 and 3 more of the dataset" in warning


def test_directory_ids_that_are_blank_or_repeat_are_named_in_a_warning(
    tmp_path, scarf_warnings
) -> None:
    folder = write_mex(tmp_path / "blank", ENTRIES)
    write_text(folder / "genes.tsv", "f0\tg0\n \tg1\nf2\tg2\n")
    write_text(folder / "barcodes.tsv", "c0\n\nc2\n")
    reader = scarf.CrDirReader(str(folder))
    assert scarf_warnings == [
        # A table without types is read as before, with the warning of 0.32.
        "feature_types extraction failed from genes.tsv in column 2",
        (
            "Feature IDs must contain non-empty values; row 2 of column 1 of "
            f"{quoted_value(str(folder) + '/genes.tsv')} is missing or blank. {STORED}"
        ),
        (
            "Barcodes must contain non-empty values; row 2 of column 1 of "
            f"{quoted_value(str(folder) + '/barcodes.tsv')} is missing or blank. {STORED}"
        ),
    ]
    assert reader.cell_names() == ["c0", "", "c2"]
    assert reader.feature_ids() == ["f0", " ", "f2"]

    scarf_warnings.clear()
    folder = write_mex(tmp_path / "repeats", ENTRIES, features_name="features.tsv.gz")
    write_text(folder / "barcodes.tsv", "c0\nc2\nc2\n")
    reader = scarf.CrDirReader(str(folder))
    assert scarf_warnings == [
        (
            "Barcodes must be unique, but column 1 of "
            f"{quoted_value(str(folder) + '/barcodes.tsv')} repeats 1 of them, such as 'c2'. "
            f"{SHARED}"
        )
    ]
    content = store_content(import_store(reader, tmp_path / "imported.zarr"))
    assert content["cells"] == ["c0", "c2", "c2"]
    assert content["assays"]["RNA"]["counts"] == COUNTS.tolist()

    # Above a cutoff of 4 the second barcode, which the third repeats, is
    # not read.
    scarf_warnings.clear()
    reader = scarf.CrDirReader(str(folder), is_filtered=False, filtering_cutoff=4)
    assert reader.cell_names() == ["c0", "c2"]
    assert scarf_warnings == []


def test_parse_cell_ids_that_repeat_are_named_by_their_column(
    tmp_path, scarf_warnings
) -> None:
    folder = tmp_path / "parse"
    folder.mkdir()
    write_text(
        folder / "count_matrix.mtx",
        "%%MatrixMarket matrix coordinate integer general\n3 2 2\n1 1 4\n3 2 1\n",
    )
    write_text(folder / "all_genes.csv", "gene_id,gene_name\nE1,G1\n,G2\n")
    write_text(folder / "cell_metadata.csv", "bc_wells\nw1\nw1\nw3\n")
    reader = scarf.CrDirReader(str(folder))
    assert reader.cell_names() == ["w1", "w1", "w3"]
    assert scarf_warnings == [
        (
            "Feature IDs must contain non-empty values; row 2 of the column "
            f"'gene_id' of {quoted_value(str(folder) + '/all_genes.csv')} is missing or blank. "
            f"{STORED}"
        ),
        (
            "Barcodes must be unique, but the column 'bc_wells' of "
            f"{quoted_value(str(folder) + '/cell_metadata.csv')} repeats 1 of them, such as "
            f"'w1'. {SHARED}"
        ),
    ]


@pytest.mark.parametrize("layout", ["v3", "v2"])
@pytest.mark.parametrize("batch_size", [1, 2, 3, 7, 100])
@pytest.mark.parametrize("empty", [slice(0, 4), slice(2, 6), slice(4, 8), slice(0, 8)])
def test_batches_of_cells_without_counts_are_imported(
    tmp_path, layout, batch_size, empty
):
    counts = np.arange(1, 8 * 5 + 1).reshape(8, 5)
    counts[empty] = 0
    path = write_10x_h5(tmp_path / "empty.h5", counts, layout=layout)
    reader = scarf.CrH5Reader(str(path))

    scarf.CrToZarr(reader, str(tmp_path / "s.zarr"), chunk_size=(3, 2)).dump(batch_size)
    reader.close()

    store = zarr.open_group(str(tmp_path / "s.zarr"), mode="r")
    (assay,) = [x for x in store.group_keys() if x != "cellData"]
    np.testing.assert_array_equal(store[f"{assay}/counts"][:], counts)
    assert store["cellData/ids"].shape == (8,)
