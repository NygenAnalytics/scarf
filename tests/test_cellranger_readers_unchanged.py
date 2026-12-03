"""What the Cell Ranger readers gave in Scarf 0.32.5, which later releases keep.

Every test of this file passes on Scarf 0.32.5 too. The expected ids, assays
and counts are the ones each test wrote into its files, or values and digests
written down from an import with Scarf 0.32.5.
"""

import inspect
import os
import tarfile
from functools import partial

import numpy as np
import pytest
import zarr
from tests.matrix_market_files import (
    ANTIBODY,
    BANNER,
    DATASETS,
    GENE,
    array_digest,
    entries_of,
    import_store,
    store_content,
    text_digest,
    write_10x_h5,
    write_mex,
    write_text,
)

import scarf

# Three cells by three features, entries sorted by barcode: (feature, barcode, count).
ENTRIES = [(1, 1, 5), (3, 1, 2), (2, 2, 4), (1, 3, 1), (3, 3, 9)]
COUNTS = [[5, 0, 2], [0, 4, 0], [1, 0, 9]]
BODY = "".join(f"{feature} {cell} {count}\n" for feature, cell, count in ENTRIES)
FEATURES = "".join(f"f{i}\tg{i}\t{GENE}\n" for i in range(3))
BARCODES = "c0\nc1\nc2\n"
CELLS = ["c0", "c1", "c2"]
IDS = ["f0", "f1", "f2"]
NAMES = ["g0", "g1", "g2"]


def rna(counts, ids=IDS, names=NAMES, cells=CELLS, assay="RNA") -> dict:
    return {
        "cells": cells,
        "assays": {assay: {"ids": ids, "names": names, "counts": counts}},
    }


def extract(name: str, folder):
    with tarfile.open(DATASETS / f"{name}.tar.gz", "r:gz") as tar:
        tar.extractall(folder, filter="data")
    return folder


def test_signatures_of_the_readers_are_those_of_0_32_5() -> None:
    def parameters(function) -> list[tuple[str, object]]:
        return [
            (name, parameter.default)
            for name, parameter in inspect.signature(function).parameters.items()
        ]

    empty = inspect.Parameter.empty
    assert parameters(scarf.CrDirReader.__init__) == [
        ("self", empty),
        ("loc", empty),
        ("mtx_separator", " "),
        ("index_offset", -1),
        ("is_filtered", True),
        ("filtering_cutoff", 500),
    ]
    assert parameters(scarf.CrDirReader.consume) == [
        ("self", empty),
        ("batch_size", empty),
        ("lines_in_mem", 100000),
        ("dtype", np.uint32),
    ]
    assert parameters(scarf.CrH5Reader.__init__) == [
        ("self", empty),
        ("h5_fn", empty),
        ("is_filtered", True),
        ("filtering_cutoff", 500),
    ]
    assert issubclass(scarf.CrDirReader, scarf.CrReader)
    assert issubclass(scarf.CrH5Reader, scarf.CrReader)


def test_toy_directory_imports_the_store_that_0_32_5_wrote(tmp_path) -> None:
    folder = extract("toy_cr_dir", tmp_path / "toy")
    reader = scarf.CrDirReader(str(folder))
    assert reader.loc == str(folder) + "/"
    assert reader.matFn == str(folder) + "/matrix.mtx"
    assert (reader.nCells, reader.nFeatures) == (3, 8)
    assert reader.cell_names() == ["b1", "b2", "b3"]
    assert reader.feature_ids() == ["g1", "a1", "a2", "g2", "g3", "h1", "g4", "a3"]
    assert reader.feature_ids() == reader.feature_names()
    assert reader.feature_types() == [
        GENE,
        ANTIBODY,
        ANTIBODY,
        GENE,
        GENE,
        "Antibody Capture2",
        GENE,
        ANTIBODY,
    ]
    assert list(reader.validBarcodeIdx) == [1, 2, 3]
    assert list(reader.assayFeats.columns) == ["RNA", "ADT", "RNA", "ASSAY4", "RNA"]
    reader.rename_assays({"ASSAY4": "HTO"})
    assert list(reader.assayFeats.columns) == ["RNA", "ADT", "RNA", "HTO", "RNA"]
    assert reader.assayFeats.values[1:].tolist() == [
        [0, 1, 3, 5, 6],
        [1, 3, 5, 6, 7],
        [1, 2, 2, 1, 1],
    ]
    assert reader.feature_ids("RNA") == ["g1", "g2", "g3", "g4"]
    assert reader.feature_ids("ADT") == ["a1", "a2"]

    batches = list(reader.consume(2))
    assert [batch.shape for batch in batches] == [(2, 8), (1, 8)]
    assert [batch.nnz for batch in batches] == [13, 6]
    assert all(batch.dtype == np.uint32 for batch in batches)
    assert all(batch.row.dtype == batch.col.dtype == np.int32 for batch in batches)
    # The entries of matrix.mtx, cells by features.
    assert np.vstack([batch.toarray() for batch in batches]).tolist() == [
        [5, 30, 40, 0, 0, 200, 2, 30],
        [3, 30, 50, 3, 0, 100, 7, 20],
        [3, 0, 50, 3, 0, 100, 7, 20],
    ]

    root = import_store(reader, tmp_path / "toy.zarr")
    assert store_content(root) == {
        "cells": ["b1", "b2", "b3"],
        "assays": {
            "ADT": {
                "ids": ["a1", "a2"],
                "names": ["a1", "a2"],
                "counts": [[30, 40], [30, 50], [0, 50]],
            },
            "HTO": {"ids": ["h1"], "names": ["h1"], "counts": [[200], [100], [100]]},
            "RNA": {
                "ids": ["g1", "g2", "g3", "g4"],
                "names": ["g1", "g2", "g3", "g4"],
                "counts": [[5, 0, 0, 2], [3, 3, 0, 7], [3, 3, 0, 7]],
            },
        },
    }
    for assay in ("RNA", "ADT", "HTO"):
        assert root[f"{assay}/counts"].dtype == np.uint32
        assert root[f"{assay}/counts"].chunks == (1000, 1000)
    assert [str(x) for x in root["cellData/names"][:]] == ["b1", "b2", "b3"]


def test_directory_without_barcodes_holds_no_cells(tmp_path) -> None:
    reader = scarf.CrDirReader(str(extract("toy_cr_dir_empty", tmp_path / "empty")))
    assert (reader.nCells, reader.nFeatures) == (0, 4)
    assert reader.feature_ids() == ["g1", "a1", "a2", "g2"]
    with pytest.raises(ValueError, match="No data to read"):
        reader.read_header()
    with pytest.raises(ValueError, match="No data to read"):
        scarf.CrDirReader(str(tmp_path / "empty"), is_filtered=False)


@pytest.fixture(scope="module")
def pbmc_directory(tmp_path_factory):
    """The RNA counts of the 1K PBMC store of scarf/tests, written by to_mtx."""
    work = tmp_path_factory.mktemp("pbmc")
    store = extract("1K_pbmc_citeseq.zarr", work / "store.zarr")
    ds = scarf.DataStore(str(store), default_assay="RNA", nthreads=1)
    scarf.to_mtx(ds.RNA, str(work / "mtx"))
    return work / "mtx"


@pytest.mark.parametrize(
    ("options", "batch_size", "expected"),
    [
        (
            {},
            1000,
            {
                "cells": 892,
                "cell_ids": "19c98fa73d53794d",
                "valid": "ad341725063a51b5",
                "counts": "5bb5343dc1c125a9",
                "sum": 6954542,
                "nnz": 2009028,
            },
        ),
        (
            {"is_filtered": False, "filtering_cutoff": 5000},
            300,
            {
                "cells": 647,
                "cell_ids": "27b583a04d1cbe3f",
                "valid": "a1d56a11a21f9daa",
                "counts": "ac67853dc6d1b365",
                "sum": 6147582,
                "nnz": 1714730,
            },
        ),
    ],
    ids=["every barcode", "barcodes above 5000 counts"],
)
def test_directory_written_by_to_mtx_imports_the_store_that_0_32_5_wrote(
    tmp_path, pbmc_directory, options, batch_size, expected
) -> None:
    assert sorted(os.listdir(pbmc_directory)) == [
        "barcodes.tsv",
        "genes.tsv",
        "matrix.mtx",
    ]
    reader = scarf.CrDirReader(str(pbmc_directory), **options)
    assert reader.nFeatures == 36601
    assert list(reader.assayFeats.columns) == ["RNA"]
    root = import_store(reader, tmp_path / "pbmc.zarr", batch_size=batch_size)
    counts = root["RNA/counts"]
    dense = counts[:]
    # Digests of the store that Scarf 0.32.5 wrote from the same directory.
    assert {
        "cells": reader.nCells,
        "cell_ids": text_digest(root["cellData/ids"][:]),
        "valid": array_digest(np.asarray(reader.validBarcodeIdx, dtype=np.int64)),
        "counts": array_digest(dense),
        "sum": int(dense.sum()),
        "nnz": int(np.count_nonzero(dense)),
    } == expected
    assert (counts.shape, counts.dtype) == ((expected["cells"], 36601), np.uint32)
    assert text_digest(root["cellData/names"][:]) == expected["cell_ids"]
    assert text_digest(root["RNA/featureData/ids"][:]) == "3a5b3f31ab21773f"
    assert text_digest(root["RNA/featureData/names"][:]) == "fc0504cedd73fb29"


def matrix(body: str = BODY, sizes: str = "3 3 5", banner: str = BANNER) -> str:
    return f"{banner}{sizes}\n{body}"


# Each case: the matrix, the table of features, the table of barcodes, the
# arguments of the reader and of dump, and the store that 0.32.5 wrote.
UNCHANGED = {
    "sorted by barcode": (matrix(), FEATURES, BARCODES, {}, {}, rna(COUNTS)),
    "barcodes above a total of 0": (
        matrix(),
        FEATURES,
        BARCODES,
        {"is_filtered": False, "filtering_cutoff": 0},
        {},
        rna(COUNTS),
    ),
    # The totals are 7, 4 and 10, and a barcode is kept above the cutoff only.
    "barcodes above a total of 4": (
        matrix(),
        FEATURES,
        BARCODES,
        {"is_filtered": False, "filtering_cutoff": 4},
        {},
        rna([COUNTS[0], COUNTS[2]], cells=["c0", "c2"]),
    ),
    "one barcode in each batch": (
        matrix(),
        FEATURES,
        BARCODES,
        {},
        {"batch_size": 1},
        rna(COUNTS),
    ),
    "two lines at a time": (
        matrix(),
        FEATURES,
        BARCODES,
        {},
        {"batch_size": 2, "lines_in_mem": 2},
        rna(COUNTS),
    ),
    "lines that end in a carriage return": (
        matrix().replace("\n", "\r\n"),
        FEATURES.replace("\n", "\r\n"),
        BARCODES.replace("\n", "\r\n"),
        {},
        {},
        rna(COUNTS),
    ),
    # Cell Ranger 2 lists the features of each barcode from last to first.
    "features from last to first": (
        matrix("3 1 2\n1 1 5\n2 2 4\n3 3 9\n1 3 1\n"),
        FEATURES,
        BARCODES,
        {},
        {},
        rna(COUNTS),
    ),
    # Sorted by feature, with the first entry in the first barcode and the
    # last one in the last, which 0.32.5 read in one batch.
    "sorted by feature in one batch": (
        matrix("1 1 5\n1 3 1\n2 2 4\n3 1 2\n3 3 9\n"),
        FEATURES,
        BARCODES,
        {},
        {},
        rna(COUNTS),
    ),
    "real values that are whole": (
        matrix("1 1 5.0\n3 1 2e0\n2 2 4\n1 3 1\n3 3 3.71E2\n").replace(
            "integer", "real"
        ),
        FEATURES,
        BARCODES,
        {},
        {},
        rna([[5, 0, 2], [0, 4, 0], [1, 0, 371]]),
    ),
    # A fraction is cut when the values are cast to uint32.
    "real values with a fraction": (
        matrix("1 1 5.7\n3 1 2.2\n2 2 4\n1 3 1\n3 3 9\n").replace("integer", "real"),
        FEATURES,
        BARCODES,
        {},
        {},
        rna(COUNTS),
    ),
    "fractions in a matrix that declares integers": (
        matrix("1 1 5.0\n3 1 2.5\n2 2 4\n1 3 1\n3 3 9\n"),
        FEATURES,
        BARCODES,
        {},
        {},
        rna(COUNTS),
    ),
    # -5 wraps to 2**32 - 5 in uint32.
    "a negative value": (
        matrix("1 1 -5\n3 1 2\n2 2 4\n1 3 1\n3 3 9\n"),
        FEATURES,
        BARCODES,
        {},
        {},
        rna([[4294967291, 0, 2], [0, 4, 0], [1, 0, 9]]),
    ),
    # The total of the first barcode, -3, is not above the cutoff.
    "a negative total": (
        matrix("1 1 -5\n3 1 2\n2 2 4\n1 3 1\n3 3 9\n"),
        FEATURES,
        BARCODES,
        {"is_filtered": False, "filtering_cutoff": 0},
        {},
        rna(COUNTS[1:], cells=["c1", "c2"]),
    ),
    "no banner": (matrix(banner=""), FEATURES, BARCODES, {}, {}, rna(COUNTS)),
    "a comment for a banner": (
        matrix(banner="% counts\n"),
        FEATURES,
        BARCODES,
        {},
        {},
        rna(COUNTS),
    ),
    "a banner that declares symmetry": (
        matrix(banner=BANNER.replace("general", "symmetric")),
        FEATURES,
        BARCODES,
        {},
        {},
        rna(COUNTS),
    ),
    "features without types": (
        matrix(),
        "f0\tg0\nf1\tg1\nf2\tg2\n",
        BARCODES,
        {},
        {},
        rna(COUNTS),
    ),
    "features without names": (
        matrix(),
        "f0\nf1\nf2\n",
        BARCODES,
        {},
        {},
        rna(COUNTS, names=IDS),
    ),
    # A blank line counts as a feature, and since it holds no name, the ids
    # are the names of every feature.
    "a blank last line of features": (
        matrix(),
        FEATURES + "\n",
        BARCODES,
        {},
        {},
        rna(
            [row + [0] for row in COUNTS],
            ids=IDS + [""],
            names=IDS + [""],
        ),
    ),
    "more features than the matrix declares": (
        matrix(),
        FEATURES + f"f3\tg3\t{GENE}\n",
        BARCODES,
        {},
        {},
        rna([row + [0] for row in COUNTS], ids=IDS + ["f3"], names=NAMES + ["g3"]),
    ),
    "fewer features than the matrix declares": (
        matrix(sizes="4 3 5"),
        FEATURES,
        BARCODES,
        {},
        {},
        rna(COUNTS),
    ),
    # Above a cutoff, barcodes past the matrix are read with a warning: at the
    # end of the table they have no counts, and a header line shifts every
    # barcode by one, as 0.32.5 stored them.
    "more barcodes than the matrix declares, barcodes above a total of 0": (
        matrix(),
        FEATURES,
        BARCODES + "c3\n",
        {"is_filtered": False, "filtering_cutoff": 0},
        {},
        rna(COUNTS),
    ),
    "a header line of barcodes, barcodes above a total of 0": (
        matrix(),
        FEATURES,
        "barcode\n" + BARCODES,
        {"is_filtered": False, "filtering_cutoff": 0},
        {},
        rna(COUNTS, cells=["barcode", "c0", "c1"]),
    ),
    "a header line of barcodes, barcodes above a total of 4": (
        matrix(),
        FEATURES,
        "barcode\n" + BARCODES,
        {"is_filtered": False, "filtering_cutoff": 4},
        {},
        rna([COUNTS[0], COUNTS[2]], cells=["barcode", "c1"]),
    ),
    "a header line and a blank last line of barcodes, barcodes above a total of 0": (
        matrix(),
        FEATURES,
        "barcode\n" + BARCODES + "\n",
        {"is_filtered": False, "filtering_cutoff": 0},
        {},
        rna(COUNTS, cells=["barcode", "c0", "c1"]),
    ),
    "fewer barcodes than the matrix declares": (
        matrix(),
        FEATURES,
        "c0\nc1\n",
        {},
        {},
        rna(COUNTS[:2], cells=["c0", "c1"]),
    ),
    "a blank last line of barcodes": (
        matrix(),
        FEATURES,
        BARCODES + "\n",
        {"is_filtered": False, "filtering_cutoff": 0},
        {},
        rna(COUNTS),
    ),
    "two blank last lines of barcodes": (
        matrix(),
        FEATURES,
        BARCODES + "\n \n",
        {"is_filtered": False, "filtering_cutoff": 0},
        {},
        rna(COUNTS),
    ),
    "a byte-order mark before the first barcode": (
        matrix(),
        FEATURES,
        "﻿" + BARCODES,
        {},
        {},
        rna(COUNTS, cells=["﻿c0", "c1", "c2"]),
    ),
    "a barcode that repeats": (
        matrix(),
        FEATURES,
        "c0\nc0\nc2\n",
        {},
        {},
        rna(COUNTS, cells=["c0", "c0", "c2"]),
    ),
    "a blank barcode": (
        matrix(),
        FEATURES,
        "c0\n\nc2\n",
        {},
        {},
        rna(COUNTS, cells=["c0", "", "c2"]),
    ),
    "a blank feature id": (
        matrix(),
        f"f0\tg0\t{GENE}\n\tg1\t{GENE}\nf2\tg2\t{GENE}\n",
        BARCODES,
        {},
        {},
        rna(COUNTS, ids=["f0", "", "f2"]),
    ),
    "coordinates from 0": (
        matrix("0 0 5\n2 0 2\n1 1 4\n0 2 1\n2 2 9\n"),
        FEATURES,
        BARCODES,
        {"index_offset": 0},
        {},
        rna(COUNTS),
    ),
    "fields separated by commas": (
        matrix(BODY.replace(" ", ","), sizes="3,3,5"),
        FEATURES,
        BARCODES,
        {"mtx_separator": ","},
        {},
        rna(COUNTS),
    ),
    "entries separated by commas after dimensions separated by spaces": (
        matrix(BODY.replace(" ", ",")),
        FEATURES,
        BARCODES,
        {"mtx_separator": ","},
        {},
        rna(COUNTS),
    ),
    "a count of 0": (
        matrix("1 1 0\n3 1 2\n2 2 0\n1 3 1\n3 3 9\n"),
        FEATURES,
        BARCODES,
        {},
        {},
        rna([[0, 0, 2], [0, 0, 0], [1, 0, 9]]),
    ),
    # A barcode whose only entry is 0 has no total above 0.
    "a count of 0 as the only entry of a barcode": (
        matrix("1 1 0\n3 1 2\n2 2 0\n1 3 1\n3 3 9\n"),
        FEATURES,
        BARCODES,
        {"is_filtered": False, "filtering_cutoff": 0},
        {},
        rna([[0, 0, 2], [1, 0, 9]], cells=["c0", "c2"]),
    ),
    "a barcode without entries below the cutoff": (
        matrix("1 1 5\n2 3 1\n3 3 4\n", sizes="3 3 3"),
        FEATURES,
        BARCODES,
        {"is_filtered": False, "filtering_cutoff": 0},
        {},
        rna([[5, 0, 0], [0, 1, 4]], cells=["c0", "c2"]),
    ),
    # No barcode without entries is kept, whatever the cutoff.
    "a barcode without entries and a negative cutoff": (
        matrix("1 1 5\n2 3 1\n3 3 4\n", sizes="3 3 3"),
        FEATURES,
        BARCODES,
        {"is_filtered": False, "filtering_cutoff": -1},
        {},
        rna([[5, 0, 0], [0, 1, 4]], cells=["c0", "c2"]),
    ),
    # The cases below are matrices that are not what they declare. 0.32.5
    # read what it could of them without a word.
    "fewer entries than the matrix declares": (
        matrix(sizes="3 3 7"),
        FEATURES,
        BARCODES,
        {},
        {},
        rna(COUNTS),
    ),
    "more entries than the matrix declares": (
        matrix(sizes="3 3 3"),
        FEATURES,
        BARCODES,
        {},
        {},
        rna(COUNTS),
    ),
    # Without a banner and without dimensions, the first entry is read as
    # the dimensions.
    "no banner and no dimensions": (
        BODY,
        FEATURES,
        BARCODES,
        {},
        {},
        rna([[0, 0, 2], [0, 4, 0], [1, 0, 9]]),
    ),
    # An entry of a barcode that the table does not list is left out.
    "an entry of a barcode beyond the matrix": (
        matrix(BODY.replace("3 3 9", "3 4 9")),
        FEATURES,
        BARCODES,
        {},
        {},
        rna([[5, 0, 2], [0, 4, 0], [1, 0, 0]]),
    ),
    "entries of a barcode beyond the table": (
        matrix(),
        FEATURES,
        "c0\nc1\n",
        {},
        {},
        rna(COUNTS[:2], cells=["c0", "c1"]),
    ),
    "an entry of barcode 0": (
        matrix(BODY.replace("1 1 5", "1 0 5")),
        FEATURES,
        BARCODES,
        {},
        {},
        rna([[0, 0, 2], [0, 4, 0], [1, 0, 9]]),
    ),
    "an entry of a feature and a barcode beyond the tables": (
        matrix(BODY.replace("3 3 9", "7 4 9")),
        FEATURES,
        BARCODES,
        {},
        {},
        rna([[5, 0, 2], [0, 4, 0], [1, 0, 0]]),
    ),
    # Feature 9 is in no table, and its barcode, with a total of 4, is not
    # read above a cutoff of 4.
    "an entry of a feature beyond the table in a barcode that is not read": (
        matrix(BODY.replace("2 2 4", "9 2 4")),
        FEATURES,
        BARCODES,
        {"is_filtered": False, "filtering_cutoff": 4},
        {},
        rna([COUNTS[0], COUNTS[2]], cells=["c0", "c2"]),
    ),
    # A file that was cut within the feature of its last line, or after it.
    "a last line that holds a feature alone": (
        matrix(BODY[: -len(" 3 9\n")]),
        FEATURES,
        BARCODES,
        {},
        {},
        rna([[5, 0, 2], [0, 4, 0], [1, 0, 0]]),
    ),
    "a last line that ends after its feature": (
        matrix(BODY[: -len("3 9\n")]),
        FEATURES,
        BARCODES,
        {},
        {},
        rna([[5, 0, 2], [0, 4, 0], [1, 0, 0]]),
    ),
    "a banner that declares a pattern over entries with values": (
        matrix(banner=BANNER.replace("integer", "pattern")),
        FEATURES,
        BARCODES,
        {},
        {},
        rna(COUNTS),
    ),
    # Text quoted in a comment never hides the entries after it.
    "a comment that holds an unbalanced quote": (
        matrix(banner=BANNER + '%made by "tool\n'),
        FEATURES,
        BARCODES,
        {},
        {},
        rna(COUNTS),
    ),
    "a comment that holds an unbalanced quote, barcodes above a total of 0": (
        matrix(banner=BANNER + '%made by "tool\n'),
        FEATURES,
        BARCODES,
        {"is_filtered": False, "filtering_cutoff": 0},
        {},
        rna(COUNTS),
    ),
    # R writes 100000 as 1e+05.
    "sizes written as floats": (
        matrix(sizes="3e+00 3.0 5e0"),
        FEATURES,
        BARCODES,
        {},
        {},
        rna(COUNTS),
    ),
    "sizes written as floats, barcodes above a total of 4": (
        matrix(sizes="3.0 3.0 5.0"),
        FEATURES,
        BARCODES,
        {"is_filtered": False, "filtering_cutoff": 4},
        {},
        rna([COUNTS[0], COUNTS[2]], cells=["c0", "c2"]),
    ),
    # A feature type that autoNames does not know keeps the name ASSAY<n>.
    "a feature type without an assay name": (
        matrix(),
        FEATURES.replace(GENE, "Custom"),
        BARCODES,
        {},
        {},
        rna(COUNTS, assay="ASSAY1"),
    ),
}


@pytest.mark.parametrize("case", list(UNCHANGED))
def test_directory_that_0_32_5_imports_gives_the_same_store(tmp_path, case) -> None:
    matrix_file, features, barcodes, options, dump_options, expected = UNCHANGED[case]
    write_text(tmp_path / "matrix.mtx", matrix_file)
    write_text(tmp_path / "genes.tsv", features)
    write_text(tmp_path / "barcodes.tsv", barcodes)
    reader = scarf.CrDirReader(str(tmp_path), **options)
    assert reader.cell_names() == expected["cells"]
    assert reader.nCells == len(expected["cells"])
    root = import_store(reader, tmp_path / "imported.zarr", **dump_options)
    assert store_content(root) == expected


@pytest.mark.parametrize(
    ("matrix_name", "features_name", "barcodes_name"),
    [
        ("matrix.mtx.gz", "features.tsv.gz", "barcodes.tsv.gz"),
        ("matrix.mtx", "features.tsv", "barcodes.tsv.gz"),
        ("matrix.mtx.gz", "genes.tsv.gz", "barcodes.tsv"),
        ("matrix.mtx", "genes.tsv", "barcodes.tsv"),
    ],
)
def test_names_of_cell_ranger_are_found_plain_or_with_gz(
    tmp_path, matrix_name, features_name, barcodes_name
) -> None:
    write_mex(
        tmp_path,
        ENTRIES,
        matrix_name=matrix_name,
        features_name=features_name,
        barcodes_name=barcodes_name,
    )
    reader = scarf.CrDirReader(str(tmp_path))
    assert reader.matFn == str(tmp_path) + "/" + matrix_name
    assert store_content(import_store(reader, tmp_path / "imported.zarr")) == rna(
        COUNTS
    )


@pytest.mark.parametrize(
    ("feature_files", "chosen"),
    [
        (
            ["features.tsv.gz", "features.tsv", "genes.tsv.gz", "genes.tsv"],
            "features.tsv.gz",
        ),
        (["features.tsv", "genes.tsv.gz", "genes.tsv", "peaks.bed"], "features.tsv"),
        (["genes.tsv.gz", "genes.tsv", "peaks.bed", "peaks.bed.gz"], "genes.tsv.gz"),
        (["genes.tsv", "peaks.bed", "peaks.bed.gz"], "genes.tsv"),
    ],
)
def test_one_file_is_chosen_among_several_names_in_the_order_of_0_32_5(
    tmp_path, feature_files, chosen
) -> None:
    # Each file holds other values than the files of the other names.
    write_text(tmp_path / "matrix.mtx.gz", matrix())
    write_text(tmp_path / "matrix.mtx", matrix("1 1 8\n", sizes="3 3 1"))
    write_text(tmp_path / "barcodes.tsv.gz", BARCODES)
    write_text(tmp_path / "barcodes.tsv", "d0\nd1\nd2\n")
    for name in feature_files:
        stem = name.replace(".", "_")
        write_text(
            tmp_path / name,
            "".join(f"{stem}{i}\t{stem}{i}\t{GENE}\n" for i in range(3)),
        )
    reader = scarf.CrDirReader(str(tmp_path))
    assert reader.matFn == str(tmp_path) + "/matrix.mtx.gz"
    assert reader.cell_names() == CELLS
    stem = chosen.replace(".", "_")
    assert reader.feature_ids() == [f"{stem}{i}" for i in range(3)]
    assert reader.grpNames == {
        "feature_ids": (chosen, 0),
        "feature_names": (chosen, 1),
        "feature_types": (chosen, 2),
        "cell_names": ("barcodes.tsv.gz", 0),
    }
    assert (
        store_content(import_store(reader, tmp_path / "imported.zarr"))["assays"][
            "RNA"
        ]["counts"]
        == COUNTS
    )


def test_header_of_the_matrix_is_read_as_a_table(tmp_path) -> None:
    reader = scarf.CrDirReader(str(write_mex(tmp_path, ENTRIES, n_features=3)))
    header = reader.read_header()
    assert list(header.columns) == ["nFeatures", "nCells", "nCounts"]
    assert header.iloc[0].tolist() == [3, 3, 5]


@pytest.mark.parametrize(
    ("sizes", "body", "barcodes", "message"),
    [
        (
            "3 0 0",
            "",
            BARCODES,
            "Barcode count in MTX header is 0 but barcodes are present",
        ),
        (
            "3 3 5",
            BODY,
            "",
            "Barcode count in MTX header is greater than 0 but no barcodes are present",
        ),
    ],
    ids=["no barcodes in the matrix", "no barcodes in the table"],
)
def test_barcodes_above_a_cutoff_need_barcodes_in_the_matrix_and_in_the_table(
    tmp_path, sizes, body, barcodes, message
) -> None:
    write_text(tmp_path / "matrix.mtx", matrix(body, sizes=sizes))
    write_text(tmp_path / "genes.tsv", FEATURES)
    write_text(tmp_path / "barcodes.tsv", barcodes)
    with pytest.raises(ValueError, match=message):
        scarf.CrDirReader(str(tmp_path), is_filtered=False)


def test_last_feature_type_of_a_single_feature_gets_no_assay(tmp_path) -> None:
    # CrReader._make_feat_table leaves out a last run of one feature. The
    # reader of directories builds its table with the same method.
    write_mex(tmp_path, ENTRIES, feature_types=[GENE, GENE, ANTIBODY])
    reader = scarf.CrDirReader(str(tmp_path))
    assert reader.nFeatures == 3
    assert list(reader.assayFeats.columns) == ["RNA"]
    assert reader.assayFeats["RNA"].tolist() == [GENE, 0, 2, 2]
    assert store_content(import_store(reader, tmp_path / "imported.zarr")) == rna(
        [[5, 0], [0, 4], [1, 0]], ids=["f0", "f1"], names=["g0", "g1"]
    )


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (
            {},
            (892, "19c98fa73d53794d", "f444e42a3a9971ab", 8671085, 2017078),
        ),
        (
            {"is_filtered": False, "filtering_cutoff": 5000},
            (776, "266c2f602c5f4202", "d3ecef721948f295", 8266868, 1918048),
        ),
    ],
    ids=["every barcode", "barcodes above 5000 counts"],
)
def test_h5_file_of_cell_ranger_reads_what_0_32_5_read(options, expected) -> None:
    reader = scarf.CrH5Reader(str(DATASETS / "1K_pbmc_citeseq.h5"), **options)
    try:
        assert reader.nFeatures == 36611
        assert list(reader.assayFeats.columns) == ["RNA", "ADT"]
        assert reader.assayFeats.loc["nFeatures"].tolist() == [36601, 10]
        # Digests of what Scarf 0.32.5 read from the same file.
        assert text_digest(reader.feature_ids()) == "aad1ea06704b8124"
        assert text_digest(reader.feature_names()) == "bc9fadc6496cb292"
        assert text_digest(reader.feature_types()) == "a6edd3d538802a5c"
        batches = list(reader.consume(250))
        assert (
            reader.nCells,
            text_digest(reader.cell_names()),
            array_digest(np.asarray(reader.validBarcodeIdx, dtype=np.int64)),
            sum(int(batch.data.sum()) for batch in batches),
            sum(batch.nnz for batch in batches),
        ) == expected
        assert all(type(value) is str for value in reader.feature_ids()[:5])
    finally:
        reader.close()


# Each case: the arguments of write_10x_h5 and of the reader, and the store
# that 0.32.5 wrote.
H5_UNCHANGED = {
    "counts alone": ({}, {}, rna(COUNTS)),
    "barcodes above a total of 4": (
        {},
        {"is_filtered": False, "filtering_cutoff": 4},
        rna([COUNTS[0], COUNTS[2]], cells=["c0", "c2"]),
    ),
    "a blank feature id": (
        {"feature_ids": ["f0", "", "f2"]},
        {},
        rna(COUNTS, ids=["f0", "", "f2"]),
    ),
    "a blank barcode": (
        {"barcodes": ["c0", "  ", "c2"]},
        {},
        rna(COUNTS, cells=["c0", "  ", "c2"]),
    ),
    "a barcode that repeats": (
        {"barcodes": ["c0", "c2", "c2"]},
        {},
        rna(COUNTS, cells=["c0", "c2", "c2"]),
    ),
    "text of several bytes to a character": (
        {"barcodes": ["c0", "細胞", "c2"], "feature_names": ["g0", "Ünïcödé", "g2"]},
        {},
        rna(COUNTS, cells=["c0", "細胞", "c2"], names=["g0", "Ünïcödé", "g2"]),
    ),
}


@pytest.mark.parametrize("layout", ["v3", "v2"])
@pytest.mark.parametrize("case", list(H5_UNCHANGED))
def test_h5_file_that_0_32_5_imports_gives_the_same_store(
    tmp_path, case, layout
) -> None:
    file_options, options, expected = H5_UNCHANGED[case]
    path = write_10x_h5(
        tmp_path / "counts.h5", np.array(COUNTS), layout=layout, **file_options
    )
    reader = scarf.CrH5Reader(str(path), **options)
    try:
        assert reader.cell_names() == expected["cells"]
        assert reader.grp.name == ("/matrix" if layout == "v3" else "/GRCh38")
        root = import_store(reader, tmp_path / "imported.zarr")
    finally:
        reader.close()
    assert store_content(root) == expected


def hashtag_types(hto_indices: list[int], feat_types: np.ndarray) -> np.ndarray:
    """Return feature types in which the antibodies at ``hto_indices`` are hashtags."""
    if set(feat_types[hto_indices]) == {ANTIBODY}:
        feat_types[hto_indices] = ["HTO"] * len(hto_indices)
    return feat_types


def mark_hashtags(reader, hto_indices: list[int]) -> None:
    """Change the assays of a reader as a caller does that knows which
    antibodies are hashtags: feature_types is replaced on the instance by a
    function that returns an array, and the assay table is built again."""
    reader.feature_types = partial(
        hashtag_types,
        hto_indices=hto_indices,
        feat_types=np.array(reader.feature_types()),
    )
    reader.assayFeats = reader._make_feat_table()
    reader.autoNames["HTO"] = "HTO"
    reader._auto_rename_assay_names()


# Five cells by eight features: four genes, two antibodies and two hashtags.
# The totals of the cells are 900, 20, 700, 501 and 500.
PANEL = np.array(
    [
        [400, 0, 100, 0, 200, 0, 150, 50],
        [5, 5, 0, 0, 0, 10, 0, 0],
        [0, 300, 0, 100, 100, 100, 0, 100],
        [1, 0, 0, 0, 250, 0, 250, 0],
        [100, 100, 100, 100, 50, 0, 0, 50],
    ]
)
PANEL_TYPES = [GENE] * 4 + [ANTIBODY] * 4


def open_panel_directory(folder, monkeypatch, **options):
    """Open a directory as a caller does that saved an upload in its working
    directory: the files are matrix.<ext>, barcodes.<ext> and genes.<ext>,
    beside other files of the job."""
    write_mex(
        folder,
        entries_of(PANEL),
        n_features=8,
        n_cells=5,
        matrix_name="matrix.mtx.gz",
        features_name="genes.tsv.gz",
        barcodes_name="barcodes.tsv.gz",
        feature_types=PANEL_TYPES,
    )
    write_text(folder / "job.log", "started\n")
    write_text(folder / "upload.mtx", "not a matrix\n")
    monkeypatch.chdir(folder)
    return scarf.CrDirReader(loc=os.getcwd(), **options)


def open_panel_h5(folder, monkeypatch, **options):
    folder.mkdir(parents=True, exist_ok=True)
    path = write_10x_h5(folder / "panel.h5", PANEL, feature_types=PANEL_TYPES)
    return scarf.CrH5Reader(str(path), **options)


@pytest.mark.parametrize("open_panel", [open_panel_directory, open_panel_h5])
@pytest.mark.parametrize(
    ("options", "kept"),
    [
        ({"is_filtered": True}, [0, 1, 2, 3, 4]),
        ({"is_filtered": False, "filtering_cutoff": 500}, [0, 2, 3]),
    ],
    ids=["every barcode", "barcodes above 500 counts"],
)
def test_assays_changed_on_the_reader_are_the_assays_of_the_store(
    tmp_path, monkeypatch, open_panel, options, kept
) -> None:
    reader = open_panel(tmp_path / "job", monkeypatch, **options)
    try:
        assert isinstance(reader, scarf.CrReader)
        assert (reader.nFeatures, reader.nCells) == (8, len(kept))
        assert list(reader.assayFeats.columns) == ["RNA", "ADT"]
        mark_hashtags(reader, [6, 7])
        assert list(reader.assayFeats.columns) == ["RNA", "ADT", "HTO"]
        assert reader.assayFeats.loc["nFeatures"].tolist() == [4, 2, 2]
        ids = reader.feature_ids()
        assert isinstance(ids, list) and ids == [f"f{i}" for i in range(8)]
        if isinstance(reader, scarf.CrH5Reader):
            genome = reader.grp.get("/matrix/features/genome")
            assert [value.decode() for value in genome[:]] == ["GRCh38"] * 8

        store = zarr.LRUStoreCache(
            zarr.DirectoryStore(str(tmp_path / "upload.zarr")), max_size=None
        )
        scarf.CrToZarr(
            reader, zarr_loc=store, workspace="dataset", chunk_size=(2, 3)
        ).dump(batch_size=1000)
    finally:
        if isinstance(reader, scarf.CrH5Reader):
            reader.close()
    root = zarr.open(str(tmp_path / "upload.zarr"), mode="r")
    assert [str(x) for x in root["dataset/cellData/ids"][:]] == [f"c{i}" for i in kept]
    for assay, columns in (("RNA", [0, 1, 2, 3]), ("ADT", [4, 5]), ("HTO", [6, 7])):
        counts = root[f"matrices/{assay}/counts"]
        assert counts.dtype == np.uint32
        assert counts.chunks == (2, 3)
        assert counts[:].tolist() == PANEL[np.ix_(kept, columns)].tolist()
        assert [str(x) for x in root[f"dataset/{assay}/featureData/ids"][:]] == [
            f"f{i}" for i in columns
        ]
