"""Matrix Market directories imported in batches of any size.

A read of `lines_in_mem` lines can hold the entries of many cells. The store
must hold the matrix of the file whatever the batch size and the read size.
"""

import gzip

import numpy as np
import pytest
import zarr

import scarf

N_GENES = 9


def write_directory(path, counts):
    """Writes a Cell Ranger directory whose matrix lists entries cell by cell."""
    path.mkdir()
    genes, cells = np.nonzero(counts.T)
    lines = [
        "%%MatrixMarket matrix coordinate integer general\n",
        f"{counts.shape[1]} {counts.shape[0]} {len(genes)}\n",
    ]
    # Cell by cell, as Cell Ranger writes it: the columns of the file are cells.
    order = np.lexsort((genes, cells))
    lines += [
        f"{genes[i] + 1} {cells[i] + 1} {counts[cells[i], genes[i]]}\n" for i in order
    ]
    with gzip.open(path / "matrix.mtx.gz", "wt", encoding="utf-8") as handle:
        handle.writelines(lines)
    with gzip.open(path / "features.tsv.gz", "wt", encoding="utf-8") as handle:
        handle.writelines(
            f"id{g}\tgene{g}\tGene Expression\n" for g in range(counts.shape[1])
        )
    with gzip.open(path / "barcodes.tsv.gz", "wt", encoding="utf-8") as handle:
        handle.writelines(f"cell{c}\n" for c in range(counts.shape[0]))
    return path


def make_counts(n_cells, seed=0):
    """Counts in which every cell has one to four entries."""
    rng = np.random.default_rng(seed)
    counts = np.zeros((n_cells, N_GENES), dtype=np.uint32)
    for cell in range(n_cells):
        genes = rng.choice(N_GENES, size=rng.integers(1, 5), replace=False)
        counts[cell, genes] = rng.integers(1, 50, size=len(genes))
    return counts


@pytest.mark.parametrize("batch_size", [1, 3, 7, 10, 40, 119, 120, 1000])
def test_batches_smaller_than_the_cells_of_a_read_store_the_matrix(
    tmp_path, batch_size
):
    """Each read of 50 lines holds the entries of about 20 cells."""
    counts = make_counts(120)
    reader = scarf.CrDirReader(str(write_directory(tmp_path / "cells", counts)))
    zarr_path = tmp_path / "cells.zarr"

    scarf.CrToZarr(reader, zarr_loc=str(zarr_path), chunk_size=(10, 4)).dump(
        batch_size=batch_size, lines_in_mem=50
    )

    store = zarr.open(str(zarr_path), mode="r")
    np.testing.assert_array_equal(store["RNA/counts"][:], counts)
    assert store["cellData/ids"][:].tolist() == [f"cell{c}" for c in range(120)]


def test_default_batch_of_a_small_row_chunk_stores_the_matrix(tmp_path):
    """The default batch is the height of a row chunk, here 6 cells."""
    counts = make_counts(200, seed=1)
    reader = scarf.CrDirReader(str(write_directory(tmp_path / "cells", counts)))
    zarr_path = tmp_path / "cells.zarr"

    scarf.CrToZarr(reader, zarr_loc=str(zarr_path), chunk_size=(6, 4)).dump(
        lines_in_mem=50
    )

    np.testing.assert_array_equal(
        zarr.open(str(zarr_path), mode="r")["RNA/counts"][:], counts
    )
