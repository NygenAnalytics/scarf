# API

## DataStore classes

### BaseDataStore
```{eval-rst}
.. autoclass:: scarf.datastore.base_datastore.BaseDataStore
    :members:
```

### GraphDataStore
```{eval-rst}
.. autoclass:: scarf.datastore.graph_datastore.GraphDataStore
    :members:
```

### MappingDatastore
```{eval-rst}
.. autoclass:: scarf.datastore.mapping_datastore.MappingDatastore
    :members:
```

### DataStore
```{eval-rst}
.. autoclass:: scarf.datastore.datastore.DataStore
    :members:
```

## Assay classes

### Assay
```{eval-rst}
.. autoclass:: scarf.assay.Assay
    :members:
```

### RNAassay
```{eval-rst}
.. autoclass:: scarf.assay.RNAassay
    :members:
```

### ATACassay
```{eval-rst}
.. autoclass:: scarf.assay.ATACassay
    :members:
```

### ADTassay
```{eval-rst}
.. autoclass:: scarf.assay.ADTassay
    :members:
```

## MetaData
```{eval-rst}
.. autoclass:: scarf.metadata.MetaData
    :members:
```

## Reader classes

### Cellranger H5 reader
```{eval-rst}
.. autoclass:: scarf.readers.CrH5Reader
    :members:
```

### Cellranger directory (MTX) reader

Import a count matrix in Matrix Market format with `CrDirReader`, which takes the directory that holds the matrix and its tables of features and barcodes.

```python
import scarf

reader = scarf.CrDirReader("filtered_feature_bc_matrix")
scarf.CrToZarr(reader, zarr_loc="pbmc.zarr").dump()
```

The reader finds these files, each plain or gzip-compressed:

| Matrix | Features | Barcodes | Written by |
|---|---|---|---|
| `matrix.mtx` | `features.tsv` or `genes.tsv` | `barcodes.tsv` | Cell Ranger |
| `matrix.mtx` | `peaks.bed` | `barcodes.tsv` | Cell Ranger ATAC |
| `<prefix>matrix.mtx` | `<prefix>features.tsv`, `<prefix>genes.tsv` or `<prefix>peaks.bed` | `<prefix>barcodes.tsv` | either of them, renamed with a shared prefix such as `GSM1_` |
| `count_matrix.mtx` or `DGE.mtx` | `all_genes.csv` or `genes.csv` | `cell_metadata.csv` | Parse Biosciences |

The names without a prefix are looked for first, and other files in the directory are ignored. A directory that holds none of them must hold exactly one matrix of the last two rows.

The entries of the matrix may come in any order, such as the order by feature that `scipy.io.mmwrite` writes. A barcode without entries is a cell without counts, and entries that repeat a feature and a barcode are summed. A matrix whose entries are not grouped by barcode is first sorted into temporary files in the temporary directory of the system, which are removed when the import ends. The files take 5 to 12 bytes for each entry of a barcode that is read: 4 for the feature, and 1, 2, 4 or 8 for the count, as many as the largest total of a barcode needs, or 8 when a value is not a count.

A matrix that is not what it declares raises a `ValueError` that names the file: one that holds another number of entries than it declares, an entry outside the tables, an entry without a value, or a pattern matrix. Under the names of Cell Ranger, where earlier releases read such a matrix, the reader logs a warning for each of them and reads on: entries without a value and entries of barcodes that the table does not list are left out, and the entries of a pattern matrix are read as counts of 1. A table that is not UTF-8 text, a compressed file that is cut short, and an entry that names a feature outside the table in a barcode that is read always raise a `ValueError`. So does a matrix that declares entries and holds none. A table of barcodes that lists more barcodes than the matrix declares, as a header line in the table makes it do, raises a `ValueError` when every barcode is read; above a cutoff, as earlier releases did, the reader reads it with a warning, and a header line then shifts every cell ID by one. Blank lines at the end of the table are left out.

```{eval-rst}
.. autoclass:: scarf.readers.CrDirReader
    :members:
    :show-inheritance:
```

### Matrix Market (MTX) reader

`MtxReader` reads a matrix and two tables that are named, wherever they are. `CrDirReader` is a `MtxReader` that finds the three files in a directory, so the methods below are also those of `CrDirReader`.

```python
import scarf

reader = scarf.MtxReader("counts.mtx.gz", "genes.tsv", "cells.tsv")
scarf.CrToZarr(reader, zarr_loc="counts.zarr").dump()
```

```{eval-rst}
.. autoclass:: scarf.readers.MtxReader
    :members:
    :show-inheritance:
```

### H5ad (Anndata) reader
```{eval-rst}
.. autoclass:: scarf.readers.H5adReader
    :members:
```

### H5ad (Anndata) inspection

An H5AD file can hold its counts in `X`, in `raw/X` or in a layer such as `layers/counts`, beside normalized values. `inspect_h5ad` finds the matrix that holds the counts and the keys that read it, and `H5adReader.from_inspect` opens a reader on that matrix. `H5adReader("pbmc.h5ad")` reads `X`.

```python
import scarf

inspection = scarf.inspect_h5ad("pbmc.h5ad")
print(inspection.matrixKey, inspection.matrixCandidates, inspection.integerLike)
reader = scarf.H5adReader.from_inspect(inspection)
scarf.H5adToZarr(reader, zarr_loc="pbmc.zarr").dump()
```

```{eval-rst}
.. autofunction:: scarf.readers.inspect_h5ad

.. autoclass:: scarf.readers.H5adInspectResult
    :members:
```

### Loom reader
```{eval-rst}
.. autoclass:: scarf.readers.LoomReader
    :members:
```

### Seurat (RDS) reader
```{eval-rst}
.. autoclass:: scarf.readers.SeuratReader
    :members:
```

### Seurat (RDS) inspection
```{eval-rst}
.. autofunction:: scarf.readers.inspect_seurat

.. autoclass:: scarf.readers.SeuratInspectResult
    :members:
    :undoc-members:
```

### Nabo H5 reader
```{eval-rst}
.. autoclass:: scarf.readers.NaboH5Reader
    :members:
```

### CSV reader
```{eval-rst}
.. autoclass:: scarf.readers.CSVReader
    :members:
```

## Writer classes

### Cellranger to Zarr
```{eval-rst}
.. autoclass:: scarf.writers.CrToZarr
    :members:
```

### H5ad (Anndata) to Zarr
```{eval-rst}
.. autoclass:: scarf.writers.H5adToZarr
    :members:
```

### Nabo H5 to Zarr
```{eval-rst}
.. autoclass:: scarf.writers.NaboH5ToZarr
    :members:
```

### Loom to Zarr
```{eval-rst}
.. autoclass:: scarf.writers.LoomToZarr
    :members:
```

### Seurat (RDS) to Zarr
```{eval-rst}
.. autoclass:: scarf.writers.SeuratToZarr
    :members:
```

### CSV to Zarr
```{eval-rst}
.. autoclass:: scarf.writers.CSVtoZarr
    :members:
```

### Sparse matrix to Zarr
```{eval-rst}
.. autoclass:: scarf.writers.SparseToZarr
    :members:
```

### Assay merge
```{eval-rst}
.. autoclass:: scarf.merge.AssayMerge
    :members:
```

### Dataset merge
```{eval-rst}
.. autoclass:: scarf.merge.DatasetMerge
    :members:
```

### Zarr Merge
```{eval-rst}
.. autoclass:: scarf.merge.ZarrMerge
    :members:
```

### Subset Zarr
```{eval-rst}
.. autoclass:: scarf.writers.SubsetZarr
    :members:
```

## Export functions

### Assay to H5ad (Anndata)
```{eval-rst}
.. autofunction:: scarf.writers.to_h5ad
```

### Assay to Matrix Market (MTX)
```{eval-rst}
.. autofunction:: scarf.writers.to_mtx
```

## Dataset download functions
```{eval-rst}
.. autofunction:: scarf.downloader.show_available_datasets

.. autofunction:: scarf.downloader.fetch_dataset
```

## Assay melding

### GFF3 reader
```{eval-rst}
.. autoclass:: scarf.meld_assay.GffReader
    :members:
```

### Coordinate melding
```{eval-rst}
.. autofunction:: scarf.meld_assay.coordinate_melding
```
