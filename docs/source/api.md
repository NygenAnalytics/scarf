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
```{eval-rst}
.. autoclass:: scarf.readers.CrDirReader
    :members:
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
```

### Nabo H5 reader
```{eval-rst}
.. autoclass:: scarf.readers.NaboH5Reader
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
