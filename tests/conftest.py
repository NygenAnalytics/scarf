from contextlib import contextmanager

import anndata as ad
import pandas as pd
import pytest
import zarr

import scarf
from scarf.utils import logger


def pytest_report_header(config):
    return f"scarf {scarf.__version__} imported from {scarf.__file__}"


@pytest.fixture
def scarf_warnings():
    """Collects the text of every warning Scarf logs during the test."""
    messages = []
    sink = logger.add(
        lambda message: messages.append(message.record["message"]),
        level="WARNING",
        filter=lambda record: record["level"].name == "WARNING",
    )
    yield messages
    logger.remove(sink)


@pytest.fixture
def write_h5ad(tmp_path):
    """Returns a function that writes an H5AD file with anndata below `tmp_path`.

    Cells are named `cell0`, `cell1`, ... and features `gene0`, `gene1`, ...
    unless `obs` or `var` is given.
    """

    def _write(x, obs=None, var=None, obsm=None, name="input.h5ad", **write_kwargs):
        if obs is None:
            obs = pd.DataFrame(index=[f"cell{i}" for i in range(x.shape[0])])
        if var is None:
            var = pd.DataFrame(index=[f"gene{i}" for i in range(x.shape[1])])
        adata = ad.AnnData(X=x, obs=obs, var=var)
        for key, value in (obsm or {}).items():
            adata.obsm[key] = value
        path = tmp_path / name
        adata.write_h5ad(path, **write_kwargs)
        return path

    return _write


@pytest.fixture
def open_h5ad():
    """Returns a context manager that opens an H5adReader and closes its file."""

    @contextmanager
    def _open(h5ad_path, **reader_kwargs):
        reader = scarf.H5adReader(str(h5ad_path), **reader_kwargs)
        try:
            yield reader
        finally:
            reader.h5.close()

    return _open


@pytest.fixture
def import_h5ad(tmp_path, open_h5ad):
    """Returns a function that imports an H5AD file and opens the store it wrote.

    Each call writes its own store below `tmp_path`.
    """
    n_imports = 0

    def _import(
        h5ad_path, batch_size=10, chunk_size=(8, 8), assay_name=None, **reader_kwargs
    ):
        nonlocal n_imports
        n_imports += 1
        zarr_path = tmp_path / f"imported_{n_imports}.zarr"
        with open_h5ad(h5ad_path, **reader_kwargs) as reader:
            scarf.H5adToZarr(
                reader,
                zarr_loc=str(zarr_path),
                assay_name=assay_name,
                chunk_size=chunk_size,
            ).dump(batch_size=batch_size)
        return zarr.open(str(zarr_path), mode="r")

    return _import
