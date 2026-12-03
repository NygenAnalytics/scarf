"""Downloads of the datasets Scarf publishes on OSF.

These are the only tests that need the network. They skip when OSF cannot be
reached, and `tests/test_download_extraction.py` covers the download logic
without the network.
"""

import zarr

from . import full_path, remove


def test_osf_lists_the_datasets_the_tutorials_use(osf_datasets):
    assert len(osf_datasets.datasets) > 15
    for name in ("tenx_5K_pbmc_rnaseq", "bastidas-ponce_4K_pancreas-d15_rnaseq"):
        assert name in osf_datasets.datasets


def test_downloaded_h5ad_file_is_read_and_imported(bastidas_ponce_data):
    from ..readers import H5adReader
    from ..writers import H5adToZarr

    reader = H5adReader(bastidas_ponce_data)
    store = full_path("bastidas.zarr")
    try:
        assert reader.nCells == 3696 == len(reader.cell_ids())
        assert reader.nFeatures == 27998 == len(reader.feat_names())
        H5adToZarr(reader, zarr_loc=store).dump()
        assert zarr.open(store, mode="r")["RNA/counts"].shape == (3696, 27998)
    finally:
        reader.h5.close()
        remove(store)
