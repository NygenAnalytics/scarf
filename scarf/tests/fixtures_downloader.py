import pytest

from tests.network import skip_for_network

from . import full_path, remove


@pytest.fixture(scope="session")
def osf_datasets():
    """The listing of the datasets Scarf publishes on OSF, read once per run.

    The tests that use the listing skip when OSF cannot be reached.
    """
    import requests

    from .. import downloader

    try:
        requests.get("https://api.osf.io/v2/", timeout=30).raise_for_status()
        if downloader.osfd is None:
            downloader.osfd = downloader.OSFdownloader("zeupv")
    except requests.exceptions.RequestException as error:
        skip_for_network(error)
    return downloader.osfd


@pytest.fixture(scope="session")
def bastidas_ponce_data(osf_datasets):
    import requests

    from ..downloader import fetch_dataset

    sample = "bastidas-ponce_4K_pancreas-d15_rnaseq"
    try:
        fetch_dataset(sample, full_path(None))
    except requests.exceptions.RequestException as error:
        skip_for_network(error)
    yield full_path(sample, "data.h5ad")
    remove(full_path(sample))
