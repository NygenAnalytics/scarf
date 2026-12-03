"""Downloads of dataset files and extraction of dataset archives.

`fetch_dataset` asks the OSF listing for the files of a dataset and downloads
them, or only the dataset's Zarr archive. `handle_download` saves a file and,
when it is a `.tar.gz` archive, extracts it next to the file. An archive may
only write below that directory. The listing is a stand-in and the downloads
are served from memory, so these tests need no network.
"""

import io
import tarfile

import pytest
import requests

from scarf import downloader
from scarf.downloader import fetch_dataset, handle_download


def make_archive(members):
    """Returns the bytes of a `.tar.gz` archive that holds `members`, a name to bytes mapping."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, content in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


@pytest.fixture
def serve(monkeypatch):
    """Returns a function that makes `requests` answer from memory.

    It takes the bytes to answer every URL with, or a mapping of each URL to
    its bytes, and returns the list that collects the URLs that are fetched.
    """

    def _serve(content):
        fetched = []

        class Response:
            def __init__(self, url):
                self.body = content[url] if isinstance(content, dict) else content
                self.headers = {"content-length": str(len(self.body))}

            def iter_content(self, chunk_size):
                yield self.body

        def get(url, **kwargs):
            fetched.append(url)
            return Response(url)

        monkeypatch.setattr(requests, "head", lambda url, **kwargs: Response(url))
        monkeypatch.setattr(requests, "get", get)
        return fetched

    return _serve


class Listing:
    """Stands in for the OSF listing with the files of one dataset and their URLs."""

    def __init__(self, files):
        self.files = files

    def get_dataset_file_ids(self, dataset_name):
        return self.files


@pytest.fixture
def toy_dataset(monkeypatch, serve):
    """A listed dataset of two files and a Zarr archive; returns the fetched URLs."""
    urls = {
        "data.h5": "https://example.invalid/h5",
        "barcodes.csv": "https://example.invalid/csv",
        "data.zarr.tar.gz": "https://example.invalid/zarr",
    }
    monkeypatch.setattr(downloader, "osfd", Listing(urls))
    return serve(
        {
            urls["data.h5"]: b"counts",
            urls["barcodes.csv"]: b"cell1,cell2",
            urls["data.zarr.tar.gz"]: make_archive({"data.zarr/.zgroup": b"{}"}),
        }
    )


def test_fetch_dataset_downloads_every_file_but_the_zarr_archive(tmp_path, toy_dataset):
    fetch_dataset("toy", save_path=str(tmp_path))
    folder = tmp_path / "toy"
    assert sorted(path.name for path in folder.iterdir()) == ["barcodes.csv", "data.h5"]
    assert (folder / "data.h5").read_bytes() == b"counts"
    assert (folder / "barcodes.csv").read_bytes() == b"cell1,cell2"
    assert sorted(toy_dataset) == [
        "https://example.invalid/csv",
        "https://example.invalid/h5",
    ]


def test_fetch_dataset_as_zarr_downloads_and_extracts_only_the_archive(
    tmp_path, toy_dataset
):
    fetch_dataset("toy", save_path=str(tmp_path), as_zarr=True)
    folder = tmp_path / "toy"
    assert sorted(path.name for path in folder.iterdir()) == [
        "data.zarr",
        "data.zarr.tar.gz",
    ]
    assert (folder / "data.zarr" / ".zgroup").read_bytes() == b"{}"
    assert toy_dataset == ["https://example.invalid/zarr"]


def test_archive_is_extracted_next_to_the_download(tmp_path, serve):
    serve(make_archive({"data.zarr/.zgroup": b"{}", "data.zarr/counts/0": b"abc"}))
    target = tmp_path / "dataset" / "data.zarr.tar.gz"
    target.parent.mkdir()
    handle_download("https://example.invalid/archive", str(target))
    assert (target.parent / "data.zarr" / ".zgroup").read_bytes() == b"{}"
    assert (target.parent / "data.zarr" / "counts" / "0").read_bytes() == b"abc"


def test_archive_cannot_write_outside_its_directory(tmp_path, serve):
    serve(make_archive({"../escaped.txt": b"outside"}))
    target = tmp_path / "dataset" / "data.tar.gz"
    target.parent.mkdir()
    with pytest.raises(tarfile.OutsideDestinationError):
        handle_download("https://example.invalid/archive", str(target))
    assert not (tmp_path / "escaped.txt").exists()


def test_file_that_is_not_an_archive_is_saved_as_it_is(tmp_path, serve):
    serve(b"plain content")
    target = tmp_path / "data.h5"
    handle_download("https://example.invalid/file", str(target))
    assert target.read_bytes() == b"plain content"
    assert [path.name for path in tmp_path.iterdir()] == ["data.h5"]
