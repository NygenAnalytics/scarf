"""Extraction of downloaded dataset archives.

`handle_download` saves a file and, when it is a `.tar.gz` archive, extracts
it next to the file. An archive may only write below that directory. The
download is served from memory, so these tests need no network.
"""

import io
import tarfile

import pytest
import requests

from scarf.downloader import handle_download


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
    """Returns a function that makes `requests` answer every URL with the given bytes."""

    def _serve(content):
        class Response:
            headers = {"content-length": str(len(content))}

            def iter_content(self, chunk_size):
                yield content

        monkeypatch.setattr(requests, "head", lambda url, **kwargs: Response())
        monkeypatch.setattr(requests, "get", lambda url, **kwargs: Response())

    return _serve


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
