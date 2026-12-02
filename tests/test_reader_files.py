"""Plain and gzip-compressed files opened by their first bytes, whatever their names.

The expected text and bytes are the ones each test wrote, compressed with the
standard library where the file is gzip.
"""

import gzip
import io
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pytest

from scarf._readers._support.files import (
    GZIP_SIGNATURE,
    HDF5_SIGNATURE,
    file_signature,
    is_gzip,
    open_binary,
    open_text,
)

TABLE = "AAAC-1\tγδ T cell\nAAAG-1\tB cell\n"


def write(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


def test_a_file_is_gzip_by_its_first_bytes_and_never_by_its_name(tmp_path):
    data = TABLE.encode("utf-8")
    plain = write(tmp_path / "barcodes.tsv.gz", data)
    compressed = write(tmp_path / "barcodes.tsv", gzip.compress(data))

    assert not is_gzip(plain)
    assert is_gzip(compressed)
    assert is_gzip(str(compressed))
    for path in (plain, compressed, str(compressed)):
        with open_text(path) as handle:
            assert handle.read() == TABLE
        with open_binary(path) as handle:
            assert handle.read() == data


def test_file_signature_is_the_first_eight_bytes_or_fewer(tmp_path):
    data = TABLE.encode("utf-8")
    assert file_signature(write(tmp_path / "long.tsv", data)) == data[:8]
    assert file_signature(write(tmp_path / "short.tsv", b"ab\n")) == b"ab\n"
    assert file_signature(write(tmp_path / "empty.tsv", b"")) == b""
    assert not is_gzip(tmp_path / "empty.tsv")
    # One byte of the two that start a gzip stream is no gzip stream.
    assert not is_gzip(write(tmp_path / "one.gz", GZIP_SIGNATURE[:1]))
    assert gzip.compress(b"")[:2] == GZIP_SIGNATURE
    with h5py.File(tmp_path / "counts.h5", "w") as h5:
        h5.create_dataset("x", data=np.arange(3))
    assert file_signature(tmp_path / "counts.h5") == HDF5_SIGNATURE
    assert len(HDF5_SIGNATURE) == 8


@pytest.mark.parametrize("compress", [False, True], ids=["plain", "gzip"])
def test_text_drops_a_byte_order_mark_and_keeps_its_line_endings(tmp_path, compress):
    data = b"\xef\xbb\xbfid\tname\r\ng1\tA\rg2\tB\nlast"
    path = write(tmp_path / "features.tsv", gzip.compress(data) if compress else data)

    with open_text(path) as handle:
        lines = list(handle)
    with open_text(path) as handle:
        text = handle.read()
    with open_binary(path) as handle:
        raw = handle.read()

    assert lines == ["id\tname\r\n", "g1\tA\r", "g2\tB\n", "last"]
    assert text == "id\tname\r\ng1\tA\rg2\tB\nlast"
    # The bytes keep the mark, which only text drops.
    assert raw == data


@pytest.mark.parametrize("compress", [False, True], ids=["plain", "gzip"])
def test_text_that_is_not_utf8_raises_unless_errors_reads_it(tmp_path, compress):
    data = b"c0\nc\xe91\nc2\n"
    path = write(tmp_path / "barcodes.tsv", gzip.compress(data) if compress else data)

    with open_text(path) as handle, pytest.raises(UnicodeDecodeError):
        handle.read()
    with open_text(path, errors="surrogateescape") as handle:
        lines = list(handle)

    # Each such byte reads as a lone surrogate, which gives the byte back.
    assert lines == ["c0\n", "c\udce91\n", "c2\n"]
    assert "".join(lines).encode("utf-8", "surrogateescape") == data


@pytest.mark.parametrize("compress", [False, True], ids=["plain", "gzip"])
def test_a_stream_reads_as_a_file_does_and_closes_with_its_text(tmp_path, compress):
    data = TABLE.encode("utf-8")
    stored = gzip.compress(data) if compress else data
    path = write(tmp_path / "barcodes.tsv", stored)
    with zipfile.ZipFile(tmp_path / "sample.zip", "w") as archive:
        archive.writestr("sample/barcodes.tsv", stored)

    buffered = io.BytesIO(stored)
    # A raw file has no peek, so it is buffered before its first bytes are read.
    with (
        open(path, "rb", buffering=0) as raw,
        zipfile.ZipFile(tmp_path / "sample.zip") as archive,
        archive.open("sample/barcodes.tsv") as member,
    ):
        for stream in (buffered, raw, member):
            assert not stream.closed
            with open_text(stream) as handle:
                assert handle.read() == TABLE
            assert stream.closed

    with open_binary(io.BytesIO(stored)) as handle:
        assert handle.read() == data


def test_a_gzip_stream_closes_its_source_when_its_own_close_fails(monkeypatch):
    source = io.BytesIO(gzip.compress(b"c0\n"))
    stream = open_binary(source)

    def failing_close(self):
        raise OSError("close failed")

    with monkeypatch.context() as patch:
        patch.setattr(gzip.GzipFile, "close", failing_close)
        with pytest.raises(OSError, match="close failed"):
            stream.close()

    assert source.closed
    stream.close()
