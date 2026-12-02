"""An RDS file reads by its bytes, whatever its name says.

R writes an RDS file gzip-compressed unless told otherwise, and the same
object can be stored plain or compressed with bzip2, xz or zstd, under any
file name. The reader finds the compression in the first bytes of the file,
decodes a compressed file into a scratch file that the size limit caps, and
refuses a damaged file without leaving scratch files behind.
"""

import bz2
import gzip
import hashlib
import lzma
import struct
from collections.abc import Callable
from pathlib import Path

import pytest
import zstandard

from scarf._readers._rds import (
    RdsCompression,
    RdsFormatError,
    RdsLimitError,
    RdsLimits,
    open_rds,
)


def _xdr(*values: int) -> bytes:
    return struct.pack(f">{len(values)}i", *values)


def _payload(numbers: list[int], names: list[str | None]) -> bytes:
    """Serialize ``list(numbers, names)`` as R does in its XDR format."""
    # Format version 3, written by R 4.4.0 for R 3.5.0 and later, in UTF-8.
    header = b"X\n" + _xdr(3, 0x040400, 0x030500, 5) + b"UTF-8"
    # Type 13 is an integer vector and type 16 a character vector.
    integers = _xdr(13, len(numbers), *numbers)
    strings = _xdr(16, len(names))
    for name in names:
        if name is None:
            # A missing string has length -1 and no bytes.
            strings += _xdr(9, -1)
        else:
            raw = name.encode("utf-8")
            # Type 9 is one string; flag bit 15 marks its bytes as UTF-8.
            strings += _xdr(9 | (1 << 15), len(raw)) + raw
    # Type 19 is a list, here of the two vectors.
    return header + _xdr(19, 2) + integers + strings


NUMBERS = [3, -1, 2_147_483_647, 0]
NAMES = ["AAACCTG-1", None, "gène", ""]
PAYLOAD = _payload(NUMBERS, NAMES)
# 20,000 counts take 80 kB, enough for a cut or a damaged byte to land inside
# the compressed data of every format.
MANY_NUMBERS = [(7 * index) % 1_000 for index in range(20_000)]
LONG_PAYLOAD = _payload(MANY_NUMBERS, [])

COMPRESSORS: dict[str, Callable[[bytes], bytes]] = {
    "none": lambda data: data,
    "gzip": gzip.compress,
    "bzip2": bz2.compress,
    "xz": lzma.compress,
    "zstd": zstandard.ZstdCompressor().compress,
}
COMPRESSED = ["gzip", "bzip2", "xz", "zstd"]


def _read(document) -> tuple[list[int], list[str | bytes | None]]:
    numbers, names = (node.value for node in document.root.value)
    return (
        numbers.read_block(0, len(numbers)).tolist(),
        names.read_block(0, len(names)),
    )


@pytest.mark.parametrize(
    "name", ["object.rds", "object.rds.gz", "object.zst", "object"]
)
@pytest.mark.parametrize("compression", sorted(COMPRESSORS))
def test_a_file_reads_by_its_bytes_whatever_its_name_says(
    tmp_path: Path, compression: str, name: str
) -> None:
    stored = COMPRESSORS[compression](PAYLOAD)
    path = tmp_path / name
    path.write_bytes(stored)
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    with open_rds(path, temp_dir=scratch) as document:
        assert _read(document) == (NUMBERS, NAMES)
        source = document.source
        assert source.compression is RdsCompression(compression)
        assert source.name == str(path)
        assert source.source_bytes == len(stored)
        assert source.source_sha256 == hashlib.sha256(stored).hexdigest()
        assert source.payload_bytes == len(PAYLOAD)
        assert source.payload_sha256 == hashlib.sha256(PAYLOAD).hexdigest()
        # Scratch files go to the directory the caller named. Only a
        # compressed file is decoded into one.
        scratch_files = list(scratch.iterdir())
        assert sorted(document.temp_paths) == sorted(map(str, scratch_files))
        assert all(file.name.startswith("scarf-rds-") for file in scratch_files)
        decoded = [file for file in scratch_files if "-payload-" in file.name]
        assert len(decoded) == (0 if compression == "none" else 1)
        assert source.spooled is (compression != "none")
        assert [file.read_bytes() for file in decoded] == [PAYLOAD] * len(decoded)

    assert list(scratch.iterdir()) == []
    # Windows removes a file only once every handle to it is closed.
    path.unlink()


def test_a_path_given_as_text_reads_like_a_path_object(tmp_path: Path) -> None:
    path = tmp_path / "object.rds"
    path.write_bytes(gzip.compress(PAYLOAD))

    # Without temp_dir the scratch files go to the system's temporary folder.
    with open_rds(str(path)) as document:
        scratch_files = [Path(file) for file in document.temp_paths]
        assert _read(document) == (NUMBERS, NAMES)
        assert document.source.name == str(path)
        assert scratch_files
        assert all(file.exists() for file in scratch_files)
        assert tmp_path not in {file.parent for file in scratch_files}

    assert not any(file.exists() for file in scratch_files)
    path.unlink()


@pytest.mark.parametrize("compression", COMPRESSED)
def test_a_file_compressed_in_two_parts_reads_as_one_payload(
    tmp_path: Path, compression: str
) -> None:
    # A compressed file may hold several members, streams or frames back to
    # back, and every format reads them as one payload.
    compress = COMPRESSORS[compression]
    half = len(PAYLOAD) // 2
    path = tmp_path / "object.rds"
    path.write_bytes(compress(PAYLOAD[:half]) + compress(PAYLOAD[half:]))

    with open_rds(path, temp_dir=tmp_path) as document:
        assert _read(document) == (NUMBERS, NAMES)
        assert document.source.compression is RdsCompression(compression)
        assert document.source.payload_sha256 == hashlib.sha256(PAYLOAD).hexdigest()


def test_a_streamed_zstd_file_reads_whole(tmp_path: Path) -> None:
    path = tmp_path / "object.rds"
    compressor = zstandard.ZstdCompressor(write_checksum=True)
    with (
        path.open("wb") as handle,
        compressor.stream_writer(handle, closefd=False) as writer,
    ):
        for start in range(0, len(LONG_PAYLOAD), 4_096):
            writer.write(LONG_PAYLOAD[start : start + 4_096])
    # A writer that streams does not know the size it will write, so the
    # frame header names none.
    assert zstandard.frame_content_size(path.read_bytes()) == -1

    with open_rds(path, temp_dir=tmp_path) as document:
        assert _read(document) == (MANY_NUMBERS, [])
        assert document.source.compression is RdsCompression.ZSTD
        assert document.source.payload_bytes == len(LONG_PAYLOAD)


def _refused(path: Path, scratch: Path, **options) -> Exception:
    """Open a file that must be refused, and check that nothing is left open."""
    scratch.mkdir()
    with pytest.raises((RdsFormatError, RdsLimitError)) as refused:
        open_rds(path, temp_dir=scratch, **options)
    assert list(scratch.iterdir()) == []
    # Windows removes a file only once every handle to it is closed.
    path.unlink()
    return refused.value


_CUTS: dict[str, Callable[[bytes], bytes]] = {
    "the last byte": lambda data: data[:-1],
    "the second half": lambda data: data[: len(data) // 2],
    "all but 12 bytes": lambda data: data[:12],
}


@pytest.mark.parametrize("missing", sorted(_CUTS))
@pytest.mark.parametrize("compression", ["gzip", "bzip2", "xz"])
def test_a_truncated_compressed_file_is_reported_as_an_invalid_stream(
    tmp_path: Path, compression: str, missing: str
) -> None:
    path = tmp_path / "object.rds"
    path.write_bytes(_CUTS[missing](COMPRESSORS[compression](LONG_PAYLOAD)))

    error = _refused(path, tmp_path / "scratch")

    assert type(error) is RdsFormatError
    assert str(error) == f"invalid {compression} compressed stream at $source"


@pytest.mark.parametrize("missing", sorted(_CUTS))
def test_a_truncated_zstd_file_is_refused(tmp_path: Path, missing: str) -> None:
    path = tmp_path / "object.rds"
    path.write_bytes(_CUTS[missing](COMPRESSORS["zstd"](LONG_PAYLOAD)))

    # zstandard returns what it decoded from an incomplete frame without an
    # error, so the parser reports the payload that ends early.
    error = _refused(path, tmp_path / "scratch")

    assert type(error) is RdsFormatError


@pytest.mark.parametrize("compression", COMPRESSED)
def test_a_damaged_compressed_file_is_reported_as_an_invalid_stream(
    tmp_path: Path, compression: str
) -> None:
    # A zstd frame carries a checksum only when its writer asks for one.
    compress = {
        **COMPRESSORS,
        "zstd": zstandard.ZstdCompressor(write_checksum=True).compress,
    }[compression]
    stored = bytearray(compress(LONG_PAYLOAD))
    stored[len(stored) // 2] ^= 0xFF
    path = tmp_path / "object.rds"
    path.write_bytes(stored)

    error = _refused(path, tmp_path / "scratch")

    assert type(error) is RdsFormatError
    assert str(error) == f"invalid {compression} compressed stream at $source"


@pytest.mark.parametrize("compression", COMPRESSED)
def test_the_scratch_limit_stops_a_file_that_decodes_to_far_more_than_its_size(
    tmp_path: Path, compression: str
) -> None:
    # A million zero counts take 4 MB and compress to a few kilobytes.
    payload = _payload([0] * 1_000_000, [])
    stored = COMPRESSORS[compression](payload)
    assert len(stored) * 100 < len(payload)
    path = tmp_path / "object.rds"
    path.write_bytes(stored)
    whole = tmp_path / "whole"
    whole.mkdir()

    with open_rds(path, temp_dir=whole) as document:
        numbers = document.root.value[0].value
        assert len(numbers) == 1_000_000
        assert not numbers.read_block(999_000, 1_000_000).any()
        # The whole decoded payload is in one scratch file.
        decoded = [file for file in whole.iterdir() if "-payload-" in file.name]
        assert [file.stat().st_size for file in decoded] == [len(payload)]

    limit = 256 * 1024
    error = _refused(path, tmp_path / "scratch", limits=RdsLimits(max_temp_bytes=limit))

    assert type(error) is RdsLimitError
    assert (error.limit, error.maximum, error.path) == (
        "max_temp_bytes",
        limit,
        "$source",
    )
    assert limit < error.actual <= len(payload)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"", "unknown R serialization format marker at $header (byte 0)"),
        (b"X", "unknown R serialization format marker at $header (byte 0)"),
        (b"\x1f\x8b", "invalid gzip compressed stream at $source"),
        (b"BZh9", "invalid bzip2 compressed stream at $source"),
        (b"\xfd7zXZ\x00", "invalid xz compressed stream at $source"),
    ],
    ids=["empty", "one byte", "gzip magic", "bzip2 magic", "xz magic"],
)
def test_a_file_that_ends_after_its_first_bytes_is_refused(
    tmp_path: Path, content: bytes, message: str
) -> None:
    path = tmp_path / "object.rds"
    path.write_bytes(content)

    error = _refused(path, tmp_path / "scratch")

    assert type(error) is RdsFormatError
    assert str(error) == message
