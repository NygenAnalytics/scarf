import bz2
import gzip
import hashlib
import io
import lzma
import os
import pathlib
import shutil
import tempfile
import threading
import weakref
from dataclasses import dataclass
from typing import Any, Protocol, TypeGuard, cast

from ._types import (
    RdsClosedError,
    RdsCompression,
    RdsFormatError,
    RdsLimitError,
    RdsLimits,
    RdsSourceMetadata,
)


class BinaryStream(Protocol):
    def read(self, size: int = -1) -> bytes: ...

    def seek(self, offset: int, whence: int = 0) -> int: ...

    def tell(self) -> int: ...

    def close(self) -> None: ...


class ReadableStream(Protocol):
    def read(self, size: int = -1) -> bytes: ...


# The bytes-like types that Python 3.11 can name. ``_exports_buffer`` finds
# the others, such as arrays.
Buffer = bytes | bytearray | memoryview
RdsInput = str | os.PathLike[str] | BinaryStream | Buffer


class RandomAccessStorage:
    """Synchronized random access to one binary backing stream."""

    def __init__(
        self,
        file: BinaryStream,
        *,
        name: str,
        close_file: bool,
        restore_position: int | None = None,
    ) -> None:
        self._file = file
        self.name = name
        self._close_file = close_file
        self._restore_position = restore_position
        self._closed = False
        self._lock = threading.RLock()

    @property
    def closed(self) -> bool:
        return self._closed

    def tell(self) -> int:
        with self._lock:
            self._ensure_open()
            return self._file.tell()

    def seek(self, offset: int, whence: int = 0) -> int:
        with self._lock:
            self._ensure_open()
            return self._file.seek(offset, whence)

    def read_at(self, offset: int, size: int, *, path: str = "$") -> bytes:
        if offset < 0 or size < 0:
            raise ValueError("offset and size must be nonnegative")
        with self._lock:
            self._ensure_open(path)
            current = self._file.tell()
            try:
                self._file.seek(offset)
                data = self._file.read(size)
            finally:
                self._file.seek(current)
        if len(data) != size:
            raise RdsFormatError(
                f"unexpected end of stream while reading {size} bytes",
                path=path,
                offset=offset,
            )
        return data

    def size(self) -> int:
        with self._lock:
            self._ensure_open()
            current = self._file.tell()
            try:
                return self._file.seek(0, os.SEEK_END)
            finally:
                self._file.seek(current)

    def flush(self) -> None:
        with self._lock:
            self._ensure_open()
            flush = getattr(self._file, "flush", None)
            if flush is not None:
                flush()

    def _append_unchecked(self, data: bytes) -> int:
        with self._lock:
            self._ensure_open()
            offset = self._file.seek(0, os.SEEK_END)
            written = self._file.write(data)  # type: ignore[attr-defined]
            if written is not None and written != len(data):
                raise OSError("short temporary-file write")
            return offset

    def _ensure_open(self, path: str = "$") -> None:
        if self._closed:
            raise RdsClosedError("RDS document is closed", path=path)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._restore_position is not None:
                try:
                    self._file.seek(self._restore_position)
                except (OSError, ValueError):
                    pass
            if self._close_file:
                self._file.close()


def _remove_temp_files(
    storages: list[RandomAccessStorage], paths: list[pathlib.Path]
) -> None:
    """Remove the temporary files of a manager that was never closed.

    POSIX systems remove files that are still open, but Windows does not, so
    only when a removal fails are the files closed, as ``close`` closes them,
    and the removal tried again.
    """
    try:
        for path in paths:
            path.unlink(missing_ok=True)
    except OSError:
        for storage in storages:
            storage.close()
        for path in paths:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass


class TempManager:
    """Own capped temporary files for one document.

    The files are removed by ``close``, or, when the manager is never
    closed, once it is garbage collected or the interpreter exits.
    """

    def __init__(
        self,
        limits: RdsLimits,
        *,
        temp_dir: str | os.PathLike[str] | None,
    ) -> None:
        self._maximum = limits.max_temp_bytes
        self._used = 0
        self._temp_dir = None if temp_dir is None else os.fspath(temp_dir)
        self._storages: list[RandomAccessStorage] = []
        self._paths: list[pathlib.Path] = []
        self._shared: dict[str, RandomAccessStorage] = {}
        self._closed = False
        self._lock = threading.RLock()
        # The finalizer holds the lists of files, never the manager, which
        # adds each file that it creates to them.
        self._finalizer = weakref.finalize(
            self, _remove_temp_files, self._storages, self._paths
        )

    @property
    def paths(self) -> tuple[pathlib.Path, ...]:
        return tuple(self._paths)

    def create(self, label: str) -> RandomAccessStorage:
        with self._lock:
            if self._closed:
                raise RdsClosedError("RDS document is closed", path="$temp")
            file = tempfile.NamedTemporaryFile(
                mode="w+b",
                prefix=f"scarf-rds-{label}-",
                suffix=".tmp",
                dir=self._temp_dir,
                delete=False,
            )
            path = pathlib.Path(file.name)
            storage = RandomAccessStorage(
                file,
                name=str(path),
                close_file=True,
            )
            self._paths.append(path)
            self._storages.append(storage)
            return storage

    def shared(self, label: str) -> RandomAccessStorage:
        """Return one append-only temporary storage per label."""
        with self._lock:
            storage = self._shared.get(label)
            if storage is not None:
                return storage
            storage = self.create(label)
            self._shared[label] = storage
            return storage

    def append(self, storage: RandomAccessStorage, data: bytes, *, path: str) -> int:
        with self._lock:
            actual = self._used + len(data)
            if actual > self._maximum:
                raise RdsLimitError(
                    "max_temp_bytes",
                    actual,
                    self._maximum,
                    path=path,
                )
            try:
                free_bytes = shutil.disk_usage(pathlib.Path(storage.name).parent).free
            except OSError as error:
                raise OSError(
                    f"Cannot inspect free scratch space for {storage.name}"
                ) from error
            if len(data) > free_bytes:
                raise RdsLimitError(
                    "scratch_free_bytes",
                    len(data),
                    free_bytes,
                    path=path,
                )
            offset = storage._append_unchecked(data)
            self._used = actual
            return offset

    def flush(self) -> None:
        for storage in self._storages:
            if not storage.closed:
                storage.flush()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._finalizer.detach()
            for storage in reversed(self._storages):
                storage.close()
            for path in reversed(self._paths):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass


class BufferedTempWriter:
    """Chunk small records into bounded temporary-file writes."""

    def __init__(
        self,
        manager: TempManager,
        storage: RandomAccessStorage,
        *,
        chunk_bytes: int = 256 * 1024,
    ) -> None:
        self._manager = manager
        self.storage = storage
        self._chunk_bytes = chunk_bytes
        self._buffer = bytearray()
        self._base = storage.size()
        self._committed = 0

    @property
    def position(self) -> int:
        return self._base + self._committed + len(self._buffer)

    def write(self, data: bytes, *, path: str) -> int:
        offset = self.position
        self._buffer.extend(data)
        if len(self._buffer) >= self._chunk_bytes:
            self.flush(path=path)
        return offset

    def flush(self, *, path: str) -> None:
        if not self._buffer:
            return
        data = bytes(self._buffer)
        actual = self._manager.append(self.storage, data, path=path)
        expected = self._base + self._committed
        if actual != expected:
            raise RuntimeError("temporary writer was interleaved")
        self._committed += len(data)
        self._buffer.clear()


@dataclass(slots=True)
class PreparedPayload:
    storage: RandomAccessStorage
    metadata: RdsSourceMetadata
    temp_manager: TempManager
    direct_storage: RandomAccessStorage | None


@dataclass(slots=True)
class _OpenedInput:
    file: BinaryStream
    name: str
    size: int | None
    initial_position: int
    owned: bool


# R writes xz payloads with a 64 MiB dictionary; a crafted header must not be
# able to make the decoder reserve more memory than this.
_XZ_MEMORY_LIMIT = 256 * 1024**2
_DECODER_READ_BYTES = 64 * 1024

_COMPRESSION_MAGIC: tuple[tuple[bytes, RdsCompression], ...] = (
    (b"\x1f\x8b", RdsCompression.GZIP),
    (b"BZh", RdsCompression.BZIP2),
    (b"\xfd7zXZ\x00", RdsCompression.XZ),
    (b"\x28\xb5\x2f\xfd", RdsCompression.ZSTD),
)


def _exports_buffer(source: object) -> TypeGuard[Buffer]:
    """Tell whether ``memoryview`` can read the bytes of ``source``.

    Arrays and memory maps export a buffer as bytes do. Python 3.12 answers
    this with ``collections.abc.Buffer``, which Python 3.11 lacks.
    """
    try:
        memoryview(cast(Any, source)).release()
    except TypeError:
        return False
    return True


def _open_input(source: RdsInput) -> _OpenedInput:
    if isinstance(source, (str, os.PathLike)):
        path = pathlib.Path(source)
        path_file = path.open("rb")
        return _OpenedInput(
            file=path_file,
            name=str(path),
            size=path.stat().st_size,
            initial_position=0,
            owned=True,
        )
    if isinstance(source, Buffer) or _exports_buffer(source):
        data = bytes(source)
        bytes_file = io.BytesIO(data)
        return _OpenedInput(
            file=bytes_file,
            name="<bytes>",
            size=len(data),
            initial_position=0,
            owned=True,
        )
    try:
        initial = source.tell()
        end = source.seek(0, os.SEEK_END)
        source.seek(initial)
    except (AttributeError, OSError, ValueError) as error:
        raise TypeError("RDS input stream must be seekable") from error
    return _OpenedInput(
        file=source,
        name=str(getattr(source, "name", "<stream>")),
        size=end,
        initial_position=initial,
        owned=False,
    )


def _detect_compression(prefix: bytes) -> RdsCompression:
    for magic, compression in _COMPRESSION_MAGIC:
        if prefix.startswith(magic):
            return compression
    return RdsCompression.NONE


def _sha256_range(file: BinaryStream, start: int, stop: int) -> str:
    digest = hashlib.sha256()
    file.seek(start)
    remaining = stop - start
    while remaining:
        chunk = file.read(min(1024 * 1024, remaining))
        if not chunk:
            raise OSError("Input stream ended while computing its digest")
        digest.update(chunk)
        remaining -= len(chunk)
    file.seek(start)
    return digest.hexdigest()


class _HashingReader:
    """Read at most ``limit`` bytes of a stream and hash each byte read.

    A decoder reads its compressed input through this reader, so the input is
    read once for both the digest and the payload.
    """

    def __init__(self, file: BinaryStream, limit: int) -> None:
        self._file = file
        self._remaining = limit
        self.digest = hashlib.sha256()
        self.error: Exception | None = None

    def read(self, size: int = -1) -> bytes:
        if size < 0 or size > self._remaining:
            size = self._remaining
        try:
            data = self._file.read(size)
        except Exception as error:
            # A failed read of the input is not corrupt input; the caller
            # raises it unchanged.
            self.error = error
            raise
        self.digest.update(data)
        self._remaining -= len(data)
        return data

    def finish(self) -> str:
        """Hash the bytes that the decoder left unread and return the digest."""
        while self._remaining:
            if not self.read(1024 * 1024):
                raise OSError("Input stream ended while computing its digest")
        return self.digest.hexdigest()


class _XzReader(io.RawIOBase):
    """Decode xz streams with a bounded decoder memory limit."""

    def __init__(self, source: ReadableStream) -> None:
        self._source = source
        self._decoder = lzma.LZMADecompressor(memlimit=_XZ_MEMORY_LIMIT)
        self._finished = False

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        view = memoryview(buffer).cast("B")
        while not self._finished:
            if self._decoder.eof:
                # xz stream padding is null bytes between or after streams.
                data = self._decoder.unused_data.lstrip(b"\x00")
                while not data:
                    data = self._source.read(_DECODER_READ_BYTES)
                    if not data:
                        break
                    data = data.lstrip(b"\x00")
                if not data:
                    self._finished = True
                    break
                # Concatenated streams continue; other trailing bytes end the input.
                self._decoder = lzma.LZMADecompressor(memlimit=_XZ_MEMORY_LIMIT)
                try:
                    output = self._decoder.decompress(data, len(view))
                except lzma.LZMAError:
                    self._finished = True
                    break
            elif self._decoder.needs_input:
                data = self._source.read(_DECODER_READ_BYTES)
                if not data:
                    raise EOFError("xz stream ended before its end marker")
                output = self._decoder.decompress(data, len(view))
            else:
                output = self._decoder.decompress(b"", len(view))
            if output:
                view[: len(output)] = output
                return len(output)
        return 0


def _decompressor(
    compression: RdsCompression,
    source: ReadableStream,
) -> BinaryStream:
    if compression is RdsCompression.GZIP:
        return cast(BinaryStream, gzip.GzipFile(fileobj=cast(Any, source), mode="rb"))
    if compression is RdsCompression.BZIP2:
        return cast(BinaryStream, bz2.BZ2File(cast(Any, source), mode="rb"))
    if compression is RdsCompression.XZ:
        return cast(BinaryStream, io.BufferedReader(_XzReader(source)))
    import zstandard

    return cast(
        BinaryStream,
        zstandard.ZstdDecompressor().stream_reader(
            cast(Any, source),
            read_across_frames=True,
            closefd=False,
        ),
    )


def prepare_payload(
    source: RdsInput,
    limits: RdsLimits,
    *,
    temp_dir: str | os.PathLike[str] | None,
) -> PreparedPayload:
    """Open an input and spool compressed payloads within the temp cap."""
    manager = TempManager(limits, temp_dir=temp_dir)
    opened = _open_input(source)
    direct: RandomAccessStorage | None = None
    try:
        if opened.size is None:
            raise AssertionError("seekable input size was not recorded")
        source_bytes = opened.size - opened.initial_position
        opened.file.seek(opened.initial_position)
        prefix = opened.file.read(8)
        opened.file.seek(opened.initial_position)
        compression = _detect_compression(prefix)
        if compression is RdsCompression.NONE:
            source_sha256 = _sha256_range(
                opened.file,
                opened.initial_position,
                opened.size,
            )
            direct = RandomAccessStorage(
                opened.file,
                name=opened.name,
                close_file=opened.owned,
                restore_position=None if opened.owned else opened.initial_position,
            )
            payload_bytes = (
                direct.size() - opened.initial_position
                if opened.size is None
                else opened.size - opened.initial_position
            )
            return PreparedPayload(
                storage=direct,
                metadata=RdsSourceMetadata(
                    name=opened.name,
                    compression=compression,
                    source_bytes=source_bytes,
                    payload_bytes=payload_bytes,
                    source_sha256=source_sha256,
                    payload_sha256=source_sha256,
                    spooled=False,
                ),
                temp_manager=manager,
                direct_storage=direct,
            )

        spool = manager.create("payload")
        hashed_input = _HashingReader(opened.file, source_bytes)
        reader = _decompressor(compression, hashed_input)
        payload_bytes = 0
        payload_digest = hashlib.sha256()
        try:
            while True:
                # Only the decoder judges the input. A failed read of the
                # input and spooling errors, such as a temp cap, missing
                # scratch space, or a full disk, keep their own type instead
                # of reading as corrupt input.
                try:
                    chunk = reader.read(1024 * 1024)
                except Exception as error:
                    if hashed_input.error is not None:
                        raise hashed_input.error
                    raise RdsFormatError(
                        f"invalid {compression.value} compressed stream",
                        path="$source",
                    ) from error
                if not chunk:
                    break
                manager.append(spool, chunk, path="$source")
                payload_bytes += len(chunk)
                payload_digest.update(chunk)
        finally:
            reader.close()
        source_sha256 = hashed_input.finish()
        spool.flush()
        spool.seek(0)
        if opened.owned:
            opened.file.close()
        else:
            opened.file.seek(opened.initial_position)
        return PreparedPayload(
            storage=spool,
            metadata=RdsSourceMetadata(
                name=opened.name,
                compression=compression,
                source_bytes=source_bytes,
                payload_bytes=payload_bytes,
                source_sha256=source_sha256,
                payload_sha256=payload_digest.hexdigest(),
                spooled=True,
            ),
            temp_manager=manager,
            direct_storage=None,
        )
    except BaseException:
        if direct is not None:
            direct.close()
        elif opened.owned:
            opened.file.close()
        else:
            try:
                opened.file.seek(opened.initial_position)
            except (OSError, ValueError):
                pass
        manager.close()
        raise
