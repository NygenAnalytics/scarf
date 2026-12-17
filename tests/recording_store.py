"""An in-memory Zarr store that records the key of every read and write."""

from zarr.core.buffer import default_buffer_prototype
from zarr.core.sync import sync
from zarr.storage import MemoryStore, WrapperStore


class RecordingStore(WrapperStore):
    """An in-memory Zarr store that records the key of every read and write.

    Zarr reads a chunk with one request for its key, so `reads` holds one key
    for each chunk read. Zarr opens a store read-only through a copy of it,
    which records into the same lists.
    """

    def __init__(self, store: MemoryStore | None = None):
        super().__init__(MemoryStore() if store is None else store)
        self.reads: list[str] = []
        self.writes: list[str] = []

    def with_read_only(self, read_only: bool = False) -> "RecordingStore":
        other = RecordingStore(self._store.with_read_only(read_only))
        other.reads, other.writes = self.reads, self.writes
        return other

    async def get(self, key, prototype, byte_range=None):
        self.reads.append(key)
        return await super().get(key, prototype, byte_range)

    async def set(self, key, value):
        self.writes.append(key)
        await super().set(key, value)

    def copy(self) -> "RecordingStore":
        """Returns a store that holds the same keys and values, with empty records."""
        return RecordingStore(MemoryStore(dict(self._store._store_dict)))

    def stored_keys(self) -> list[str]:
        """Returns every key that the store holds, without recording a read."""

        async def keys():
            return [key async for key in self._store.list()]

        return sorted(sync(keys()))

    def stored_bytes(self, key: str) -> bytes:
        """Returns the bytes stored at `key`, without recording a read."""
        return sync(self._store.get(key, default_buffer_prototype())).to_bytes()

