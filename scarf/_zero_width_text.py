"""Repair of text columns that Scarf 0.32.5 or older stored with zero width.

Those releases stored a text column whose values were all empty strings as an
array of dtype `<U0`. Zarr 3 cannot read that metadata, and no group that
holds such an array can be listed. The repair writes the column as Zarr 2
would have stored those values: dtype `<U1` and fill value `""`, with no
chunks, so that every value reads as an empty string.
"""

import json
import re

import zarr
from zarr.core.buffer import default_buffer_prototype
from zarr.core.sync import sync

from .utils import logger

# The dtype of text of zero width, in any byte order.
ZERO_WIDTH_TEXT = re.compile(r"[<>|=]?U0")


def repair_zero_width_text(group: zarr.Group) -> list[str]:
    """Repairs the zero-width text arrays among the members of `group`.

    Each member's `.zarray` is read as it is stored, since Zarr 3 cannot parse
    the ones to repair. An array whose dtype is text of zero width has its
    `.zarray` rewritten with dtype `<U1` and fill value `""`, the other fields
    kept, and its chunks removed. Nothing else is read or written.

    Args:
        group: A group that Zarr 3 failed to list.

    Returns:
        The names of the repaired arrays, which is empty when no member has
        text of zero width.

    Raises:
        ValueError: When `group` holds such arrays and was opened read-only.
    """
    store, prefix = group.store, f"{group.path}/" if group.path else ""

    async def zero_width_members() -> list[tuple[str, dict]]:
        found = []
        async for name in store.list_dir(group.path):
            raw = await store.get(f"{prefix}{name}/.zarray", default_buffer_prototype())
            if raw is None:
                continue
            try:
                metadata = json.loads(raw.to_bytes())
            except ValueError:
                # Not the metadata to repair; the caller raises Zarr's own error.
                continue
            if isinstance(metadata, dict) and ZERO_WIDTH_TEXT.fullmatch(
                str(metadata.get("dtype"))
            ):
                found.append((name, metadata))
        return found

    found = sync(zero_width_members())
    names = sorted(name for name, _ in found)
    if names and group.read_only:
        raise ValueError(
            f"The text columns {', '.join(names)} of {group.store}/{group.path} were "
            "stored with zero width by Scarf 0.32.5 or older, which Zarr 3 cannot "
            "read. Open the store once with mode 'r+' to repair them."
        )

    async def rewrite(name: str, metadata: dict) -> None:
        array = f"{prefix}{name}/"
        # The dtype ends in the width, 0.
        metadata["dtype"] = metadata["dtype"][:-1] + "1"
        metadata["fill_value"] = ""
        text = json.dumps(metadata, indent=4, sort_keys=True).encode()
        await store.set(
            f"{array}.zarray", default_buffer_prototype().buffer.from_bytes(text)
        )
        chunks = [
            key
            async for key in store.list_prefix(array)
            if key not in (f"{array}.zarray", f"{array}.zattrs")
        ]
        for key in chunks:
            await store.delete(key)

    for name, metadata in found:
        sync(rewrite(name, metadata))
    if names:
        logger.warning(
            f"Repaired the text columns {', '.join(names)} of {group.path or 'the root group'}: "
            "Scarf 0.32.5 or older stored them with zero width, which Zarr 3 cannot "
            "read. They hold empty strings, as before."
        )
    return names
