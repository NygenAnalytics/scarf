"""Utility methods.

- Methods:
    - clean_array: returns input array with nan and infinite values removed
    - controlled_compute: performs computation with Dask
    - rescale_array: performs edge trimming on values of the input vector
    - show_progress: performs computation with Dask and shows progress bar
    - rolling_window: applies rolling window mean over a vector
"""

import asyncio
import os
import sys
import threading
from contextlib import AbstractContextManager
from functools import partial
from typing import Any, List, Literal, Optional, TypeAlias, cast

import numpy as np
import zarr
import zarr.errors
from dask.array.core import Array
from fsspec.implementations.asyn_wrapper import AsyncFileSystemWrapper
from fsspec.implementations.cached import CachingFileSystem, SimpleCacheFileSystem
from fsspec.implementations.local import LocalFileSystem
from fsspec.mapping import FSMap
from loguru import logger as _loguru_logger
from loguru._defaults import LOGURU_AUTOINIT
from numba import jit
from tqdm.dask import TqdmCallback
from zarr.abc.store import Store
from zarr.core.sync import sync
from zarr.storage import FsspecStore, LocalStore, ZipStore

__all__ = [
    "logger",
    "tqdmbar",
    "tqdm_params",
    "set_verbosity",
    "get_log_level",
    "rescale_array",
    "clean_array",
    "load_zarr",
    "permute_into_chunks",
    "show_dask_progress",
    "controlled_compute",
    "rolling_window",
]

# The record extra that names the library that logged a record. CyteArc marks
# its records the same way, so each library's handler shows only its own
# records, and loguru's default handler shows neither.
_LIBRARY_KEY = "emitting_library"

logger = _loguru_logger.bind(**{_LIBRARY_KEY: "scarf"})
"""Loguru's logger, marking each record that Scarf logs through it."""

_LOG_FORMAT = "<level>{level}</level>: {message}"
_handler_id: int | None = None
_log_level = "INFO"


def _scarf_record(record: Any) -> bool:
    """Returns whether Scarf logged `record`, the only records its handler shows."""
    return record["extra"].get(_LIBRARY_KEY) == "scarf"


def _unmarked_record(record: Any, own_filter: Any) -> bool:
    """Returns whether no library marked `record` as its own and `own_filter` passes it."""
    return _LIBRARY_KEY not in record["extra"] and (
        own_filter is None or own_filter(record)
    )


def _print_on_stdout(message: str) -> None:
    """Writes to the `sys.stdout` of the moment, which a notebook cell can redirect."""
    if sys.stdout is not None:
        sys.stdout.write(message)
        # Some replacements of sys.stdout can only write, and loguru's own sinks allow for them too
        if callable(getattr(sys.stdout, "flush", None)):
            sys.stdout.flush()


def _install_handler(level: str, sink: Any) -> None:
    global _handler_id, _log_level
    if _handler_id is not None:
        try:
            logger.remove(_handler_id)
        except ValueError:
            # An application removed it, with all other handlers.
            pass
    _handler_id = logger.add(
        sink, colorize=True, format=_LOG_FORMAT, level=level, filter=_scarf_record
    )
    _log_level = level


def _leave_library_records_out_of_loguru_default() -> None:
    """Filters the records of libraries out of loguru's default handler.

    Loguru adds handler 0 when it is imported, which prints every record on
    stderr. Scarf prints its own records on stdout, so they would appear
    twice. The filter is added to the handler in place, beside the one that it
    has from `LOGURU_FILTER`, so that `logger.remove(0)` still removes it. An
    application that removed it manages its own handlers. With
    `LOGURU_AUTOINIT` off, or without a stderr, loguru adds no handler, and
    handler 0 is the first one of the application, which is not touched.
    """
    default = _loguru_logger._core.handlers.get(0)  # type: ignore
    if default is None or not LOGURU_AUTOINIT or sys.__stderr__ is None:
        return
    default._filter = partial(_unmarked_record, own_filter=default._filter)


_leave_library_records_out_of_loguru_default()
_install_handler(_log_level, _print_on_stdout)

tqdm_params = {
    "bar_format": "{desc}: {percentage:3.0f}%| {bar} {n_fmt}/{total_fmt} [{elapsed}]",
    "ncols": 500,
    "colour": "#34abeb",
}

ZARRLOC: TypeAlias = str | os.PathLike | Store


def get_log_level() -> int:
    """Returns the number of the lowest level that Scarf's handler shows."""
    return logger.level(_log_level).no


def is_notebook() -> bool:
    try:
        shell = get_ipython().__class__.__name__  # type: ignore
        if shell == "ZMQInteractiveShell":
            return True
        elif shell == "TerminalInteractiveShell":
            return False
        else:
            return False
    except NameError:
        return False


def tqdmbar(*args, **kwargs):
    params = dict(tqdm_params)
    for i in kwargs:
        if i in params:
            del params[i]
    if "disable" not in kwargs and "disable" not in params:
        if get_log_level() <= 20:
            params["disable"] = False
        else:
            params["disable"] = True
    if is_notebook():
        from tqdm import tqdm_notebook

        return tqdm_notebook(*args, **kwargs, **params)
    else:
        from tqdm.auto import tqdm

        return tqdm(*args, **kwargs, **params)


def set_verbosity(level: Optional[str] = None, filepath: Optional[str] = None):
    """Set verbosity level of Scarf's output. Setting value of level='CRITICAL'
    should silence Scarf's logs. Progress bars are automatically disabled for
    levels above 'INFO'. The handlers of other libraries are not touched.

    Args:
        level: A valid level name. Run without any parameter to see available options
        filepath: The output file path. Scarf's logs will be saved to this file. If no file path
                  is provided then they are printed on standard output.

    Returns:
    """
    # noinspection PyUnresolvedReferences
    available_levels = logger._core.levels.keys()  # type: ignore

    if level is None or level not in available_levels:
        raise ValueError(
            f"Please provide a value for level: {', '.join(available_levels)}"
        )
    _install_handler(level, _print_on_stdout if filepath is None else filepath)


def cytearc_output(quiet: bool = False) -> AbstractContextManager[None]:
    """Shows the messages and progress bars of CyteArc as Scarf's own.

    Wrap each call into CyteArc with it. `set_verbosity` then decides about
    them too: their level, the file they go to, and whether bars are shown.

    Args:
        quiet: Whether nothing is shown, for a call that repeats the messages
            of an earlier one.
    """
    from cytearc.utils import host_output

    if quiet:
        # No handler shows the messages of a library with this name
        return host_output("nobody", progress=False)
    return host_output("scarf", progress=get_log_level() <= 20)


def rescale_array(a: np.ndarray, frac: float = 0.9) -> np.ndarray:
    """Performs edge trimming on values of the input vector.

    Performs edge trimming on values of the input vector and constraints them between within frac and 1-frac density of
    normal distribution created with the sample mean and std. dev. of a.

    Args:
        a: numeric vector
        frac: Value between 0 and 1.

    Return:
        The input array, edge trimmed and constrained.
    """
    from scipy.stats import norm

    loc = (np.median(a) + np.median(a[::-1])) / 2
    dist = norm(loc, np.std(a))
    minv, maxv = dist.ppf(1 - frac), dist.ppf(frac)
    a[a < minv] = minv
    a[a > maxv] = maxv
    return a


def clean_array(x, fill_val: int = 0):
    """Returns input array with nan and infinite values removed.

    Args:
        x (np.ndarray): input array
        fill_val: value to fill zero values with (default: 0)
    """
    x = np.nan_to_num(x, copy=True)
    x[(x == np.inf) | (x == -np.inf)] = 0
    x[x == 0] = fill_val
    return x


type ZarrMode = Literal["r", "r+", "a", "w", "w-"]
ZARR_MODES = ("r", "r+", "a", "w", "w-")


class _LocalFolder(LocalStore):
    """A local folder that is written without hard links.

    Zarr's class puts the metadata of parent groups in place with a hard link.
    Drives without them, such as exFAT disks and many network and cloud mounts,
    refuse that when the array to replace is already deleted. The method of the
    base class looks for the file and then writes it, as Zarr 2 did.
    """

    set_if_not_exists = Store.set_if_not_exists

    async def exists(self, key: str) -> bool:
        # Zarr's class asks another thread, which takes longer than the look
        # itself, and a new array takes twelve of them.
        return (self.root / key).is_file()


class _FsspecFolder(FsspecStore):
    """A place that fsspec reaches, whose folders are made when a file needs them.

    Zarr's class leaves that to the file system, and SFTP, for example, refuses
    a file whose folder does not exist. Zarr 2 made the folders too.
    """

    async def set(self, key, value, byte_range=None):
        try:
            await super().set(key, value, byte_range)
        except FileNotFoundError:
            path = f"{self.path.rstrip('/')}/{key}"
            await self.fs._makedirs(path.rsplit("/", 1)[0], exist_ok=True)
            await super().set(key, value, byte_range)


def local_path(zarr_loc: ZARRLOC) -> str | None:
    """Returns the absolute path of `zarr_loc`, or None when it is not on the local file system.

    Text without "://" is a path as it stands, so `#`, `?` and `%` are
    characters of a name. The path is absolute, so a store stays where it was
    opened when the working directory changes.
    """
    if type(zarr_loc) is LocalStore or (
        isinstance(zarr_loc, FSMap) and isinstance(zarr_loc.fs, LocalFileSystem)
    ):
        path = zarr_loc.root
    elif isinstance(zarr_loc, (str, os.PathLike)):
        path = os.fspath(zarr_loc)
        if path == "":
            raise ValueError("The location of a Zarr store must not be empty text")
        if path.startswith(("file://", "local://")):
            path = LocalFileSystem._strip_protocol(path)
        elif "://" in path:
            return None
    else:
        return None
    return os.path.abspath(path)


def _store_at(zarr_loc: ZARRLOC, mode: str) -> Any:
    """Returns the store at `zarr_loc`, to be opened with `mode`."""
    path = local_path(zarr_loc)
    if path is None:
        store: Any = zarr_loc
        if isinstance(zarr_loc, str):
            store = _FsspecFolder.from_url(zarr_loc)
        elif isinstance(zarr_loc, FSMap):
            store = _FsspecFolder.from_mapper(zarr_loc)
        files = getattr(store, "fs", None)
        # Zarr wraps file systems that are not asynchronous
        cache = getattr(files, "sync_fs", files)
        if not isinstance(cache, CachingFileSystem):
            return store
        if mode != "r":
            raise ValueError(
                f"{location_name(zarr_loc)} is read through a cache, which keeps files that were replaced or deleted since. "
                f"Open it with mode 'r', or use the address without the cache to change the store."
            )
        # A cache of S3 says that it is asynchronous, as S3 is, so Zarr does not
        # wrap it. It reads S3 on the event loop of fsspec, though, not on Zarr's.
        # The caches other than `simplecache` list their files in a record that
        # threads would change at the same time, so they read one file at a time.
        one_file = (
            None if isinstance(cache, SimpleCacheFileSystem) else asyncio.Semaphore(1)
        )
        return FsspecStore(
            AsyncFileSystemWrapper(cache, asynchronous=True, semaphore=one_file),
            read_only=True,
            path=store.path,
        )
    if path.endswith(".zip"):
        if mode not in ("r", "w"):
            raise ValueError(
                f"{path} is a zipped store, which can be read with mode 'r' or written "
                f"anew with mode 'w', not opened with mode {mode!r}. Unpack it to change it."
            )
        return ZipStore(path, mode=cast(Literal["r", "w"], mode))
    # Zarr would make the folder before it looks for the group.
    if mode in ("r", "r+") and not os.path.isdir(path):
        raise FileNotFoundError(path)
    read_only = isinstance(zarr_loc, LocalStore) and zarr_loc.read_only
    return _LocalFolder(path, read_only=read_only)


def location_name(zarr_loc: ZARRLOC) -> str:
    """Returns the path or the address of `zarr_loc`, for a message."""
    if isinstance(zarr_loc, FSMap):
        return zarr_loc.fs.unstrip_protocol(zarr_loc.root)
    return str(zarr_loc)


def load_zarr(zarr_loc: ZARRLOC, mode: str, synchronizer: None = None) -> zarr.Group:
    """Opens or creates the Zarr group at `zarr_loc`, a path, an address or a Zarr store.

    The modes are Zarr's: "r" and "r+" open an existing group, read-only or
    for writing; "a" opens a group, or creates one beside the files that are
    there; "w" creates a group and replaces what is there; "w-" creates a
    group and fails if something is there. A mode means the same for a store
    as for a path. Scarf creates groups in Zarr format 2 and opens no other
    format. Consolidated metadata is not used, because it does not follow what
    Scarf writes.

    Args:
        zarr_loc: Path of a folder, or of a zipped store that ends in ".zip"; an address
                  that fsspec opens, such as "s3://bucket/store.zarr"; or a Zarr store
                  that holds the group at its root.
        mode: One of "r", "r+", "a", "w" and "w-". A zipped store takes "r" and "w".
        synchronizer: Must be None. Zarr 3 has no synchronizers; every write
                      that Scarf makes to a chunk comes from one thread.

    Returns:
        The group.

    Raises:
        FileNotFoundError: With mode "r" or "r+", when there is no group at `zarr_loc`.
        ValueError: For any other mode, a synchronizer, or a group of another Zarr format.
    """
    if synchronizer is not None:
        raise ValueError(
            "synchronizer must be None: Zarr 3 has no synchronizers, and every "
            "write that Scarf makes to a chunk comes from one thread"
        )
    if mode not in ZARR_MODES:
        raise ValueError(f"mode must be one of {', '.join(ZARR_MODES)}, not {mode!r}")
    if mode in ("w", "w-"):
        return zarr.open_group(
            _store_at(zarr_loc, mode), mode=cast(ZarrMode, mode), zarr_format=2
        )
    try:
        # Opened without a format, so that a group of another format is found
        # rather than shadowed by a new format 2 group at the same location.
        group = zarr.open_group(
            _store_at(zarr_loc, mode),
            mode="r" if mode == "r" else "r+",
            use_consolidated=False,
        )
    except (FileNotFoundError, zarr.errors.GroupNotFoundError) as error:
        if mode == "a":
            return zarr.create_group(_store_at(zarr_loc, mode), zarr_format=2)
        raise FileNotFoundError(
            f"There is no Zarr group at {location_name(zarr_loc)}"
        ) from error
    if group.metadata.zarr_format != 2:
        raise ValueError(
            f"{location_name(zarr_loc)} holds a Zarr format {group.metadata.zarr_format} group, "
            "and Scarf reads and writes Zarr format 2"
        )
    return group


def location_in_use(zarr_loc: ZARRLOC) -> bool:
    """Returns whether there is anything at `zarr_loc`: a file, a folder or a Zarr group."""
    path = local_path(zarr_loc)
    if path is not None:
        return os.path.exists(path)
    return not sync(_store_at(zarr_loc, "r").is_empty(""))


def is_location_of(zarr_loc: ZARRLOC, group: zarr.Group) -> bool:
    """Returns whether `group` belongs to the store at `zarr_loc`, where something must be."""
    # As text, because a store for reading is not equal to the same one for writing
    return str(_store_at(zarr_loc, "r")) == str(group.store_path.store)


def member_name(name: Any, argument: str) -> str:
    """Returns `name` as the text that names a member of a Zarr group.

    An integer names the member of the same digits. Zarr leaves slashes at
    either end out of a name, and so does this function, as paths that are
    made from the name would differ otherwise. Zarr reads text that is empty
    or holds only slashes as the group itself, which would then be replaced or
    deleted with all that it holds, so such text is refused.

    Args:
        name: The name, as a caller gave it.
        argument: What the name is, for the error.

    Raises:
        TypeError: If `name` is neither text nor an integer.
        ValueError: If `name` names no member.
    """
    if isinstance(name, (int, np.integer)) and not isinstance(name, bool):
        return str(name)
    if not isinstance(name, str):
        raise TypeError(
            f"`{argument}` must be text or an integer, not {name!r} of type "
            f"{type(name).__name__}"
        )
    stripped = name.strip("/\\")
    if not stripped:
        raise ValueError(f"`{argument}` must be a name, not {name!r}")
    return stripped


def column_name(name: Any, argument: str) -> str:
    """Returns `name` as `member_name` does, and refuses one with a slash inside.

    Zarr would store such a column as an array in a group, which no table can hold. Labels that become a part of
    column names are checked with it too.
    """
    name = member_name(name, argument)
    if "/" in name or "\\" in name:
        raise ValueError(
            f"`{argument}` must not hold a slash, as {name!r} does: Zarr would store a group of that name instead "
            f"of a column. Use another character, such as '_'."
        )
    return name


def integer_argument(value: Any, argument: str, minimum: int) -> int:
    """Returns `value` as an `int`, and refuses one that is not an integer of at least `minimum`.

    NumPy integers count as integers, and booleans do not.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise ValueError(
            f"{argument} must be an integer of at least {minimum}, got {value!r}"
        )
    return int(value)


# Held while attributes are read and written back, as threads can share a store.
# Code that calculates an attribute from its stored value holds it around both.
attrs_lock = threading.RLock()


def set_attrs(node: zarr.Group | zarr.Array, values: dict[str, Any]) -> None:
    """Stores `values` as attributes of `node`, beside those that it has on disk.

    Zarr 3 keeps the attributes as they were when `node` was opened and writes
    all of them back. They are read again here, so what another session stored
    in the meantime is kept, and `node` then holds it too.

    NumPy scalars and arrays, also inside dicts, lists and tuples, are stored
    as the Python numbers, booleans, strings and lists they hold, and tuples as
    lists. Any other value that JSON cannot hold raises `TypeError` naming its
    key, and then nothing is stored. Checking first matters: Zarr 3 keeps a
    rejected value in memory and refuses every later write to the node.

    Args:
        node: The group or array.
        values: The attributes, by name.
    """
    checked = {key: _json_value(value, key) for key, value in values.items()}
    with attrs_lock:
        stored = zarr.open(
            node.store_path, mode="r+", zarr_format=2, use_consolidated=False
        )
        stored.update_attributes(checked)
        # In this order, so that another thread that reads `node` misses none
        held = node.metadata.attributes
        held.update(stored.metadata.attributes)
        for key in set(held) - set(stored.metadata.attributes):
            del held[key]


def _json_value(value: Any, key: str) -> Any:
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist(), key)
    if isinstance(value, np.generic):
        return _json_value(value.item(), key)
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise TypeError(
                f"Attribute {key!r} holds a dict whose keys are not all text"
            )
        return {k: _json_value(v, key) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v, key) for v in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(
        f"Attribute {key!r} holds a value of type {type(value).__name__}, "
        "which a Zarr attribute cannot store"
    )


def _read_members(
    group: zarr.Group,
) -> dict[str, zarr.Array | zarr.Group | Exception]:
    """Reads the members of `group`, with the error in place of each that cannot be read."""
    nodes = zarr.AsyncGroup(metadata=group.metadata, store_path=group.store_path)
    limit = asyncio.Semaphore(zarr.config.get("async.concurrency"))

    async def read(name: str) -> Any:
        async with limit:
            return await nodes.getitem(name)

    async def read_all() -> dict[str, Any]:
        names = sorted([name async for name in group.store.list_dir(group.path)])
        found = await asyncio.gather(*map(read, names), return_exceptions=True)
        return dict(zip(names, found))

    members: dict[str, zarr.Array | zarr.Group | Exception] = {}
    for name, node in sync(read_all()).items():
        if isinstance(node, zarr.AsyncArray):
            members[name] = zarr.Array(node)
        elif isinstance(node, zarr.AsyncGroup):
            members[name] = zarr.Group(node)
        elif not isinstance(node.__cause__, FileNotFoundError):
            # A file or folder without Zarr's metadata is no member.
            members[name] = node
    return members


def group_members(group: zarr.Group) -> list[tuple[str, zarr.Array | zarr.Group]]:
    """Returns the arrays and groups in `group`, by name, sorted by name.

    Text columns that Scarf 0.32.5 or older stored with zero width cannot be
    read. They are repaired, and the group is read again, also when another
    process repaired them first.

    Raises:
        ValueError: When a member cannot be read. The message names it.
    """
    members = _read_members(group)
    if any(isinstance(node, Exception) for node in members.values()):
        # Imported here: the repair logs through this module's logger.
        from ._zero_width_text import repair_zero_width_text

        repair_zero_width_text(group)
        members = _read_members(group)
    listed = []
    for name, node in members.items():
        if isinstance(node, Exception):
            raise ValueError(
                f"Cannot read {name!r} in {group.store_path}: {type(node).__name__}: {node}. "
                "Restore its folder from a copy of the store, or move the folder out of "
                "the store to open the rest. If Zarr 3 does not support its type, Scarf "
                "0.36.0 can save it with another one."
            ) from node
        listed.append((name, node))
    return listed


def member_names(group: zarr.Group) -> list[str]:
    """Returns the names of the arrays and groups in `group`, sorted."""
    return [name for name, _ in group_members(group)]


def controlled_compute(arr, nthreads):
    """Performs computation with Dask.

    Args:
        arr: A Dask array, or a list or tuple of Dask arrays. The arrays of a list or tuple are computed with
             one call, so the tasks that they share, such as reading the same chunks, run once.
        nthreads: number of threads to use for computation

    Returns:
        Result of computation. For a list or tuple, a tuple with the result of each array in the same order.
    """
    import dask

    try:
        # Multiprocessing may be faster, but it throws exception if SemLock is not implemented.
        # For example, multiprocessing won't work on AWS Lambda, in those scenarios we switch ThreadPoolExecutor
        from multiprocessing.pool import ThreadPool

        pool = ThreadPool(nthreads)
    except Exception:
        from concurrent.futures import ThreadPoolExecutor

        pool = ThreadPoolExecutor(nthreads)

    with dask.config.set(schedular="threads", pool=pool):  # type: ignore
        if isinstance(arr, (list, tuple)):
            res = dask.compute(*arr)
        else:
            res = arr.compute()
    return res


def show_dask_progress(arr: Array, msg: Optional[str] = None, nthreads: int = 1):
    """Performs computation with Dask and shows progress bar.

    Args:
        arr: A Dask array, or a list or tuple of Dask arrays to compute with one call
        msg: message to log, default None
        nthreads: number of threads to use for computation, default 1

    Returns:
        Result of computation. For a list or tuple, a tuple with the result of each array in the same order.
    """

    params = dict(tqdm_params)
    if "disable" not in params:
        if get_log_level() <= 20:
            params["disable"] = False
        else:
            params["disable"] = True
    with TqdmCallback(desc=msg, **params):
        res = controlled_compute(arr, nthreads)
    return res


@jit(nopython=True)
def rolling_window(a, w):
    n, m = a.shape
    b = np.zeros(shape=(n, m))
    for i in range(n):
        if i < w:
            x = i
            y = w - i
        elif (n - i) < w:
            x = w - (n - i)
            y = n - i
        else:
            x = w // 2
            y = w // 2
        x = i - x
        y = i + y
        for j in range(m):
            b[i, j] = a[x:y, j].mean()
    return b


def permute_into_chunks(size: int, chunk_size: int, seed: int = 42) -> List[np.ndarray]:
    """
    Permute the chunks of an array of the given size.
    Args:
        size: The size of the array to be permuted
        chunk_size: The size of the chunks to permute
    Returns:
        A permuted array of the given size
    Examples:
    >>> permute_into_chunks(10, 3)
    [array([2, 1, 0]), array([3, 5, 4]), array([7, 8, 6]), array([9])]
    """
    rng = np.random.default_rng(seed=seed)
    arr = np.arange(size)
    start = 0
    end = len(arr) - len(arr) % chunk_size
    chunks = [arr[i : i + chunk_size] for i in range(start, end, chunk_size)]
    p_values = [rng.permutation(chunk) for chunk in chunks]
    # add the remaining elements
    if end < len(arr):
        p_values.append(rng.permutation(arr[end:]))
    return p_values
