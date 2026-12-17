"""Utility methods.

- Methods:
    - clean_array: returns input array with nan and infinite values removed
    - controlled_compute: performs computation with Dask
    - rescale_array: performs edge trimming on values of the input vector
    - show_progress: performs computation with Dask and shows progress bar
    - rolling_window: applies rolling window mean over a vector
"""

import os
import sys
from typing import Any, List, Literal, Optional, TypeAlias, cast

import numpy as np
import zarr
import zarr.errors
from dask.array.core import Array
from loguru import logger as _loguru_logger
from numba import jit
from tqdm.dask import TqdmCallback
from zarr.abc.store import Store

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
_LOGURU_FILTER = os.environ.get("LOGURU_FILTER")
_handler_id: int | None = None
_log_level = "INFO"


def _scarf_record(record: Any) -> bool:
    """Returns whether Scarf logged `record`, the only records its handler shows."""
    return record["extra"].get(_LIBRARY_KEY) == "scarf"


def _unclaimed_record(record: Any) -> bool:
    """Returns whether loguru's default handler shows `record`.

    That handler shows every record that no library marked as its own, as
    filtered by `LOGURU_FILTER`, a module name whose records and whose
    submodules' records it keeps.
    """
    if _LIBRARY_KEY in record["extra"]:
        return False
    if not _LOGURU_FILTER:
        return True
    name = record["name"]
    return name is not None and f"{name}.".startswith(f"{_LOGURU_FILTER}.")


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
    """Keeps loguru's default handler for other code, without library records.

    Loguru prints every record on stderr through its default handler 0 until
    an application removes it. Scarf prints its own records on stdout, so that
    handler would print them a second time. When the handler is still
    installed, it is replaced by one with the same sink and settings that
    leaves out the records a library marked as its own. A library imported
    later finds handler 0 gone and leaves the replacement as it is. An
    application that removed handler 0 manages its own handlers, and they are
    not touched.
    """
    try:
        logger.remove(0)
    except ValueError:
        return
    logger.add(sys.stderr, filter=_unclaimed_record)


_leave_library_records_out_of_loguru_default()
_install_handler(_log_level, sys.stdout)

tqdm_params = {
    "bar_format": "{desc}: {percentage:3.0f}%| {bar} {n_fmt}/{total_fmt} [{elapsed}]",
    "ncols": 500,
    "colour": "#34abeb",
}

ZARRLOC: TypeAlias = str | Store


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
    _install_handler(level, sys.stdout if filepath is None else filepath)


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


ZarrMode: TypeAlias = Literal["r", "r+", "a", "w", "w-"]
ZARR_MODES = ("r", "r+", "a", "w", "w-")


def load_zarr(zarr_loc: ZARRLOC, mode: str, synchronizer: None = None) -> zarr.Group:
    """Opens or creates the Zarr group at `zarr_loc`, a path or a Zarr store.

    The modes are Zarr's: "r" and "r+" open an existing group, read-only or
    for writing; "a" opens a group or creates one; "w" creates a group and
    replaces what is there; "w-" creates a group and fails if something is
    there. A mode means the same for a store as for a path. Scarf creates
    groups in Zarr format 2 and opens no other format.

    Args:
        zarr_loc: Path of the group, or a Zarr store that holds it at its root.
        mode: One of "r", "r+", "a", "w" and "w-".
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
        return zarr.open_group(zarr_loc, mode=cast(ZarrMode, mode), zarr_format=2)
    try:
        # Opened without a format, so that a group of another format is found
        # rather than shadowed by a new format 2 group at the same location.
        group = zarr.open_group(zarr_loc, mode="r" if mode == "r" else "r+")
    except (FileNotFoundError, zarr.errors.GroupNotFoundError) as error:
        if mode == "a":
            return zarr.open_group(zarr_loc, mode="w-", zarr_format=2)
        raise FileNotFoundError(f"There is no Zarr group at {zarr_loc}") from error
    if group.metadata.zarr_format != 2:
        raise ValueError(
            f"{zarr_loc} holds a Zarr format {group.metadata.zarr_format} group, "
            "and Scarf reads and writes Zarr format 2"
        )
    return group


def set_attrs(node: zarr.Group | zarr.Array, values: dict[str, Any]) -> None:
    """Stores `values` as attributes of `node`.

    NumPy scalars and arrays, also inside dicts, lists and tuples, are stored
    as the Python numbers, booleans, strings and lists they hold, and tuples as
    lists. Any other value that JSON cannot hold raises `TypeError` naming its
    key, and then nothing is stored. Checking first matters: Zarr 3 keeps a
    rejected value in memory and refuses every later write to the node.

    Args:
        node: The group or array.
        values: The attributes, by name.
    """
    node.attrs.update({key: _json_value(value, key) for key, value in values.items()})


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


def group_members(group: zarr.Group) -> list[tuple[str, zarr.Array | zarr.Group]]:
    """Returns the arrays and groups in `group`, by name, sorted by name.

    Zarr 3 lists members in the order of the store's listing, which can change
    from one call to the next. A text column that Scarf 0.32.5 or older stored
    with zero width makes the listing fail; such columns are repaired, and the
    group is listed again.
    """
    try:
        members = group.members()
    except ValueError:
        # Imported here: the repair logs through this module's logger.
        from ._zero_width_text import repair_zero_width_text

        if not repair_zero_width_text(group):
            raise
        members = group.members()
    return sorted(members, key=lambda member: member[0])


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
