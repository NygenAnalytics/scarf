"""t-SNE of a cell graph with the optional `sgtsnepi` package.

`sgtsnepi` wraps SG-t-SNE-Π, which lays out a sparse graph directly. The
package is licensed under the GPL-3.0 and is installed only with the optional
`tsne` extra. Scarf calls the installed package and contains none of its code.
"""

import ctypes
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager, redirect_stderr, redirect_stdout

import numpy as np
from scipy.sparse import spmatrix

__all__ = ["require_sgtsnepi", "run_sgtsne", "sgtsne_settings"]

# The platform facts are those of sgtsnepi 0.7, the oldest version that the
# tsne extra accepts.
SGTSNEPI_GUIDANCE = (
    "t-SNE needs the optional 'sgtsnepi' package, which could not be imported. "
    "Scarf does not install it by default because it is licensed under the "
    "GPL-3.0. Install it with: pip install scarf[tsne]. sgtsnepi publishes "
    "wheels for Linux x86_64 and for macOS 26 or newer on arm64. On other "
    "systems pip compiles it from source, which needs a C++ compiler and FFTW, "
    "and sgtsnepi does not support Windows."
)


def require_sgtsnepi() -> Callable[..., np.ndarray]:
    """Returns the `sgtsnepi` function of the package of the same name.

    Raises:
        ImportError: If the package cannot be imported. The message names the
            `tsne` extra that installs it.
    """
    try:
        from sgtsnepi import sgtsnepi
    except ImportError as error:
        raise ImportError(SGTSNEPI_GUIDANCE) from error
    return sgtsnepi


def _integer(value: object, name: str, minimum: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise ValueError(
            f"{name} must be an integer of at least {minimum}, got {value!r}"
        )
    return int(value)


def _positive_number(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not 0 < value < np.inf
    ):
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    return float(value)


def sgtsne_settings(
    *,
    tsne_dims: int,
    lambda_scale: float,
    max_iter: int,
    early_iter: int,
    alpha: int,
    box_h: float,
) -> dict[str, int | float]:
    """Checks the SG-t-SNE-Π settings and names them as `sgtsnepi` does.

    Args:
        tsne_dims: Number of t-SNE dimensions, at least 1.
        lambda_scale: λ rescaling parameter, above 0.
        max_iter: Number of iterations, at least 1.
        early_iter: Number of early exaggeration iterations, at least 0.
        alpha: Early exaggeration multiplier, at least 1.
        box_h: Side length of the grid boxes used for the repulsive forces,
            above 0.

    Returns:
        The settings as keyword arguments of the `sgtsnepi` function.

    Raises:
        ValueError: If a setting has the wrong type or is outside its range.
    """
    return {
        "d": _integer(tsne_dims, "tsne_dims", 1),
        "lambda_par": _positive_number(lambda_scale, "lambda_scale"),
        "max_iter": _integer(max_iter, "max_iter", 1),
        "early_exag": _integer(early_iter, "early_iter", 0),
        "alpha": _integer(alpha, "alpha", 1),
        "h": _positive_number(box_h, "box_h"),
    }


@contextmanager
def _discard_output() -> Iterator[None]:
    """Sends what the process writes to stdout and stderr to the null device.

    sgtsnepi writes its log to file descriptors 1 and 2 directly, which
    redirecting `sys.stdout` does not reach. Both descriptors are restored on
    exit. Output that other threads write meanwhile is discarded as well.
    """
    c_library = ctypes.CDLL(None)
    # Text that C buffered before the run still belongs on the real streams.
    c_library.fflush(None)
    saved = [(fd, os.dup(fd)) for fd in (1, 2)]
    try:
        with (
            open(os.devnull, "w") as null,
            redirect_stdout(null),
            redirect_stderr(null),
        ):
            for fd, _ in saved:
                os.dup2(null.fileno(), fd)
            yield
    finally:
        # Log lines that C buffered during the run go to the null device too.
        c_library.fflush(None)
        for fd, copy in saved:
            os.dup2(copy, fd)
            os.close(copy)


def run_sgtsne(
    graph: spmatrix,
    ini_embed: np.ndarray,
    settings: dict[str, int | float],
    verbose: bool = True,
) -> np.ndarray:
    """Lays out the cells of a graph with SG-t-SNE-Π, using `sgtsnepi`.

    Args:
        graph: Square sparse matrix of edge weights, with one row and one
            column per cell.
        ini_embed: Starting coordinates, with one row per cell and one column
            per t-SNE dimension.
        settings: The settings that `sgtsne_settings` returns.
        verbose: If True, sgtsnepi writes its log to the standard output of
            the process. If False, the log is discarded.

    Returns:
        The coordinates, with one row per cell and one column per t-SNE
        dimension.

    Raises:
        ImportError: If `sgtsnepi` is not installed.
        ValueError: If `ini_embed` has the wrong shape or holds values that
            are not finite.
        RuntimeError: If sgtsnepi does not return finite coordinates for
            every cell.
    """
    sgtsnepi = require_sgtsnepi()
    n_cells, tsne_dims = graph.shape[0], settings["d"]
    ini_embed = np.asarray(ini_embed, dtype=np.float64)
    if ini_embed.shape != (n_cells, tsne_dims):
        raise ValueError(
            "ini_embed must have one row per cell and one column per t-SNE "
            f"dimension, which is shape {(n_cells, tsne_dims)}, got shape "
            f"{ini_embed.shape}"
        )
    if not np.isfinite(ini_embed).all():
        raise ValueError("ini_embed must hold only finite numbers, got NaN or infinity")

    def embed() -> np.ndarray:
        # sgtsnepi takes and returns one row per dimension. The silent mode of
        # sgtsnepi before 0.7 closes file descriptors 1 and 2 for the rest of
        # the process, so a quiet run redirects them around the call instead.
        return np.asarray(
            sgtsnepi(graph.tocsr(), y0=ini_embed.T, silent=False, **settings)
        )

    if verbose:
        embedding = embed()
    else:
        with _discard_output():
            embedding = embed()
    if embedding.shape != (tsne_dims, n_cells):
        raise RuntimeError(
            f"sgtsnepi returned an array of shape {embedding.shape}, where Scarf "
            f"expects {(tsne_dims, n_cells)}: one row per t-SNE dimension and "
            "one column per cell"
        )
    if not np.isfinite(embedding).all():
        raise RuntimeError(
            "sgtsnepi returned coordinates that are not finite. Check that the "
            "graph weights are finite"
        )
    return embedding.T
