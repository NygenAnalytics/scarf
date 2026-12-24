"""Results that are stored below the data they are made from, such as reductions, graphs and mappings.

A result is used again only if it is finished and was made from the same inputs with the same settings. Its attribute
`made_from` tells both. It holds the settings, and a digest of the content of each input, and it is written last. The
attribute `run` names the run that makes the result, so that a run notices when another one replaced it meanwhile.

Results of Scarf 0.36.0 and earlier have neither. They are finished when no chunk is missing, and `made_from` returns
what their other attributes tell. A group of a kind that those releases did not store, such as a regulon fit, is
finished only when it has `made_from`.
"""

import hashlib
import json
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import zarr
from zarr.core.sync import sync

from .utils import attrs_lock, logger, set_attrs

# The `make_graph` settings that the stored result of each reduction method
# depends on, with their defaults. A PCA does not use `lsi_skip_first`, and an
# LSI does not scale features.
REDUCTION_PARAM_DEFAULTS: dict[str, dict[str, bool]] = {
    "pca": {"feat_scaling": True},
    "lsi": {"lsi_skip_first": True},
    "custom": {},
}

# The kinds of result that Scarf 0.36.0 stored as groups, by the start of their name or by the name of the group above
# them, and the arrays that each holds. The ANN index is a file, which `make_graph` checks as it loads it.
RESULT_ARRAYS = {
    "reduction__": ("reduction",),
    "ann__": (),
    "kmeans__": ("cluster_centers", "cluster_labels"),
    "knn__": ("indices", "distances"),
    "graph__": ("edges", "weights"),
    "magic_": ("row", "col", "data"),
    "dendrogram_coalesced_": ("edgelist", "nodelist", "partition_id"),
    "integratedGraphs": ("edges", "weights"),
    "projections": ("indices", "distances"),
}


def digest(values: Any) -> str:
    """Returns a digest of the content of an array or a table, which is the same in every session."""
    values = np.asarray(values)
    if values.dtype.kind in "biuf":
        content = values.astype("<f8" if values.dtype.kind == "f" else "<i8").tobytes()
    else:
        content = json.dumps(values.astype(str).tolist()).encode()
    return hashlib.sha256(str(values.shape).encode() + content).hexdigest()


def reopened(group: zarr.Group) -> zarr.Group:
    """Returns `group` with the attributes that it has in the store now."""
    return zarr.open_group(
        group.store_path,
        mode="r" if group.read_only else "r+",
        zarr_format=2,
        use_consolidated=False,
    )


@contextmanager
def new_result(
    parent: zarr.Group,
    name: str,
    made_from: dict[str, Any],
    create: Callable[[], zarr.Array] | None = None,
) -> Iterator[Any]:
    """Replaces the result `name` of `parent`, and records that it is finished when the block ends.

    Args:
        parent: The group to store the result in.
        name: The name of the result.
        made_from: The settings and the digests of the inputs that the result is made from.
        create: Creates the result when it is an array. By default, it is a group.

    Yields:
        The new group or array.

    Raises:
        RuntimeError: When another run replaced the result, or the one above that it is made from, meanwhile.
    """
    run, parent_run = uuid.uuid4().hex, parent.attrs.get("run")

    def check(started: bool, error: Exception | None = None) -> None:
        try:
            replaced = reopened(parent).attrs.get("run") != parent_run or (
                started and parent[name].attrs.get("run") != run
            )
        except (KeyError, FileNotFoundError):
            replaced = True
        if replaced:
            raise RuntimeError(
                f"Another run replaced {parent.path}/{name}, or what it is made from, while this one made it. "
                f"Wait until that run has ended, and run this step again."
            ) from error

    check(started=False)
    try:
        delete_result(parent, name)
        if create is None:
            node: Any = parent.create_group(name, attributes={"run": run})
        else:
            node = create()
            set_attrs(node, {"run": run})
        yield node
    except Exception as error:
        check(True, error)
        raise
    with attrs_lock:
        check(started=True)
        set_attrs(node, {"made_from": made_from})


def delete_result(parent: zarr.Group, name: str) -> None:
    """Deletes the result `name` of `parent`, if there is one, with all that is below it.

    `parent` notes the name meanwhile, so that what an interrupted deletion leaves is not used, and that the next
    deletion there finishes it.
    """
    with attrs_lock:
        noted = reopened(parent).attrs.get("deleting") or []
        if name not in noted and name not in parent:
            return
        noted = sorted({*noted, name})
        set_attrs(parent, {"deleting": noted})
    for x in noted:
        for tries_left in reversed(range(20)):
            try:
                # Its own metadata can be gone already, and then `del parent[x]` raises
                sync((parent.store_path / x).delete_dir())
                break
            except OSError:
                # Another run can be writing there
                if tries_left == 0:
                    raise
    set_attrs(parent, {"deleting": []})


def find_result(parent: zarr.Group | None, name: str) -> Any:
    """Returns the result `name` of `parent`, or None when there is none or it is not finished."""
    if parent is None or name in (parent.attrs.get("deleting") or []):
        return None
    try:
        node = parent[name]
    except KeyError:
        return None
    if "made_from" in node.attrs:
        return node
    return node if "run" not in node.attrs and _older_is_whole(parent, node) else None


def latest_result(parent: zarr.Group | None, kind: str) -> Any:
    """Returns the result that `parent` records as its latest one of a kind, or None when it cannot be used."""
    location = None if parent is None else parent.attrs.get(f"latest_{kind}")
    return None if location is None else find_result(parent, location.rsplit("/", 1)[1])


def reusable_result(parent: zarr.Group | None, name: str, asked: dict[str, Any]) -> Any:
    """Returns the result `name` of `parent` if it was made from what is asked for, or None.

    Only what both know is compared. A message says why a result that is there is not used.
    """
    node = find_result(parent, name)
    if node is None:
        if parent is not None and name in parent:
            logger.warning(
                f"{parent.path}/{name} was left unfinished by an interrupted run, or another run is making it. "
                f"It is made again."
            )
        return None
    known = made_from(node, parent)
    changed = [x for x in known if x in asked and known[x] != asked[x]]
    if changed:
        logger.info(
            f"{node.path} was made from other values of {', '.join(changed)}. It is made again."
        )
        return None
    return node


def made_from(
    node: zarr.Group | zarr.Array, parent: zarr.Group | None = None
) -> dict[str, Any]:
    """Returns what a result was made from, as far as it tells. An index of an older release needs its `parent`."""
    attrs = node.attrs
    if "made_from" in attrs:
        return dict(attrs["made_from"])  # type: ignore
    kind, _, settings = node.basename.partition("__")
    if kind == "normed":
        return {"subset_hash": attrs["subset_hash"], **attrs["subset_params"]}  # type: ignore
    if kind == "reduction":
        method = settings.split("__")[0]
        known: Any = attrs.get("reduction_params", REDUCTION_PARAM_DEFAULTS[method])
        if method == "custom":
            return {**known, "loadings": digest(node["reduction"][:])}  # type: ignore
        return dict(known)
    if kind == "harmonizedData":
        return {"batch_columns": attrs.get("batches")}
    if kind == "ann" and parent is not None:
        corrected = parent.get("harmonizedData")
        if corrected is None or attrs.get("isHarmonized") is False:
            return {"batch_columns": []}
        if "isHarmonized" in attrs:
            return {"batch_columns": corrected.attrs.get("batches")}
        # An interrupted run left it, and did not say which values it holds
        return {"batch_columns": None}
    if kind.startswith("dendrogram_coalesced_"):
        return {"clusters": None}
    return {}


def _older_is_whole(parent: zarr.Group, node: Any) -> bool:
    """Returns whether a result of Scarf 0.36.0 or earlier was stored to its end.

    Those releases stored every chunk of an array, also one of zeros, and the hash of normalized data last. A group of
    a kind that they did not store is no result of theirs, but one of a run that stopped before it wrote attributes.
    """
    name = node.basename
    if name.startswith("normed__"):
        return "subset_hash" in node.attrs
    if isinstance(node, zarr.Array):
        arrays = [node]
    elif name.startswith("reduction__") and name.split("__")[2] == "0":
        # No reduction was asked for, so there are no loadings
        arrays = []
    else:
        kinds = [x for x in RESULT_ARRAYS if x == parent.basename or name.startswith(x)]
        if not kinds:
            return False
        arrays = [node.get(x) for kind in kinds for x in RESULT_ARRAYS[kind]]
    if any(x is None or x.nchunks_initialized != x.nchunks for x in arrays):
        return False
    if name.startswith("graph__"):
        latest = str(parent.attrs.get("latest_graph")).rsplit("/", 1)[-1]
        # The last steps were to give weights of zero another value, and to record the graph as the latest
        return latest == name or bool(np.all(node["weights"][:]))
    return True
