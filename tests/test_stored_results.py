"""The construct that stores a result, and the check whether a stored one can be used again."""

import functools
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from scarf.stored_results import (
    delete_result,
    digest,
    find_result,
    new_result,
    reopened,
    reusable_result,
)
from scarf.utils import load_zarr, member_names, set_attrs
from scarf.writers import create_zarr_dataset


@pytest.fixture
def root(tmp_path):
    return load_zarr(tmp_path / "s.zarr", "w")


def store(parent, name, value=1, **record):
    with new_result(parent, name, record) as result:
        create_zarr_dataset(result, "x", (2,), "i8", (4,))[:] = value
    return result


def test_a_result_is_finished_when_the_block_ends(root):
    with new_result(root, "a", {"cells": "c", "k": 3}) as result:
        assert find_result(root, "a") is None
        result.create_group("below")

    assert find_result(root, "a").attrs["made_from"] == {"cells": "c", "k": 3}
    assert member_names(root["a"]) == ["below"]


@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt])
def test_a_result_whose_block_fails_is_not_finished(root, error):
    store(root, "a", k=1)

    with pytest.raises(error, match="stopped"):
        with new_result(root, "a", {"k": 1}):
            raise error("stopped")

    assert find_result(root, "a") is None
    assert reusable_result(root, "a", {"k": 1}) is None


def test_a_result_can_be_an_array(root):
    def create():
        return create_zarr_dataset(root, "a", (2,), "i8", (4,))

    with new_result(root, "a", {"k": 1}, create) as result:
        result[:] = 7
        assert find_result(root, "a") is None

    assert find_result(root, "a")[:].tolist() == [7] * 4


def test_only_what_both_know_is_compared(root):
    store(root, "a", k=1, cells="c")

    assert reusable_result(root, "a", {"k": 1, "cells": "c"}) is not None
    assert reusable_result(root, "a", {"k": 1, "asked": 5}) is not None
    assert reusable_result(root, "a", {"k": 2, "cells": "c"}) is None
    assert reusable_result(root, "none", {}) is None
    assert reusable_result(None, "a", {}) is None


def test_a_run_whose_result_is_replaced_fails_and_the_other_one_stays(root):
    with pytest.raises(RuntimeError, match="Another run replaced /?a"):
        with new_result(root, "a", {"k": 1}) as first:
            create_zarr_dataset(first, "x", (2,), "i8", (4,))[:] = 1
            store(reopened(root), "a", 2, k=2)

    assert find_result(root, "a").attrs["made_from"] == {"k": 2}
    assert root["a/x"][:].tolist() == [2] * 4


def test_an_error_that_the_replacement_caused_is_explained(root):
    with pytest.raises(RuntimeError, match="Another run replaced") as raised:
        with new_result(root, "a", {"k": 1}) as first:
            delete_result(reopened(root), "a")
            first["x"]

    assert isinstance(raised.value.__cause__, KeyError)


@pytest.mark.parametrize("when", ["before", "during"])
def test_a_result_is_not_stored_below_what_replaced_its_input(root, when):
    data = store(root, "data", 1, k=1)
    held = root["data"]
    if when == "before":
        store(reopened(root), "data", 2, k=1)

    with pytest.raises(RuntimeError, match="or what it is made from"):
        with new_result(held, "below", {"k": 1}):
            store(reopened(root), "data", 2, k=1)

    # The run that replaced the data does not find a result of the other one
    assert data.attrs["run"] != root["data"].attrs["run"]
    assert reusable_result(root["data"], "below", {"k": 1}) is None
    assert root["data/x"][:].tolist() == [2] * 4


def test_a_deletion_finishes_those_that_were_stopped_before(root):
    for name in ("a", "b", "c"):
        store(root, name, k=1)
    # A deletion of "a" was stopped when its own attributes were gone, which
    # leaves a group that looks like one of an older release.
    set_attrs(root, {"deleting": ["a"]})
    (root.store.root / "a" / ".zattrs").unlink()
    assert find_result(reopened(root), "a") is None

    delete_result(root, "b")

    assert member_names(root) == ["c"]
    assert reopened(root).attrs["deleting"] == []


def test_a_digest_tells_content_shape_and_order():
    values = [
        np.arange(6),
        np.arange(6)[::-1],
        np.arange(6).reshape(2, 3),
        np.arange(6) / 2,
        np.array(list("abcdef")),
        np.array(["ab", "c"]),
        np.array(["a", "bc"]),
        pd.DataFrame({"x": ["a", "b"], "y": [1, 2]}),
    ]
    digests = [digest(x) for x in values]
    assert len(set(digests)) == len(values)
    # The width of a type is no part of the content
    assert digest(np.arange(6, dtype="u1")) == digests[0]
    assert digest(np.arange(6, dtype="f4") / 2) == digests[3]
    assert digest(np.array(list("abcdef"), dtype=object)) == digests[4]


def test_a_digest_is_the_same_in_another_session():
    code = (
        "import numpy as np; from scarf.stored_results import digest;"
        "print(digest(np.array(['b1', 'T cell', 'é'])), digest(np.arange(5)))"
    )
    run = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    expected = digest(np.array(["b1", "T cell", "é"])), digest(np.arange(5))
    assert tuple(run.stdout.split()) == expected


GENES = [f"g{i}" for i in range(6)]


@pytest.mark.parametrize(
    "method",
    [
        lambda assay, counts: counts * 2.0,
        functools.partial(lambda factor, assay, counts: counts * factor, 3.0),
    ],
    ids=["lambda", "partial"],
)
def test_a_normalization_without_a_name_is_told_from_others(
    write_store, load_datastore, method
):
    counts = np.random.default_rng(0).poisson(5.0, (30, 6)).astype(np.uint32) + 1
    path = write_store(
        "s.zarr", [f"c{i}" for i in range(30)], {"RNA": (counts, GENES, GENES)}
    )
    ds = load_datastore(path, default_assay="RNA")
    ds.RNA.feats.insert("I__all", np.ones(6, dtype=bool))
    settings = dict(feat_key="all", k=3, dims=2, n_centroids=3, log_transform=False)
    ds.make_graph(**settings)
    normed = ds.z["RNA/normed__I__all"]
    before = normed["data"][:]

    ds.RNA.normMethod = method
    runs = set()
    for _ in range(2):
        ds.make_graph(**settings)
        runs.add(ds.z["RNA/normed__I__all"].attrs["run"])

    data = ds.z["RNA/normed__I__all/data"][:]
    np.testing.assert_allclose(data, method(None, counts))
    assert not np.allclose(data, before)
    # The second call used the data of the first
    assert len(runs) == 1
