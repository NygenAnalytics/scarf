"""What `run_topacedo_sampler` requires of the packages it calls.

TopACeDo selects cells with pcst-fast. The wheels of pcst-fast 1.0.10 were
compiled against NumPy 1 and, under NumPy 2, return arrays of zeros without
raising. The sampler then keeps one cell. Scarf checks pcst-fast on a problem
whose answer is known before it samples.
"""

import sys

import numpy as np
import pytest

from scarf.datastore.graph_datastore import _require_working_pcst_fast

pcst_fast = pytest.importorskip("pcst_fast", reason="pcst-fast is not installed")


@pytest.fixture
def store(write_store, load_datastore):
    counts = np.random.default_rng(0).poisson(2.0, size=(20, 8)).astype(np.uint32)
    ids = np.array([f"gene{i}" for i in range(8)])
    cells = [f"cell{i}" for i in range(20)]
    return load_datastore(write_store("counts.zarr", cells, {"RNA": (counts, ids, ids)}))


def test_installed_pcst_fast_solves_the_known_problem():
    _require_working_pcst_fast()


def test_known_problem_has_the_answer_the_check_expects():
    # Nodes 0 and 2 carry a prize of 10 and each edge of the path 0-1-2-3
    # costs 1. Joining them through node 1 nets 20 - 2 = 18, more than either
    # node alone (10), and node 3 adds a cost and no prize.
    edges = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int64)
    nodes, kept = pcst_fast.pcst_fast(
        edges, np.array([10.0, 0.0, 10.0, 0.0]), np.ones(3), -1, 1, "strong", 0
    )
    assert sorted(nodes.tolist()) == [0, 1, 2]
    assert sorted(kept.tolist()) == [0, 1]


@pytest.mark.parametrize(
    "wrong_answer",
    [
        # What the NumPy 1 wheels return under NumPy 2.
        (np.zeros(3, dtype=np.int32), np.zeros(2, dtype=np.int32)),
        (np.array([0, 1, 2, 3], dtype=np.int32), np.array([0, 1, 2], dtype=np.int32)),
        (np.array([0], dtype=np.int32), np.array([], dtype=np.int32)),
    ],
)
def test_pcst_fast_with_a_wrong_answer_is_refused(monkeypatch, wrong_answer):
    monkeypatch.setattr(pcst_fast, "pcst_fast", lambda *args: wrong_answer)
    with pytest.raises(RuntimeError, match="--no-binary pcst-fast pcst-fast"):
        _require_working_pcst_fast()


def test_sampler_stops_before_sampling_when_pcst_fast_is_wrong(monkeypatch, store):
    pytest.importorskip("topacedo", reason="topacedo is not installed")
    monkeypatch.setattr(
        pcst_fast,
        "pcst_fast",
        lambda *args: (np.zeros(3, dtype=np.int32), np.zeros(2, dtype=np.int32)),
    )
    with pytest.raises(RuntimeError, match="wrong results with NumPy"):
        store.run_topacedo_sampler(cluster_key="RNA_cluster")
    assert "RNA_sketched" not in store.cells.columns


def test_sampler_without_topacedo_names_the_package(monkeypatch, store):
    # A None entry makes the import raise ImportError, as a missing package does.
    monkeypatch.setitem(sys.modules, "topacedo", None)
    with pytest.raises(ImportError, match="pip install topacedo"):
        store.run_topacedo_sampler(cluster_key="RNA_cluster")
    assert "RNA_sketched" not in store.cells.columns
