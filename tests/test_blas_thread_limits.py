"""Fitting a PCA with more threads than BLAS started with.

`AnnStream` raises the BLAS thread limit to `nthreads` while it fits. SciPy 1.15.0
to 1.16.1 bundle OpenBLAS 0.3.28, which crashes the process when its thread
count is raised above the count it started with. The fit runs in a child
process, because the crash is a segmentation fault and because the starting
thread count is read from the environment when BLAS loads.
"""

import os
import subprocess
import sys

import pytest

FIT_PCA = """
import dask.array as da
import numpy as np
from threadpoolctl import threadpool_info

from scarf.ann import AnnStream

blas_threads = [
    library["num_threads"]
    for library in threadpool_info()
    if library["user_api"] == "blas"
]
assert blas_threads and max(blas_threads) == 1, blas_threads

n_cells, n_features = 1200, 600
values = np.random.default_rng(0).random((n_cells, n_features))
stream = AnnStream(
    data=da.from_array(values, chunks=(n_cells, n_features)),
    k=5,
    n_cluster=2,
    reduction_method="pca",
    dims=20,
    loadings=None,
    use_for_pca=np.ones(n_cells, dtype=bool),
    mu=values.mean(axis=0),
    sigma=values.std(axis=0),
    ann_metric="l2",
    ann_efc=50,
    ann_ef=50,
    ann_m=16,
    nthreads=4,
    ann_parallel=False,
    rand_state=0,
    do_kmeans_fit=False,
    disable_scaling=False,
    ann_idx=None,
    lsi_skip_first=False,
    lsi_params={},
    harmonize=False,
)
assert stream.loadings.shape == (n_features, 20), stream.loadings.shape
print("fitted")
"""


@pytest.mark.parametrize("variable", ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"])
def test_pca_fits_with_more_threads_than_blas_started_with(variable):
    environment = {
        name: value
        for name, value in os.environ.items()
        if name not in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    }
    environment[variable] = "1"
    done = subprocess.run(
        [sys.executable, "-c", FIT_PCA],
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, (
        f"exit code {done.returncode}\n{done.stdout}\n{done.stderr}"
    )
    assert done.stdout.strip().endswith("fitted")
