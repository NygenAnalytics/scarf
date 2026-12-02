"""H5AD inspection: the matrix chosen for the layouts that files commonly have.

Counts in X, in raw/X or in a layer beside normalized values, velocity layers,
processed files without counts, graphs in obsp, and the layout that AnnData
wrote before 0.7 (raw.X and raw.var at the root, tables as compound datasets).
Each test names the matrix, the feature table and the columns of IDs and names
that an import has to read, and compares what the file stores under them with
the values that went into the file, read back with h5py alone.
"""

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from scarf.readers import inspect_h5ad

N_CELLS, N_GENES = 30, 20
CELLS = [f"AAAC{i:03d}-1" for i in range(N_CELLS)]
GENES = [f"GENE{i}" for i in range(N_GENES)]
GENE_IDS = [f"ENSG{i:011d}" for i in range(N_GENES)]
LEGACY_CLUSTERS = ["B cell", "T cell", "NK cell"]


def make_counts(seed: int = 0) -> np.ndarray:
    """Counts stored as floats, as most tools write them. Each seed gives other values."""
    counts = np.random.default_rng(seed).poisson(1.5, size=(N_CELLS, N_GENES))
    counts[:, 0] += 1
    return counts.astype(np.float32)


def log_normalise(counts: np.ndarray) -> np.ndarray:
    return np.log1p(counts / counts.sum(axis=1, keepdims=True) * 1e4).astype(np.float32)


def scale(counts: np.ndarray) -> np.ndarray:
    values = log_normalise(counts)
    return ((values - values.mean(axis=0)) / (values.std(axis=0) + 1e-6)).astype(
        np.float32
    )


def graph(seed: int) -> sparse.csr_matrix:
    return sparse.random(
        N_CELLS, N_CELLS, density=0.2, random_state=seed, format="csr", dtype=np.float32
    )


def write_h5ad(path, x, raw=None, layers=None, obsp=None) -> str:
    """Write an H5AD file with anndata. ``raw`` is the matrix for raw/X, over the same genes."""
    adata = ad.AnnData(
        X=x if raw is None else raw,
        obs=pd.DataFrame(index=CELLS),
        var=pd.DataFrame({"gene_ids": GENE_IDS}, index=GENES),
    )
    if raw is not None:
        adata.raw = adata
        adata.X = x
    for name, layer in (layers or {}).items():
        adata.layers[name] = layer
    for name, pairwise in (obsp or {}).items():
        adata.obsp[name] = pairwise
    adata.write_h5ad(path)
    return str(path)


def write_legacy_h5ad(path, x, layers=None, raw=None, fixed_width=False) -> str:
    """Write the layout of AnnData before 0.7 with h5py.

    obs and var are compound datasets whose first field is the index. Text is
    stored as variable-length strings or, with ``fixed_width``, as bytes. A
    categorical column holds codes and its categories are in uns. Sparse
    matrices carry h5sparse attributes, and raw is stored as raw.X and raw.var.
    """
    text_type = h5py.string_dtype()

    def table(columns: dict) -> np.ndarray:
        arrays = {}
        for name, values in columns.items():
            values = np.asarray(values)
            if values.dtype.kind == "U":
                values = values.astype("S") if fixed_width else values.astype(object)
            arrays[name] = values
        formats = [text_type if v.dtype == object else v.dtype for v in arrays.values()]
        records = np.empty(
            len(next(iter(arrays.values()))),
            dtype={"names": list(arrays), "formats": formats},
        )
        for name, values in arrays.items():
            records[name] = values
        return records

    def write_matrix(file: h5py.File, name: str, matrix) -> None:
        if not sparse.issparse(matrix):
            file.create_dataset(name, data=matrix)
            return
        group = file.create_group(name)
        group.attrs["h5sparse_format"] = "csr"
        group.attrs["h5sparse_shape"] = np.array(matrix.shape)
        for part in ("data", "indices", "indptr"):
            group.create_dataset(part, data=getattr(matrix, part))

    n_genes = x.shape[1]
    with h5py.File(path, mode="w") as file:
        write_matrix(file, "X", x)
        for name, layer in (layers or {}).items():
            write_matrix(file, f"layers/{name}", layer)
        file.create_dataset(
            "obs",
            data=table(
                {
                    "index": CELLS,
                    "louvain": np.array([i % 3 for i in range(N_CELLS)], dtype=np.int8),
                    "n_counts": np.arange(N_CELLS, dtype=np.float32) + 0.5,
                    "n_genes": np.arange(N_CELLS, dtype=np.int64) % 7,
                }
            ),
        )
        file.create_dataset(
            "var",
            data=table(
                {
                    "index": GENES[-n_genes:],
                    # Text that repeats and numbers can be neither IDs nor names.
                    "feature_types": ["Gene Expression"] * n_genes,
                    "n_cells": np.arange(n_genes, dtype=np.int64),
                    "gene_ids": GENE_IDS[-n_genes:],
                }
            ),
        )
        categories = np.array(LEGACY_CLUSTERS, dtype="S" if fixed_width else object)
        file.create_dataset(
            "uns/louvain_categories",
            data=categories,
            dtype=None if fixed_width else text_type,
        )
        # Scanpy keeps the parameters of a clustering next to its categories.
        file.create_dataset("uns/louvain/params/resolution", data=1.0)
        if raw is not None:
            write_matrix(file, "raw.X", raw)
            file.create_dataset(
                "raw.var", data=table({"index": GENES, "gene_ids": GENE_IDS})
            )
    return str(path)


def stored_matrix(path: str, matrix_path: str) -> np.ndarray:
    """Read a matrix straight from the file, without the code under test."""
    with h5py.File(path, mode="r") as file:
        item = file[matrix_path]
        if isinstance(item, h5py.Dataset):
            return item[:]
        shape = item.attrs.get("shape", item.attrs.get("h5sparse_shape"))
        return sparse.csr_matrix(
            (item["data"][:], item["indices"][:], item["indptr"][:]), shape=shape
        ).toarray()


def stored_column(path: str, table_path: str, column: str) -> list[str]:
    """Read a column of obs or var straight from the file."""
    with h5py.File(path, mode="r") as file:
        table = file[table_path]
        # A table written before 0.7 is one dataset and the column one field.
        values = table[column] if isinstance(table, h5py.Dataset) else table[column][:]
    return [x.decode() if isinstance(x, bytes) else str(x) for x in values]


def assert_reads(path, inspection, matrix, genes=slice(None)) -> None:
    """Check that the inspected keys name ``matrix``, the cells and ``genes`` in the file."""
    np.testing.assert_array_equal(stored_matrix(path, inspection.matrixKey), matrix)
    assert (inspection.nCells, inspection.nFeatures) == matrix.shape
    assert inspection.cellAttrsKey == "obs"
    assert stored_column(path, "obs", inspection.cellIdsKey) == CELLS
    table = inspection.featureAttrsKey
    assert stored_column(path, table, inspection.featureIdsKey) == GENE_IDS[genes]
    assert stored_column(path, table, inspection.featureNameKey) == GENES[genes]


@pytest.mark.parametrize("to_matrix", [sparse.csr_matrix, np.asarray])
def test_counts_in_x_are_chosen(tmp_path, to_matrix, scarf_warnings):
    counts = make_counts()
    path = write_h5ad(tmp_path / "x.h5ad", to_matrix(counts))

    inspection = inspect_h5ad(path)

    assert inspection.matrixKey == "X"
    assert inspection.matrixEncoding == (
        "csr" if sparse.issparse(to_matrix(counts)) else "dense"
    )
    assert inspection.featureAttrsKey == "var"
    assert inspection.integerLike is True
    assert_reads(path, inspection, counts)
    assert scarf_warnings == []


def test_counts_in_raw_are_chosen_when_x_is_normalized(tmp_path):
    counts = make_counts()
    path = write_h5ad(
        tmp_path / "raw.h5ad",
        sparse.csr_matrix(log_normalise(counts)),
        raw=sparse.csr_matrix(counts),
    )

    inspection = inspect_h5ad(path)

    assert inspection.matrixKey == "raw/X"
    assert inspection.featureAttrsKey == "raw/var"
    assert inspection.featureIdsKey == "gene_ids"
    assert inspection.integerLike is True
    assert_reads(path, inspection, counts)


def test_a_counts_layer_is_chosen_when_x_is_normalized(tmp_path):
    counts = make_counts()
    path = write_h5ad(
        tmp_path / "layer.h5ad",
        sparse.csr_matrix(log_normalise(counts)),
        layers={
            "counts": sparse.csr_matrix(counts),
            "scaled": sparse.csr_matrix(scale(counts)),
        },
    )

    inspection = inspect_h5ad(path)

    assert inspection.matrixKey == "layers/counts"
    assert inspection.featureAttrsKey == "var"
    assert_reads(path, inspection, counts)


def test_dense_counts_in_x_are_chosen_over_a_normalized_sparse_layer(tmp_path):
    counts = make_counts()
    path = write_h5ad(
        tmp_path / "dense.h5ad",
        counts,
        layers={"lognorm": sparse.csr_matrix(log_normalise(counts))},
    )

    inspection = inspect_h5ad(path)

    assert inspection.matrixKey == "X"
    assert inspection.matrixEncoding == "dense"
    assert_reads(path, inspection, counts)


@pytest.mark.parametrize(
    "x",
    [
        sparse.csr_matrix(log_normalise(make_counts())),
        sparse.csr_matrix((N_CELLS, N_GENES), dtype=np.float32),
        np.zeros((N_CELLS, N_GENES), dtype=np.float32),
    ],
    ids=["normalized", "empty sparse", "all zero dense"],
)
def test_spliced_counts_are_chosen_when_x_has_no_counts(tmp_path, x):
    spliced, unspliced = make_counts(0), make_counts(1)
    path = write_h5ad(
        tmp_path / "velocity.h5ad",
        x,
        layers={
            "ambiguous": sparse.csr_matrix(make_counts(2)),
            "spliced": sparse.csr_matrix(spliced),
            "unspliced": sparse.csr_matrix(unspliced),
        },
    )

    inspection = inspect_h5ad(path)

    assert inspection.matrixKey == "layers/spliced"
    assert inspection.integerLike is True
    assert_reads(path, inspection, spliced)
    assert not np.array_equal(stored_matrix(path, inspection.matrixKey), unspliced)


@pytest.mark.parametrize(
    ("x", "obsp"),
    [
        (make_counts(), {"distances": graph(1)}),
        (make_counts(), {"connectivities": graph(1), "distances": graph(2)}),
        (
            sparse.csr_matrix(log_normalise(make_counts())),
            {"connectivities": graph(1), "distances": graph(2)},
        ),
    ],
    ids=["dense X, one graph", "dense X, two graphs", "normalized X, two graphs"],
)
def test_graphs_in_obsp_are_never_the_matrix(tmp_path, x, obsp):
    path = write_h5ad(tmp_path / "graphs.h5ad", x, obsp=obsp)

    inspection = inspect_h5ad(path)

    assert inspection.matrixCandidates == ("X",)
    assert_reads(path, inspection, x.toarray() if sparse.issparse(x) else x)


def test_raw_is_chosen_from_a_file_without_counts(tmp_path):
    """Scanpy tutorial layout: raw is log-normalized, X is scaled, graphs are in obsp."""
    counts = make_counts()
    path = write_h5ad(
        tmp_path / "processed.h5ad",
        scale(counts),
        raw=sparse.csr_matrix(log_normalise(counts)),
        obsp={"connectivities": graph(1), "distances": graph(2)},
    )

    inspection = inspect_h5ad(path)

    assert inspection.matrixKey == "raw/X"
    assert inspection.featureAttrsKey == "raw/var"
    assert inspection.matrixCandidates == ("raw/X", "X")
    # The file holds no counts, and inspection says so.
    assert inspection.integerLike is False
    assert_reads(path, inspection, log_normalise(counts))


@pytest.mark.parametrize("to_matrix", [sparse.csr_matrix, np.asarray])
def test_normalized_x_alone_is_still_chosen(tmp_path, to_matrix):
    counts = make_counts()
    path = write_h5ad(tmp_path / "lognorm.h5ad", to_matrix(log_normalise(counts)))

    inspection = inspect_h5ad(path)

    assert inspection.matrixKey == "X"
    assert inspection.integerLike is False
    assert_reads(path, inspection, log_normalise(counts))


def test_a_raw_matrix_without_a_raw_table_uses_var(tmp_path):
    counts = make_counts()
    path = write_h5ad(
        tmp_path / "raw.h5ad",
        sparse.csr_matrix(log_normalise(counts)),
        raw=sparse.csr_matrix(counts),
    )
    with h5py.File(path, mode="a") as file:
        del file["raw/var"]

    inspection = inspect_h5ad(path)

    assert inspection.matrixKey == "raw/X"
    assert inspection.featureAttrsKey == "var"
    assert_reads(path, inspection, counts)


def test_features_come_from_the_table_of_the_chosen_matrix(tmp_path):
    """raw keeps every gene, X and layers/counts keep a subset of them."""
    counts = make_counts()
    adata = ad.AnnData(
        X=sparse.csr_matrix(log_normalise(counts)),
        obs=pd.DataFrame(index=CELLS),
        var=pd.DataFrame({"gene_ids": GENE_IDS}, index=GENES),
    )
    adata.layers["counts"] = sparse.csr_matrix(counts)
    adata.raw = adata
    adata = adata[:, 8:].copy()
    path = str(tmp_path / "subset.h5ad")
    adata.write_h5ad(path)

    inspection = inspect_h5ad(path)

    assert inspection.matrixKey == "layers/counts"
    assert inspection.featureAttrsKey == "var"
    assert_reads(path, inspection, counts[:, 8:], genes=slice(8, None))

    raw = inspect_h5ad(path, matrix_key="raw/X")
    assert raw.featureAttrsKey == "raw/var"
    assert raw.integerLike is False
    assert_reads(path, raw, log_normalise(counts))


def velocity_layers() -> dict:
    return {
        "spliced": sparse.csr_matrix(make_counts(0)),
        "unspliced": sparse.csr_matrix(make_counts(1)),
    }


@pytest.mark.parametrize("fixed_width", [False, True], ids=["text", "bytes"])
def test_the_older_layout_is_a_file_that_anndata_reads(tmp_path, fixed_width):
    """Anchors the hand-written layout to what anndata accepts as one."""
    counts = make_counts()
    path = write_legacy_h5ad(
        tmp_path / "legacy.h5ad",
        scale(counts)[:, 8:],
        layers={"counts": sparse.csr_matrix(counts[:, 8:])},
        raw=sparse.csr_matrix(counts),
        fixed_width=fixed_width,
    )

    with pytest.warns(Warning, match="very old version of AnnData"):
        adata = ad.read_h5ad(path)

    assert list(adata.obs_names) == CELLS
    assert list(adata.var_names) == GENES[8:]
    assert list(adata.obs["louvain"]) == [
        LEGACY_CLUSTERS[i % 3] for i in range(N_CELLS)
    ]
    np.testing.assert_array_equal(adata.layers["counts"].toarray(), counts[:, 8:])
    assert list(adata.raw.var_names) == GENES
    np.testing.assert_array_equal(adata.raw.X.toarray(), counts)

    # raw.X and layers/counts both hold counts under a conventional name, and
    # raw.X holds more of them.
    inspection = inspect_h5ad(path)
    assert inspection.matrixKey == "raw.X"
    assert inspection.matrixCandidates == ("raw.X", "layers/counts", "X")
    assert inspection.featureAttrsKey == "raw.var"
    assert_reads(path, inspection, counts)


@pytest.mark.parametrize("fixed_width", [False, True], ids=["text", "bytes"])
@pytest.mark.parametrize(
    "x",
    [sparse.csr_matrix(log_normalise(make_counts())), log_normalise(make_counts())],
    ids=["sparse X", "dense X"],
)
def test_velocity_layers_of_the_older_layout_are_chosen(tmp_path, x, fixed_width):
    path = write_legacy_h5ad(
        tmp_path / "legacy.h5ad", x, layers=velocity_layers(), fixed_width=fixed_width
    )

    inspection = inspect_h5ad(path)

    assert inspection.matrixKey == "layers/spliced"
    assert inspection.matrixEncoding == "csr"
    assert inspection.featureAttrsKey == "var"
    assert (inspection.cellIdsKey, inspection.featureIdsKey) == ("index", "gene_ids")
    assert inspection.featureNameKey == "index"
    assert inspection.categoryNamesKey == "__categories"
    assert inspection.assaySplitKey == "feature_types"
    assert inspection.suggestedAssays == {"RNA": N_GENES}
    assert_reads(path, inspection, make_counts(0))


def test_raw_counts_of_the_older_layout_are_chosen_with_the_genes_of_raw(tmp_path):
    counts = make_counts()
    path = write_legacy_h5ad(
        tmp_path / "legacy_raw.h5ad",
        scale(counts)[:, 8:],
        raw=sparse.csr_matrix(counts),
    )

    inspection = inspect_h5ad(path)

    assert inspection.matrixKey == "raw.X"
    assert inspection.featureAttrsKey == "raw.var"
    assert_reads(path, inspection, counts)

    # X fits var, which holds the last twelve genes.
    scaled = inspect_h5ad(path, matrix_key="X")
    assert scaled.featureAttrsKey == "var"
    assert_reads(path, scaled, scale(counts)[:, 8:], genes=slice(8, None))


def test_the_choice_among_counts_everywhere_fractions_and_an_empty_x(tmp_path):
    counts = make_counts()
    velocity = {
        "ambiguous": sparse.csr_matrix(make_counts(2)),
        "spliced": sparse.csr_matrix(counts),
        "unspliced": sparse.csr_matrix(make_counts(1)),
    }
    # The first values of this matrix add up to a whole number.
    halves = np.full((N_CELLS, N_GENES), 0.5, dtype=np.float32)
    halves[5, 0] = 1.0
    expected = {
        write_h5ad(
            tmp_path / "counts_everywhere.h5ad",
            sparse.csr_matrix(counts),
            layers=velocity,
        ): "X",
        write_h5ad(
            tmp_path / "halves.h5ad",
            sparse.csr_matrix(halves),
            layers={"counts": sparse.csr_matrix(counts)},
        ): "layers/counts",
        write_h5ad(
            tmp_path / "empty_x.h5ad",
            sparse.csr_matrix((N_CELLS, N_GENES), dtype=np.float32),
            layers=velocity,
        ): "layers/spliced",
    }

    assert {path: inspect_h5ad(path).matrixKey for path in expected} == expected


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (np.array([[0, 3], [1, 0]], dtype=np.int32), True),
        (np.array([[0.0, 3.0], [1.0, 0.0]], dtype=np.float32), True),
        (np.array([[True, False], [False, False]]), True),
        (np.array([[0.0, 3.0], [1.5, 0.0]], dtype=np.float32), False),
        (np.array([[0.0, 3.0], [-1.0, 0.0]], dtype=np.float32), False),
        (np.array([[0.0, 3.0], [np.nan, 0.0]], dtype=np.float32), False),
        (np.array([[0.0, 3.0], [np.inf, 0.0]], dtype=np.float32), False),
        (np.zeros((2, 2), dtype=np.float32), False),
    ],
    ids=[
        "integers",
        "whole floats",
        "booleans",
        "fraction",
        "negative",
        "nan",
        "inf",
        "zeros",
    ],
)
@pytest.mark.parametrize("to_matrix", [sparse.csr_matrix, np.asarray])
def test_x_alone_is_chosen_and_holds_counts_when_its_values_are_counts(
    tmp_path, values, expected, to_matrix
):
    path = str(tmp_path / "matrix.h5ad")
    ad.AnnData(X=to_matrix(values)).write_h5ad(path)

    inspection = inspect_h5ad(path)

    assert inspection.matrixKey == "X"
    assert inspection.integerLike is expected
