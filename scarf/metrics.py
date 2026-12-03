"""
Methods and classes for evluation
"""

from typing import Iterable, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from zarr.core import Array as zarrArrayType

from .ann import AnnStream
from .datastore.datastore import DataStore
from .harmony import import_harmonypy
from .utils import (
    logger,
    tqdmbar,
)


# LISI - The Local Inverse Simpson Index
def compute_lisi(
    distances: zarrArrayType,
    indices: zarrArrayType,
    metadata: pd.DataFrame,
    label_colnames: Iterable[str],
    perplexity: float = 30,
) -> np.ndarray:
    """Compute the Local Inverse Simpson Index (LISI) for each column in metadata.

    LISI measures how well mixed different groups of cells are in the neighborhood of each cell.
    Higher values indicate better mixing of different groups.

    Args:
        distances: Pre-computed distances between cells, stored in zarr array format
        indices: Pre-computed nearest neighbor indices, stored in zarr array format
        metadata: DataFrame containing categorical labels for each cell
        label_colnames: Column names in metadata to compute LISI for
        perplexity: Parameter controlling the effective number of neighbors (default: 30)

    Returns:
        np.ndarray: Matrix of LISI scores with shape (n_cells, n_labels)
        Each column corresponds to LISI scores for one label column in metadata

    Example:
        For metadata with a 'batch' column having 3 categories:
        - LISI ≈ 3: Cell has neighbors from all 3 batches (well mixed)
        - LISI ≈ 1: Cell has neighbors from only 1 batch (poorly mixed)

    References:
        Korsunsky et al. 2019 doi: 10.1038/s41592-019-0619-0
    """

    # The nearest neighbour of every cell is the cell itself
    distances = distances[:, 1:].T
    indices = indices[:, 1:].T
    lisi = np.zeros((metadata.shape[0], len(label_colnames)))
    for n, label in enumerate(label_colnames):
        logger.info(f"Computing LISI for {label}")
        labels = pd.Categorical(metadata[label])
        # Scarf has always passed the number of categories as the perplexity and
        # `perplexity` as the tolerance, so this keeps LISI scores as they were.
        simpson = compute_simpson(
            distances,
            indices,
            labels,
            perplexity=len(labels.categories),
            tol=perplexity,
        )
        lisi[:, n] = 1 / simpson
    return lisi


def compute_simpson(
    distances: np.ndarray,
    indices: np.ndarray,
    labels: pd.Categorical,
    perplexity: float,
    tol: float = 1e-5,
) -> np.ndarray:
    """Compute Simpson's diversity index with Gaussian kernel weighting.

    This function implements the core calculation for LISI, computing a diversity score
    based on the distribution of categories in each cell's neighborhood. The calculation is
    done by the optional `harmonypy` package (install it with: pip install scarf[harmony]).

    Args:
        distances: Distance matrix between points, shape (n_neighbors, n_points)
        indices: Index matrix for nearest neighbors, shape (n_neighbors, n_points)
        labels: Categorical labels for each point
        perplexity: Target perplexity for Gaussian kernel
        tol: Convergence tolerance for perplexity calibration (default: 1e-5)

    Returns:
        np.ndarray: Array of Simpson's diversity indices, one per point
    """
    harmonypy = import_harmonypy()
    return harmonypy.lisi.compute_simpson(
        distances, indices, labels, len(labels.categories), perplexity, tol
    )


# SILHOUETTE SCORE - The Silhouette Score
def calculate_top_k_neighbor_distances(
    matrix_a: np.ndarray, matrix_b: np.ndarray, k: int
) -> np.ndarray:
    """Calculate distances to k nearest neighbors between two sets of points.

    For each point in matrix_a, finds the k nearest neighbors in matrix_b
    and returns their distances.

    Args:
        matrix_a: First set of points, shape (m, d)
        matrix_b: Second set of points, shape (n, d)
        k: Number of nearest neighbors to find

    Returns:
        np.ndarray: Matrix of shape (m, k) containing the distances to the
        k nearest neighbors in matrix_b for each point in matrix_a

    Raises:
        AssertionError: If matrices don't have the same number of features
    """
    # Check if the matrices have the same number of features (d)
    assert matrix_a.shape[1] == matrix_b.shape[1], (
        "Matrices must have the same number of features"
    )

    # Ensure k is not larger than the number of points in matrix_b
    k = min(k, matrix_b.shape[0])

    # Calculate squared Euclidean distances
    a_squared = np.sum(np.square(matrix_a), axis=1, keepdims=True)
    b_squared = np.sum(np.square(matrix_b), axis=1)

    # Use broadcasting to compute pairwise distances
    distances = a_squared + b_squared - 2 * np.dot(matrix_a, matrix_b.T)

    # Use np.maximum to avoid small negative values due to floating point errors
    distances = np.maximum(distances, 0)

    # Find the k smallest distances for each point in matrix_a
    top_k_distances = np.partition(distances, k, axis=1)[:, :k]

    # Calculate the square root to get Euclidean distances
    return np.sqrt(top_k_distances)


def process_cluster(
    cluster_cells: np.ndarray,
    hvg_data: Union[np.ndarray, zarrArrayType],
    ann_obj: AnnStream,
    k: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Process a cluster of cells to prepare data for silhouette scoring.

    Randomly splits cluster cells into two groups and applies dimensionality reduction.

    Args:
        cluster_cells: Indices of cells belonging to the cluster
        hvg_data: Expression data for highly variable genes
        ann_obj: Object containing dimensionality reduction method
        k: Number of cells to sample from cluster

    Returns:
        Tuple[np.ndarray, np.ndarray]: Two arrays containing reduced data for
        different subsets of cells from the cluster
    """
    np.random.shuffle(cluster_cells)
    data_cells = np.array(
        [ann_obj.reducer(hvg_data[i]) for i in sorted(cluster_cells[:k])]
    )
    data_cells_2 = np.array(
        [ann_obj.reducer(hvg_data[i]) for i in sorted(cluster_cells[k : 2 * k])]
    )
    return data_cells, data_cells_2


def silhouette_scoring(
    ds: DataStore,
    ann_obj: AnnStream,
    hvg_data: Union[np.ndarray, zarrArrayType],
    assay_type: str,
    res_label: str,
    cell_key: str = "I",
) -> np.ndarray:
    """Compute modified silhouette scores for clusters in single-cell data.

    Two samples of up to 11 cells are drawn from every cluster. The score of a
    cluster compares the distances between its two samples with the distances
    from its first sample to the nearest other cluster, which is the cluster
    whose sample is closest.

    Args:
        ds: DataStore object containing cell metadata
        ann_obj: Object containing dimensionality reduction method
        hvg_data: Normalized data of the cells of `cell_key`, which `ann_obj` reduces
        assay_type: Name of the assay. The cluster labels are read from the
            cell metadata column `<assay_type>_<res_label>`
        res_label: Label for clustering resolution
        cell_key: Cell key of the graph that the clusters are scored on

    Returns:
        np.ndarray: Array of silhouette scores, one for each cluster in the
        sorted order of the cluster labels

    Raises:
        ValueError: If the cluster labels are not found, do not cover the cells
            of `hvg_data`, or hold fewer than two clusters

    Notes:
        Scores are calculated using a sampling approach for efficiency.
        NaN values indicate clusters that couldn't be scored due to size constraints.
    """
    column = f"{assay_type}_{res_label}"
    if column not in ds.cells.columns:
        raise ValueError(
            f"The cell metadata has no column '{column}' to read the cluster labels from. "
            f"`res_label` is the column name without the assay name: '{res_label}' was given."
        )
    clusters = ds.cells.fetch(column, key=cell_key)
    if clusters.shape[0] != hvg_data.shape[0]:
        raise ValueError(
            f"The column '{column}' has {clusters.shape[0]} cluster labels for cell key '{cell_key}', "
            f"but the data to score has {hvg_data.shape[0]} cells."
        )
    cluster_ids = np.unique(clusters)
    if len(cluster_ids) < 2:
        raise ValueError(
            f"Silhouette scores compare clusters, and the column '{column}' holds {len(cluster_ids)} "
            f"cluster for cell key '{cell_key}'. At least two are needed."
        )

    samples = []
    for cluster_id in tqdmbar(cluster_ids, desc="Calculating Silhouette Scores"):
        cluster_cells = np.where(clusters == cluster_id)[0]
        # Each cluster is sampled at its own size, so a small cluster does not
        # shrink the samples of the others.
        k = min(11, len(cluster_cells) // 2)
        if k < 2:
            logger.warning(
                f"Cluster {cluster_id} has fewer than 4 cells, which is too few to sample twice. "
                "It gets no score."
            )
            samples.append(None)
        else:
            samples.append(process_cluster(cluster_cells, hvg_data, ann_obj, k))

    score = []
    for n, sample in enumerate(samples):
        if sample is None:
            score.append(np.nan)
            continue
        data_this_cells, data_this_cells_2 = sample
        self_dist = calculate_top_k_neighbor_distances(
            data_this_cells, data_this_cells_2, data_this_cells_2.shape[0] - 1
        ).mean()
        # The nearest cluster is the other cluster whose sample is closest
        other_dists = [
            calculate_top_k_neighbor_distances(
                data_this_cells, other[0], other[0].shape[0] - 1
            ).mean()
            for m, other in enumerate(samples)
            if m != n and other is not None
        ]
        if len(other_dists) == 0:
            logger.warning(
                f"Cluster {cluster_ids[n]} has no other cluster of at least 4 cells to compare with. "
                "It gets no score."
            )
            score.append(np.nan)
            continue
        other_dist = min(other_dists)
        score.append((other_dist - self_dist) / max(self_dist, other_dist))

    return np.array(score)


def integration_score(
    batch_labels: Sequence[np.ndarray], metric: str = "ari"
) -> Optional[float]:
    """Calculate integration score between two sets of batch labels.

    Args:
        batch_labels: Sequence containing two arrays of batch labels to compare
        metric: Metric to use for comparison, one of:
            - 'ari': Adjusted Rand Index
            - 'nmi': Normalized Mutual Information

    Returns:
        Optional[float]: Integration score between 0 and 1, or None if metric
        is not recognized

    Notes:
        Higher scores indicate better agreement between batch labels,
        suggesting more effective batch integration.
    """
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    if metric == "ari":
        return adjusted_rand_score(batch_labels[0], batch_labels[1])
    elif metric == "nmi":
        return normalized_mutual_info_score(batch_labels[0], batch_labels[1])
    else:
        logger.error(
            f"Metric {metric} not recognized. Please choose from 'ari', 'nmi', 'calinski_harabasz', or 'davies_bouldin'."
        )
        return None
