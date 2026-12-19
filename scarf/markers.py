"""Module to find biomarkers."""

from typing import Optional

import numpy as np
import pandas as pd
from numba import jit
from scipy.stats import linregress, norm
from scipy.stats import rankdata

from scarf.assay import Assay, RNAassay, norm_lib_size
from scarf.marker_statistics import marker_statistics
from scarf.utils import logger, member_names, tqdmbar


def read_prenormed_batches(store, cell_idx: np.ndarray, batch_size: int, desc: str):
    batch = {}
    for i in tqdmbar(member_names(store), desc=desc):
        batch[int(i)] = store[i][:][cell_idx]
        if len(batch) == batch_size:
            yield pd.DataFrame(batch)
            batch = {}
    if len(batch) > 0:
        yield pd.DataFrame(batch)


def mannwhitneyu_from_ranks(ranked_df, groups, group_set):
    """
    Vectorized Mann-Whitney U test using pre-computed ranks with tie correction.

    This function calculates two-sided p-values by reusing rank data that has 
    already been computed, avoiding redundant ranking operations. Includes tie 
    correction which is critical for zero-inflated data (e.g., scRNA-seq) where 
    many values are identical.

    Args:
        ranked_df: DataFrame with ranks (same shape as original data)
        groups: Array of group labels for each sample
        group_set: Sorted array of unique group labels

    Returns:
        DataFrame of two-sided p-values (groups x features)
    """
    n_total = len(groups)

    # Calculate rank sums for each group and feature (vectorized)
    rank_sums = ranked_df.groupby(groups).sum().reindex(group_set)

    # Group sizes
    group_counts = pd.Series(groups).value_counts().reindex(group_set).values

    # Calculate tie correction factor for each feature (column)
    # This is critical for zero-inflated data where many cells have the same value
    # T = Σ(t³ - t) / (n * (n - 1)) where t is the size of each tied group
    tie_corrections = np.zeros(ranked_df.shape[1])
    
    for col_idx in range(ranked_df.shape[1]):
        ranks = ranked_df.iloc[:, col_idx].values
        # Count occurrences of each unique rank
        unique_ranks, counts = np.unique(ranks, return_counts=True)
        if len(unique_ranks) == 1:
            tie_corrections[col_idx] = n_total + 1
            continue
        # Only tied ranks (appearing more than once) contribute to correction
        tied_counts = counts[counts > 1].astype(float)
        if len(tied_counts) > 0:
            # Σ(t³ - t) for all tied groups
            tie_sum = np.sum(tied_counts ** 3 - tied_counts)
            # Normalize by n*(n-1) to get the correction term
            tie_corrections[col_idx] = tie_sum / (n_total * (n_total - 1))

    pvals = {}

    for idx, cluster in enumerate(group_set):
        n1 = group_counts[idx]  # Size of current cluster
        n2 = n_total - n1  # Size of rest

        # Get rank sum for this cluster (vectorized across all features)
        R1 = rank_sums.iloc[idx].values

        # Calculate U statistic from rank sum
        # U = R1 - n1*(n1+1)/2
        U1 = R1 - (n1 * (n1 + 1)) / 2

        # Mean of U under null hypothesis
        mu_U = (n1 * n2) / 2

        # Standard deviation of U with tie correction
        # Without ties: σ = sqrt(n1*n2*(n+1)/12)
        # With ties: σ = sqrt((n1*n2/12) * ((n+1) - T))
        # where T = Σ(t³-t)/(n*(n-1))
        sigma_U = np.sqrt((n1 * n2 / 12) * ((n_total + 1) - tie_corrections))

        # Continuity correction for normal approximation
        # Reduces bias when approximating discrete distribution with continuous
        distance = np.maximum(np.abs(U1 - mu_U) - 0.5, 0)
        z = np.divide(
            distance, sigma_U, out=np.zeros_like(sigma_U), where=sigma_U != 0
        )

        # Two-sided p-value: test if cluster is different (either direction)
        # P(|U - μ| > |observed - μ|) = 2 * P(Z > |z|)
        pvals[cluster] = 2 * norm.sf(np.abs(z))

    return pd.DataFrame(pvals, index=ranked_df.columns).T


def can_rank_stored_counts(assay: Assay) -> bool:
    """Tells whether `marker_statistics` gives the marker statistics of an assay.

    It does for an RNA assay that normalizes its stored counts by library size.
    The values of any other assay are ranked as `Assay.normed` returns them.

    Args:
        assay: The assay of the marker search.

    Returns:
        Whether to compute the statistics with `marker_statistics`.
    """
    dtype = assay._counts.dtype
    return (
        type(assay) is RNAassay
        and assay.normMethod is norm_lib_size
        and assay.rawData is getattr(assay, "_stored_raw_data", None)
        and dtype.isnative
        and (dtype.kind in "iu" or dtype in (np.float32, np.float64))
    )


def find_markers_by_rank(
    assay: Assay,
    group_key: str,
    cell_key: str,
    feat_key: str,
    batch_size: int,
    use_prenormed: bool,
    prenormed_store: Optional[str],
    n_threads: int,
    **norm_params,
) -> dict:
    """Identify marker genes/features for given groups using a rank-based approach.

    Uses a two-sided Mann-Whitney U test with tie correction to identify genes
    that are differentially expressed (either up or down) in each group compared
    to all other groups.

    The statistics of an RNA assay that normalizes its stored counts by library
    size come from `marker_statistics`, which reads each stored chunk once and
    runs on `n_threads` threads. Any other assay is read `batch_size` features
    at a time through `iter_normed_feature_wise`.

    Args:
        assay: An Assay object containing the data to analyze
        group_key: Column name in cell metadata containing group labels
        cell_key: Column name in cell metadata indicating which cells to use
        feat_key: Column name in feature metadata indicating which features to analyze
        batch_size: Number of features to process at once. Not used by `marker_statistics`.
        use_prenormed: Whether to use pre-normalized data if available
        prenormed_store: Name of the store containing pre-normalized data
        n_threads: Number of threads of `marker_statistics` or of the search with `use_prenormed`
        **norm_params: Additional parameters to pass to normalization functions

    Returns:
        dict: Dictionary containing marker analysis results for each group, with statistics
              like fold changes, two-sided p-values, and effect sizes
    """

    from joblib import Parallel, delayed

    def calc(vdf):
        # Rank data once for all subsequent calculations
        ranked_vdf = vdf.rank(method="dense")
        ranked_vdf_average = vdf.rank(method="average")

        # Calculate normalized mean ranks
        r = ranked_vdf.groupby(groups).mean().reindex(group_set)
        r = r / r.sum()

        g = np.array([pd.Series(groups).value_counts().reindex(group_set).values]).T
        g_o = len(groups) - g

        s = vdf.groupby(groups).sum().reindex(group_set)
        m = s / g
        m_o = (s.sum() - s) / g_o

        s = (vdf > 0).groupby(groups).sum().reindex(group_set)
        e = s / g
        e_o = (s.sum() - s) / g_o

        fc = (m / m_o).fillna(0)

        # Vectorized Mann-Whitney U test using pre-computed ranks
        pvals = mannwhitneyu_from_ranks(ranked_vdf_average, groups, group_set)

        return np.array(
            [
                r.values,
                m.values,
                m_o.values,
                e.values,
                e_o.values,
                fc.values,
                pvals.values,
            ]
        ).T

    @jit(nopython=True)
    def calc_rank_mean(v):
        """Calculates the mean rank of the data."""
        r = np.ones(n_groups)
        for x in range(n_groups):
            r[x] = v[int_indices == x].mean()
        return r / r.sum()

    @jit(nopython=True)
    def calc_frac_fc(v):
        """Calculates the mean rank of the data."""
        m = np.zeros(n_groups)
        m_o = np.zeros(n_groups)
        e = np.zeros(n_groups)
        e_o = np.zeros(n_groups)
        fc = np.zeros(n_groups)
        for x in range(n_groups):
            i = int_indices == x
            m[x] = v[i].mean()
            m_o[x] = v[~i].mean()
            e[x] = v[i].nonzero()[0].shape[0] / i.sum()
            e_o[x] = v[~i].nonzero()[0].shape[0] / (i.shape[0] - i.sum())
            if m_o[x] == 0:
                fc[x] = 100.100
            else:
                fc[x] = m[x] / (m_o[x])
        return m, m_o, e, e_o, fc

    def prenormed_mean_rank_wrapper(gene_idx):
        d = prenormed_store[gene_idx][:][cell_idx]
        r = calc_rank_mean(rankdata(d, method="dense"))
        m, m_o, e, e_o, fc = calc_frac_fc(d)
        # Calculate p-values for this single feature
        ranked_d = rankdata(d, method="average").reshape(-1, 1)
        ranked_df = pd.DataFrame(ranked_d)
        pvals_df = mannwhitneyu_from_ranks(ranked_df, groups, group_set)
        p = pvals_df.iloc[:, 0].values  # Extract p-values for all groups
        return gene_idx, np.vstack([r, m, m_o, e, e_o, fc, p])

    groups = assay.cells.fetch(group_key, cell_key)
    group_set = np.array(sorted(set(groups)))
    n_groups = len(group_set)
    idx_map = dict(zip(group_set, range(n_groups)))
    int_indices = np.array([idx_map[x] for x in groups])
    out_cols = [
        "feature_index",
        "score",
        "mean",
        "mean_rest",
        "frac_exp",
        "frac_exp_rest",
        "fold_change",
        "p_value",
    ]
    if use_prenormed:
        if prenormed_store is None:
            if "prenormed" in assay.z:
                prenormed_store = assay.z["prenormed"]
            else:
                raise ValueError(
                    "Could not find prenormed values. Run with use_prenormed=False or create pre-normed values."
                )

        results = {x: [] for x in group_set}
        cell_idx = assay.cells.active_index(cell_key)
        batch_iterator = tqdmbar(member_names(prenormed_store), desc="Finding markers")
        temp = Parallel(n_jobs=n_threads)(
            delayed(prenormed_mean_rank_wrapper)(i) for i in batch_iterator
        )
        for i in temp:
            for j, k in zip(group_set, i[1].T):
                results[j].append([i[0]] + list(k))
        for i in results:
            results[i] = (
                pd.DataFrame(results[i], columns=out_cols)
                .sort_values(by="score", ascending=False)
                .round(5)
            )
        return results
    else:
        feat_index = assay.feats.active_index(feat_key)
        if can_rank_stored_counts(assay):
            cell_idx = assay.cells.active_index(cell_key)
            # `normed` leaves the value that divides the counts of each cell
            # in `assay.scalar`.
            assay.normed(cell_idx=cell_idx, feat_idx=feat_index, **norm_params)
            temp = marker_statistics(
                counts=assay._counts,
                cell_idx=cell_idx,
                feat_idx=feat_index,
                cell_groups=int_indices,
                n_groups=n_groups,
                cell_divisor=assay.scalar,
                size_factor=assay.sf,
                log_transform=bool(norm_params.get("log_transform", False)),
                n_threads=n_threads,
            )
        else:
            batch_iterator = assay.iter_normed_feature_wise(
                cell_key=cell_key,
                feat_key=feat_key,
                batch_size=batch_size,
                msg="Finding markers",
                **norm_params,
            )
            temp = np.vstack([calc(x) for x in batch_iterator])
        results = {}
        pval_col = "p_value"
        for n, i in enumerate(group_set):
            df = pd.DataFrame(
                temp[:, n, :], columns=out_cols[1:], index=feat_index
            ).sort_values(by="score", ascending=False)
            
            cols_to_round = [col for col in df.columns if col != pval_col]
            df.loc[:, cols_to_round] = df.loc[:, cols_to_round].round(5)
            results[i] = df

            results[i]["feature_index"] = results[i].index
            results[i] = results[i][out_cols]
        return results


def find_markers_by_regression(
    assay: Assay,
    cell_key: str,
    feat_key: str,
    regressor: np.ndarray,
    min_cells: int,
    batch_size: int = 50,
    **norm_params,
) -> pd.DataFrame:
    """Find features that correlate with a continuous variable using linear regression.

    Args:
        assay: An Assay object containing the data to analyze
        cell_key: Column name in cell metadata indicating which cells to use
        feat_key: Column name in feature metadata indicating which features to analyze
        regressor: 1D numpy array containing the continuous variable to correlate against
        min_cells: Minimum number of cells where feature must be expressed to be analyzed
        batch_size: Number of features to process at once for memory efficiency
        **norm_params: Additional parameters to pass to normalization functions

    Returns:
        pd.DataFrame: DataFrame containing correlation results with columns:
            - r_value: Pearson correlation coefficient
            - p_value: Statistical significance of correlation
    """

    # A cell without a regressor value cannot enter the regression. One NaN would turn every result into NaN.
    has_value = ~pd.isna(np.asarray(regressor))
    n_without_value = int((~has_value).sum())
    if n_without_value == len(regressor):
        raise ValueError(
            f"None of the {len(regressor)} cells of cell key '{cell_key}' has a regressor value, so no "
            f"regression can be calculated."
        )
    if n_without_value > 0:
        logger.warning(
            f"{n_without_value} of the {len(regressor)} cells of cell key '{cell_key}' have no regressor "
            f"value (NaN). These cells are left out of the regression."
        )
        regressor = np.asarray(regressor)[has_value]

    res = {}
    for df in assay.iter_normed_feature_wise(
        cell_key=cell_key,
        feat_key=feat_key,
        batch_size=batch_size,
        msg="Finding correlated features",
        **norm_params,
    ):
        if n_without_value > 0:
            df = df[has_value]
        for i in df:
            v = df[i].values
            if (v > 0).sum() > min_cells:
                lin_obj = linregress(regressor, v)
                res[i] = (lin_obj.rvalue, lin_obj.pvalue)
            else:
                res[i] = (0, 1)
    res = pd.DataFrame(res, index=["r_value", "p_value"]).T
    return res


def knn_clustering(
    d_array, n_neighbours: int, n_clusters: int, n_threads: int, ann_params: dict = None
) -> np.ndarray:
    """

    Args:
        d_array: 2D numpy array of data to cluster (n_samples x n_features)
        n_neighbours: Number of nearest neighbors to use for building the graph
        n_clusters: Number of clusters to generate
        n_threads: Number of threads to use for parallel processing
        ann_params: Dictionary of parameters for approximate nearest neighbor search.
                   See default_ann_params in function for available options.

    Returns:
        np.ndarray: 1D array of cluster assignments (integers from 1 to n_clusters)
    """

    from .ann import instantiate_knn_index, fix_knn_query
    from .utils import controlled_compute, tqdmbar, show_dask_progress
    from scipy.sparse import csr_matrix

    def make_knn_mat(data, k, t):
        """Create a sparse KNN adjacency matrix from the input data.

        Args:
            data: Input data array to build KNN graph from
            k: Number of nearest neighbors to find for each point
            t: Number of threads to use for parallel processing

        Returns:
            scipy.sparse.csr_matrix: Sparse adjacency matrix representing the KNN graph
        """

        for i in tqdmbar(data.blocks, desc="Fitting KNNs", total=data.numblocks[0]):
            i = controlled_compute(i, t)
            ann_idx.add_items(i)
        s, e = 0, 0
        indices = []
        for i in tqdmbar(
            data.blocks, desc="Identifying feature KNNs", total=data.numblocks[0]
        ):
            e += i.shape[0]
            i = controlled_compute(i, t)
            inds, d = ann_idx.knn_query(i, k=k + 1)
            inds, _, _ = fix_knn_query(inds, d, np.arange(s, e))
            indices.append(inds)
            s = e
        indices = np.vstack(indices)
        assert indices.shape[0] == data.shape[0]

        return csr_matrix(
            (
                np.ones(indices.shape[0] * indices.shape[1]),
                (
                    np.repeat(range(indices.shape[0]), indices.shape[1]),
                    indices.flatten(),
                ),
            ),
            shape=(indices.shape[0], indices.shape[0]),
        )

    def make_clusters(mat, nc):
        """Generate clusters from a KNN adjacency matrix using hierarchical clustering.

        Args:
            mat: Sparse adjacency matrix representing the KNN graph
            nc: Number of clusters to generate

        Returns:
            np.ndarray: Cluster assignments for each point
        """
        import sknetwork as skn

        paris = skn.hierarchy.Paris(reorder=False)
        logger.info("Performing clustering, this might take a while...")
        dendrogram = paris.fit_transform(mat)
        return skn.hierarchy.cut_straight(dendrogram, n_clusters=nc)

    def fix_cluster_order(data, clusters, t):
        """Reorder cluster labels based on feature expression patterns.

        Args:
            data: Original data array used for clustering
            clusters: Initial cluster assignments
            t: Number of threads to use for parallel processing

        Returns:
            np.ndarray: Reordered cluster assignments (1-based indexing)
        """

        idxmax = show_dask_progress(data.argmax(axis=1), "Sorting clusters", t)
        cmm = pd.DataFrame([idxmax, clusters]).T.groupby(1).median()[0]
        cmm = cmm.sort_values(kind="stable")
        return (
            pd.Series(clusters)
            .replace(dict(zip(cmm.index, range(1, 1 + len(cmm)))))
            .values
        )

    default_ann_params = {
        "space": "l2",
        "dim": d_array.shape[1],
        "max_elements": d_array.shape[0],
        "ef_construction": 80,
        "M": 50,
        "random_seed": 444,
        "ef": 80,
        "num_threads": 1,
    }
    if ann_params is None:
        ann_params = {}
    default_ann_params.update(ann_params)
    ann_idx = instantiate_knn_index(**default_ann_params)
    clusters = make_clusters(make_knn_mat(d_array, n_neighbours, n_threads), n_clusters)
    n_found = len(np.unique(clusters))
    if n_found != n_clusters:
        raise ValueError(
            f"The clustering gave {n_found} clusters, not the {n_clusters} asked for with `n_clusters`. This "
            f"happens when many of the {d_array.shape[0]} rows are copies of each other or hold NaN."
        )
    return fix_cluster_order(d_array, clusters, n_threads)
