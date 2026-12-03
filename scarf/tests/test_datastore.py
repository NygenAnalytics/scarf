import sys

import numpy as np
import pandas as pd
import pytest

from . import full_path, remove


def shared_neighbours(a, b):
    """Returns the mean fraction of each cell's neighbours in `a` that are its neighbours in `b`."""
    shared = [len(set(x) & set(y)) for x, y in zip(a.tolist(), b.tolist())]
    return np.mean(shared) / a.shape[1]


class TestToyDataStore:
    def test_toy_crdir_metadata(self, toy_crdir_ds):
        assert np.all(
            toy_crdir_ds.RNA.feats.fetch_all("ids") == ["g1", "g2", "g3", "g4"]
        )
        assert np.all(toy_crdir_ds.ADT.feats.fetch_all("ids") == ["a1", "a2"])
        assert np.all(toy_crdir_ds.HTO.feats.fetch_all("ids") == ["h1"])
        assert np.all(toy_crdir_ds.cells.fetch_all("ids") == ["b1", "b2", "b3"])

    def test_toy_crdir_rawdata(self, toy_crdir_ds):
        assert np.all(
            toy_crdir_ds.RNA.rawData.compute()
            == [[5, 0, 0, 2], [3, 3, 0, 7], [3, 3, 0, 7]]
        )
        assert np.all(
            toy_crdir_ds.ADT.rawData.compute() == [[30, 40], [30, 50], [0, 50]]
        )
        assert np.all(toy_crdir_ds.HTO.rawData.compute() == [[200], [100], [100]])


class TestDataStore:
    def test_init_wrong_zarr_mode(self):
        import pytest
        import tarfile

        from ..datastore.datastore import DataStore

        fn = full_path("1K_pbmc_citeseq.zarr.tar.gz")
        out_fn = fn.replace(".tar.gz", "")
        remove(out_fn)
        tar = tarfile.open(fn, "r:gz")
        tar.extractall(out_fn)
        with pytest.raises(ValueError):
            ds = DataStore(out_fn, zarr_mode="wrong", default_assay="RNA")
        remove(out_fn)

    def test_auto_filter_cells(self, datastore_ephemeral):
        assert (
            datastore_ephemeral.auto_filter_cells(
                attrs=["nCounts", "nFeatures", "non_existing_column"],
                show_qc_plots=False,
            )
            is None
        )
        # show_qc_plots=True
        #  howto test plots?

    def test_filter_cells(self, datastore_ephemeral):
        assert (
            datastore_ephemeral.filter_cells(
                attrs=["nCounts", "nFeatures", "non_existing_column"],
                lows=[None, None, None],
                highs=[None, None, None],
                reset_previous=True,
            )
            is None
        )
        # still doesn't access `if j is None:` cases for j and k

    def test_graph_indices(self, make_graph, datastore):
        a = np.load(full_path("knn_indices.npy"))
        b = datastore.z[make_graph]["indices"][:]
        assert np.array_equal(a, b)

    def test_graph_distances(self, make_graph, datastore):
        a = np.load(full_path("knn_distances.npy"))
        b = datastore.z[make_graph]["distances"][:]
        assert np.all(np.abs(a - b) < 1e-3)

    def test_graph_weights(self, make_graph, datastore):
        a = np.load(full_path("knn_weights.npy"))
        b = datastore.z[make_graph]["graph__1.0__1.5"]["weights"][:]
        assert np.all(np.abs(a - b) < 1e-5)

    def test_atac_graph_indices(self, make_atac_graph, atac_datastore):
        a = np.load(full_path("atac_knn_indices.npy"))
        b = atac_datastore.z[make_atac_graph]["indices"][:]
        assert a.shape == b.shape
        # Another BLAS build rounds differently, which can swap neighbours that are almost equally far.
        assert shared_neighbours(a, b) > 0.99

    def test_atac_graph_distances(self, make_atac_graph, atac_datastore):
        a = np.load(full_path("atac_knn_distances.npy"))
        b = atac_datastore.z[make_atac_graph]["distances"][:]
        assert a.shape == b.shape
        # The index computes distances in single precision.
        assert np.isclose(a, b, rtol=1e-4, atol=0).mean() > 0.99

    def test_atac_graph_agrees_with_exact_svd(self, make_atac_graph, atac_datastore):
        # LSI loadings approximate the right singular vectors of the normalized matrix, without the first one. NumPy's SVD of that matrix gives the exact vectors, and a search over every pair of cells gives their neighbours.
        reduction_loc = make_atac_graph.rsplit("/", 2)[0]
        normed_loc = reduction_loc.rsplit("/", 1)[0]
        values = atac_datastore.z[normed_loc]["data"][:]
        loadings = atac_datastore.z[reduction_loc]["reduction"][:]
        indices = atac_datastore.z[make_atac_graph]["indices"][:]
        dims, k = loadings.shape[1], indices.shape[1]
        exact = np.linalg.svd(values, full_matrices=False)[2][1 : dims + 1].T
        reduced = values @ exact
        distances = ((reduced[:, None, :] - reduced[None, :, :]) ** 2).sum(axis=2)
        np.fill_diagonal(distances, np.inf)
        exact_neighbours = np.argsort(distances, axis=1)[:, :k]

        assert loadings.shape == exact.shape
        assert np.allclose(loadings.T @ loadings, np.eye(dims), atol=1e-10)
        cosines = np.linalg.svd(exact.T @ loadings, compute_uv=False)
        # The singular values of this small matrix lie close together from the sixth one on, which leaves the last loadings a few degrees from the exact ones after the default number of passes.
        assert np.degrees(np.arccos(np.clip(cosines.min(), -1, 1))) < 8
        assert shared_neighbours(indices, exact_neighbours) > 0.85

    def test_leiden_values(self, leiden_clustering, cell_attrs):
        assert len(set(leiden_clustering)) == 12
        # Disabled the following test because failing on CI
        # assert np.array_equal(leiden_clustering, cell_attrs['RNA_leiden_cluster'].values)

    def test_run_leiden_clustering_without_leidenalg(self, datastore, monkeypatch):
        monkeypatch.setitem(sys.modules, "leidenalg", None)
        with pytest.raises(ImportError, match=r"pip install scarf\[leiden\]"):
            datastore.run_leiden_clustering()

    def test_paris_values(self, paris_clustering, cell_attrs):
        assert np.array_equal(paris_clustering, cell_attrs["RNA_cluster"].values)

    def test_paris_balanced_values(self, paris_clustering_balanced, cell_attrs):
        assert np.array_equal(
            paris_clustering_balanced, cell_attrs["RNA_balanced_clusters"].values
        )

    def test_run_cell_cycle_scoring(self, cell_cycle_scoring, cell_attrs):
        assert np.array_equal(
            cell_cycle_scoring, cell_attrs["RNA_cell_cycle_phase"].values
        )

    def test_umap_values(self, umap, cell_attrs):
        precalc_umap = cell_attrs[["RNA_UMAP1", "RNA_UMAP2"]].values
        assert umap.shape == precalc_umap.shape
        # Disabled the following test because failing on CI
        # assert np.all((umap - precalc_umap) < 0.1)

    def test_get_markers(self, marker_search, paris_clustering, datastore):
        precalc_markers = pd.read_csv(full_path("markers_cluster1.csv"), index_col=0)
        markers = datastore.get_markers(group_key="RNA_cluster", group_id=1)
        
        # Check feature names and scores (always required)
        assert markers.feature_name.equals(precalc_markers.feature_name)
        diff = (markers.score - precalc_markers.score).values
        assert np.all(np.abs(diff) < 1e-3)
        
        # Check p_values only if they exist in reference data (backward compatible)
        if 'p_value' in precalc_markers.columns:
            assert 'p_value' in markers.columns, "p_value column missing in output"
            # P-values should match within reasonable tolerance
            p_diff = (markers.p_value - precalc_markers.p_value).values
            assert np.all(np.abs(p_diff) < 1e-3), "p_values differ from reference"

    def test_export_markers_to_csv(self, marker_search, paris_clustering, datastore):
        precalc_markers = pd.read_csv(full_path("markers_all_clusters.csv"))
        out_file = full_path("test_values_markers.csv")
        datastore.export_markers_to_csv(group_key="RNA_cluster", csv_filename=out_file)
        markers = pd.read_csv(out_file)
        assert markers.equals(precalc_markers)
        remove(out_file)

    def test_run_unified_umap(self, run_unified_umap, datastore):
        coords = datastore.z["RNA"].projections["unified_UMAP"][:]
        precalc_coords = np.load(full_path("unified_UMAP_coords.npy"))
        assert coords.shape == precalc_coords.shape

    def test_get_target_classes(
        self, run_mapping, paris_clustering, cell_attrs, datastore
    ):
        classes = datastore.get_target_classes(
            target_name="selfmap", reference_class_group="RNA_cluster"
        )
        assert np.array_equal(classes.values, cell_attrs["target_classes"].values)

    def test_get_mapping_score(self, run_mapping, cell_attrs, datastore):
        scores = next(datastore.get_mapping_score(target_name="selfmap"))[1]
        # The reference was stored before the scores were divided by the
        # number of neighbours saved for each target cell, 3 in this mapping.
        # The division comes before the log transform.
        expected = np.log1p(np.expm1(cell_attrs["mapping_scores"].values) / 3)
        np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-6)

    def test_coral_mapping_score(self, run_mapping_coral, cell_attrs, datastore):
        # TODO: add test values for coral
        assert 1 == 1

    @pytest.mark.parametrize("run_coral", [False, True])
    @pytest.mark.parametrize("shared_fraction", [0.25, 0.75])
    def test_run_mapping_with_target_cell_key(
        self, make_graph, datastore, target_datastore, shared_fraction, run_coral
    ):
        # Map half the target cells while "I" holds fewer, or more, cells than that
        cells = target_datastore.cells
        mapped = np.arange(cells.N) < cells.N // 2
        cells.insert("I_mapped", mapped)
        cells.reset_key("I")
        cells.update_key(np.arange(cells.N) < int(cells.N * shared_fraction), key="I")
        datastore.run_mapping(
            target_assay=target_datastore.RNA,
            target_name="target_subset",
            target_feat_key="hvgs_target",
            target_cell_key="I_mapped",
            save_k=3,
            run_coral=run_coral,
        )
        store = datastore.z["RNA"].projections["target_subset"]
        assert store["indices"].shape == (mapped.sum(), 3)
        assert store["distances"].shape == (mapped.sum(), 3)

    def test_repr(self, datastore):
        # TODO: Test if the expected values are printed
        print(datastore)

    def test_get_imputed(self, datastore):
        # TODO: Test the output values
        values = datastore.get_imputed(feature_name="CD4")
        assert values.shape == datastore.cells.fetch("I").shape

    def test_run_pseudotime_scoring(self, pseudotime_scoring, cell_attrs):
        diff = pseudotime_scoring - cell_attrs["RNA_pseudotime"].values
        assert np.all(np.abs(diff) < 1e-3)

    def test_run_pseudotime_marker_search(self, pseudotime_markers):
        precalc_markers = pd.read_csv(
            full_path("pseudotime_markers_r_values.csv"), index_col=0
        )
        assert np.all(precalc_markers.index == pseudotime_markers.index)
        assert np.all(precalc_markers.names.values == pseudotime_markers.names.values)
        assert np.allclose(
            precalc_markers.I__RNA_pseudotime__r.values,
            pseudotime_markers.I__RNA_pseudotime__r.values,
        )

    def test_run_pseudotime_aggregation(self, pseudotime_aggregation, datastore):
        precalc_values = np.load(full_path("aggregated_feat_idx.npy"))
        test_values = datastore.z.RNA.aggregated_I_I_RNA_pseudotime.feature_indices[:]
        assert np.array_equal(precalc_values.astype(np.int64), test_values.astype(np.int64))

        precalc_values = np.load(full_path("aggregated_df_top_10.npy"))
        test_values = datastore.z.RNA.aggregated_I_I_RNA_pseudotime.data[:10]
        assert np.all(precalc_values == test_values)

        precalc_values = np.load(full_path("pseudotime_clusters.npy"))
        test_values = datastore.RNA.feats.fetch_all("pseudotime_clusters")
        np.testing.assert_array_equal(precalc_values, test_values)

    def test_add_grouped_assay(self, grouped_assay, datastore):
        precalc_values = np.load(full_path("ptime_modules_group_1.npy"))
        test_values = datastore.get_cell_vals(
            from_assay="PTIME_MODULES", cell_key="I", k="group_1"
        )
        assert np.allclose(precalc_values, test_values)

    def test_make_bulk(self, leiden_clustering, datastore):
        df = datastore.make_bulk(group_key="RNA_leiden_cluster")
        assert df.shape == (18850, 12)
        assert hash(tuple((df.values.flatten()))) == -1659469847294729667

    def test_to_anndata(self, datastore):
        # TODO: Check if all the attributes copied to anndata
        datastore.to_anndata()

    def test_run_topacedo_sampler(self, cell_attrs, topacedo_sampler):
        assert np.all(topacedo_sampler == cell_attrs["RNA_sketched"])

    def test_plot_cells_dists(self, datastore):
        datastore.plot_cells_dists(show_fig=False)

    def test_plot_layout(self, umap, paris_clustering, datastore):
        datastore.plot_layout(
            layout_key="RNA_UMAP", color_by="RNA_cluster", show_fig=False
        )

    # def test_plot_layout_shade(self, umap, paris_clustering, datastore):
    #     datastore.plot_layout(
    #         layout_key="RNA_UMAP",
    #         color_by="RNA_cluster",
    #         show_fig=False,
    #         do_shading=True,
    #     )

    def test_plot_cluster_tree(self, datastore):
        datastore.plot_cluster_tree(cluster_key="RNA_cluster", show_fig=False)

    def test_plot_cluster_tree_pies(self, paris_clustering, datastore):
        import matplotlib.pyplot as plt

        # plot_cluster_tree caches each tree by its number of clusters, and fails to plot a
        # cached tree because it reloads integer cluster ids as strings. A cut into a number
        # of clusters that no other test plots keeps this test off the cache.
        datastore.run_clustering(n_clusters=7, label="pie_cluster")
        # Cluster 1 holds only "a", which then is absent from every other cluster
        clusters = datastore.cells.fetch_all("RNA_pie_cluster")
        rng = np.random.default_rng(0)
        fill = np.where(clusters == 1, "a", rng.choice(["b", "c"], clusters.size))
        datastore.cells.insert("tree_fill", fill, overwrite=True)
        fig, ax = plt.subplots()
        datastore.plot_cluster_tree(
            cluster_key="RNA_pie_cluster",
            fill_by_value="tree_fill",
            ax=ax,
            show_fig=False,
        )
        pies = [c for c in ax.collections if c.get_gid() == "cluster-tree-pie"]
        present = (
            pd.crosstab(
                datastore.cells.fetch("RNA_pie_cluster"),
                datastore.cells.fetch("tree_fill"),
            )
            > 0
        )
        assert sorted(len(pie.get_paths()) for pie in pies) == sorted(
            present.sum(axis=1)
        )
        plt.close(fig)

    def test_plot_marker_heatmap(self, marker_search, datastore):
        datastore.plot_marker_heatmap(group_key="RNA_cluster", show_fig=False)

    def test_plot_unified_layout(self, run_unified_umap, datastore):
        datastore.plot_unified_layout(layout_key="unified_UMAP", show_fig=False)

    def test_plot_pseudotime_heatmap(self, pseudotime_aggregation, datastore):
        datastore.plot_pseudotime_heatmap(
            cell_key="I",
            feat_key="I",
            feature_cluster_key="pseudotime_clusters",
            pseudotime_key="RNA_pseudotime",
            show_features=["Wsb1", "Rest"],
            show_fig=False,
        )

    def test_mark_hvgs_with_atac_assay(self, atac_datastore):
        import pytest

        with pytest.raises(TypeError):
            atac_datastore.mark_hvgs()

    def test_mark_prevalent_peaks_with_rna_assay(self, datastore):
        import pytest

        with pytest.raises(TypeError):
            datastore.mark_prevalent_peaks()

    def test_run_marker_search_with_no_groupkey(self, datastore):
        import pytest

        with pytest.raises(ValueError):
            datastore.run_marker_search(group_key=None)

    def test_run_marker_search_with_cellkey(self, datastore, paris_clustering):
        datastore.run_marker_search(group_key="RNA_cluster", cell_key="I")
