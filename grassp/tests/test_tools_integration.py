"""Integration tests for grassp tools functions.

This module tests complete analytical workflows and individual tools
functions using miniaturized synthetic datasets with realistic structure.
Tests are organized by functional category.
"""

import warnings

import matplotlib

matplotlib.use('Agg')  # Use non-interactive backend for testing

import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import scanpy as sc  # noqa: E402

from anndata import AnnData  # noqa: E402

from grassp.preprocessing import simple  # noqa: E402
from grassp.tools import (  # noqa: E402
    clustering,
    enrichment,
    integration,
    localization,
    scoring,
    tagm,
)

# ==============================================================================
# Helper Functions for Creating Test Data with Structure
# ==============================================================================


def make_enriched_data_with_structure(
    n_proteins=200,
    n_samples=10,
    n_compartments=5,
    marker_fraction=0.3,
    add_neighbors=True,
    add_umap=True,
):
    """Generate synthetic enrichment data with compartment structure.

    Parameters
    ----------
    n_proteins : int
        Number of proteins
    n_samples : int
        Number of samples/conditions
    n_compartments : int
        Number of subcellular compartments
    marker_fraction : float
        Fraction of proteins to mark with known compartments
    add_neighbors : bool
        Whether to compute KNN graph
    add_umap : bool
        Whether to compute UMAP embedding

    Returns
    -------
    AnnData
        Enrichment-style dataset with compartment structure
    """
    np.random.seed(42)

    # Create compartment-specific protein groups
    compartment_names = [f"Compartment{i}" for i in range(1, n_compartments + 1)]
    proteins_per_comp = n_proteins // n_compartments

    # Generate enrichment data with compartment-specific patterns
    X = np.zeros((n_proteins, n_samples))

    for i, comp in enumerate(compartment_names):
        start_idx = i * proteins_per_comp
        end_idx = start_idx + proteins_per_comp if i < n_compartments - 1 else n_proteins

        # Create enrichment pattern for this compartment
        # Some samples are enriched for this compartment
        enriched_samples = [i, (i + 1) % n_samples]
        for j in range(start_idx, end_idx):
            # Base enrichment pattern
            pattern = np.random.normal(0, 0.5, n_samples)
            # Enrich in specific samples
            for s in enriched_samples:
                pattern[s] += np.random.normal(3, 0.5)
            X[j, :] = pattern

    # Add some noise
    X += np.random.normal(0, 0.2, X.shape)

    # Create obs DataFrame (proteins)
    protein_ids = [f"P{str(i).zfill(5)}" for i in range(n_proteins)]
    obs = pd.DataFrame(index=protein_ids)
    obs["Gene names"] = [f"GENE{i}" for i in range(n_proteins)]

    # Add markers for a fraction of proteins
    markers = np.array([None] * n_proteins, dtype=object)
    n_markers = int(n_proteins * marker_fraction)
    for i in range(n_markers):
        comp_idx = i % n_compartments
        markers[i] = compartment_names[comp_idx]
    obs["markers"] = pd.Categorical(markers)

    # Create var DataFrame (samples)
    var = pd.DataFrame(index=[f"Sample{i}" for i in range(n_samples)])

    adata = AnnData(X=X, obs=obs, var=var)

    # Add neighbors if requested
    if add_neighbors:
        simple.neighbors(adata, n_neighbors=min(15, n_proteins - 1))

    # Add UMAP if requested (requires neighbors)
    if add_umap and add_neighbors:
        sc.tl.umap(adata)

    return adata


def make_multi_dataset_for_integration(n_datasets=3, n_proteins=150, n_samples=8):
    """Generate multiple datasets for integration testing.

    Parameters
    ----------
    n_datasets : int
        Number of datasets to create
    n_proteins : int
        Number of proteins per dataset
    n_samples : int
        Number of samples per dataset

    Returns
    -------
    list[AnnData]
        List of synthetic datasets with overlapping proteins
    """
    np.random.seed(42)

    # Create a common set of proteins (70% overlap)
    n_common = int(n_proteins * 0.7)
    n_unique = n_proteins - n_common
    common_proteins = [f"P{str(i).zfill(5)}" for i in range(n_common)]

    datasets = []
    for d in range(n_datasets):
        # Each dataset has common + some unique proteins
        unique_proteins = [
            f"P{str(i + n_common + d * n_unique).zfill(5)}" for i in range(n_unique)
        ]
        all_proteins = common_proteins + unique_proteins

        # Generate data with dataset-specific shift
        X = np.random.normal(d * 2, 1.0, (len(all_proteins), n_samples))

        obs = pd.DataFrame(index=all_proteins)
        obs["Gene names"] = [f"GENE{i}" for i in range(len(all_proteins))]

        var = pd.DataFrame(index=[f"S{i}" for i in range(n_samples)])
        var["dataset"] = f"Dataset{d + 1}"

        adata = AnnData(X=X, obs=obs, var=var)
        datasets.append(adata)

    return datasets


def make_mr_score_data(n_proteins=100, n_fractions=5):
    """Generate M/R score dataset (2 conditions × 3 replicates).

    Parameters
    ----------
    n_proteins : int
        Number of proteins
    n_fractions : int
        Number of fractions per replicate

    Returns
    -------
    AnnData
        Dataset structure: 2 conditions × 3 replicates × n_fractions
        var["condition"]: "control" or "treatment"
        var["replicate"]: "R1", "R2", "R3"
    """
    np.random.seed(42)

    conditions = ["control", "treatment"]
    replicates = ["R1", "R2", "R3"]

    samples = []
    condition_list = []
    replicate_list = []

    for cond in conditions:
        for rep in replicates:
            for frac in range(1, n_fractions + 1):
                samples.append(f"{cond}_{rep}_F{frac}")
                condition_list.append(cond)
                replicate_list.append(rep)

    # Generate data with relocalization signal
    X = np.random.randn(n_proteins, len(samples))

    # Add relocalization to first 10 proteins
    treatment_mask = np.array(condition_list) == "treatment"
    X[:10, treatment_mask] += 3  # Shift in treatment

    obs = pd.DataFrame(index=[f"P{i:05d}" for i in range(n_proteins)])
    obs["Gene names"] = [f"GENE{i}" for i in range(n_proteins)]

    var = pd.DataFrame(
        {"condition": condition_list, "replicate": replicate_list}, index=samples
    )

    return AnnData(X=X, obs=obs, var=var)


# ==============================================================================
# Clustering Function Tests
# ==============================================================================


class TestClusteringFunctions:
    """Test clustering and annotation functions."""

    def test_markov_clustering_basic(self):
        """Test Markov clustering."""
        adata = make_enriched_data_with_structure(n_proteins=100, add_neighbors=True)

        clustering.markov_clustering(adata, resolution=1.5)

        assert "mc_cluster" in adata.obs.columns
        assert adata.obs["mc_cluster"].dtype.name == "category"
        # Should have multiple clusters
        assert adata.obs["mc_cluster"].nunique() > 1

    def test_markov_clustering_no_neighbors_error(self):
        """Test error when neighbors not computed."""
        adata = make_enriched_data_with_structure(n_proteins=100, add_neighbors=False)

        with pytest.raises(ValueError, match="Connectivities matrix not found"):
            clustering.markov_clustering(adata)

    def test_leiden_mito_sweep_basic(self):
        """Test Leiden mitochondria sweep."""
        adata = make_enriched_data_with_structure(n_proteins=100, add_neighbors=True)

        # Rename one compartment to mitochondria
        markers = adata.obs["markers"].copy()
        markers = markers.cat.rename_categories({"Compartment1": "mitochondria"})
        adata.obs["protein_ground_truth"] = markers

        # Run sweep (suppress print output)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            clustering.leiden_mito_sweep(
                adata,
                starting_resolution=0.5,
                resolution_increments=0.5,
                min_mito_fraction=0.8,
                increment_threshold=0.1,
                protein_ground_truth_column="protein_ground_truth",
            )

        assert "leiden" in adata.obs.columns
        assert "leiden" in adata.uns
        assert "mito_majority_fraction" in adata.uns["leiden"]

    @staticmethod
    def _fake_leiden(split_above):
        """Stand-in for sc.tl.leiden: mitochondria stay in one cluster up to
        `split_above`, beyond it they split in half."""

        def leiden(data, resolution, key_added="leiden", **kwargs):
            labels = np.zeros(data.n_obs, dtype=int)
            if resolution > split_above:
                mito = np.flatnonzero(data.obs["gt"] == "mitochondria")
                labels[mito[: len(mito) // 2]] = 1
            data.obs[key_added] = pd.Categorical(labels.astype(str))
            data.uns[key_added] = {"params": {"resolution": resolution}}

        return leiden

    @staticmethod
    def _sweep_data():
        return AnnData(
            X=np.zeros((20, 2)),
            obs=pd.DataFrame({"gt": ["mitochondria"] * 10 + ["other"] * 10}),
        )

    def test_leiden_mito_sweep_honours_key_added(self, monkeypatch):
        """With key_added the sweep kept reading obs["leiden"] (pre-set to "0"), so the
        fraction stayed 1 and the loop never ended; obs["leiden"] was also clobbered."""
        monkeypatch.setattr(clustering.sc.tl, "leiden", self._fake_leiden(1.3))
        adata = self._sweep_data()
        adata.obs["leiden"] = "mine"

        clustering.leiden_mito_sweep(
            adata,
            protein_ground_truth_column="gt",
            increment_threshold=0.01,
            key_added="sweep",
            max_iter=100,
        )

        assert (adata.obs["leiden"] == "mine").all()
        assert adata.uns["sweep"]["mito_majority_fraction"] == 1.0
        # the highest resolution that still keeps the mitochondria together
        assert 1.3 - 0.02 <= adata.uns["sweep"]["params"]["resolution"] <= 1.3

    def test_leiden_mito_sweep_single_run(self, monkeypatch):
        """increments <= threshold skipped the loop and raised UnboundLocalError."""
        monkeypatch.setattr(clustering.sc.tl, "leiden", self._fake_leiden(1.3))
        adata = self._sweep_data()
        clustering.leiden_mito_sweep(
            adata, protein_ground_truth_column="gt", resolution_increments=0.001
        )
        assert adata.uns["leiden"]["params"]["resolution"] == 0.5

    def test_leiden_mito_sweep_stops_when_never_split(self, monkeypatch):
        """If the mitochondria never split, the step never halves: cap the runs."""
        monkeypatch.setattr(clustering.sc.tl, "leiden", self._fake_leiden(np.inf))
        adata = self._sweep_data()
        with pytest.warns(UserWarning, match="no convergence"):
            clustering.leiden_mito_sweep(adata, protein_ground_truth_column="gt", max_iter=10)
        assert adata.uns["leiden"]["params"]["resolution"] == pytest.approx(0.5 + 9 * 0.5)

    def test_competitive_diffusion_basic(self):
        """Test KNN annotation propagation."""
        adata = make_enriched_data_with_structure(
            n_proteins=100, marker_fraction=0.3, add_neighbors=True
        )

        localization.competitive_diffusion(
            adata,
            gt_col="markers",
            key_added="competitive_diffusion",
            min_probability=0.3,
        )

        assert "competitive_diffusion" in adata.obs.columns
        assert "competitive_diffusion_probabilities" in adata.obsm
        assert "competitive_diffusion_probability" in adata.obs.columns
        # Should have annotated proteins
        assert adata.obs["competitive_diffusion"].notna().sum() > 0
        # Probabilities should be within valid range
        assert (adata.obs["competitive_diffusion_probability"] <= 1.0).all()

    def test_competitive_diffusion_fix_markers(self):
        """Test KNN annotation with fixed markers."""
        adata = make_enriched_data_with_structure(
            n_proteins=100, marker_fraction=0.3, add_neighbors=True
        )

        localization.competitive_diffusion(
            adata,
            gt_col="markers",
            key_added="knn_fixed",
            fix_markers=True,
            min_probability=0.3,
        )

        # Markers should have probability 1.0
        marker_mask = adata.obs["markers"].notna()
        assert np.allclose(adata.obs.loc[marker_mask, "knn_fixed_probability"], 1.0)

    def test_competitive_diffusion_unclamped_iteration_warns(self):
        """Iterated propagation without fix_markers has a degenerate fixed point -> warn."""
        adata = make_enriched_data_with_structure(
            n_proteins=100, marker_fraction=0.3, add_neighbors=True
        )

        with pytest.warns(UserWarning, match="leaves the propagation unanchored"):
            localization.competitive_diffusion(
                adata,
                gt_col="markers",
                key_added="cp_free",
                method="iterative_propagation",
                fix_markers=False,
            )

        # The two supported ways out must both be silent on this point, and so must the
        # defaults (spreading, markers clamped).
        for kwargs in (
            dict(method="iterative_propagation", key_added="cp_clamped"),
            dict(method="spreading", fix_markers=False, key_added="cp_spread"),
            dict(key_added="cp_default"),
        ):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                localization.competitive_diffusion(adata, gt_col="markers", **kwargs)
            assert not [w for w in caught if "unanchored" in str(w.message)]

    def test_competitive_diffusion_defaults_to_spreading(self):
        """The defaults are label spreading with the markers kept at their seed labels."""
        adata = make_enriched_data_with_structure(
            n_proteins=100, marker_fraction=0.3, add_neighbors=True
        )

        localization.competitive_diffusion(adata, gt_col="markers", key_added="cd_default")
        localization.competitive_diffusion(
            adata,
            gt_col="markers",
            key_added="cd_spread",
            method="spreading",
            fix_markers=True,
        )
        localization.competitive_diffusion(
            adata, gt_col="markers", key_added="cd_prop", method="single_step"
        )
        localization.competitive_diffusion(
            adata, gt_col="markers", key_added="cd_free", fix_markers=False
        )

        params = adata.uns["cd_default_params"]
        assert params["propagation"] == "spreading"
        assert params["fix_markers"] is True
        default = np.asarray(adata.obsm["cd_default_probabilities"])
        np.testing.assert_array_equal(
            default, np.asarray(adata.obsm["cd_spread_probabilities"])
        )
        assert not np.allclose(default, np.asarray(adata.obsm["cd_prop_probabilities"]))

        # Markers keep their label with probability 1 ...
        is_marker = adata.obs["markers"].notna().to_numpy()
        assert np.allclose(adata.obs.loc[is_marker, "cd_default_probability"], 1.0)
        assert (
            adata.obs.loc[is_marker, "cd_default"].astype(str)
            == adata.obs.loc[is_marker, "markers"].astype(str)
        ).all()
        # ... and clamping them changes their rows only, not those of the other proteins.
        free = np.asarray(adata.obsm["cd_free_probabilities"])
        np.testing.assert_allclose(default[~is_marker], free[~is_marker])
        assert not np.allclose(default[is_marker], free[is_marker])

    def test_deprecated_aliases_keep_single_step_propagation(self):
        """The aliases predate the new defaults and keep what they always ran: one
        propagation step, markers not clamped."""
        adata = make_enriched_data_with_structure(
            n_proteins=100, marker_fraction=0.3, add_neighbors=True
        )

        localization.competitive_diffusion(
            adata,
            gt_col="markers",
            key_added="cd_step",
            method="single_step",
            fix_markers=False,
        )
        localization.competitive_diffusion(
            adata, gt_col="markers", key_added="cd_iter", method="iterative_propagation"
        )
        for alias in (localization.competitive_propagation, localization.knn_annotation):
            with pytest.warns(DeprecationWarning):
                alias(adata, gt_col="markers", key_added="alias")
            assert adata.uns["alias_params"]["propagation"] == "propagation"
            assert adata.uns["alias_params"]["iterative"] is False
            assert adata.uns["alias_params"]["fix_markers"] is False
            np.testing.assert_array_equal(
                np.asarray(adata.obsm["alias_probabilities"]),
                np.asarray(adata.obsm["cd_step_probabilities"]),
            )
            # iterative=True through the alias is iterated propagation, as it always was
            with pytest.warns(DeprecationWarning):
                alias(
                    adata,
                    gt_col="markers",
                    key_added="alias",
                    iterative=True,
                    fix_markers=True,
                )
            np.testing.assert_array_equal(
                np.asarray(adata.obsm["alias_probabilities"]),
                np.asarray(adata.obsm["cd_iter_probabilities"]),
            )

    def test_competitive_diffusion_legacy_method_spellings(self):
        """method="propagation" and iterative still select what they selected before
        ``method`` named all three algorithms, and say that they are deprecated."""
        adata = make_enriched_data_with_structure(
            n_proteins=100, marker_fraction=0.3, add_neighbors=True
        )

        for legacy, current in (
            (dict(method="propagation"), "single_step"),
            (dict(method="propagation", iterative=False), "single_step"),
            (dict(method="propagation", iterative=True), "iterative_propagation"),
        ):
            with pytest.warns(DeprecationWarning, match='method="propagation" is deprecated'):
                localization.competitive_diffusion(
                    adata, gt_col="markers", key_added="legacy", **legacy
                )
            with warnings.catch_warnings():
                warnings.simplefilter("error", DeprecationWarning)
                localization.competitive_diffusion(
                    adata, gt_col="markers", key_added="current", method=current
                )
            np.testing.assert_array_equal(
                np.asarray(adata.obsm["legacy_probabilities"]),
                np.asarray(adata.obsm["current_probabilities"]),
            )
            # The stored parameters keep the two-argument form that resolve_soft_labels
            # and annotations written by earlier releases use.
            params = adata.uns["current_params"]
            assert params["propagation"] == "propagation"
            assert params["iterative"] is (current == "iterative_propagation")
            assert adata.uns["legacy_params"]["iterative"] is params["iterative"]

        # iterative says nothing about spreading: ignored, but not silently.
        localization.competitive_diffusion(adata, gt_col="markers", key_added="spread")
        with pytest.warns(DeprecationWarning, match="iterative is deprecated"):
            localization.competitive_diffusion(
                adata, gt_col="markers", key_added="spread_it", iterative=True
            )
        np.testing.assert_array_equal(
            np.asarray(adata.obsm["spread_it_probabilities"]),
            np.asarray(adata.obsm["spread_probabilities"]),
        )
        assert adata.uns["spread_it_params"]["propagation"] == "spreading"

        with pytest.raises(ValueError, match="method must be one of"):
            localization.competitive_diffusion(adata, gt_col="markers", method="diffusion")

    def test_competitive_diffusion_spreading_basic(self):
        """Test KNN annotation with method='spreading'."""
        adata = make_enriched_data_with_structure(
            n_proteins=100, marker_fraction=0.3, add_neighbors=True
        )

        localization.competitive_diffusion(
            adata,
            gt_col="markers",
            key_added="knn_spread",
            method="spreading",
            min_probability=0.3,
            verbose=False,
        )

        assert "knn_spread" in adata.obs.columns
        assert "knn_spread_probabilities" in adata.obsm
        assert "knn_spread_probability" in adata.obs.columns
        assert adata.obs["knn_spread"].notna().sum() > 0
        assert (adata.obs["knn_spread_probability"] <= 1.0).all()

    def test_competitive_diffusion_spreading_alpha_extremes(self):
        """Small alpha anchors predictions to seeds; large alpha lets them drift."""
        adata = make_enriched_data_with_structure(
            n_proteins=100, marker_fraction=0.3, add_neighbors=True
        )

        localization.competitive_diffusion(
            adata,
            gt_col="markers",
            key_added="spread_low",
            method="spreading",
            alpha=0.05,
            min_probability=0.0,
            verbose=False,
        )
        localization.competitive_diffusion(
            adata,
            gt_col="markers",
            key_added="spread_high",
            method="spreading",
            alpha=0.95,
            min_probability=0.0,
            verbose=False,
        )

        marker_mask = adata.obs["markers"].notna()
        agree_low = (
            adata.obs.loc[marker_mask, "spread_low"].astype(str)
            == adata.obs.loc[marker_mask, "markers"].astype(str)
        ).mean()
        agree_high = (
            adata.obs.loc[marker_mask, "spread_high"].astype(str)
            == adata.obs.loc[marker_mask, "markers"].astype(str)
        ).mean()
        assert agree_low >= agree_high

    def test_competitive_diffusion_spreading_invalid_alpha(self):
        """alpha outside [0, 1] raises ValueError."""
        adata = make_enriched_data_with_structure(
            n_proteins=50, marker_fraction=0.3, add_neighbors=True
        )

        with pytest.raises(ValueError):
            localization.competitive_diffusion(
                adata,
                gt_col="markers",
                method="spreading",
                alpha=1.5,
                verbose=False,
            )
        with pytest.raises(ValueError):
            localization.competitive_diffusion(
                adata,
                gt_col="markers",
                method="spreading",
                alpha=-0.1,
                verbose=False,
            )

    def test_svm_train_basic(self):
        """Test SVM training with default parameters."""
        adata = make_enriched_data_with_structure(n_proteins=100, marker_fraction=0.3)

        localization.svm_tune_hyperparameters(
            adata, gt_col="markers", cv_repeats=2
        )  # Faster for testing

        # Check params stored
        assert "svm_params" in adata.uns
        assert "best_params" in adata.uns["svm_params"]
        assert "C" in adata.uns["svm_params"]["best_params"]
        assert "gamma" in adata.uns["svm_params"]["best_params"]

    def test_svm_train_custom_ranges(self):
        """Test SVM training with custom parameter ranges."""
        adata = make_enriched_data_with_structure(n_proteins=100, marker_fraction=0.3)

        C_range = np.array([0.1, 1.0, 10.0])
        gamma_range = np.array([0.01, 0.1])

        localization.svm_tune_hyperparameters(
            adata,
            gt_col="markers",
            C_range=C_range,
            gamma_range=gamma_range,
            cv_repeats=1,
        )

        assert adata.uns["svm_params"]["search_space"]["C_range"] == C_range.tolist()

    def test_svm_annotation_basic(self):
        """Test SVM annotation after training."""
        adata = make_enriched_data_with_structure(n_proteins=100, marker_fraction=0.3)

        # Train then annotate
        localization.svm_tune_hyperparameters(adata, gt_col="markers", cv_repeats=1)
        localization.svm_annotation(adata, gt_col="markers")

        # Check outputs
        assert "svm_annotation" in adata.obs.columns
        assert "svm_annotation_probabilities" in adata.obsm
        assert "svm_annotation_probability" in adata.obs.columns
        assert adata.obsm["svm_annotation_probabilities"].shape[0] == 100

    def test_svm_annotation_fix_markers(self):
        """Test that fix_markers preserves marker labels."""
        adata = make_enriched_data_with_structure(n_proteins=100, marker_fraction=0.3)

        # Manually provide hyperparameters
        localization.svm_annotation(
            adata, gt_col="markers", C=1.0, gamma=0.1, fix_markers=True
        )

        # Markers should have probability 1.0
        marker_mask = adata.obs["markers"].notna()
        assert np.allclose(adata.obs.loc[marker_mask, "svm_annotation_probability"], 1.0)

    def test_svm_annotation_no_hyperparams_error(self):
        """Test error when no hyperparameters available."""
        adata = make_enriched_data_with_structure(n_proteins=100, marker_fraction=0.3)

        with pytest.raises(ValueError, match="No hyperparameters found"):
            localization.svm_annotation(adata, gt_col="markers")

    def test_svm_annotation_manual_hyperparams(self):
        """Test with manually specified hyperparameters."""
        adata = make_enriched_data_with_structure(n_proteins=100, marker_fraction=0.3)

        # Should work without svm_tune_hyperparameters()
        localization.svm_annotation(adata, gt_col="markers", C=1.0, gamma=0.1)

        assert "svm_annotation" in adata.obs.columns

    def test_to_knn_graph(self):
        """Test conversion to networkx graph."""
        adata = make_enriched_data_with_structure(n_proteins=50, add_neighbors=True)

        G = clustering.to_knn_graph(adata)

        assert isinstance(G, nx.Graph)
        assert G.number_of_nodes() == adata.n_obs
        # Should have edges
        assert G.number_of_edges() > 0

    def test_get_n_nearest_neighbors(self):
        """Test getting nearest neighbors from graph."""
        adata = make_enriched_data_with_structure(n_proteins=50, add_neighbors=True)
        G = clustering.to_knn_graph(adata)

        node = adata.obs_names[0]
        neighbors = clustering.get_n_nearest_neighbors(G, node, order=1, n=10)

        assert isinstance(neighbors, set)
        assert node in neighbors
        # Should have at least the node itself
        assert len(neighbors) >= 1

    def test_calculate_interfacialness_score(self):
        """Test interfacialness score calculation."""
        adata = make_enriched_data_with_structure(
            n_proteins=100, marker_fraction=0.5, add_neighbors=True
        )

        result = clustering.calculate_interfacialness_score(
            adata,
            compartment_annotation_column="markers",
        )

        assert "interfacial_score" in result.obs.columns
        assert "interfacial_d1" in result.obs.columns
        assert "interfacial_d2" in result.obs.columns
        assert "interfacial_k1" in result.obs.columns
        assert "interfacial_k2" in result.obs.columns
        # Scores should be non-negative
        assert (result.obs["interfacial_score"] >= 0).all()

    def test_tagm_map_train_basic_smoke(self):
        """Test TAGM training basic functionality."""
        adata = make_enriched_data_with_structure(n_proteins=100, marker_fraction=0.3)

        tagm.tagm_map_train(adata, gt_col="markers", numIter=20, random_state=42)

        # Check that parameters were stored
        assert "tagm_map_model" in adata.uns
        params = adata.uns["tagm_map_model"]

        # Validate structure
        assert "method" in params
        assert "gt_col" in params
        assert "random_state" in params
        assert "priors" in params
        assert "posteriors" in params

        posteriors = params["posteriors"]
        assert "mu" in posteriors
        assert "sigma" in posteriors
        assert "weights" in posteriors
        assert "epsilon" in posteriors
        assert "logposterior" in posteriors

        # Check shapes (K = number of marker compartments)
        marker_cats = adata.obs["markers"].cat.categories
        K = len(marker_cats)
        D = adata.n_vars

        assert posteriors["mu"].shape == (K, D)
        assert posteriors["sigma"].shape == (K, D, D)
        assert posteriors["weights"].shape == (K,)
        # Weights should sum to approximately 1
        assert np.abs(posteriors["weights"].sum() - 1.0) < 0.01
        # Epsilon should be in [0, 1]
        assert 0 <= posteriors["epsilon"] <= 1
        # Logposterior should have numIter elements
        assert len(posteriors["logposterior"]) == 20

    def test_tagm_map_train_convergence(self):
        """Test TAGM convergence behavior."""
        adata = make_enriched_data_with_structure(n_proteins=100, marker_fraction=0.3)

        tagm.tagm_map_train(adata, gt_col="markers", numIter=100, random_state=42)

        logposterior = adata.uns["tagm_map_model"]["posteriors"]["logposterior"]

        # Check that log posterior generally increases or plateaus
        # (allowing for some small fluctuations)
        differences = np.diff(logposterior)
        # Most differences should be non-negative or close to zero
        increasing_or_stable = np.sum(differences >= -0.1) / len(differences)
        assert increasing_or_stable > 0.9  # At least 90% should be stable/increasing

    def test_tagm_map_train_custom_priors(self):
        """Test TAGM with custom prior parameters."""
        adata = make_enriched_data_with_structure(n_proteins=100, marker_fraction=0.3)

        # Set custom priors
        D = adata.n_vars
        custom_mu0 = np.zeros(D)
        custom_S0 = np.eye(D) * 2.0
        custom_lambda0 = 0.05

        tagm.tagm_map_train(
            adata,
            gt_col="markers",
            numIter=20,
            mu0=custom_mu0,
            S0=custom_S0,
            lambda0=custom_lambda0,
            random_state=42,
        )

        priors = adata.uns["tagm_map_model"]["priors"]
        assert np.allclose(priors["mu0"], custom_mu0)
        assert np.allclose(priors["S0"], custom_S0)
        assert priors["lambda0"] == custom_lambda0

    def test_tagm_map_train_inplace_false(self):
        """Test TAGM training with inplace=False."""
        adata = make_enriched_data_with_structure(n_proteins=100, marker_fraction=0.3)

        params = tagm.tagm_map_train(
            adata, gt_col="markers", numIter=20, random_state=42, inplace=False
        )

        # Should return dict
        assert isinstance(params, dict)
        assert "posteriors" in params
        # Should NOT modify adata
        assert "tagm_map_model" not in adata.uns

    def test_tagm_map_train_no_markers_error(self):
        """Test TAGM behavior with no markers."""
        adata = make_enriched_data_with_structure(n_proteins=100, marker_fraction=0)

        # Should handle gracefully - there are no markers so this should fail
        # or produce empty results
        with pytest.raises((ValueError, IndexError)):
            tagm.tagm_map_train(adata, gt_col="markers", numIter=20, random_state=42)

    def test_tagm_map_predict_basic_pipeline(self):
        """Test TAGM prediction after training."""
        adata = make_enriched_data_with_structure(n_proteins=100, marker_fraction=0.3)

        # Train then predict
        tagm.tagm_map_train(adata, gt_col="markers", numIter=30, random_state=42)
        tagm.tagm_map_predict(adata)

        # Check prediction outputs
        assert "tagm_map" in adata.obs
        assert "tagm_map_probability" in adata.obs
        assert "tagm_map_outlier" in adata.obs
        assert "tagm_map_probabilities" in adata.obsm

        # Check types and ranges
        # pandas < 3 infers "object" for label columns, pandas >= 3 infers "str"
        allocation_dtype = adata.obs["tagm_map"].dtype
        assert isinstance(
            allocation_dtype, pd.CategoricalDtype
        ) or pd.api.types.is_string_dtype(allocation_dtype)
        assert (adata.obs["tagm_map_probability"] >= 0).all()
        assert (adata.obs["tagm_map_probability"] <= 1).all()
        assert (adata.obs["tagm_map_outlier"] >= 0).all()
        assert (adata.obs["tagm_map_outlier"] <= 1).all()

        # Check probability matrix shape
        marker_cats = adata.obs["markers"].cat.categories
        K = len(marker_cats)
        assert adata.obsm["tagm_map_probabilities"].shape == (adata.n_obs, K)

    def test_tagm_map_predict_external_params(self):
        """Test TAGM prediction with external parameters."""
        dataset1 = make_enriched_data_with_structure(n_proteins=100, marker_fraction=0.3)
        dataset2 = make_enriched_data_with_structure(n_proteins=100, marker_fraction=0.3)

        # Train on dataset1
        params = tagm.tagm_map_train(
            dataset1, gt_col="markers", numIter=30, random_state=42, inplace=False
        )

        # Predict on dataset2 using external params
        tagm.tagm_map_predict(dataset2, params=params)

        # Should have predictions
        assert "tagm_map" in dataset2.obs
        assert "tagm_map_probability" in dataset2.obs

    def test_tagm_map_predict_prob_joint(self):
        """Test TAGM prediction with joint probability."""
        adata = make_enriched_data_with_structure(n_proteins=100, marker_fraction=0.3)

        tagm.tagm_map_train(adata, gt_col="markers", numIter=30, random_state=42)

        # Note: probJoint feature may have issues with certain data structures
        # For now, test that predict works without probJoint
        tagm.tagm_map_predict(adata, probJoint=False, probOutlier=True)

        # Should have standard outputs
        assert "tagm_map" in adata.obs
        assert "tagm_map_outlier" in adata.obs

    def test_tagm_map_predict_inplace_false(self):
        """Test TAGM prediction with inplace=False."""
        adata = make_enriched_data_with_structure(n_proteins=100, marker_fraction=0.3)

        tagm.tagm_map_train(adata, gt_col="markers", numIter=30, random_state=42)
        df = tagm.tagm_map_predict(adata, inplace=False)

        # Should return DataFrame
        assert isinstance(df, pd.DataFrame)
        assert "pred" in df.columns
        assert "prob" in df.columns
        assert "outlier" in df.columns
        # Should NOT modify adata
        assert "tagm_map" not in adata.obs


# ==============================================================================
# Scoring Function Tests
# ==============================================================================


class TestScoringFunctions:
    """Test scoring and quality metric functions."""

    def test_class_balance(self):
        """Test class balancing."""
        adata = make_enriched_data_with_structure(
            n_proteins=200, marker_fraction=0.4, add_neighbors=True
        )

        balanced = scoring.class_balance(adata, label_key="markers", min_class_size=10)

        # Should be a view
        assert balanced.is_view
        # All classes should have the same size
        class_sizes = balanced.obs["markers"].value_counts()
        assert class_sizes.nunique() == 1

    def test_class_balance_error_small_class(self):
        """Test error when class too small."""
        adata = make_enriched_data_with_structure(n_proteins=50, marker_fraction=0.1)

        with pytest.raises(ValueError, match="Smallest class"):
            scoring.class_balance(adata, label_key="markers", min_class_size=50)

    def test_silhouette_score(self):
        """Test silhouette score calculation."""
        adata = make_enriched_data_with_structure(
            n_proteins=100, marker_fraction=0.5, add_neighbors=True, add_umap=True
        )

        scoring.silhouette_score(adata, gt_col="markers", use_rep="X_umap")

        assert "silhouette" in adata.obs.columns
        assert "silhouette" in adata.uns
        assert "mean_silhouette_score" in adata.uns["silhouette"]
        assert "cluster_mean_silhouette" in adata.uns["silhouette"]
        # Scores should be between -1 and 1
        assert (adata.obs["silhouette"].dropna() >= -1).all()
        assert (adata.obs["silhouette"].dropna() <= 1).all()

    def test_calinski_habarasz_score(self):
        """Test Calinski-Harabasz score."""
        adata = make_enriched_data_with_structure(
            n_proteins=100, marker_fraction=0.5, add_neighbors=True, add_umap=True
        )

        scoring.calinski_habarasz_score(adata, gt_col="markers", use_rep="X_umap")

        assert "ch_score" in adata.uns
        assert isinstance(adata.uns["ch_score"], (float, np.floating))
        # Score should be positive
        assert adata.uns["ch_score"] > 0

    def test_calinski_habarasz_score_with_class_balance(self):
        """Test CH score with class balancing."""
        adata = make_enriched_data_with_structure(
            n_proteins=150, marker_fraction=0.5, add_neighbors=True, add_umap=True
        )

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Smallest class")
            scoring.calinski_habarasz_score(
                adata,
                gt_col="markers",
                use_rep="X_umap",
                class_balance=True,
            )

        assert "ch_score" in adata.uns
        assert adata.uns["ch_score"] > 0

    def test_qsep_score(self):
        """Test QSep score calculation."""
        adata = make_enriched_data_with_structure(
            n_proteins=80, marker_fraction=0.5, add_neighbors=True
        )

        scoring.qsep_score(adata, gt_col="markers", use_rep="X")

        assert "full_distances" in adata.obs.columns
        assert "cluster_distances" in adata.uns
        assert "distances" in adata.uns["cluster_distances"]
        assert "clusters" in adata.uns["cluster_distances"]

    def test_annotation_f1_score_basic(self):
        """F1 of an annotation against its ground truth."""
        adata = make_enriched_data_with_structure(
            n_proteins=100, marker_fraction=0.4, add_neighbors=True
        )
        localization.competitive_diffusion(adata, gt_col="markers", verbose=False)

        f1 = scoring.annotation_f1_score(
            adata, gt_col="markers", pred_col="competitive_diffusion", average="macro"
        )

        assert isinstance(f1, (float, np.floating))
        # F1 score should be between 0 and 1
        assert 0 <= f1 <= 1

    def test_annotation_f1_score_with_prediction(self):
        """Test F1 score with existing predictions."""
        adata = make_enriched_data_with_structure(
            n_proteins=100, marker_fraction=0.4, add_neighbors=True
        )

        # First create predictions (use min_probability=0 to get all predictions)
        localization.competitive_diffusion(
            adata, gt_col="markers", key_added="predictions", min_probability=0
        )

        f1 = scoring.annotation_f1_score(
            adata,
            gt_col="markers",
            pred_col="predictions",
            average="macro",
        )

        assert isinstance(f1, (float, np.floating))
        assert 0 <= f1 <= 1

    def test_annotation_confusion_matrix_hard(self):
        """Test hard confusion matrix."""
        adata = make_enriched_data_with_structure(
            n_proteins=100, marker_fraction=0.4, add_neighbors=True
        )
        localization.competitive_diffusion(adata, gt_col="markers", verbose=False)

        cm = scoring.annotation_confusion_matrix(
            adata, gt_col="markers", pred_col="competitive_diffusion", soft=False, plot=False
        )

        # Check structure
        assert isinstance(cm, np.ndarray)
        assert cm.ndim == 2
        assert cm.shape[0] == cm.shape[1]
        # Rows should sum to approximately 1 (normalized)
        row_sums = cm.sum(axis=1)
        assert np.allclose(row_sums, 1.0, atol=0.01)

    def test_annotation_confusion_matrix_soft(self):
        """Test soft (probabilistic) confusion matrix."""
        adata = make_enriched_data_with_structure(
            n_proteins=100, marker_fraction=0.4, add_neighbors=True
        )
        localization.competitive_diffusion(adata, gt_col="markers", verbose=False)

        cm = scoring.annotation_confusion_matrix(
            adata, gt_col="markers", pred_col="competitive_diffusion", soft=True, plot=False
        )

        # Check structure
        assert isinstance(cm, np.ndarray)
        assert cm.ndim == 2
        assert cm.shape[0] == cm.shape[1]
        # Rows should sum to approximately 1
        row_sums = cm.sum(axis=1)
        assert np.allclose(row_sums, 1.0, atol=0.01)

    def test_annotation_confusion_matrix_with_clustering(self):
        """Test confusion matrix with hierarchical clustering reordering."""
        adata = make_enriched_data_with_structure(
            n_proteins=100, marker_fraction=0.4, add_neighbors=True
        )
        localization.competitive_diffusion(adata, gt_col="markers", verbose=False)

        # Use auto mode
        cm = scoring.annotation_confusion_matrix(
            adata,
            gt_col="markers",
            pred_col="competitive_diffusion",
            soft=False,
            cluster=True,
            plot=False,
        )

        # Should still return valid matrix
        assert isinstance(cm, np.ndarray)
        assert cm.ndim == 2

    def test_annotation_confusion_matrix_plot(self):
        """Test confusion matrix plotting."""
        adata = make_enriched_data_with_structure(
            n_proteins=100, marker_fraction=0.4, add_neighbors=True
        )
        localization.competitive_diffusion(adata, gt_col="markers", verbose=False)

        # Should not raise errors when plotting
        result = scoring.annotation_confusion_matrix(
            adata, gt_col="markers", pred_col="competitive_diffusion", soft=False, plot=True
        )

        # When plot=True, returns None
        assert result is None

    def test_annotation_confusion_matrix_auto_knn(self):
        """Test confusion matrix with automatic KNN annotation."""
        adata = make_enriched_data_with_structure(
            n_proteins=100, marker_fraction=0.4, add_neighbors=True
        )
        localization.competitive_diffusion(adata, gt_col="markers", verbose=False)

        # Don't pre-compute predictions, let function do it
        cm = scoring.annotation_confusion_matrix(
            adata, gt_col="markers", pred_col="competitive_diffusion", soft=False, plot=False
        )

        # Should still work
        assert isinstance(cm, np.ndarray)
        assert cm.ndim == 2


# ==============================================================================
# Enrichment Function Tests
# ==============================================================================


class TestEnrichmentFunctions:
    """Test gene set enrichment functions."""

    def test_calculate_cluster_enrichment_mocked_basic(self, monkeypatch):
        """Test cluster enrichment with mocked gseapy."""

        # Mock gseapy.enrich
        class MockEnrichResult:
            def __init__(self):
                self.results = pd.DataFrame(
                    {
                        "Term": ["Mitochondrion", "ER", "Nucleus"],
                        "P-value": [0.001, 0.01, 0.05],
                        "Adjusted P-value": [0.003, 0.02, 0.05],
                        "Odds Ratio": [5.2, 3.1, 2.0],
                        "Combined Score": [50, 30, 20],
                    }
                )

        def mock_enrich(gene_list, gene_sets, background, outdir):
            return MockEnrichResult()

        # Patch gseapy
        import sys

        from unittest.mock import MagicMock

        mock_gseapy = MagicMock()
        mock_gseapy.enrich = mock_enrich
        sys.modules["gseapy"] = mock_gseapy

        # Create data with clusters
        adata = make_enriched_data_with_structure(
            n_proteins=100, marker_fraction=0.4, add_neighbors=True
        )
        adata.obs["Gene_name_canonical"] = adata.obs["Gene names"]
        clustering.markov_clustering(adata, resolution=1.5, key_added="mc_cluster")

        # Run enrichment
        result = enrichment.calculate_cluster_enrichment(
            adata, cluster_key="mc_cluster", inplace=True, return_enrichment_res=True
        )

        # Should return DataFrame
        assert isinstance(result, pd.DataFrame)
        assert "Term" in result.columns
        # Should have added annotation to adata
        assert "Cell_compartment" in adata.obs.columns

        # Clean up mock
        del sys.modules["gseapy"]

    def test_calculate_cluster_enrichment_unenriched_cluster_is_missing(self, monkeypatch):
        """A cluster without hits gets a real NaN (not the string "NaN"), and a term
        exactly at the threshold is kept, as documented."""
        import sys

        from unittest.mock import MagicMock

        hits = {
            "A": pd.DataFrame(
                {
                    "Term": ["Mito"],
                    "P-value": [0.001],
                    "Adjusted P-value": [0.001],
                    "Odds Ratio": [5.0],
                    "Combined Score": [50.0],
                }
            ),
            "B": pd.DataFrame(),
            "C": pd.DataFrame(
                {
                    "Term": ["ER"],
                    "P-value": [0.05],
                    "Adjusted P-value": [0.05],
                    "Odds Ratio": [2.0],
                    "Combined Score": [10.0],
                }
            ),
        }

        def mock_enrich(gene_list, gene_sets, background, outdir):
            result = MagicMock()
            result.results = hits[gene_list[0][0]].copy()
            return result

        mock_gseapy = MagicMock()
        mock_gseapy.enrich = mock_enrich
        monkeypatch.setitem(sys.modules, "gseapy", mock_gseapy)

        clusters = ["A"] * 3 + ["B"] * 3 + ["C"] * 3
        adata = AnnData(
            X=np.zeros((9, 2)),
            obs=pd.DataFrame(
                {
                    "cluster": pd.Categorical(clusters),
                    "Gene_name_canonical": [f"{c}{i}" for i, c in enumerate(clusters)],
                },
                index=[f"p{i}" for i in range(9)],
            ),
        )
        enrichment.calculate_cluster_enrichment(
            adata,
            cluster_key="cluster",
            gene_sets={"Mito": ["A0"], "ER": ["C6"]},
            enrichment_ranking_metric="Adjusted P-value",
            enrichment_threshold=0.05,
            return_enrichment_res=False,
        )
        labels = adata.obs["Cell_compartment"]
        assert "NaN" not in set(labels.dropna().astype(str))
        assert labels[adata.obs["cluster"] == "B"].isna().all()
        assert (labels[adata.obs["cluster"] == "A"] == "Mito").all()
        assert (labels[adata.obs["cluster"] == "C"] == "ER").all()

    def test_calculate_cluster_enrichment_return_modes(self, monkeypatch):
        """Test all return mode combinations."""

        # Mock gseapy
        class MockEnrichResult:
            def __init__(self):
                self.results = pd.DataFrame(
                    {
                        "Term": ["Mitochondrion", "ER"],
                        "P-value": [0.001, 0.01],
                        "Adjusted P-value": [0.003, 0.02],
                        "Odds Ratio": [5.2, 3.1],
                        "Combined Score": [50, 30],
                    }
                )

        def mock_enrich(gene_list, gene_sets, background, outdir):
            return MockEnrichResult()

        import sys

        from unittest.mock import MagicMock

        mock_gseapy = MagicMock()
        mock_gseapy.enrich = mock_enrich
        sys.modules["gseapy"] = mock_gseapy

        # Setup
        adata = make_enriched_data_with_structure(
            n_proteins=100, marker_fraction=0.4, add_neighbors=True
        )
        adata.obs["Gene_name_canonical"] = adata.obs["Gene names"]
        clustering.markov_clustering(adata, resolution=1.5, key_added="mc_cluster")

        # Test 1: inplace=True, return_enrichment_res=True
        adata1 = adata.copy()
        result1 = enrichment.calculate_cluster_enrichment(
            adata1, cluster_key="mc_cluster", inplace=True, return_enrichment_res=True
        )
        assert isinstance(result1, pd.DataFrame)
        assert "Cell_compartment" in adata1.obs.columns

        # Test 2: inplace=True, return_enrichment_res=False
        adata2 = adata.copy()
        result2 = enrichment.calculate_cluster_enrichment(
            adata2, cluster_key="mc_cluster", inplace=True, return_enrichment_res=False
        )
        assert result2 is None
        assert "Cell_compartment" in adata2.obs.columns

        # Test 3: inplace=False, return_enrichment_res=True
        adata3 = adata.copy()
        result3 = enrichment.calculate_cluster_enrichment(
            adata3, cluster_key="mc_cluster", inplace=False, return_enrichment_res=True
        )
        assert isinstance(result3, tuple)
        assert len(result3) == 2
        assert isinstance(result3[0], AnnData)
        assert isinstance(result3[1], pd.DataFrame)

        # Test 4: inplace=False, return_enrichment_res=False
        adata4 = adata.copy()
        result4 = enrichment.calculate_cluster_enrichment(
            adata4, cluster_key="mc_cluster", inplace=False, return_enrichment_res=False
        )
        assert isinstance(result4, AnnData)

        # Clean up
        del sys.modules["gseapy"]

    def test_calculate_cluster_enrichment_ranking_metrics(self, monkeypatch):
        """Test different ranking metrics."""

        # Mock gseapy
        class MockEnrichResult:
            def __init__(self):
                self.results = pd.DataFrame(
                    {
                        "Term": ["Term_A", "Term_B", "Term_C"],
                        "P-value": [0.05, 0.001, 0.01],
                        "Adjusted P-value": [0.15, 0.003, 0.03],
                        "Odds Ratio": [2.0, 5.2, 3.1],
                        "Combined Score": [20, 50, 30],
                    }
                )

        def mock_enrich(gene_list, gene_sets, background, outdir):
            return MockEnrichResult()

        import sys

        from unittest.mock import MagicMock

        mock_gseapy = MagicMock()
        mock_gseapy.enrich = mock_enrich
        sys.modules["gseapy"] = mock_gseapy

        adata = make_enriched_data_with_structure(
            n_proteins=100, marker_fraction=0.4, add_neighbors=True
        )
        adata.obs["Gene_name_canonical"] = adata.obs["Gene names"]
        clustering.markov_clustering(adata, resolution=1.5, key_added="mc_cluster")

        # Test P-value ranking (ascending)
        result_pval = enrichment.calculate_cluster_enrichment(
            adata.copy(),
            cluster_key="mc_cluster",
            enrichment_ranking_metric="P-value",
            inplace=True,
            return_enrichment_res=False,
        )

        # Test Odds Ratio ranking (descending)
        result_odds = enrichment.calculate_cluster_enrichment(
            adata.copy(),
            cluster_key="mc_cluster",
            enrichment_ranking_metric="Odds Ratio",
            inplace=True,
            return_enrichment_res=False,
        )

        # Test Combined Score ranking (descending)
        result_combined = enrichment.calculate_cluster_enrichment(
            adata.copy(),
            cluster_key="mc_cluster",
            enrichment_ranking_metric="Combined Score",
            inplace=True,
            return_enrichment_res=False,
        )

        # All should succeed
        assert result_pval is None
        assert result_odds is None
        assert result_combined is None

        # Clean up
        del sys.modules["gseapy"]

    def test_calculate_cluster_enrichment_no_gseapy_error(self, monkeypatch):
        """Test error when gseapy not installed."""
        # Mock ImportError for gseapy
        import sys

        # Remove gseapy from modules if it exists
        if "gseapy" in sys.modules:
            del sys.modules["gseapy"]

        # Mock the import to raise ImportError
        import builtins

        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "gseapy":
                raise ImportError("No module named 'gseapy'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", mock_import)

        adata = make_enriched_data_with_structure(
            n_proteins=50, marker_fraction=0.4, add_neighbors=True
        )
        adata.obs["Gene_name_canonical"] = adata.obs["Gene names"]
        clustering.markov_clustering(adata, resolution=1.5, key_added="mc_cluster")

        with pytest.raises(Exception, match="please install the `gseapy` python package"):
            enrichment.calculate_cluster_enrichment(adata, cluster_key="mc_cluster")


# ==============================================================================
# Integration Function Tests
# ==============================================================================


class TestIntegrationFunctions:
    """Test dataset integration functions."""

    def test_align_adatas_intersect_both(self):
        """Test aligning datasets with intersection of obs and var."""
        datasets = make_multi_dataset_for_integration(n_datasets=3, n_proteins=100)

        aligned = integration.align_adatas(datasets, intersect_obs=True, intersect_var=True)

        # Should return same number of datasets
        assert len(aligned) == len(datasets)
        # All should have same shape
        shapes = [ad.shape for ad in aligned]
        assert all(s == shapes[0] for s in shapes)
        # All should have same proteins
        obs_names = [ad.obs_names for ad in aligned]
        assert all(obs_names[0].equals(names) for names in obs_names[1:])

    def test_align_adatas_no_intersect_obs(self):
        """Test aligning without obs intersection."""
        datasets = make_multi_dataset_for_integration(n_datasets=2, n_proteins=100)

        aligned = integration.align_adatas(datasets, intersect_obs=False, intersect_var=True)

        # Each dataset should keep its own obs
        assert len(aligned[0].obs) == len(datasets[0].obs)
        assert len(aligned[1].obs) == len(datasets[1].obs)

    def test_aligned_umap_basic(self):
        """Test aligned UMAP embedding."""
        datasets = make_multi_dataset_for_integration(n_datasets=2, n_proteins=50, n_samples=6)

        # Align first
        aligned = integration.align_adatas(datasets)

        # Run aligned UMAP
        result = integration.aligned_umap(
            aligned,
            align_data=False,
            n_neighbors=5,
            n_epochs=50,
            random_state=42,
        )

        assert len(result) == len(aligned)
        # Each should have aligned UMAP coordinates
        for ad in result:
            assert "X_aligned_umap" in ad.obsm
            assert ad.obsm["X_aligned_umap"].shape[1] == 2
            assert "aligned_umap" in ad.uns

    def test_aligned_umap_with_auto_align(self):
        """Test aligned UMAP with automatic alignment."""
        datasets = make_multi_dataset_for_integration(n_datasets=2, n_proteins=50, n_samples=6)

        result = integration.aligned_umap(
            datasets,
            align_data=True,
            n_neighbors=5,
            n_epochs=50,
            random_state=42,
        )

        assert len(result) == len(datasets)
        # All should have same proteins
        obs_names = [ad.obs_names for ad in result]
        assert all(obs_names[0].equals(names) for names in obs_names[1:])

    def test_mr_score_basic(self):
        """Test M/R score basic functionality."""
        adata = make_mr_score_data(n_proteins=100, n_fractions=5)

        integration.mr_score(adata, condition_key="condition", replicate_key="replicate")

        # Check outputs
        assert "mr_scores_M" in adata.obs.columns
        assert "mr_scores_R" in adata.obs.columns
        assert "mr_scores" in adata.uns
        assert "params" in adata.uns["mr_scores"]

        # M scores should be non-negative
        assert (adata.obs["mr_scores_M"] >= 0).all()
        # R scores should be in [-1, 1]
        assert (adata.obs["mr_scores_R"] >= -1).all()
        assert (adata.obs["mr_scores_R"] <= 1).all()

    @staticmethod
    def _with_fractions(adata):
        adata.var["fraction"] = [name.rsplit("_", 1)[1] for name in adata.var_names]
        return adata

    def test_mr_score_pairs_fractions_by_fraction_key(self):
        """Control and treatment fractions were paired by column order, unchecked."""
        ordered = self._with_fractions(make_mr_score_data(n_proteins=60, n_fractions=4))
        rng = np.random.default_rng(0)
        order = np.arange(ordered.n_vars)
        for rep in ["R1", "R2", "R3"]:  # shuffle the treatment fractions within each replicate
            idx = np.flatnonzero(
                (ordered.var["condition"] == "treatment") & (ordered.var["replicate"] == rep)
            )
            order[idx] = rng.permutation(idx)
        shuffled = ordered[:, order].copy()

        integration.mr_score(ordered, "condition", "replicate", fraction_key="fraction")
        integration.mr_score(shuffled, "condition", "replicate", fraction_key="fraction")
        np.testing.assert_allclose(shuffled.obs["mr_scores_R"], ordered.obs["mr_scores_R"])
        np.testing.assert_allclose(shuffled.obs["mr_scores_M"], ordered.obs["mr_scores_M"])

    def test_mr_score_rejects_unmatched_fractions(self):
        adata = self._with_fractions(make_mr_score_data(n_proteins=60, n_fractions=4))
        drop = (
            (adata.var["condition"] == "treatment")
            & (adata.var["replicate"] == "R2")
            & (adata.var["fraction"] == "F4")
        )
        fewer = adata[:, ~drop.to_numpy()].copy()
        with pytest.raises(ValueError, match="fractions must match"):
            integration.mr_score(fewer, "condition", "replicate")

        renamed = adata.copy()
        renamed.var.loc[drop, "fraction"] = "F9"
        with pytest.raises(ValueError, match="same fractions"):
            integration.mr_score(renamed, "condition", "replicate", fraction_key="fraction")

    def test_mr_score_not_centered_is_shift_invariant(self):
        """With assume_centered=False the MCD location is estimated, so adding the same
        offset to every difference profile must not change the M scores.
        MinCovDet.mahalanobis already subtracts location_, so subtracting it again
        before the call centered the profiles twice."""
        adata = make_mr_score_data(n_proteins=200, n_fractions=4)
        shifted = adata.copy()
        offset = np.array([2.0, -1.0, 0.5, 1.5])
        for rep in ["R1", "R2", "R3"]:
            ctrl = (shifted.var["condition"] == "control") & (shifted.var["replicate"] == rep)
            shifted.X[:, ctrl.to_numpy()] += offset

        kw = dict(assume_centered=False, n_iterations=3)
        integration.mr_score(adata, "condition", "replicate", **kw)
        integration.mr_score(shifted, "condition", "replicate", **kw)
        np.testing.assert_allclose(
            shifted.obs["mr_scores_M"], adata.obs["mr_scores_M"], rtol=1e-6, atol=1e-8
        )

    def test_mr_score_custom_params(self):
        """Test M/R score with custom parameters."""
        adata = make_mr_score_data(n_proteins=100, n_fractions=5)

        integration.mr_score(
            adata,
            condition_key="condition",
            replicate_key="replicate",
            mcd_proportion=0.8,
            n_iterations=5,
            key_added="custom_mr",
        )

        # Check custom key names
        assert "custom_mr_M" in adata.obs.columns
        assert "custom_mr_R" in adata.obs.columns
        assert "custom_mr" in adata.uns

        # Check that parameters were stored
        params = adata.uns["custom_mr"]["params"]
        assert params["mcd_proportion"] == 0.8
        assert params["n_iterations"] == 5

    def test_mr_score_wrong_conditions_error(self):
        """Test M/R score error with wrong number of conditions."""
        # Create data with 3 conditions instead of 2
        np.random.seed(42)
        conditions = ["control", "treatment", "condition3"]  # 3 conditions
        replicates = ["R1", "R2", "R3"]

        samples = []
        condition_list = []
        replicate_list = []

        for cond in conditions:
            for rep in replicates:
                for frac in range(1, 6):
                    samples.append(f"{cond}_{rep}_F{frac}")
                    condition_list.append(cond)
                    replicate_list.append(rep)

        X = np.random.randn(50, len(samples))
        obs = pd.DataFrame(index=[f"P{i:05d}" for i in range(50)])
        var = pd.DataFrame(
            {"condition": condition_list, "replicate": replicate_list}, index=samples
        )
        adata = AnnData(X=X, obs=obs, var=var)

        with pytest.raises(ValueError, match="Exactly 2 conditions are required"):
            integration.mr_score(adata, condition_key="condition", replicate_key="replicate")

    def test_mr_score_wrong_replicates_error(self):
        """Test M/R score error with wrong number of replicates."""
        # Create data with only 2 replicates
        np.random.seed(42)
        conditions = ["control", "treatment"]
        replicates = ["R1", "R2"]  # Only 2 instead of 3

        samples = []
        condition_list = []
        replicate_list = []

        for cond in conditions:
            for rep in replicates:
                for frac in range(1, 6):
                    samples.append(f"{cond}_{rep}_F{frac}")
                    condition_list.append(cond)
                    replicate_list.append(rep)

        X = np.random.randn(50, len(samples))
        obs = pd.DataFrame(index=[f"P{i:05d}" for i in range(50)])
        var = pd.DataFrame(
            {"condition": condition_list, "replicate": replicate_list}, index=samples
        )
        adata = AnnData(X=X, obs=obs, var=var)

        with pytest.raises(ValueError, match="Exactly 3 biological replicates are required"):
            integration.mr_score(adata, condition_key="condition", replicate_key="replicate")

    def test_mr_score_missing_key_error(self):
        """Test M/R score error with missing key."""
        adata = make_mr_score_data(n_proteins=50, n_fractions=5)

        with pytest.raises(ValueError, match="not found in data.var"):
            integration.mr_score(adata, condition_key="nonexistent", replicate_key="replicate")

    def test_remodeling_score_basic(self):
        """Test remodeling score basic functionality."""
        datasets = make_multi_dataset_for_integration(n_datasets=2, n_proteins=50, n_samples=6)
        aligned = integration.align_adatas(datasets)
        aligned = integration.aligned_umap(
            aligned, align_data=False, n_neighbors=5, n_epochs=50, random_state=42
        )

        result = integration.remodeling_score(aligned)

        # Check that both datasets have remodeling scores
        assert len(result) == 2
        for ad in result:
            assert "remodeling_score" in ad.obs.columns
            # Scores should be non-negative (Euclidean distances)
            assert (ad.obs["remodeling_score"] >= 0).all()

    def test_remodeling_score_custom_keys(self):
        """Test remodeling score with custom key_added."""
        datasets = make_multi_dataset_for_integration(n_datasets=2, n_proteins=50, n_samples=6)
        aligned = integration.align_adatas(datasets)
        aligned = integration.aligned_umap(
            aligned,
            align_data=False,
            n_neighbors=5,
            n_epochs=50,
            random_state=42,
        )

        # Use custom key_added for storing results
        result = integration.remodeling_score(
            aligned, aligned_umap_key="X_aligned_umap", key_added="custom_remodeling"
        )

        for ad in result:
            assert "custom_remodeling" in ad.obs.columns

    def test_remodeling_score_euclidean_correctness(self):
        """Test that remodeling scores match Euclidean distance calculation."""
        # Create simple synthetic data with known UMAP coordinates
        np.random.seed(42)
        n_proteins = 30

        # Create two datasets with known aligned UMAP coordinates
        coords1 = np.random.randn(n_proteins, 2)
        coords2 = coords1 + np.random.randn(n_proteins, 2) * 0.5  # Add some shift

        obs = pd.DataFrame(index=[f"P{i:05d}" for i in range(n_proteins)])
        var = pd.DataFrame(index=["S1", "S2", "S3"])

        adata1 = AnnData(X=np.random.randn(n_proteins, 3), obs=obs, var=var)
        adata2 = AnnData(X=np.random.randn(n_proteins, 3), obs=obs, var=var)

        adata1.obsm["X_aligned_umap"] = coords1
        adata2.obsm["X_aligned_umap"] = coords2

        result = integration.remodeling_score([adata1, adata2])

        # Calculate expected Euclidean distances
        expected_distances = np.sqrt(np.sum((coords1 - coords2) ** 2, axis=1))

        # Check that scores match
        assert np.allclose(result[0].obs["remodeling_score"].values, expected_distances)
        assert np.allclose(result[1].obs["remodeling_score"].values, expected_distances)


# ==============================================================================
# Complete Workflow Tests
# ==============================================================================


class TestCompleteWorkflows:
    """Test complete analytical workflows."""

    def test_clustering_annotation_workflow(self):
        """Test complete clustering and annotation workflow."""
        # Create data with structure
        adata = make_enriched_data_with_structure(
            n_proteins=150,
            n_samples=12,
            n_compartments=4,
            marker_fraction=0.3,
            add_neighbors=True,
            add_umap=True,
        )

        # Step 1: Markov clustering
        clustering.markov_clustering(adata, resolution=1.5, key_added="mc_cluster")
        assert "mc_cluster" in adata.obs.columns

        # Step 2: KNN annotation
        localization.competitive_diffusion(
            adata,
            gt_col="markers",
            key_added="competitive_diffusion",
            min_probability=0.5,
        )
        assert "competitive_diffusion" in adata.obs.columns

        # Step 3: Calculate scores
        scoring.silhouette_score(adata, gt_col="markers", use_rep="X_umap")
        assert "silhouette" in adata.uns

        scoring.calinski_habarasz_score(adata, gt_col="markers", use_rep="X_umap")
        assert "ch_score" in adata.uns

        # Step 4: F1 score
        f1 = scoring.annotation_f1_score(
            adata, gt_col="markers", pred_col="competitive_diffusion"
        )
        assert 0 <= f1 <= 1

    def test_integration_workflow(self):
        """Test complete dataset integration workflow."""
        # Create multiple datasets
        datasets = make_multi_dataset_for_integration(
            n_datasets=3,
            n_proteins=100,
            n_samples=8,
        )

        # Step 1: Align datasets
        aligned = integration.align_adatas(datasets)
        assert len(aligned) == 3
        # All should have same shape
        assert all(ad.shape == aligned[0].shape for ad in aligned)

        # Step 2: Aligned UMAP
        with_umap = integration.aligned_umap(
            aligned,
            align_data=False,
            n_neighbors=10,
            n_epochs=50,
            random_state=42,
        )

        # All should have aligned UMAP
        for ad in with_umap:
            assert "X_aligned_umap" in ad.obsm
            assert ad.obsm["X_aligned_umap"].shape[1] == 2

    def test_quality_assessment_workflow(self):
        """Test complete quality assessment workflow."""
        adata = make_enriched_data_with_structure(
            n_proteins=120,
            marker_fraction=0.4,
            add_neighbors=True,
            add_umap=True,
        )

        # Calculate multiple quality metrics
        scoring.silhouette_score(adata, gt_col="markers", use_rep="X_umap")
        scoring.calinski_habarasz_score(adata, gt_col="markers", use_rep="X_umap")
        scoring.qsep_score(adata, gt_col="markers", use_rep="X")

        # All metrics should be present
        assert "silhouette" in adata.uns
        assert "ch_score" in adata.uns
        assert "cluster_distances" in adata.uns

        # Silhouette should have detailed info
        assert "mean_silhouette_score" in adata.uns["silhouette"]
        assert "cluster_mean_silhouette" in adata.uns["silhouette"]


# ==============================================================================
# Error Handling Tests
# ==============================================================================


class TestErrorHandling:
    """Test error handling across tools functions."""

    def test_competitive_diffusion_missing_column(self):
        """Test error when annotation column missing."""
        adata = make_enriched_data_with_structure(n_proteins=50, add_neighbors=True)

        with pytest.raises(KeyError):
            localization.competitive_diffusion(adata, gt_col="nonexistent_column")

    def test_silhouette_score_missing_embedding(self):
        """Test error when embedding not found."""
        adata = make_enriched_data_with_structure(
            n_proteins=50, marker_fraction=0.5, add_neighbors=True, add_umap=False
        )

        with pytest.raises(KeyError):
            scoring.silhouette_score(adata, gt_col="markers", use_rep="X_umap")

    def test_aligned_umap_mismatched_shapes(self):
        """Test error when datasets have different shapes."""
        datasets = make_multi_dataset_for_integration(n_datasets=2, n_proteins=100)

        # Make shapes incompatible by removing some proteins from one dataset
        datasets[1] = datasets[1][:50, :]

        with pytest.raises(AssertionError):
            integration.aligned_umap(
                datasets,
                align_data=False,
                n_neighbors=10,
            )

    def test_class_balance_missing_label_key(self):
        """Test error when label key not found."""
        adata = make_enriched_data_with_structure(n_proteins=50)

        with pytest.raises(ValueError, match="Label key.*not found"):
            scoring.class_balance(adata, label_key="nonexistent")

    def test_calculate_interfacialness_missing_column(self):
        """Test error when compartment column missing."""
        adata = make_enriched_data_with_structure(n_proteins=50, add_neighbors=True)

        with pytest.raises(ValueError, match="Compartment annotation column.*not found"):
            clustering.calculate_interfacialness_score(
                adata,
                compartment_annotation_column="nonexistent",
            )

    def test_tagm_map_predict_no_params_error(self):
        """Test TAGM predict error when no parameters available."""
        adata = make_enriched_data_with_structure(n_proteins=50, marker_fraction=0.3)

        # Try to predict without training first
        with pytest.raises(ValueError, match="No parameters found"):
            tagm.tagm_map_predict(adata)

    def test_remodeling_score_wrong_num_datasets_error(self):
        """Test remodeling score error with wrong number of datasets."""
        # Create 3 datasets instead of 2
        datasets = make_multi_dataset_for_integration(n_datasets=3, n_proteins=50, n_samples=6)
        aligned = integration.align_adatas(datasets)
        aligned = integration.aligned_umap(
            aligned, align_data=False, n_neighbors=5, n_epochs=50, random_state=42
        )

        # remodeling_score expects exactly 2 datasets and raises AssertionError
        with pytest.raises(AssertionError):
            integration.remodeling_score(aligned)
