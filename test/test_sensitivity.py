import tempfile
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

artemis_model_agnostic = types.ModuleType("artemis.interactions_methods.model_agnostic")
artemis_model_agnostic.FriedmanHStatisticMethod = object
artemis_model_agnostic.GreenwellMethod = object
artemis_model_agnostic.SejongOhMethod = object
artemis_importance = types.ModuleType("artemis.importance_methods.model_agnostic")
artemis_importance.PartialDependenceBasedImportance = object
sys.modules.setdefault("artemis", types.ModuleType("artemis"))
sys.modules.setdefault("artemis.interactions_methods", types.ModuleType("artemis.interactions_methods"))
sys.modules.setdefault("artemis.interactions_methods.model_agnostic", artemis_model_agnostic)
sys.modules.setdefault("artemis.importance_methods", types.ModuleType("artemis.importance_methods"))
sys.modules.setdefault("artemis.importance_methods.model_agnostic", artemis_importance)

try:
    from cvdiscovery.vcn import sensitivity as sensitivity_module
except ImportError as exc:  # pragma: no cover - depends on optional sensitivity deps
    sensitivity_module = None
    SENSITIVITY_IMPORT_ERROR = exc
else:
    SENSITIVITY_IMPORT_ERROR = None


@unittest.skipIf(sensitivity_module is None, f"sensitivity dependencies unavailable: {SENSITIVITY_IMPORT_ERROR}")
class SensitivityReuseTests(unittest.TestCase):
    def test_qgrad_groups_angle_pairs_with_tangential_derivative(self):
        traj = pd.DataFrame(
            {
                "theta_sin": [0.6, 0.0],
                "theta_cos": [0.8, 1.0],
                "x": [1.0, 2.0],
            }
        )
        grads = np.array(
            [
                [2.0, 3.0, 4.0],
                [5.0, 7.0, -6.0],
            ]
        )

        importance = sensitivity_module._angle_tangential_qgrad_importance(
            grads,
            traj,
            ["theta_sin", "theta_cos", "x"],
        )
        scores = importance.set_index("CV")["qgrad"]

        self.assertAlmostEqual(scores["theta"], 2.6)
        self.assertAlmostEqual(scores["x"], 5.0)
        self.assertEqual(
            importance.set_index("CV").loc["theta", "sensitivity_type"],
            "tangential_angle",
        )

    def test_pd_plot_rows_match_pair_completed_top_k_selection(self):
        importance = pd.DataFrame(
            {
                "Feature": ["theta_sin", "x", "theta_cos", "y"],
                "Importance": [10.0, 8.0, 1.0, 0.5],
            }
        )
        pair_partner = {
            "theta_sin": "theta_cos",
            "theta_cos": "theta_sin",
        }

        selected, plot_rows = sensitivity_module._paired_top_importance_rows(
            importance,
            "Feature",
            2,
            pair_partner,
            available_features=["theta_sin", "theta_cos", "x", "y"],
        )

        self.assertEqual(selected, ["theta_sin", "theta_cos"])
        self.assertEqual(plot_rows["Feature"].tolist(), ["theta_sin", "theta_cos"])

    def test_pair_completed_top_k_counts_final_columns(self):
        importance = pd.DataFrame(
            {
                "Feature": ["a_sin", "b_sin", "a_cos", "b_cos", "c_sin", "c_cos"],
                "Importance": [10.0, 9.0, 8.0, 7.0, 6.0, 5.0],
            }
        )
        pair_partner = {
            "a_sin": "a_cos",
            "a_cos": "a_sin",
            "b_sin": "b_cos",
            "b_cos": "b_sin",
            "c_sin": "c_cos",
            "c_cos": "c_sin",
        }

        selected, _ = sensitivity_module._paired_top_importance_rows(
            importance,
            "Feature",
            4,
            pair_partner,
            available_features=["a_sin", "a_cos", "b_sin", "b_cos", "c_sin", "c_cos"],
        )

        self.assertEqual(selected, ["a_sin", "a_cos", "b_sin", "b_cos"])

    def test_greenwell_compact_plot_settings(self):
        figsize, fontsize, kwargs = sensitivity_module._greenwell_heatmap_plot_settings(
            {"greenwell_plot_style": "compact"}
        )

        self.assertEqual(figsize, (3.25, 3.0))
        self.assertEqual(fontsize, 11.0)
        self.assertEqual(kwargs["interaction_color_map"], "Blues")
        self.assertEqual(kwargs["importance_color_map"], "YlOrBr")

    def test_greenwell_display_tables_use_cv_labels(self):
        ovo = pd.DataFrame(
            {
                "Feature 1": ["Dihedral_a_sin", "Bond_b"],
                "Feature 2": ["Angle_c_cos", "Agle_d"],
                "Greenwell Variable Interaction Measure": [0.2, 0.4],
            }
        )
        importance = pd.DataFrame(
            {
                "Feature": ["Dihedral_a_sin", "Bond_b", "Angle_c_cos", "Agle_d"],
                "Importance": [1.0, 0.8, 0.5, 0.3],
            }
        )

        ovo_plot, importance_plot = sensitivity_module._greenwell_display_tables(
            ovo,
            importance,
            {"greenwell_plot_style": "compact"},
        )

        self.assertEqual(ovo_plot.columns.tolist(), ["CV1", "CV2", "Greenwell interaction"])
        self.assertEqual(ovo_plot["CV1"].tolist(), ["a_sin", "b"])
        self.assertEqual(ovo_plot["CV2"].tolist(), ["c_cos", "d"])
        self.assertEqual(importance_plot["Feature"].tolist(), ["a_sin", "b", "c_cos", "d"])

    def test_greenwell_ordered_heatmap_labels_include_all_cvs(self):
        ovo_plot = pd.DataFrame(
            {
                "CV1": ["a", "a", "b"],
                "CV2": ["b", "c", "c"],
                "Greenwell interaction": [0.2, 0.5, 0.1],
            }
        )
        importance_plot = pd.DataFrame(
            {
                "Feature": ["a", "b", "c"],
                "Importance": [0.9, 0.4, 0.7],
            }
        )

        labels = sensitivity_module._greenwell_ordered_heatmap_labels(
            ovo_plot,
            importance_plot,
            asc_order=False,
        )

        self.assertEqual(set(labels), {"a", "b", "c"})
        self.assertEqual(len(labels), 3)

    def test_resolution_scan_selects_lowest_resolution_in_stable_plateau(self):
        scan = pd.DataFrame(
            {
                "resolution": [1.0, 1.5, 2.0, 3.0, 4.0],
                "n_clusters": [2, 3, 4, 5, 5],
                "modularity": [0.015, -0.016, -0.050, -0.131, -0.131],
                "singleton_fraction": [0.0, 0.0, 0.0, 0.0, 0.0],
                "largest_cluster_fraction": [0.8, 0.4, 0.4, 0.2, 0.2],
                "previous_ari": [np.nan, 0.049, 0.762, 0.667, 1.0],
                "next_ari": [0.049, 0.762, 0.667, 1.0, np.nan],
                "neighbor_ari": [0.049, 0.406, 0.714, 0.833, 1.0],
            }
        )

        selected_idx, annotated, reason = sensitivity_module._choose_resolution_scan_row(
            scan,
            stability_min=0.95,
        )

        self.assertEqual(float(annotated.loc[selected_idx, "resolution"]), 3.0)
        self.assertEqual(reason, "stable_plateau_lowest_resolution")
        self.assertEqual(int(annotated.loc[selected_idx, "plateau_size"]), 2)

    def test_resolution_scan_fallback_does_not_prefer_smaller_clusters(self):
        scan = pd.DataFrame(
            {
                "resolution": [0.5, 1.0, 2.0],
                "n_clusters": [1, 3, 6],
                "modularity": [0.4, 0.2, 0.1],
                "singleton_fraction": [0.0, 0.0, 0.5],
                "largest_cluster_fraction": [1.0, 0.5, 0.2],
                "previous_ari": [np.nan, 0.2, 0.2],
                "next_ari": [0.2, 0.2, np.nan],
                "neighbor_ari": [0.2, 0.2, 0.2],
            }
        )

        selected_idx, _, reason = sensitivity_module._choose_resolution_scan_row(
            scan,
            stability_min=0.95,
        )

        self.assertEqual(float(scan.loc[selected_idx, "resolution"]), 0.5)
        self.assertEqual(reason, "fallback_highest_modularity")

    def test_louvain_resolution_clusters_existing_greenwell_ovo_without_loading_model(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            ovo_path = tmp_path / "existing_greenwell_ovo.csv"
            pd.DataFrame(
                {
                    "Feature 1": [
                        "a_sin",
                        "a_sin",
                        "a_sin",
                        "a_cos",
                        "a_cos",
                        "b_sin",
                    ],
                    "Feature 2": [
                        "a_cos",
                        "b_sin",
                        "b_cos",
                        "b_sin",
                        "b_cos",
                        "b_cos",
                    ],
                    "Greenwell Variable Interaction Measure": [0.9, 0.001, 0.001, 0.001, 0.001, 0.8],
                }
            ).to_csv(ovo_path)

            with patch.object(sensitivity_module.torch.jit, "load", side_effect=AssertionError("loaded model")):
                results = sensitivity_module.sensitivity_analysis(
                    {
                        "label": "reuse",
                        "out_dir": str(tmp_path),
                        "interaction_ovo_path": str(ovo_path),
                        "clustering_method": "louvain",
                        "resolution": 1.0,
                        "random_seed": 123,
                    }
                )

            self.assertIn("interactions", results)
            self.assertIn("clusters", results)
            self.assertEqual(sorted(len(cluster) for cluster in results["clusters"].values()), [2, 2])
            self.assertTrue((tmp_path / "reuse_clusters.txt").exists())
            self.assertTrue((tmp_path / "reuse_louvain_graph.pdf").exists())

    def test_missing_louvain_resolution_runs_scan_and_plots_metrics(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            ovo_path = tmp_path / "existing_greenwell_ovo.csv"
            pd.DataFrame(
                {
                    "Feature 1": ["a", "a", "a", "b", "b", "c"],
                    "Feature 2": ["b", "c", "d", "c", "d", "d"],
                    "Greenwell Variable Interaction Measure": [0.9, 0.05, 0.04, 0.04, 0.05, 0.85],
                }
            ).to_csv(ovo_path)

            results = sensitivity_module.sensitivity_analysis(
                {
                    "label": "scan",
                    "out_dir": str(tmp_path),
                    "interaction_ovo_path": str(ovo_path),
                    "clustering_method": "louvain",
                    "resolution_scan": [0.5, 1.0, 1.5],
                    "random_seed": 123,
                }
            )

            self.assertIn("clusters", results)
            scan_csv = tmp_path / "scan_resolution_scan.csv"
            scan_png = tmp_path / "scan_resolution_scan_metrics.png"
            self.assertTrue(scan_csv.exists())
            self.assertTrue(scan_png.exists())
            scan = pd.read_csv(scan_csv)
            self.assertEqual(scan["resolution"].tolist(), [0.5, 1.0, 1.5])
            self.assertIn("neighbor_ari", scan.columns)
            self.assertIn("previous_ari", scan.columns)
            self.assertIn("next_ari", scan.columns)
            self.assertIn("plateau_id", scan.columns)
            self.assertEqual(int(scan["selected"].sum()), 1)
            self.assertTrue((tmp_path / "scan_resolution_1_clusters.txt").exists())
            self.assertTrue((tmp_path / "scan_clusters.txt").exists())

    def test_cluster_importance_filter_excludes_weak_feature_with_strong_interaction(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            ovo_path = tmp_path / "existing_greenwell_ovo.csv"
            importance_path = tmp_path / "pd_importance.csv"
            pd.DataFrame(
                {
                    "Feature 1": ["x", "x", "y"],
                    "Feature 2": ["y", "z", "z"],
                    "Greenwell Variable Interaction Measure": [0.95, 0.1, 0.1],
                }
            ).to_csv(ovo_path)
            pd.DataFrame(
                {
                    "Feature": ["x", "y", "z"],
                    "Importance": [1.0, 0.01, 0.8],
                }
            ).to_csv(importance_path)

            results = sensitivity_module.sensitivity_analysis(
                {
                    "label": "filtered",
                    "out_dir": str(tmp_path),
                    "interaction_ovo_path": str(ovo_path),
                    "cluster_importance_path": str(importance_path),
                    "cluster_importance_filter": True,
                    "clustering_method": "louvain",
                    "resolution": 2.0,
                }
            )

            clustered_features = {
                feature
                for cluster in results["clusters"].values()
                for feature in cluster
            }
            self.assertEqual(clustered_features, {"x", "z"})
            self.assertNotIn("y", clustered_features)
            self.assertTrue((tmp_path / "filtered_importance_elbow.png").exists())
            self.assertTrue((tmp_path / "filtered_clusters.txt").exists())


if __name__ == "__main__":
    unittest.main()
