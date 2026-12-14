from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml

from cvdiscovery.inputs.generate import _build_cluster_config
from cvdiscovery.iterative import run_generated_iterative
from cvdiscovery.rate.projected import calc_projected_rate, calc_separatrix_analysis, project_committor_knn


class ProjectedRateTests(unittest.TestCase):
    def test_project_committor_knn_uniform_groups_duplicate_coordinates(self):
        positions = np.array([[0.0], [0.0], [1.0], [1.0]])
        q_full = np.array([0.2, 0.4, 0.8, 1.0])
        weights = np.ones(4)

        projected, diagnostics = project_committor_knn(
            positions,
            q_full,
            weights,
            {
                "n_neighbors": 2,
                "kernel": "uniform",
                "exclude_self": False,
                "standardize": False,
                "clip": None,
            },
        )

        np.testing.assert_allclose(projected, [0.3, 0.3, 0.9, 0.9])
        self.assertEqual(diagnostics["effective_neighbors"].tolist(), [2, 2, 2, 2])

    def test_project_committor_knn_uses_trajectory_weights(self):
        positions = np.array([[0.0], [0.0]])
        q_full = np.array([0.2, 0.6])
        weights = np.array([1.0, 3.0])

        projected, _ = project_committor_knn(
            positions,
            q_full,
            weights,
            {
                "n_neighbors": 2,
                "kernel": "uniform",
                "exclude_self": False,
                "standardize": False,
                "clip": None,
            },
        )

        np.testing.assert_allclose(projected, [0.5, 0.5])

    def test_calc_projected_rate_writes_standard_outputs(self):
        root = Path(__file__).resolve().parents[1]
        with open(root / "test/configs/10_projected_rate_fixture.yaml") as fh:
            config = yaml.safe_load(fh)["projected_rate"]

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            config["out_dir"] = str(out_dir)

            calc_projected_rate(config)

            rate_path = out_dir / "projected_fixture_committor_rate.csv"
            values_path = out_dir / "projected_fixture_committor_projected_values.csv"
            diag_path = out_dir / "projected_fixture_committor_projection_diagnostics.csv"
            fit_path = out_dir / "projected_fixture_committor_fit_results.csv"
            hist_csv_path = out_dir / "projected_fixture_committor_separatrix_q_full_histogram.csv"
            hist_fig_path = out_dir / "projected_fixture_committor_separatrix_q_full_histogram.pdf"

            for path in (rate_path, values_path, diag_path, fit_path, hist_csv_path, hist_fig_path):
                self.assertTrue(path.exists(), f"Missing expected output: {path}")

            rate = pd.read_csv(rate_path)
            self.assertTrue({"tau(ps)", "C_q", "var_q"}.issubset(rate.columns))
            self.assertTrue(np.isfinite(rate["C_q"]).all())

            values = pd.read_csv(values_path)
            self.assertTrue(values["q_projected"].between(0.0, 1.0).all())

            diagnostics = pd.read_csv(diag_path)
            self.assertEqual(diagnostics.loc[0, "estimator"], "knn")
            self.assertEqual(int(diagnostics.loc[0, "n_cvs"]), 1)

            histogram = pd.read_csv(hist_csv_path)
            self.assertEqual(histogram["count"].sum(), int(histogram.loc[0, "n_selected"]))
            self.assertEqual(histogram.loc[0, "separatrix_level"], 0.5)
            self.assertEqual(histogram.loc[0, "separatrix_dq"], 0.1)

    def test_calc_separatrix_analysis_uses_existing_projected_values_and_defaults(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            values_path = out_dir / "cluster_1_committor_projected_values.csv"
            pd.DataFrame(
                {
                    "q_full": [0.1, 0.3, 0.7, 0.9],
                    "q_projected": [0.39, 0.4, 0.5, 0.61],
                }
            ).to_csv(values_path, index=False)

            written = calc_separatrix_analysis({"label": "cluster_1", "out_dir": str(out_dir), "font_path": None})

            hist_csv_path = out_dir / "cluster_1_committor_separatrix_q_full_histogram.csv"
            hist_fig_path = out_dir / "cluster_1_committor_separatrix_q_full_histogram.pdf"
            self.assertEqual(set(written), {hist_csv_path, hist_fig_path})
            self.assertTrue(hist_csv_path.exists())
            self.assertTrue(hist_fig_path.exists())

            histogram = pd.read_csv(hist_csv_path)
            self.assertEqual(histogram["count"].sum(), 2)
            self.assertEqual(int(histogram.loc[0, "n_selected"]), 2)
            self.assertEqual(histogram.loc[0, "separatrix_level"], 0.5)
            self.assertEqual(histogram.loc[0, "separatrix_dq"], 0.1)
            self.assertEqual(len(histogram), 20)

    def test_calc_separatrix_analysis_accepts_plural_weights_column(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            pd.DataFrame(
                {
                    "q_full": [0.1, 0.3, 0.7, 0.9],
                    "q_projected": [0.39, 0.4, 0.5, 0.61],
                    "weights": [1.0, 2.0, 3.0, 4.0],
                }
            ).to_csv(out_dir / "cluster_1_committor_projected_values.csv", index=False)

            calc_separatrix_analysis(
                {
                    "label": "cluster_1",
                    "out_dir": str(out_dir),
                    "font_path": None,
                    "separatrix_hist_weighted": True,
                }
            )

            histogram = pd.read_csv(
                out_dir / "cluster_1_committor_separatrix_q_full_histogram.csv"
            )
            self.assertTrue(bool(histogram.loc[0, "weighted"]))
            self.assertEqual(histogram["count"].sum(), 5.0)
            self.assertEqual(histogram.loc[0, "weight_sum"], 5.0)

    def test_generate_cluster_config_patches_projected_rate_block(self):
        cfg = _build_cluster_config(
            {
                "train_vcn": {"out_dir": "models", "patience": 20},
                "rate": {},
                "projected_rate": {"full_cvs": "full.csv", "model_fn": "full_model.pt"},
            },
            3,
            Path("cluster_3_cvs.csv"),
        )

        self.assertEqual(cfg["projected_rate"]["label"], "cluster_3")
        self.assertEqual(cfg["projected_rate"]["cvs"], "cluster_3_cvs.csv")
        self.assertEqual(cfg["projected_rate"]["full_cvs"], "full.csv")

    def test_generated_iterative_projected_rate_loads_trajectory_once(self):
        root = Path(__file__).resolve().parents[1]
        fixture_traj = root / "test/fixtures/projected_rate/projected_traj.csv"
        fixture_full_cvs = root / "test/fixtures/projected_rate/full_cvs.csv"

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            selected_csv = tmp_path / "selected.csv"
            clusters_txt = tmp_path / "clusters.txt"
            base_yaml = tmp_path / "iterative.yaml"
            csv_out_dir = tmp_path / "inputs"
            rate_out_dir = tmp_path / "rates"

            pd.DataFrame({"selected_cv": ["x", "y", "z"]}).to_csv(selected_csv, index=False)
            clusters_txt.write_text("x,y\nz\n")
            base_yaml.write_text(
                yaml.safe_dump(
                    {
                        "generate": {
                            "csv_path": str(selected_csv),
                            "clusters_path": str(clusters_txt),
                            "csv_out_dir": str(csv_out_dir),
                            "stem": "cluster_cvs",
                        },
                        "projected_rate": {
                            "label": "template",
                            "traj_fn_pattern": str(fixture_traj),
                            "full_cvs": str(fixture_full_cvs),
                            "q_full_column": "q_full",
                            "out_dir": str(rate_out_dir),
                            "method": "committor",
                            "print_rate": False,
                            "lag_step": 1,
                            "finish": 2,
                            "stride": 1,
                            "n_frames": 8,
                            "save_freq": 1000,
                            "timestep": 1.0,
                            "projection": {
                                "estimator": "knn",
                                "n_neighbors": 3,
                                "kernel": "uniform",
                                "exclude_self": True,
                                "standardize": True,
                            },
                            "trend_filter": {
                                "lambda_min": 1.0e-3,
                                "lambda_max": 1.0e-3,
                                "n_lambda": 1,
                                "robust": False,
                            },
                            "font_path": None,
                        },
                    },
                    sort_keys=False,
                )
            )

            load_calls = []

            def counted_loader(pattern):
                load_calls.append(pattern)
                return pd.read_csv(pattern)

            with patch("cvdiscovery.rate.rate._load_trajectories", side_effect=counted_loader):
                run_generated_iterative(base_yaml, steps=["projected_rate"])

            self.assertEqual(len(load_calls), 1)
            self.assertTrue((csv_out_dir / "cluster_cvs_only_1.csv").exists())
            self.assertTrue((csv_out_dir / "cluster_cvs_only_2.csv").exists())
            self.assertFalse(list(tmp_path.glob("cluster_*_config.yaml")))

            for index in (1, 2):
                rate_path = rate_out_dir / f"cluster_{index}_committor_rate.csv"
                values_path = rate_out_dir / f"cluster_{index}_committor_projected_values.csv"
                self.assertTrue(rate_path.exists(), f"Missing expected output: {rate_path}")
                self.assertTrue(values_path.exists(), f"Missing expected output: {values_path}")

            first_cvs = pd.read_csv(csv_out_dir / "cluster_cvs_only_1.csv")
            self.assertEqual(first_cvs["selected_cv"].tolist(), ["x", "y"])

    def test_generated_iterative_separatrix_analysis_reuses_existing_projected_values(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            selected_csv = tmp_path / "selected.csv"
            clusters_txt = tmp_path / "clusters.txt"
            base_yaml = tmp_path / "iterative.yaml"
            csv_out_dir = tmp_path / "inputs"
            rate_out_dir = tmp_path / "rates"

            pd.DataFrame({"selected_cv": ["x", "y"]}).to_csv(selected_csv, index=False)
            clusters_txt.write_text("x\ny\n")
            rate_out_dir.mkdir()
            for index in (1, 2):
                pd.DataFrame(
                    {
                        "q_full": [0.1, 0.3, 0.7, 0.9],
                        "q_projected": [0.2, 0.45, 0.55, 0.8],
                    }
                ).to_csv(rate_out_dir / f"cluster_{index}_committor_projected_values.csv", index=False)

            base_yaml.write_text(
                yaml.safe_dump(
                    {
                        "generate": {
                            "csv_path": str(selected_csv),
                            "clusters_path": str(clusters_txt),
                            "csv_out_dir": str(csv_out_dir),
                            "stem": "cluster_cvs",
                        },
                        "projected_rate": {
                            "label": "template",
                            "traj_fn_pattern": "not_needed_for_separatrix.csv",
                            "out_dir": str(rate_out_dir),
                            "font_path": None,
                        },
                    },
                    sort_keys=False,
                )
            )

            with patch("cvdiscovery.rate.rate._load_trajectories") as loader:
                run_generated_iterative(base_yaml, steps=["separatrix_analysis"])

            loader.assert_not_called()
            self.assertTrue((csv_out_dir / "cluster_cvs_only_1.csv").exists())
            self.assertTrue((csv_out_dir / "cluster_cvs_only_2.csv").exists())
            for index in (1, 2):
                hist_path = rate_out_dir / f"cluster_{index}_committor_separatrix_q_full_histogram.csv"
                self.assertTrue(hist_path.exists(), f"Missing expected output: {hist_path}")
                histogram = pd.read_csv(hist_path)
                self.assertEqual(histogram["count"].sum(), 2)


if __name__ == "__main__":
    unittest.main()
