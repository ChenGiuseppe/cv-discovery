from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from cvdiscovery.inputs.generate import _build_cluster_config
from cvdiscovery.iterative import run_generated_iterative
from cvdiscovery.rate.separatrix_normal import (
    _assign_block_split,
    _plot_coefficients,
    _plot_normal_coordinate,
    _plot_q_distribution,
    _plane_statistics,
    calc_separatrix_normal,
)


class SeparatrixNormalTests(unittest.TestCase):
    def _config(self, path, output, **updates):
        config = {
            "label": "cluster_1",
            "projected_values_path": str(path),
            "cvs": ["x", "y", "noise"],
            "out_dir": str(output),
            "device": "cpu",
            "validation": {"enabled": True, "fraction": 0.2, "block_size": 5, "seed": 12345},
            "plane": {"bandwidth": 0.20, "min_effective_samples": 5},
            "optimization": {"n_starts": 4, "adam_steps": 40, "lbfgs_steps": 2, "trace_every": 10},
        }
        config.update(updates)
        return config

    def test_weighted_slab_statistics(self):
        x = np.array([[0.0], [1.0], [2.0]])
        q = np.array([0.0, 1.0, 1.0])
        weights = np.array([1.0, 1.0, 8.0])
        stats = _plane_statistics(x, q, weights, np.array([1.0]), 1.0, 0.5)
        conditional = np.asarray(stats["conditional_weight"])
        expected = float(np.sum(conditional * q) / np.sum(conditional))
        self.assertNotAlmostEqual(float(stats["mean_q"]), float(np.mean(q)))
        self.assertAlmostEqual(float(stats["mean_q"]), expected, places=3)

    def test_normal_plot_labels_and_shared_save_helper(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            values = pd.DataFrame({
                "q_full": [0.2, 0.5, 0.8],
                "conditional_weight": [1.0, 2.0, 1.0],
                "equilibrium_weight": [1.0, 1.0, 1.0],
                "projected_coordinate": [-1.0, 0.0, 1.0],
            })
            masks = np.array([True, True, False]), np.array([False, False, True])
            cfg = {"plots": {"histogram_bins": 4, "coordinate_bins": 3}, "figsize": [3.0, 2.4]}
            coeff_path = root / "coefficients.csv"
            pd.DataFrame({"cv": ["x"], "coefficient_standardized": [1.0], "abs_coefficient_standardized": [1.0]}).to_csv(coeff_path, index=False)
            with patch("cvdiscovery.rate.separatrix_normal.save_figure") as saver:
                _, q_ax = _plot_q_distribution(values, cfg, root / "q.pdf", *masks, 0.5)
                _, coordinate_ax = _plot_normal_coordinate(values, cfg, root / "coordinate.pdf", *masks, 0.5, 0.0)
                _plot_coefficients(coeff_path, cfg, root / "coefficients.pdf")
            self.assertEqual(q_ax.get_xlabel(), r"$q$")
            self.assertEqual(q_ax.get_ylabel(), "Weighted cond. probability")
            q_text = " ".join(text.get_text() for text in q_ax.texts)
            q_text += " " + " ".join(text.get_text() for text in q_ax.get_legend().get_texts())
            self.assertNotIn("q_full", q_text)
            self.assertNotIn("ESS", q_text)
            self.assertIn("mean=", q_text)
            self.assertIn("std=", q_text)
            self.assertEqual(coordinate_ax.get_xlabel(), r"$s$")
            self.assertEqual(coordinate_ax.get_ylabel(), r"$\langle q\rangle_{\pi,s}$")
            coordinate_text = " ".join(text.get_text() for text in coordinate_ax.texts)
            self.assertNotIn("q_full", coordinate_text)
            self.assertNotIn("E_\\pi", coordinate_text)
            self.assertEqual(saver.call_count, 3)
            for call in saver.call_args_list:
                self.assertIs(call.args[2], cfg)

    def test_block_split_is_deterministic_and_disjoint(self):
        positions = np.arange(47)
        first = _assign_block_split(positions, len(positions), {"enabled": True, "fraction": 0.2, "block_size": 10, "seed": 7})
        second = _assign_block_split(positions, len(positions), {"enabled": True, "fraction": 0.2, "block_size": 10, "seed": 7})
        self.assertEqual(first[1:], second[1:])
        np.testing.assert_array_equal(first[0], second[0])
        blocks = positions // first[1]
        self.assertFalse(set(blocks[first[0] == "train"]) & set(blocks[first[0] == "validation"]))

    def test_known_normal_and_outputs(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(180, 3))
        true_n = np.array([0.8, -0.6, 0.0])
        q = 1.0 / (1.0 + np.exp(-4.0 * (x @ true_n - 0.2)))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "cluster_1_committor_projected_values.csv"
            pd.DataFrame({"frame_index": np.arange(len(q)), "weight": 1.0, "x": x[:, 0], "y": x[:, 1], "noise": x[:, 2], "q_full": q, "q_projected": q}).to_csv(source, index=False)
            result = calc_separatrix_normal(self._config(source, root / "out"))
            self.assertTrue(result["success"])
            for key in ("summary_path", "coefficients_path", "values_path", "trace_path"):
                self.assertTrue(result[key].exists())
            coefficients = pd.read_csv(result["coefficients_path"])
            recovered = coefficients["coefficient_standardized"].to_numpy()
            recovered /= np.linalg.norm(recovered)
            self.assertGreater(abs(float(np.dot(recovered, true_n))), 0.8)
            summary = pd.read_csv(result["summary_path"]).iloc[0]
            self.assertTrue(np.isfinite(summary["plane_offset_standardized"]))
            self.assertGreater(summary["validation_effective_sample_size"], 0)
            self.assertEqual(Path(summary["coefficients_path"]), result["coefficients_path"])
            self.assertTrue(Path(summary["coefficients_path"]).exists())

    def test_constant_cv_is_inactive(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=80)
        q = 1.0 / (1.0 + np.exp(-4 * x))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "cluster_1_committor_projected_values.csv"
            pd.DataFrame({"frame_index": np.arange(80), "weight": 1.0, "constant": 3.0, "x": x, "q_full": q}).to_csv(source, index=False)
            config = self._config(source, root / "out")
            config["cvs"] = ["constant", "x"]
            with patch("cvdiscovery.rate.separatrix_normal.warnings.warn"):
                result = calc_separatrix_normal(config)
            coefficients = pd.read_csv(result["coefficients_path"]).set_index("cv")
            self.assertFalse(bool(coefficients.loc["constant", "active"]))
            self.assertEqual(coefficients.loc["constant", "coefficient_standardized"], 0.0)
            self.assertTrue(bool(coefficients.loc["x", "active"]))

    def test_generated_config_patches_normal_block(self):
        cfg = _build_cluster_config({"projected_rate": {"out_dir": "projected"}, "separatrix_normal": {}}, 3, Path("cvs_3.csv"))
        normal = cfg["separatrix_normal"]
        self.assertEqual(normal["label"], "cluster_3")
        self.assertEqual(normal["cvs"], "cvs_3.csv")
        self.assertEqual(normal["projected_values_dir"], "projected")

    def test_generated_normal_run_does_not_load_trajectory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pd.DataFrame({"selected_cv": ["x"]}).to_csv(root / "selected.csv", index=False)
            (root / "clusters.txt").write_text("x\n")
            projected = root / "projected"
            projected.mkdir()
            x = np.linspace(-2, 2, 50)
            q = 1.0 / (1.0 + np.exp(-3.0 * x))
            pd.DataFrame({"frame_index": np.arange(50), "weight": 1.0, "x": x, "q_full": q}).to_csv(projected / "cluster_1_committor_projected_values.csv", index=False)
            base = {
                "generate": {"csv_path": str(root / "selected.csv"), "clusters_path": str(root / "clusters.txt"), "csv_out_dir": str(root / "inputs")},
                "separatrix_normal": {"projected_values_dir": str(projected), "out_dir": str(root / "normal"), "validation": {"enabled": False}, "optimization": {"n_starts": 2, "adam_steps": 2, "lbfgs_steps": 0}},
            }
            base_yaml = root / "base.yaml"
            base_yaml.write_text(yaml.safe_dump(base))
            with patch("cvdiscovery.rate.rate._load_trajectories") as loader:
                run_generated_iterative(base_yaml, steps=["separatrix_normal"])
            loader.assert_not_called()
            self.assertTrue((root / "normal" / "cluster_1_committor_separatrix_normal_summary.csv").exists())


if __name__ == "__main__":
    unittest.main()
