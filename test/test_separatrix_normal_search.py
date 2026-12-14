from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml

from cvdiscovery.rate.separatrix_normal_search import (
    _load_candidate_coefficients,
    _load_candidate_coordinate,
    _load_candidate_distribution,
    _load_existing_search_summary,
    _normal_coefficients_path,
    _order_candidates_by_cluster_index,
    _place_non_overlapping_annotations,
    _plot_coefficients_comparison,
    _plot_coordinate_comparison,
    _validate_coefficients_config,
    _validate_coordinate_config,
    analyze_normal_search,
)
from cvdiscovery.rate.separatrix_normal import _weighted_coordinate_profile


class SeparatrixNormalSearchTests(unittest.TestCase):
    def _write_candidate_files(self, root, stem, coefficients, cvs=("x", "y")):
        summary = root / f"{stem}_separatrix_normal_summary.csv"
        values = root / f"{stem}_separatrix_normal_values.csv"
        coeff = root / f"{stem}_separatrix_normal_coefficients.csv"
        pd.DataFrame([{"label": stem, "level": 0.5, "plane_offset_standardized": 0.0}]).to_csv(summary, index=False)
        pd.DataFrame({
            "split": ["train", "train"],
            "q_full": [0.4, 0.6],
            "conditional_weight": [1.0, 1.0],
            "equilibrium_weight": [1.0, 2.0],
            "projected_coordinate": [-1.0, 1.0],
            "plane_offset": [0.0, 0.0],
        }).to_csv(values, index=False)
        pd.DataFrame({"cv": list(cvs), "coefficient_standardized": list(coefficients)}).to_csv(coeff, index=False)
        return summary, values, coeff

    def test_ranks_successful_rate_converged_candidate_and_writes_selector(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            template = root / "cluster_{i}.csv"
            rows = [
                {"label": "narrow", "cvs": "x;y", "n_cvs_active": 2, "validation_available": True, "validation_mse_from_half": 0.01, "validation_std_q": 0.1, "train_mse_from_half": 0.02, "train_std_q": 0.2, "success": True, "level": 0.5, "plane_offset_standardized": 0.0},
                {"label": "broad", "cvs": "x;y;z", "n_cvs_active": 3, "validation_available": True, "validation_mse_from_half": 0.05, "validation_std_q": 0.2, "train_mse_from_half": 0.06, "train_std_q": 0.3, "success": True, "level": 0.5, "plane_offset_standardized": 0.0},
                {"label": "failed", "cvs": "z", "n_cvs_active": 1, "validation_available": True, "validation_mse_from_half": 0.001, "validation_std_q": 0.01, "train_mse_from_half": 0.001, "train_std_q": 0.01, "success": False, "level": 0.5, "plane_offset_standardized": 0.0},
            ]
            for index, row in enumerate(rows, 1):
                pd.DataFrame([row]).to_csv(str(template).format(i=index), index=False)
                split = ["validation", "train", "train"] if index == 1 else ["train", "train", "train"]
                pd.DataFrame({
                    "split": split,
                    "q_full": [0.45, 0.50, 0.60] if index == 1 else [0.10, 0.50, 0.90],
                    "conditional_weight": [1.0, 2.0, 1.0],
                    "equilibrium_weight": [1.0, 2.0, 1.0],
                    "projected_coordinate": [-1.0, 0.0, 1.0],
                    "plane_offset": [0.0, 0.0, 0.0],
                }).to_csv(root / f"cluster_{index}_values.csv", index=False)
                pd.DataFrame({
                    "cv": ["x", "y", "z"],
                    "coefficient_standardized": [0.2, -0.1, 0.0],
                }).to_csv(root / f"cluster_{index}_coefficients.csv", index=False)
            rate_path = root / "rates.csv"
            pd.DataFrame({"cluster_index": [1, 2, 3], "converged": [True, False, True], "rank": [1, 2, 3]}).to_csv(rate_path, index=False)
            result = analyze_normal_search({
                "clusters": {"range": [1, 3], "summary_path_template": str(template)},
                "cv_search": {"rate_convergence_path": str(rate_path)},
                "output_dir": str(root / "search"),
                "output_path": "ranking.pdf",
            })
            self.assertEqual(result.iloc[0]["label"], "narrow")
            self.assertEqual(int(result["recommended"].sum()), 1)
            self.assertIn("failed", result["label"].tolist())
            selected = pd.read_csv(root / "search" / "ranking_recommended_cvs.csv")
            self.assertEqual(selected["selected_cv"].tolist(), ["x", "y"])
            self.assertTrue((root / "search" / "ranking_summary.csv").exists())
            self.assertTrue((root / "search" / "ranking.pdf").exists())
            self.assertTrue((root / "search" / "ranking_q_distributions.pdf").exists())
            self.assertTrue((root / "search" / "ranking_coordinates.pdf").exists())
            self.assertEqual(result.iloc[0]["distribution_split"], "validation")
            self.assertEqual(result.iloc[1]["distribution_split"], "train")

    def test_weighted_histogram_uses_selected_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary = root / "candidate_separatrix_normal_summary.csv"
            values_path = root / "candidate_separatrix_normal_values.csv"
            pd.DataFrame([{
                "label": "weighted", "values_path": str(values_path), "validation_available": True,
            }]).to_csv(summary, index=False)
            pd.DataFrame({
                "split": ["validation", "validation", "train"],
                "q_full": [0.1, 0.9, 0.5],
                "conditional_weight": [9.0, 1.0, 10.0],
            }).to_csv(values_path, index=False)
            record = _load_candidate_distribution(
                {"label": "weighted", "values_path": str(values_path), "validation_available": True, "normal_summary_path": str(summary)},
                {"distribution_plot": {"range": [0.0, 1.0]}},
                np.linspace(0.0, 1.0, 3),
            )
            self.assertEqual(record["split"], "validation")
            self.assertAlmostEqual(float(record["probability"].sum()), 1.0)
            self.assertGreater(float(record["probability"][0]), float(record["probability"][1]))

    def test_old_and_explicit_coefficient_path_resolution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary, _, coefficients = self._write_candidate_files(root, "candidate", [1.0, -0.5])
            inferred = _normal_coefficients_path({"label": "candidate", "normal_summary_path": str(summary)})
            self.assertEqual(inferred, coefficients)
            explicit_dir = root / "artifacts"
            explicit_dir.mkdir()
            explicit = explicit_dir / "coefficients.csv"
            pd.DataFrame({"cv": ["a"], "coefficient_standardized": [0.25]}).to_csv(explicit, index=False)
            row = {"label": "candidate", "normal_summary_path": str(summary), "coefficients_path": "artifacts/coefficients.csv"}
            self.assertEqual(_normal_coefficients_path(row), explicit)
            loaded = _load_candidate_coefficients(row)
            self.assertEqual(loaded["cv_labels"], ["a"])
            self.assertEqual(loaded["coefficient_values"].tolist(), [0.25])

    def test_cluster_index_ordering_is_numeric_and_nonmutating(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frame = pd.DataFrame([
                {"label": "cluster_10", "cluster_index": 10, "normal_rank": 1, "normal_summary_path": str(root / "a.csv")},
                {"label": "additional_set", "cluster_index": np.nan, "normal_rank": 2, "normal_summary_path": str(root / "b.csv")},
                {"label": "cluster_2", "cluster_index": np.nan, "normal_rank": 3, "normal_summary_path": str(root / "c.csv")},
                {"label": "candidate", "cluster_index": np.nan, "normal_rank": 4, "normal_summary_path": str(root / "cluster_1_summary.csv")},
            ])
            original = frame.copy(deep=True)
            ordered = _order_candidates_by_cluster_index(frame)
            self.assertEqual(ordered["label"].tolist(), ["candidate", "cluster_2", "cluster_10", "additional_set"])
            self.assertEqual(ordered["normal_rank"].tolist(), [4, 3, 1, 2])
            pd.testing.assert_frame_equal(frame, original)

    def test_coefficient_panels_use_cluster_order_common_xlim_and_figsize(self):
        import matplotlib
        matplotlib.use("Agg")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidates = [
                self._write_candidate_files(root, "cluster_3", [-1.0, 0.0], ("a", "b")),
                self._write_candidate_files(root, "cluster_1", [0.5] * 5, ("a", "b", "c", "d", "e")),
                self._write_candidate_files(root, "cluster_2", [0.25] * 9, tuple(f"cv{i}" for i in range(9))),
            ]
            frame = pd.DataFrame([
                {"label": "cluster_3", "normal_rank": 1, "normal_summary_path": str(candidates[0][0])},
                {"label": "cluster_1", "normal_rank": 3, "normal_summary_path": str(candidates[1][0])},
                {"label": "cluster_2", "normal_rank": 2, "normal_summary_path": str(candidates[2][0])},
            ])
            cfg = {"output_dir": str(root), "coefficients_plot": {"ncols": 3, "figsize": [8.0, 4.5], "bar_width": 0.6, "y_label": "Coefficient label", "ylabel_x": 0.035, "left": 0.17, "right": 0.95, "bottom": 0.22, "top": 0.96, "wspace": 0.07, "hspace": 0.21}}
            with patch("cvdiscovery.rate.separatrix_normal_search.save_figure") as saver:
                _plot_coefficients_comparison(frame, cfg, root / "ranking.pdf")
            fig = saver.call_args.args[0]
            visible = [ax for ax in fig.axes if ax.get_visible()]
            self.assertEqual([ax.texts[0].get_text().split()[0] for ax in visible], ["cluster_1", "cluster_2", "cluster_3"])
            np.testing.assert_allclose(fig.get_size_inches(), [8.0, 4.5])
            self.assertEqual(fig._supylabel.get_text(), "Coefficient label")
            self.assertTrue(all(ax.get_ylabel() == "" for ax in visible))
            self.assertAlmostEqual(fig._supylabel.get_position()[0], 0.035)
            self.assertAlmostEqual(fig.subplotpars.left, 0.17)
            self.assertAlmostEqual(fig.subplotpars.right, 0.95)
            self.assertAlmostEqual(fig.subplotpars.bottom, 0.22)
            self.assertAlmostEqual(fig.subplotpars.top, 0.96)
            self.assertAlmostEqual(fig.subplotpars.wspace, 0.07)
            self.assertAlmostEqual(fig.subplotpars.hspace, 0.21)
            self.assertTrue(all(ax.get_xlim() == (-0.5, 8.5) for ax in visible))
            self.assertTrue(all(np.isclose(patch.get_width(), 0.6) for ax in visible for patch in ax.patches))
            self.assertEqual([len(ax.patches) for ax in visible], [5, 9, 2])

    def test_weighted_coordinate_profile_uses_equilibrium_weights(self):
        centers, means = _weighted_coordinate_profile(
            np.array([0.0, 0.5, 1.0]),
            np.array([0.0, 1.0, 0.5]),
            np.array([1.0, 3.0, 1.0]),
            2,
        )
        np.testing.assert_allclose(centers, [0.0, 0.625])
        np.testing.assert_allclose(means, [0.0, 0.875])

    def test_coordinate_comparison_reconstructs_profiles_and_orders_panels(self):
        import matplotlib
        matplotlib.use("Agg")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidates = [
                self._write_candidate_files(root, "cluster_3", [0.1, -0.1]),
                self._write_candidate_files(root, "cluster_1", [0.2, -0.2]),
                self._write_candidate_files(root, "cluster_2", [0.3, -0.3]),
            ]
            for index, (_, values, _) in enumerate(candidates):
                validation = ["validation", "train", "train"][index]
                pd.DataFrame({
                    "split": ["train", validation],
                    "q_full": [0.2, 0.8],
                    "conditional_weight": [1.0, 1.0],
                    "equilibrium_weight": [1.0, 2.0],
                    "projected_coordinate": [float(index), float(index + 10)],
                    "plane_offset": [0.0, 0.0],
                }).to_csv(values, index=False)
            frame = pd.DataFrame([
                {"label": "cluster_3", "normal_rank": 1, "normal_summary_path": str(candidates[0][0])},
                {"label": "cluster_1", "normal_rank": 3, "normal_summary_path": str(candidates[1][0])},
                {"label": "cluster_2", "normal_rank": 2, "normal_summary_path": str(candidates[2][0])},
            ])
            cfg = {"output_dir": str(root), "coordinate_plot": {"ncols": 2, "legend": {"enabled": True}, "y_label": "Coordinate label", "ylabel_x": 0.035, "left": 0.17, "right": 0.95, "bottom": 0.22, "top": 0.96, "wspace": 0.06, "hspace": 0.16}}
            with patch("cvdiscovery.rate.separatrix_normal_search.save_figure") as saver:
                output = _plot_coordinate_comparison(frame, cfg, root / "ranking.pdf")
            fig = saver.call_args.args[0]
            visible = [ax for ax in fig.axes if ax.get_visible()]
            self.assertEqual(len(visible), 3)
            self.assertEqual([ax.texts[0].get_text().split()[0] for ax in visible], ["cluster_1", "cluster_2", "cluster_3"])
            self.assertEqual(sum(not ax.get_visible() for ax in fig.axes), 1)
            self.assertIsNone(fig._suptitle)
            self.assertTrue(all(ax.get_title() == "" for ax in visible))
            self.assertEqual(fig._supylabel.get_text(), "Coordinate label")
            self.assertTrue(all(ax.get_ylabel() == "" for ax in visible))
            self.assertAlmostEqual(fig._supylabel.get_position()[0], 0.035)
            self.assertAlmostEqual(fig.subplotpars.left, 0.17)
            self.assertAlmostEqual(fig.subplotpars.right, 0.95)
            self.assertAlmostEqual(fig.subplotpars.bottom, 0.22)
            self.assertAlmostEqual(fig.subplotpars.top, 0.96)
            self.assertAlmostEqual(fig.subplotpars.wspace, 0.06)
            self.assertAlmostEqual(fig.subplotpars.hspace, 0.16)
            self.assertTrue(all(len(ax.lines) >= 2 for ax in visible))
            self.assertEqual(len(fig.legends), 1)
            self.assertEqual(output.name, "ranking_coordinates.pdf")

    def test_existing_results_mode_preserves_stored_ranking(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old = root / "old"
            old.mkdir()
            first = self._write_candidate_files(old, "candidate_one", [-1.0, 0.0])
            second = self._write_candidate_files(old, "candidate_two", [0.5, -0.25])
            previous = old / "separatrix_normal_search_summary.csv"
            pd.DataFrame([
                {"label": "candidate_two", "normal_rank": 2, "selection_metric": 0.2, "normal_summary_path": second[0].name, "values_path": second[1].name, "recommended": False},
                {"label": "candidate_one", "normal_rank": 1, "selection_metric": 0.1, "normal_summary_path": first[0].name, "values_path": first[1].name, "recommended": True},
            ]).to_csv(previous, index=False)
            before = previous.read_bytes()
            with patch("cvdiscovery.rate.separatrix_normal_search._load_normal_summaries", side_effect=AssertionError), \
                 patch("cvdiscovery.rate.separatrix_normal_search._merge_search_table", side_effect=AssertionError), \
                 patch("cvdiscovery.rate.separatrix_normal_search._rank", side_effect=AssertionError):
                result = analyze_normal_search({
                    "existing_results": {"summary_path": str(previous)},
                    "output_dir": str(root / "new"),
                    "output_path": "separatrix_normal_search.pdf",
                })
            self.assertEqual(result["normal_rank"].tolist(), [1, 2])
            self.assertEqual(result["recommended"].tolist(), [True, False])
            self.assertEqual(previous.read_bytes(), before)
            self.assertTrue((root / "new" / "separatrix_normal_search.pdf").exists())
            self.assertTrue((root / "new" / "separatrix_normal_search_q_distributions.pdf").exists())
            self.assertTrue((root / "new" / "separatrix_normal_search_coefficients.pdf").exists())
            self.assertTrue((root / "new" / "separatrix_normal_search_coordinates.pdf").exists())

    def test_coefficient_comparison_has_signed_shared_panels(self):
        import matplotlib
        matplotlib.use("Agg")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidates = [
                self._write_candidate_files(root, "one", [-1.0, 0.0], ("x", "inactive")),
                self._write_candidate_files(root, "two", [0.5, -0.25, 0.0], ("a", "b", "c")),
                self._write_candidate_files(root, "three", [0.2], ("z",)),
            ]
            frame = pd.DataFrame([
                {"label": "one", "normal_rank": 1, "normal_summary_path": str(candidates[0][0])},
                {"label": "two", "normal_rank": 2, "normal_summary_path": str(candidates[1][0])},
                {"label": "three", "normal_rank": 3, "normal_summary_path": str(candidates[2][0])},
            ])
            with patch("cvdiscovery.rate.separatrix_normal_search.save_figure") as saver:
                output = _plot_coefficients_comparison(frame, {"output_dir": str(root), "coefficients_plot": {"ncols": 2}}, root / "ranking.pdf")
            fig = saver.call_args.args[0]
            visible = [ax for ax in fig.axes if ax.get_visible()]
            self.assertEqual(len(visible), 3)
            self.assertEqual(sum(not ax.get_visible() for ax in fig.axes), 1)
            self.assertTrue(all(ax.get_title() == "" for ax in fig.axes))
            self.assertIsNone(fig._suptitle)
            self.assertEqual(visible[0].get_xticklabels()[1].get_text(), "inactive")
            self.assertEqual(float(visible[0].patches[0].get_height()), -1.0)
            limits = [ax.get_ylim() for ax in visible]
            self.assertTrue(all(limit == limits[0] for limit in limits))
            self.assertAlmostEqual(limits[0][0], -limits[0][1])
            self.assertIsNone(visible[0].get_legend())
            self.assertEqual(output, root / "ranking_coefficients.pdf")

    def test_coefficient_validation_errors_are_informative(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary = root / "candidate_separatrix_normal_summary.csv"
            summary.write_text("label\nmissing\n")
            row = {"label": "missing", "normal_summary_path": str(summary)}
            with self.assertRaisesRegex(FileNotFoundError, "missing"):
                _load_candidate_coefficients(row)
            coefficient_path = root / "candidate_separatrix_normal_coefficients.csv"
            for columns, message in (({"coefficient_standardized": [1.0]}, "cv"), ({"cv": ["x"]}, "coefficient_standardized"), ({"cv": ["x"], "coefficient_standardized": ["bad"]}, "nonnumeric")):
                pd.DataFrame(columns).to_csv(coefficient_path, index=False)
                with self.assertRaisesRegex(ValueError, message):
                    _load_candidate_coefficients(row)
            with self.assertRaisesRegex(ValueError, "ncols"):
                _validate_coefficients_config({"coefficients_plot": {"ncols": 0}})
            with self.assertRaisesRegex(ValueError, "subplot_size"):
                _validate_coefficients_config({"coefficients_plot": {"subplot_size": [1.0]}})
            empty_coefficients = root / "empty_separatrix_normal_coefficients.csv"
            empty_coefficients.write_text("cv,coefficient_standardized\n")
            with self.assertRaisesRegex(ValueError, "no data rows"):
                _load_candidate_coefficients({"label": "empty", "normal_summary_path": str(root / "empty_separatrix_normal_summary.csv")})

    def test_coordinate_validation_errors_are_informative(self):
        with self.assertRaisesRegex(ValueError, "coordinate_plot.ncols"):
            _validate_coordinate_config({"coordinate_plot": {"ncols": 0}})
        with self.assertRaisesRegex(ValueError, "coordinate_plot.figsize"):
            _validate_coordinate_config({"coordinate_plot": {"figsize": [1.0]}})
        with self.assertRaisesRegex(ValueError, "coordinate_plot.bins"):
            _validate_coordinate_config({"coordinate_plot": {"bins": 1}})
        with self.assertRaisesRegex(ValueError, "coordinate_plot.y_range"):
            _validate_coordinate_config({"coordinate_plot": {"y_range": [1.0, 0.0]}})
        with self.assertRaisesRegex(ValueError, "coordinate_plot.left"):
            _validate_coordinate_config({"coordinate_plot": {"left": 0.9, "right": 0.8}})
        with self.assertRaisesRegex(ValueError, "coordinate_plot.bottom"):
            _validate_coordinate_config({"coordinate_plot": {"bottom": 0.9, "top": 0.8}})
        with self.assertRaisesRegex(ValueError, "coordinate_plot.ylabel_x"):
            _validate_coordinate_config({"coordinate_plot": {"ylabel_x": "bad"}})
        with self.assertRaisesRegex(ValueError, "coordinate_plot.left"):
            _validate_coordinate_config({"coordinate_plot": {"left": np.nan}})
        with self.assertRaisesRegex(ValueError, "coefficients_plot.right"):
            _validate_coefficients_config({"coefficients_plot": {"right": 1.1}})
        _validate_coordinate_config({"coordinate_plot": {"wspace": 0.0, "hspace": 0.0}})
        _validate_coefficients_config({"coefficients_plot": {"wspace": 0.0, "hspace": 0.0}})
        for key, value in (("wspace", -0.1), ("hspace", -0.1), ("wspace", np.nan), ("hspace", np.inf), ("wspace", "compact")):
            with self.assertRaisesRegex(ValueError, f"coordinate_plot.{key}"):
                _validate_coordinate_config({"coordinate_plot": {key: value}})

    def test_existing_summary_validation_errors_name_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            missing = root / "missing.csv"
            with self.assertRaisesRegex(FileNotFoundError, str(missing)):
                _load_existing_search_summary(missing)
            empty = root / "empty.csv"
            empty.write_text("")
            with self.assertRaisesRegex(ValueError, str(empty)):
                _load_existing_search_summary(empty)
            malformed = root / "malformed.csv"
            pd.DataFrame([{"label": "candidate"}]).to_csv(malformed, index=False)
            with self.assertRaisesRegex(ValueError, "normal_rank"):
                _load_existing_search_summary(malformed)

    def test_non_overlapping_annotations_skip_nonfinite_points(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(4, 3))
        points = [(index, 0.5 + index * 1e-5) for index in range(8)] + [(8, float("nan"))]
        labels = ["a very long candidate label" for _ in points]
        annotations = _place_non_overlapping_annotations(fig, ax, points, labels, fontsize=7)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes = [annotation.get_window_extent(renderer).expanded(1.01, 1.01) for annotation in annotations]
        self.assertEqual(len(annotations), 8)
        self.assertTrue(all(not first.overlaps(second) for index, first in enumerate(boxes) for second in boxes[index + 1:]))
        self.assertTrue(any(annotation.get_position() != (3, 3) for annotation in annotations))
        plt.close(fig)


if __name__ == "__main__":
    unittest.main()
