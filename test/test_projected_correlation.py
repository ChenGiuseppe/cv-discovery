from __future__ import annotations

import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml

from cvdiscovery.rate.projected_correlation import (
    CONFIG,
    load_records,
    main,
    plot,
    select_plot_indices,
    weighted_pearson,
)


class ProjectedCorrelationTests(unittest.TestCase):
    def _write_candidate(self, root: Path, index: int, q_projected, q_full, **extra):
        data = {"q_projected": q_projected, "q_full": q_full, **extra}
        pd.DataFrame(data).to_csv(root / f"data_{index}.csv", index=False)
        pd.DataFrame({"selected_cv": [f"Dihedral_phi_{index}", "psi"]}).to_csv(
            root / f"cvs_{index}.csv", index=False
        )

    def _config(self, root: Path, **plot_options):
        cfg = {
            "clusters": {
                "range": [1, 1],
                "data_path_template": str(root / "data_{i}.csv"),
                "cvs_path_template": str(root / "cvs_{i}.csv"),
            },
            "correlation": {"weighted": False},
            "plot": {"output_path": "correlation.pdf", **plot_options},
            "output_dir": str(root / "output"),
        }
        return cfg

    def test_exact_ordinary_correlations_and_constants(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_candidate(root, 1, [1, 2, 3], [2, 4, 6])
            cfg = self._config(root)
            summary = plot(cfg)
            self.assertAlmostEqual(summary.loc[0, "pearson_r"], 1.0)

            self._write_candidate(root, 1, [1, 2, 3], [6, 4, 2])
            summary = plot(cfg)
            self.assertAlmostEqual(summary.loc[0, "pearson_r"], -1.0)

            for q_projected, q_full, status in (
                ([1, 1, 1], [1, 2, 3], "constant_q_projected"),
                ([1, 2, 3], [1, 1, 1], "constant_q_full"),
                ([1, 1, 1], [2, 2, 2], "constant_both"),
            ):
                self._write_candidate(root, 1, q_projected, q_full)
                summary = plot(cfg)
                self.assertTrue(math.isnan(summary.loc[0, "pearson_r"]))
                self.assertEqual(summary.loc[0, "status"], status)

    def test_weighted_correlation_is_explicit_and_differs(self):
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 2.0, 1.0])
        weights = np.array([1.0, 2.0, 3.0])
        actual = weighted_pearson(x, y, weights)
        mean_x = np.sum(weights * x) / weights.sum()
        mean_y = np.sum(weights * y) / weights.sum()
        expected = (
            np.sum(weights * (x - mean_x) * (y - mean_y)) / weights.sum()
            / np.sqrt(
                (np.sum(weights * (x - mean_x) ** 2) / weights.sum())
                * (np.sum(weights * (y - mean_y) ** 2) / weights.sum())
            )
        )
        self.assertAlmostEqual(actual, expected)
        self.assertNotAlmostEqual(actual, np.corrcoef(x, y)[0, 1])

    def test_joint_finite_filtering_preserves_alignment(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_candidate(
                root, 1,
                [0.0, np.nan, 0.5, np.inf, 1.0],
                [0.0, 0.9, np.nan, 0.2, 1.0],
            )
            summary = plot(self._config(root))
            row = summary.iloc[0]
            self.assertEqual(row["n_total"], 5)
            self.assertEqual(row["n_finite"], 2)
            self.assertEqual(row["n_nonfinite_excluded"], 3)
            self.assertAlmostEqual(row["pearson_r"], 1.0)

    def test_ordering_additional_sets_and_converged_label(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for index in (1, 3, 4):
                self._write_candidate(root, index, [0, 1, 2], [0, 1, 2])
            for name in ("first", "converged"):
                pd.DataFrame({"q_projected": [0, 1], "q_full": [0, 1]}).to_csv(
                    root / f"{name}.csv", index=False
                )
            cfg = self._config(root)
            cfg["clusters"].update(
                {"range": [1, 4], "skip": [2],}
            )
            cfg["additional_sets"] = [
                {"label": "First extra", "data_path": str(root / "first.csv")},
                {"label": "Converged CVs", "data_path": str(root / "converged.csv")},
            ]
            records = load_records(cfg)
            self.assertEqual([r.cluster_index for r in records[:3]], [1, 3, 4])
            self.assertEqual([r.label for r in records[-2:]], ["First extra", "Converged CVs"])

            with patch("cvdiscovery.rate.projected_correlation.save_figure") as saver:
                plot(cfg)
                figure = saver.call_args.args[0]
                visible = [ax for ax in figure.axes if ax.get_visible()]
                self.assertEqual(len(visible), 5)
                self.assertTrue(any("Converged CVs" in text.get_text() for text in visible[-1].texts))

    def test_subsampling_is_reproducible_and_does_not_change_statistic(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            q_projected = np.linspace(0, 1, 100)
            q_full = q_projected**2
            self._write_candidate(root, 1, q_projected, q_full)
            cfg = self._config(root, max_points_per_panel=11, sampling_seed=42)
            first = plot(cfg)
            second = plot(cfg)
            self.assertEqual(first.loc[0, "n_plotted"], 11)
            self.assertAlmostEqual(first.loc[0, "pearson_r"], np.corrcoef(q_projected, q_full)[0, 1])
            self.assertTrue(np.array_equal(select_plot_indices(100, 11, 42, 0), select_plot_indices(100, 11, 42, 0)))
            pd.testing.assert_frame_equal(first, second)

    def test_cli_writes_pdf_and_summary(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_candidate(root, 1, [0, 1, 2], [0, 1, 2])
            config_path = root / "config.yaml"
            config_path.write_text(yaml.safe_dump(self._config(root)))
            self.assertEqual(main(["--config", str(config_path)]), 0)
            self.assertTrue((root / "output" / "correlation.pdf").exists())
            self.assertTrue((root / "output" / "correlation_summary.csv").exists())

    def test_validation_errors_identify_field_or_file(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_candidate(root, 1, [0, 1], [0, 1])
            with self.assertRaisesRegex(ValueError, "plot.ncols"):
                plot(self._config(root, ncols=0))
            with self.assertRaisesRegex(ValueError, "required columns"):
                pd.DataFrame({"q_full": [0, 1]}).to_csv(root / "data_1.csv", index=False)
                plot(self._config(root))

            self._write_candidate(root, 1, [0, 1], [0, 1], weight=[1, -1])
            cfg = self._config(root)
            cfg["correlation"] = {"weighted": True}
            with self.assertRaisesRegex(ValueError, "negative weights"):
                plot(cfg)


if __name__ == "__main__":
    unittest.main()
