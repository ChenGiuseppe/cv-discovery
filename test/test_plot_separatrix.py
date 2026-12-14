from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt

from cvdiscovery.rate.separatrix import (
    CONFIG,
    SeparatrixRecord,
    _add_distribution_inset,
    _configure_q_axis_ticks,
    _load_cluster_records,
    _plot_title,
    main,
    plot,
)


def _normal_quantile_values(n: int, sigma: float) -> np.ndarray:
    from scipy import stats

    probabilities = (np.arange(n) + 0.5) / n
    return 0.5 + sigma * stats.norm.ppf(probabilities)


class PlotSeparatrixTests(unittest.TestCase):
    def test_distribution_inset_repeats_stairs_with_configured_zoom(self):
        records = [
            SeparatrixRecord(
                cluster_index=1,
                label="CV 1",
                source_path="values.csv",
                cvs_path="cvs.csv",
                q_values=np.array([0.25, 0.75]),
                hist_edges=np.array([0.0, 0.5, 1.0]),
                hist_density=np.array([12.0, 2.0]),
                summary={},
                style={"color": "darkorange", "linestyle": ":", "linewidth": 1.5},
            )
        ]
        fig, ax = plt.subplots()
        try:
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 12.0)
            inset = _add_distribution_inset(
                ax,
                records,
                {
                    "inset": {
                        "bounds": [0.4, 0.1, 0.5, 0.5],
                        "xlim": [0.1, 0.9],
                        "ylim": [0.0, 3.0],
                        "xticks": [0.1, 0.5, 0.9],
                        "yticks": 2,
                        "mark": False,
                    }
                },
            )

            self.assertIsNotNone(inset)
            np.testing.assert_allclose(inset.get_xlim(), [0.1, 0.9])
            np.testing.assert_allclose(inset.get_ylim(), [0.0, 3.0])
            np.testing.assert_allclose(inset.get_xticks(), [0.1, 0.5, 0.9])
            self.assertEqual(len(inset.patches), 1)
            self.assertEqual(inset.patches[0].get_edgecolor(), (1.0, 0.5490196078431373, 0.0, 1.0))
            self.assertEqual(inset.patches[0].get_linestyle(), ":")
        finally:
            plt.close(fig)

    def test_distribution_inset_is_optional(self):
        fig, ax = plt.subplots()
        try:
            self.assertIsNone(_add_distribution_inset(ax, [], {"inset": False}))
            self.assertEqual(len(fig.axes), 1)
        finally:
            plt.close(fig)

    def test_q_axis_shows_endpoints_midpoint_and_minor_ticks(self):
        fig, ax = plt.subplots()
        try:
            ax.set_xlim(0.0, 1.0)
            _configure_q_axis_ticks(ax, CONFIG)
            np.testing.assert_allclose(ax.get_xticks(), [0.0, 0.5, 1.0])
            np.testing.assert_allclose(ax.get_xticks(minor=True), [0.25, 0.75])
            self.assertEqual(
                [label.get_text() for label in ax.get_xticklabels()],
                ["0", "0.5", "1.0"],
            )
        finally:
            plt.close(fig)

    def test_auto_title_uses_upright_projected_subscript(self):
        self.assertEqual(
            _plot_title({"title": "auto", "separatrix": {"level": 0.5, "dq": 0.1}}),
            r"$q_{\mathrm{proj}}\in[0.4, 0.6]$",
        )

    def test_plot_separatrix_ranks_single_peak_clusters_by_q_std(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            values_dir = tmp_path / "values"
            cvs_dir = tmp_path / "cvs"
            output_dir = tmp_path / "plots"
            values_dir.mkdir()
            cvs_dir.mkdir()

            q_projected = np.full(200, 0.5)
            q_sets = {
                1: _normal_quantile_values(200, 0.04),
                2: _normal_quantile_values(200, 0.10),
                3: np.concatenate(
                    [
                        _normal_quantile_values(100, 0.025) - 0.2,
                        _normal_quantile_values(100, 0.025) + 0.2,
                    ]
                ),
            }
            cv_sets = {
                1: ["Dihedral_alpha_sin", "Dihedral_alpha_cos"],
                2: ["Dihedral_beta_sin", "Dihedral_beta_cos"],
                3: ["Dihedral_gamma_sin", "Dihedral_gamma_cos"],
            }

            for index, q_full in q_sets.items():
                pd.DataFrame({"q_full": q_full, "q_projected": q_projected}).to_csv(
                    values_dir / f"cluster_{index}_committor_projected_values.csv",
                    index=False,
                )
                pd.DataFrame({"selected_cv": cv_sets[index]}).to_csv(
                    cvs_dir / f"cvs_with_cluster_only_{index}.csv",
                    index=False,
                )

            config = {
                "font_path": None,
                "clusters": {
                    "range": [1, 3],
                    "data_path_template": str(values_dir / "cluster_{i}_committor_projected_values.csv"),
                    "cvs_path_template": str(cvs_dir / "cvs_with_cluster_only_{i}.csv"),
                    "cvs_col": "selected_cv",
                    "cv_strip_prefixes": ["Dihedral_", "_sin", "_cos"],
                },
                "histogram": {"bins": 40, "range": [0.0, 1.0], "density": True},
                "modality": {
                    "min_samples": 20,
                    "smooth_sigma_bins": 1.0,
                    "peak_prominence_fraction": 0.05,
                },
                "x_label": "$q$",
                "legend": {
                    "enabled": False,
                    "save_separate": True,
                    "separate_figsize": [4, 1],
                    "fontsize": 7,
                    "ncols": 3,
                },
                "convergence": {"enabled": True},
                "output_dir": str(output_dir),
                "output_path": "separatrix.pdf",
            }

            summary = plot(config)

            self.assertTrue((output_dir / "separatrix.pdf").exists())
            self.assertTrue((output_dir / "separatrix_legend.pdf").exists())
            self.assertTrue((output_dir / "separatrix_convergence.pdf").exists())
            self.assertTrue((output_dir / "separatrix_convergence.csv").exists())
            self.assertTrue((output_dir / "separatrix_summary.csv").exists())

            by_cluster = summary.set_index("cluster_index")
            self.assertTrue(bool(by_cluster.loc[1, "unimodal_success"]))
            self.assertTrue(bool(by_cluster.loc[2, "unimodal_success"]))
            self.assertFalse(bool(by_cluster.loc[3, "unimodal_success"]))
            self.assertEqual(int(by_cluster.loc[1, "unimodal_rank"]), 1)
            self.assertEqual(int(by_cluster.loc[2, "unimodal_rank"]), 2)
            self.assertLess(by_cluster.loc[1, "q_std"], by_cluster.loc[2, "q_std"])
            self.assertEqual(int(by_cluster.loc[3, "n_local_maxima"]), 2)
            self.assertEqual(by_cluster.loc[3, "failure_reason"], "not_one_local_maximum")

    def test_plot_separatrix_cli_loads_yaml_config(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            values_path = tmp_path / "cluster_1_committor_projected_values.csv"
            cvs_path = tmp_path / "cvs_with_cluster_only_1.csv"
            output_dir = tmp_path / "out"
            config_path = tmp_path / "plot_separatrix.yaml"

            pd.DataFrame(
                {
                    "q_full": _normal_quantile_values(100, 0.05),
                    "q_projected": np.full(100, 0.5),
                }
            ).to_csv(values_path, index=False)
            pd.DataFrame({"selected_cv": ["x"]}).to_csv(cvs_path, index=False)
            config_path.write_text(
                yaml.safe_dump(
                    {
                        "font_path": None,
                        "clusters": {
                            "range": [1, 1],
                            "data_path_template": str(tmp_path / "cluster_{i}_committor_projected_values.csv"),
                            "cvs_path_template": str(tmp_path / "cvs_with_cluster_only_{i}.csv"),
                            "cvs_col": "selected_cv",
                            "cv_strip_prefixes": [],
                        },
                        "modality": {"min_samples": 10},
                        "output_dir": str(output_dir),
                        "output_path": "cli_separatrix.pdf",
                    },
                    sort_keys=False,
                )
            )

            self.assertEqual(main(["--config", str(config_path), "--separatrix-dq", "0.05"]), 0)
            self.assertTrue((output_dir / "cli_separatrix.pdf").exists())
            summary = pd.read_csv(output_dir / "cli_separatrix_summary.csv")
            self.assertEqual(len(summary), 1)
            self.assertTrue(bool(summary.loc[0, "unimodal_success"]))

    def test_plot_separatrix_includes_additional_projected_value_sets(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            cluster_values = tmp_path / "cluster_1_committor_projected_values.csv"
            cluster_cvs = tmp_path / "cluster_1_cvs.csv"
            converged_values = tmp_path / "converged_cvs_committor_projected_values.csv"
            converged_cvs = tmp_path / "converged_cvs.csv"

            q_projected = np.full(100, 0.5)
            pd.DataFrame(
                {"q_full": _normal_quantile_values(100, 0.08), "q_projected": q_projected}
            ).to_csv(cluster_values, index=False)
            pd.DataFrame(
                {"q_full": _normal_quantile_values(100, 0.04), "q_projected": q_projected}
            ).to_csv(converged_values, index=False)
            pd.DataFrame({"selected_cv": ["cluster_cv"]}).to_csv(cluster_cvs, index=False)
            pd.DataFrame({"selected_cv": ["converged_cv"]}).to_csv(converged_cvs, index=False)

            summary = plot(
                {
                    "font_path": None,
                    "clusters": {
                        "range": [1, 1],
                        "data_path_template": str(cluster_values).replace("cluster_1", "cluster_{i}"),
                        "cvs_path_template": str(cluster_cvs).replace("cluster_1", "cluster_{i}"),
                        "cvs_col": "selected_cv",
                        "cv_strip_prefixes": [],
                    },
                    "additional_sets": [
                        {
                            "label": "Converged CVs",
                            "path": str(converged_values),
                            "cvs_path": str(converged_cvs),
                        }
                    ],
                    "modality": {"min_samples": 10},
                    "legend": {"enabled": False, "save_separate": False},
                    "convergence": {"enabled": False},
                    "output_dir": str(tmp_path / "out"),
                    "output_path": "combined.pdf",
                }
            )

            self.assertEqual(len(summary), 2)
            converged = summary.loc[summary["label"] == "Converged CVs"].iloc[0]
            self.assertEqual(Path(converged["source_path"]), converged_values)
            self.assertEqual(int(converged["cluster_index"]), 2)
            self.assertEqual(int(converged["unimodal_rank"]), 1)

    def test_additional_sets_can_overlay_weighted_and_unweighted_from_one_read(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            values_path = tmp_path / "projected_values.csv"
            pd.DataFrame(
                {
                    "q_full": [0.0, 1.0],
                    "q_projected": [0.5, 0.5],
                    "weight": [1.0, 9.0],
                }
            ).to_csv(values_path, index=False)

            config = {
                "clusters": {
                    "range": [1, 0],
                    "data_path_template": "unused_{i}.csv",
                    "cvs_path_template": "unused_{i}.csv",
                    "cvs_col": "selected_cv",
                },
                "additional_sets": [
                    {
                        "label": "Weighted",
                        "path": str(values_path),
                        "histogram": {"weighted": True, "weight_column": "weight"},
                        "style": {"color": "C0", "linestyle": "-"},
                    },
                    {
                        "label": "Unweighted",
                        "path": str(values_path),
                        "histogram": {"weighted": False},
                        "style": {"color": "C0", "linestyle": "--"},
                    },
                ],
                "histogram": {"bins": 2, "range": [0.0, 1.0], "density": True},
                "modality": {"min_samples": 1, "smooth_sigma_bins": 0},
            }

            original_read_csv = pd.read_csv
            with patch("cvdiscovery.rate.separatrix.pd.read_csv", wraps=original_read_csv) as read_csv:
                records = _load_cluster_records(config)

            self.assertEqual(read_csv.call_count, 1)
            self.assertTrue(bool(records[0].summary["weighted"]))
            self.assertFalse(bool(records[1].summary["weighted"]))
            self.assertAlmostEqual(records[0].summary["mean_q_full"], 0.9)
            self.assertAlmostEqual(records[1].summary["mean_q_full"], 0.5)
            self.assertEqual(records[0].style["linestyle"], "-")
            self.assertEqual(records[1].style["linestyle"], "--")


if __name__ == "__main__":
    unittest.main()
