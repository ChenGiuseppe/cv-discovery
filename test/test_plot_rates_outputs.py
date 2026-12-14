import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
from matplotlib import ticker
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PolyCollection

from cvdiscovery.plotting import (
    _visible_tick_labels,
    publication_subplots,
    save_figure,
    set_plot_style,
)
from cvdiscovery.rate import curves


class PlotRateOutputTests(unittest.TestCase):
    def test_default_config_reads_no_reference_or_cluster_files(self):
        cfg = curves.CONFIG
        self.assertIsNone(cfg["reference"]["path"])
        self.assertIsNone(cfg["clusters"]["data_path_template"])
        self.assertIsNone(cfg["clusters"]["cvs_path_template"])
        fig, axs = plt.subplots(1, 2)
        try:
            with patch("cvdiscovery.rate.curves.pd.read_csv") as read_csv:
                self.assertIsNone(curves.plot_reference(axs, cfg["reference"], "tau(ps)", cfg))
                self.assertIsNone(curves.plot_clusters(axs, cfg, "tau(ps)", cfg))
            read_csv.assert_not_called()
        finally:
            plt.close(fig)

    def test_narrow_publication_rate_slope_fits_without_label_overlap(self):
        config = {
            "publication": {
                "publisher": "acs",
                "target": "single",
                "fraction": "half",
                "figure_width": 1.625,
                "axes_aspect": 1.0,
                "axes_left": 0.62,
                "axes_right": 0.075,
                "axes_bottom": 0.30,
                "axes_top": 0.06,
            },
            "y1_label": r"$\dot{C}[q_{\mathrm{proj}};\tau]/p_A$ (ps$^{-1}$)",
        }

        def render(labelpad, path):
            set_plot_style(config)
            fig, ax = publication_subplots(config, figsize=(1.0, 1.0), axes_aspect=1.0)
            try:
                ax.plot([0.0, 5.0], [1.0e-7, 1.0e-2])
                ax.set_xlim(0.0, 5.0)
                ax.set_ylim(1.0e-7, 1.0e-2)
                ax.set_yscale("log")
                if labelpad is None:
                    curves._set_rate_slope_ylabel(ax, config["y1_label"])
                else:
                    ax.set_ylabel(config["y1_label"], labelpad=labelpad)
                ax.set_xlabel(r"$\tau$ (ps)")
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                before_axes = ax.get_window_extent(renderer).width / fig.dpi
                initial_width = float(fig.get_size_inches()[0])
                save_figure(fig, path, config)
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                ylabel_box = ax.yaxis.label.get_window_extent(renderer)
                tick_boxes = [
                    label.get_window_extent(renderer)
                    for label in _visible_tick_labels(ax.yaxis)
                ]
                gap = min(box.x0 - ylabel_box.x1 for box in tick_boxes) / fig.dpi
                media_box = re.search(
                    rb"/MediaBox\s*\[\s*0\s+0\s+([0-9.]+)\s+[0-9.]+\s*\]",
                    Path(path).read_bytes(),
                )
                self.assertIsNotNone(media_box)
                return {
                    "initial_width": initial_width,
                    "final_width": float(fig.get_size_inches()[0]),
                    "pdf_width": float(media_box.group(1)) / 72.0,
                    "main_axes_width": ax.get_window_extent(renderer).width / fig.dpi,
                    "before_axes_width": before_axes,
                    "gap": gap,
                    "labelpad": ax.yaxis.labelpad,
                }
            finally:
                plt.close(fig)

        with tempfile.TemporaryDirectory() as tmpdir:
            before = render(2.0, str(Path(tmpdir) / "rate_slope_before.pdf"))
            after = render(None, str(Path(tmpdir) / "rate_slope_after.pdf"))

        self.assertGreater(before["final_width"], 1.625)
        self.assertGreater(before["pdf_width"], 1.625)
        self.assertLessEqual(after["final_width"], 1.625 + 1.0e-6)
        self.assertLessEqual(after["pdf_width"], 1.625 + 1.0e-6)
        self.assertAlmostEqual(after["initial_width"], 1.625)
        self.assertAlmostEqual(after["main_axes_width"], after["before_axes_width"], places=6)
        self.assertGreater(after["gap"], 0.0)
        self.assertEqual(before["labelpad"], 2.0)
        self.assertEqual(after["labelpad"], curves._RATE_SLOPE_YLABEL_PAD)

    def test_cluster_label_overrides_support_combined_math_labels(self):
        cfg = {
            "clusters": {
                "label_overrides": {
                    1: "$x$",
                    "6": "$x,y,z$",
                }
            }
        }

        self.assertEqual(curves._cluster_label(["x"], [], 1, config=cfg), "$x$")
        self.assertEqual(
            curves._cluster_label(["x", "y", "z"], [], 6, config=cfg),
            "$x,y,z$",
        )

    def test_cluster_label_override_precedes_individual_cv_overrides(self):
        cfg = {
            "plot_style": {
                "cv_label_overrides": {"CV_A": "$a$", "CV_B": "$b$"},
                "cluster_label_overrides": {2: "$x,y$"},
            }
        }
        self.assertEqual(curves._cluster_label(["CV_A", "CV_B"], [], 2, config=cfg), "$x,y$")
        self.assertEqual(curves._cluster_label(["CV_A", "CV_B"], [], 3, config=cfg), "$a$\n$b$")

    def test_reference_uncertainty_is_unhatched_and_uses_publication_linewidth(self):
        config = {"publication": {"publisher": "acs", "target": "single", "fraction": "full"}}
        fig, ax = plt.subplots()
        try:
            curves._plot_reference_line(
                ax,
                {"y": 1.0, "std": 0.1, "n_std": 2, "color": "gray"},
                0.0,
                1.0,
                config,
            )
            band = next(collection for collection in ax.collections if isinstance(collection, PolyCollection))
            line = next(collection for collection in ax.collections if not isinstance(collection, PolyCollection))
            self.assertIsNone(band.get_hatch())
            self.assertIsNone(band.get_alpha())
            self.assertAlmostEqual(band.get_facecolors()[0, 3], 0.2)
            self.assertAlmostEqual(band.get_edgecolors()[0, 3], 1.0)
            self.assertEqual(line.get_linewidths()[0], 1.2)
            fig_override, ax_override = plt.subplots()
            try:
                curves._plot_reference_line(
                    ax_override,
                    {
                        "y": 1.0,
                        "std": 0.1,
                        "n_std": 2,
                        "color": "gray",
                        "alpha": 0.35,
                        "hatch": "xx",
                    },
                    0.0,
                    1.0,
                    config,
                )
                overridden = next(
                    collection for collection in ax_override.collections if isinstance(collection, PolyCollection)
                )
                self.assertIsNone(overridden.get_alpha())
                self.assertAlmostEqual(overridden.get_facecolors()[0, 3], 0.35)
                self.assertAlmostEqual(overridden.get_edgecolors()[0, 3], 1.0)
                self.assertEqual(overridden.get_hatch(), "xx")
            finally:
                plt.close(fig_override)
        finally:
            plt.close(fig)

    def test_save_converged_cvs_merges_in_rank_order_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            pd.DataFrame({"selected_cv": ["cv_b", "cv_c"]}).to_csv(
                root / "cluster_1.csv", index=False
            )
            pd.DataFrame({"selected_cv": ["cv_a", "cv_b"]}).to_csv(
                root / "cluster_2.csv", index=False
            )
            pd.DataFrame({"selected_cv": ["not_selected"]}).to_csv(
                root / "cluster_3.csv", index=False
            )
            convergence = pd.DataFrame(
                [
                    {"source_type": "cluster", "cluster_index": 1, "converged": True, "rank": 2},
                    {"source_type": "cluster", "cluster_index": 2, "converged": True, "rank": 1},
                    {"source_type": "cluster", "cluster_index": 3, "converged": False, "rank": 3},
                    {"source_type": "additional", "cluster_index": np.nan, "converged": True, "rank": 4},
                ]
            )
            cfg = {
                "output_dir": str(root),
                "output_path": "rates.pdf",
                "clusters": {
                    "cvs_path_template": str(root / "cluster_{i}.csv"),
                    "cvs_col": "selected_cv",
                },
                "convergence": {},
            }

            result = curves._save_converged_cvs(convergence, cfg)

            self.assertEqual(result["clusters"], ["2", "1"])
            self.assertEqual(result["cvs"], ["cv_a", "cv_b", "cv_c"])
            saved = pd.read_csv(root / "rates_converged_cvs.csv")
            self.assertEqual(saved.columns.tolist(), ["selected_cv"])
            self.assertEqual(saved["selected_cv"].tolist(), ["cv_a", "cv_b", "cv_c"])

    def test_plot_additional_curves_accepts_explicit_heterogeneous_paths(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "retrained_rate.csv"
            pd.DataFrame({"tau(ps)": [0.0, 1.0, 2.0], "C_q": [0.0, 0.2, 0.4]}).to_csv(
                path, index=False
            )
            record = {
                "source_type": "additional",
                "cluster_index": None,
                "label": "Retrained converged VCN",
                "source_path": str(path),
                "y_col": "C_q",
                "t": np.array([0.0, 1.0, 2.0]),
                "raw_y": np.array([0.0, 0.2, 0.4]),
                "fit_y": np.array([0.0, 0.2, 0.4]),
                "rate_x": np.array([0.5, 1.5]),
                "rate": np.array([0.2, 0.2]),
                "signed_derivative": np.array([0.2, 0.2]),
                "derivative_std": np.array([0.01, 0.01]),
                "x_left": np.array([0.0, 1.0]),
                "x_right": np.array([1.0, 2.0]),
                "fit_result": None,
                "best_lambda": 1.0,
                "uncertainty_mode": "reference",
                "color": "purple",
                "linestyle": "--",
                "linewidth": 3.0,
                "zorder": None,
            }
            cfg = {
                "additional_curves": [
                    {
                        "path": str(path),
                        "y_col": "C_q",
                        "label": "Retrained converged VCN",
                        "color": "purple",
                        "linestyle": "--",
                        "linewidth": 3,
                    }
                ],
                "clusters": {
                    "range": [1, 1],
                    "y_col": "C_q",
                    "cv_strip_prefixes": [],
                },
                "trend_filter": {"plot_raw": False},
            }
            fig, axs = plt.subplots(1, 2)
            summaries = []
            records = []
            try:
                with patch.object(curves, "_fit_curve_record", return_value=record) as fit:
                    last_t = curves.plot_additional_curves(
                        axs,
                        cfg,
                        "tau(ps)",
                        summary_rows=summaries,
                        curve_records=records,
                    )
            finally:
                plt.close(fig)

            self.assertEqual(last_t.tolist(), [0.0, 1.0, 2.0])
            self.assertEqual(records[0]["source_type"], "additional")
            self.assertEqual(summaries[0]["source_type"], "additional")
            self.assertEqual(summaries[0]["label"], "Retrained converged VCN")
            self.assertEqual(fit.call_args.kwargs["source_type"], "additional")

    def test_slope_inset_preserves_log_scale_and_reference_artists(self):
        fig, ax = plt.subplots()
        try:
            ax.plot([0.0, 10.0], [1e-6, 1e-3], color="C0")
            curves._plot_reference_line(
                ax,
                {"y": 1e-4, "std": 1e-5, "n_std": 2, "color": "gray"},
                0.0,
                10.0,
                {},
            )
            ax.set_yscale("log")
            ax.set_xlim(0.0, 10.0)
            ax.set_ylim(1e-6, 1e-2)

            inset = curves._add_curve_inset(
                ax,
                {
                    "slope_inset": {
                        "position": [50, 50],
                        "size_percent": [40, 40],
                        "xlim": [2.0, 4.0],
                        "ylim": [1e-5, 1e-3],
                        "mark": False,
                    }
                },
                key="slope_inset",
            )

            self.assertIsNotNone(inset)
            self.assertEqual(inset.get_yscale(), "log")
            np.testing.assert_allclose(inset.get_xlim(), [2.0, 4.0])
            np.testing.assert_allclose(inset.get_ylim(), [1e-5, 1e-3])
            self.assertEqual(len(inset.lines), 1)
            self.assertTrue(any(isinstance(item, LineCollection) for item in inset.collections))
            self.assertTrue(any(isinstance(item, PolyCollection) for item in inset.collections))
        finally:
            plt.close(fig)

    def test_slope_inset_percentage_limits_interpolate_in_log_space(self):
        fig, ax = plt.subplots()
        try:
            ax.set_yscale("log")
            ax.set_xlim(0.0, 100.0)
            ax.set_ylim(1e-8, 1e-2)
            inset = curves._add_curve_inset(
                ax,
                {
                    "slope_inset": {
                        "xlim_percent": [20, 40],
                        "ylim_percent": [50, 100],
                        "mark": False,
                    }
                },
                key="slope_inset",
            )

            np.testing.assert_allclose(inset.get_xlim(), [20.0, 40.0])
            np.testing.assert_allclose(inset.get_ylim(), [1e-5, 1e-2])
        finally:
            plt.close(fig)

    def test_inset_accepts_an_explicit_log_y_scale(self):
        fig, ax = plt.subplots()
        try:
            ax.plot([0.0, 1.0], [1e-6, 1e-3])
            inset = curves._add_curve_inset(
                ax,
                {
                    "slope_inset": {
                        "xlim": [0.0, 1.0],
                        "ylim": [1e-6, 1e-3],
                        "yscale": "log",
                        "mark": False,
                    }
                },
                key="slope_inset",
            )

            self.assertEqual(inset.get_yscale(), "log")
            self.assertEqual(len(inset.get_yticks()), 3)
            self.assertIsInstance(inset.yaxis.get_minor_locator(), ticker.NullLocator)
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
