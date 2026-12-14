import tempfile
import unittest
import importlib
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from cvdiscovery import plotting
correlation = importlib.import_module("cvdiscovery.inputs.correlation")


class SaveFigureLayoutTests(unittest.TestCase):
    def test_default_layout_uses_tight_bbox_and_point_one_padding(self):
        fig = plt.figure()
        try:
            with patch.object(fig, "savefig") as savefig:
                plotting.save_figure(fig, "figure.pdf")
            savefig.assert_called_once_with(
                "figure.pdf", bbox_inches="tight", pad_inches=0.1
            )
        finally:
            plt.close(fig)

    def test_layout_options_and_explicit_save_options_are_preserved(self):
        fig = plt.figure()
        try:
            with patch.object(fig, "savefig") as savefig:
                plotting.save_figure(
                    fig,
                    "figure.pdf",
                    {"plot_layout": {"pad_inches": 0.35}},
                    dpi=200,
                    transparent=True,
                )
            savefig.assert_called_once_with(
                "figure.pdf",
                dpi=200,
                transparent=True,
                bbox_inches="tight",
                pad_inches=0.35,
            )
        finally:
            plt.close(fig)

    def test_bbox_can_be_disabled_and_tight_layout_is_off_by_default(self):
        for bbox_inches in (None, False):
            fig = plt.figure()
            try:
                with patch.object(fig, "savefig") as savefig, patch.object(
                    fig, "tight_layout"
                ) as tight_layout:
                    plotting.save_figure(
                        fig, "figure.pdf", {"plot_layout": {"bbox_inches": bbox_inches}}
                    )
                savefig.assert_called_once_with("figure.pdf")
                tight_layout.assert_not_called()
            finally:
                plt.close(fig)


class CorrelationPlottingTests(unittest.TestCase):
    def setUp(self):
        self.matrix = pd.DataFrame(
            [[1.0, 0.2, -0.4], [0.2, 1.0, 0.7], [-0.4, 0.7, 1.0]],
            columns=["Bond_a", "Custom_Dist_b", "Angle_c_cos"],
            index=["Bond_a", "Custom_Dist_b", "Angle_c_cos"],
        )

    def test_heatmap_presentation_and_palette(self):
        captured = {}

        def capture(fig, path, config=None, **kwargs):
            captured["fig"] = fig
            captured["path"] = path
            captured["kwargs"] = kwargs

        with patch.object(correlation, "save_figure", side_effect=capture):
            correlation._save_heatmap(self.matrix, "title", "heatmap.pdf", {})

        fig = captured["fig"]
        ax = fig.axes[0]
        try:
            self.assertEqual(ax.get_xlabel(), "CV1")
            self.assertEqual(ax.get_ylabel(), "CV2")
            self.assertEqual(ax.get_title(), "")
            self.assertTrue(all(not label.get_visible() for label in ax.get_xticklabels()))
            self.assertTrue(all(not label.get_visible() for label in ax.get_yticklabels()))
            self.assertEqual(ax.collections[0].colorbar.ax.get_ylabel(), "Pearson r")
            self.assertEqual(ax.collections[0].norm.vmin, -1)
            self.assertEqual(ax.collections[0].norm.vmax, 1)
            self.assertEqual(ax.collections[0].get_linewidths()[0], 0)
            self.assertEqual(np.ma.getmaskarray(ax.collections[0].get_array()).sum(), 3)
            self.assertGreater(len(ax.texts), 0)

            expected = sns.diverging_palette(
                250, 30, l=65, center="dark", as_cmap=True
            )
            actual = ax.collections[0].cmap
            for sample in (0.0, 0.25, 0.5, 0.75, 1.0):
                np.testing.assert_allclose(actual(sample), expected(sample))
            self.assertEqual(captured["path"], "heatmap.pdf")
            self.assertEqual(captured["kwargs"]["dpi"], 150)
        finally:
            plt.close(fig)

    def test_heatmap_figsize_validation_and_dynamic_default(self):
        self.assertEqual(correlation._resolve_heatmap_figsize({}, 3), (7, 5))
        self.assertEqual(
            correlation._resolve_heatmap_figsize({"figsize": [4.5, 3.25]}, 3),
            (4.5, 3.25),
        )
        for value in ([4], [4, 5, 6], [0, 3], [-1, 3], [np.nan, 3], [np.inf, 3], "4,3"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    correlation._resolve_heatmap_figsize({"figsize": value}, 3)

    def test_label_cleaning_and_global_chunks(self):
        labels = [
            "Dihedral_0-16-14-12_sin",
            "Dihed_phi",
            "Angle_13-12-14_cos",
            "Dist_5-42",
            "Bond_13-12",
            "Custom_Dist_5-42",
        ]
        cleaned = [correlation._clean_cv_label(label) for label in labels]
        self.assertEqual(
            cleaned,
            [
                "0,16,14,12_sin",
                "phi",
                "13,12,14_cos",
                "5,42",
                "13,12",
                "Custom_Dist_5,42",
            ],
        )

        rows = correlation._build_cv_label_rows([f"CV_{i}" for i in range(23)])
        chunks = correlation._chunk_cv_label_rows(rows)
        self.assertEqual([len(chunk) for chunk in chunks], [10, 10, 3])
        self.assertEqual([index for index, _ in chunks[0]], list(range(1, 11)))
        self.assertEqual([index for index, _ in chunks[1]], list(range(11, 21)))
        self.assertEqual([index for index, _ in chunks[2]], list(range(21, 24)))
        self.assertEqual([index for index, _ in rows], list(range(1, 24)))
        self.assertEqual([label for _, label in rows], [f"CV_{i}" for i in range(23)])

    def test_svg_table_is_saved_with_three_subtables_and_configured_font(self):
        columns = [f"Dihedral_{i}" for i in range(23)]
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "labels.svg"
            correlation._save_cv_label_table(
                columns, path, {"table_fontsize": 13}
            )
            self.assertTrue(path.exists())
            contents = path.read_text()
            self.assertIn("<svg", contents)
            self.assertGreater(len(contents), 0)

        captured = []
        with patch.object(correlation, "save_figure", side_effect=lambda fig, *args, **kwargs: captured.append(fig)):
            correlation._save_cv_label_table(["CV_a"], "labels.svg", {})
        table = captured[-1].axes[0].tables[0]
        self.assertLess(captured[-1].get_figwidth(), 5.5)
        self.assertAlmostEqual(table.get_celld()[(1, 1)].PAD, 0.14)
        self.assertEqual(table.get_celld()[(1, 1)].visible_edges, "")
        self.assertEqual(table.get_celld()[(0, 0)].visible_edges, "TB")
        self.assertEqual(
            table.get_celld()[(1, 1)].get_text().get_fontsize(),
            10.0,
        )

        captured = []
        with patch.object(correlation, "save_figure", side_effect=lambda fig, *args, **kwargs: captured.append(fig)):
            correlation._save_cv_label_table(["CV_a"], "labels.svg", {"table_fontsize": 13})
        self.assertEqual(
            captured[-1].axes[0].tables[0].get_celld()[(1, 1)].get_text().get_fontsize(),
            13.0,
        )

    def test_correlation_output_paths_use_pdf_and_svg(self):
        traj = pd.DataFrame(
            {
                "Bond_a": [0.0, 1.0, 2.0, 3.0],
                "Angle_b": [3.0, 0.0, 2.0, 1.0],
                "Dist_c": [1.0, 3.0, 0.0, 2.0],
            }
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            correlation.compute_and_filter_correlations(
                config={"figsize": None, "table_fontsize": 10},
                traj=traj,
                label="run",
                threshold=0.99,
                out_dir=tmp_dir,
                mode="feature",
                strategy="greedy",
            )
            output_names = {path.name for path in Path(tmp_dir).iterdir()}
            self.assertIn("run_feature_corr_full.pdf", output_names)
            self.assertIn("run_feature_corr_full_cv_labels.svg", output_names)
            self.assertIn(
                "run_feature_greedy_thres0.99_corr_selected.pdf", output_names
            )
            self.assertIn(
                "run_feature_greedy_thres0.99_corr_selected_cv_labels.svg", output_names
            )
            self.assertNotIn("run_feature_corr_full.png", output_names)

            correlation.compute_and_filter_correlations(
                config={},
                traj=traj,
                label="clustered",
                out_dir=tmp_dir,
                mode="feature",
                strategy="clustering",
                n_clusters=2,
            )
            output_names = {path.name for path in Path(tmp_dir).iterdir()}
            self.assertIn("clustered_feature_n_clust2_dendrogram.pdf", output_names)


if __name__ == "__main__":
    unittest.main()
