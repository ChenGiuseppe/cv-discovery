import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from cvdiscovery.cli import plot_committor
from cvdiscovery.cli.plot_committor import (
    PRESENTATION_COMMITTOR_PATHWAY_LINEWIDTH_SCALE,
    _apply_presentation_committor_style,
    _apply_trajectory_stride,
    _committor_grid_level_mesh_trace,
    _committor_scatter_trace,
    _grid_isosurface_mesh_trace,
    _normalize_pathways_config,
)


class PlotCommittor3DTests(unittest.TestCase):
    def setUp(self):
        centers = np.linspace(0.0, 1.0, 4)
        self.values = np.broadcast_to(centers[:, None, None], (4, 4, 4)).copy()
        self.edges = [np.linspace(-1.0 / 6.0, 7.0 / 6.0, 5)] * 3

    def test_presentation_committor_style_scales_only_presentation_details(self):
        cfg = {
            "plot_style": {"mode": "presentation"},
            "presentation": {
                "colorbar": {
                    "integrated_orientation": "horizontal",
                    "integrated_height": 0.05,
                }
            },
            "free_energy": {},
            "annotations": {"paths": ["states.csv"], "fontsize": 8},
        }

        pathway_scale = _apply_presentation_committor_style(cfg)

        self.assertEqual(cfg["presentation"]["colorbar"]["integrated_height"], 0.1875)
        self.assertAlmostEqual(cfg["free_energy"]["label_fontsize"], 16.2)
        self.assertEqual(cfg["annotations"]["fontsize"], 18.0)
        self.assertEqual(pathway_scale, PRESENTATION_COMMITTOR_PATHWAY_LINEWIDTH_SCALE)
        pathways = _normalize_pathways_config(
            {"directory": "/tmp/pathways", "linewidth": 2.0, "outline_linewidth": 1.0},
            linewidth_scale=pathway_scale,
        )
        self.assertEqual(pathways["linewidth"], 4.5)
        self.assertEqual(pathways["outline_linewidth"], 2.25)

        publication_cfg = {
            "plot_style": {"mode": "publication"},
            "publication": {"colorbar": {"integrated_height": 0.05}},
            "free_energy": {},
            "annotations": {"paths": ["states.csv"], "fontsize": 8},
        }
        self.assertEqual(_apply_presentation_committor_style(publication_cfg), 1.0)
        self.assertEqual(publication_cfg["publication"]["colorbar"]["integrated_height"], 0.05)
        self.assertNotIn("label_fontsize", publication_cfg["free_energy"])
        self.assertEqual(publication_cfg["annotations"]["fontsize"], 8)

    def test_grid_committor_uses_indexed_mesh_and_committor_opacity(self):
        cfg = {
            "plot": {"cmap": "RdBu_r", "vmin": 0.0, "vmax": 1.0},
            "plot_3d": {"committor_opacity": 0.8},
        }

        trace = _committor_grid_level_mesh_trace(
            go,
            self.values,
            self.edges,
            0.25,
            cfg,
        )

        self.assertIsInstance(trace, go.Mesh3d)
        self.assertGreater(len(trace.i), 0)
        self.assertEqual(len(trace.i), len(trace.j))
        self.assertEqual(len(trace.i), len(trace.k))
        self.assertIsNone(trace.alphahull)
        self.assertEqual(trace.opacity, 0.8)

    def test_shared_grid_mesh_builder_accepts_separate_opacity(self):
        trace = _grid_isosurface_mesh_trace(
            go,
            self.values,
            self.edges,
            0.5,
            opacity=0.25,
            color="lightgray",
            name="separatrix q = 0.5",
        )

        self.assertEqual(trace.opacity, 0.25)
        self.assertEqual(trace.color, "lightgray")
        self.assertGreater(len(trace.i), 0)

    def test_trajectory_stride_subsamples_computation_and_plot_rows(self):
        trajectory = pd.DataFrame({"frame": np.arange(205)})

        result = _apply_trajectory_stride(trajectory, 100)

        self.assertEqual(result["frame"].tolist(), [0, 100, 200])
        self.assertEqual(result.index.tolist(), [0, 1, 2])
        with self.assertRaisesRegex(ValueError, "positive integer"):
            _apply_trajectory_stride(trajectory, 0)

    def test_committor_scatter_colors_samples_by_committor(self):
        points = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
        qvalues = np.array([0.2, 0.8])
        cfg = {
            "plot": {"cmap": "viridis", "vmin": 0.0, "vmax": 1.0},
            "plot_3d": {
                "scatter_size": 5.0,
                "scatter_opacity": 0.4,
                "scatter_colorbar": True,
                "scatter_colorbar_title": "committor",
            },
        }

        trace = _committor_scatter_trace(go, points, qvalues, cfg)

        self.assertIsInstance(trace, go.Scatter3d)
        self.assertEqual(trace.mode, "markers")
        np.testing.assert_allclose(trace.marker.color, qvalues)
        self.assertEqual(trace.marker.size, 5.0)
        self.assertEqual(trace.marker.opacity, 0.4)
        self.assertTrue(trace.marker.showscale)
        self.assertEqual(trace.marker.colorbar.title.text, "committor")

    def test_scatter_only_plot_skips_committor_grid_and_surfaces(self):
        plot_data = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
        qvalues = np.array([0.2, 0.8])
        cfg = {
            "output_path": "unused.pdf",
            "font_path": None,
            "plot": {
                "cmap": "RdBu_r",
                "nbins": [120, 120, 120],
                "range": None,
                "vmin": 0.0,
                "vmax": 1.0,
            },
            "plot_3d": {
                "scatter": True,
                "committor_levels": [],
                "separatrix": False,
                "free_energy": False,
            },
            "free_energy": {},
            "pathways": None,
            "axes": {},
        }

        with (
            patch.object(plot_committor, "_histogramdd") as histogram,
            patch.object(plot_committor, "_save_plotly_figure") as save_figure,
        ):
            plot_committor.plot_3d(cfg, ["x", "y", "z"], plot_data, qvalues)

        histogram.assert_not_called()
        figure = save_figure.call_args.args[0]
        self.assertEqual([trace.type for trace in figure.data], ["scatter3d"])

    def test_plot_3d_uses_filled_grid_meshes_with_independent_opacities(self):
        axis = np.arange(4, dtype=float)
        x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
        plot_data = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
        qvalues = x.ravel() / x.max()
        cfg = {
            "output_path": "unused.pdf",
            "font_path": None,
            "plot": {
                "cmap": "RdBu_r",
                "nbins": [4, 4, 4],
                "range": None,
                "vmin": 0.0,
                "vmax": 1.0,
            },
            "plot_3d": {
                "committor_levels": [0.25, 0.75],
                "committor_alphahull_source": "grid",
                "committor_opacity": 0.8,
                "separatrix": True,
                "separatrix_level": 0.5,
                "separatrix_opacity": 0.2,
                "separatrix_color": "lightgray",
                "separatrix_mesh": False,
                "smooth_sigma": 0.0,
                "min_density_fraction": 0.0,
                "free_energy": False,
            },
            "free_energy": {},
            "pathways": None,
            "axes": {},
        }

        with patch.object(plot_committor, "_save_plotly_figure") as save_figure:
            plot_committor.plot_3d(cfg, ["x", "y", "z"], plot_data, qvalues)

        figure = save_figure.call_args.args[0]
        self.assertEqual([trace.type for trace in figure.data], ["mesh3d", "mesh3d", "mesh3d"])
        self.assertEqual([trace.opacity for trace in figure.data], [0.8, 0.8, 0.2])
        self.assertTrue(all(trace.alphahull is None for trace in figure.data))
        self.assertTrue(all(len(trace.i) > 0 for trace in figure.data))


if __name__ == "__main__":
    unittest.main()
