import unittest

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from cvdiscovery.pathways import (
    periodic_dimensions_for_columns,
    split_periodic_path_for_plotting,
)
from cvdiscovery.cli.committor_paths import plot_paths
from cvdiscovery.cli.plot_committor import _plot_pathway_table
from cvdiscovery.cli.plot_committor import _plot_pathway_table_3d


class PeriodicPathwayTests(unittest.TestCase):
    def test_nonperiodic_path_is_one_unchanged_segment(self):
        coordinates = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        original = coordinates.copy()

        segments = split_periodic_path_for_plotting(coordinates, [False, False])

        self.assertEqual(len(segments), 1)
        np.testing.assert_allclose(segments[0], original)
        np.testing.assert_allclose(coordinates, original)

    def test_x_periodic_crossing_reaches_both_boundaries(self):
        coordinates = np.array([[170.0, 0.0], [179.0, 1.0], [-178.0, 2.0], [-170.0, 3.0]])

        segments = split_periodic_path_for_plotting(coordinates, [True, False])

        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0][-1, 0], 180.0)
        self.assertEqual(segments[1][0, 0], -180.0)
        self.assertTrue(all(np.max(np.abs(np.diff(segment[:, 0]))) <= 180.0 for segment in segments))

    def test_reverse_y_crossing_and_two_dimensional_crossing(self):
        reverse = np.array([[0.0, -170.0], [1.0, -179.0], [2.0, 178.0], [3.0, 170.0]])
        both = np.array([[170.0, 170.0], [179.0, 179.0], [-178.0, -178.0]])

        reverse_segments = split_periodic_path_for_plotting(reverse, [False, True])
        both_segments = split_periodic_path_for_plotting(both, [True, True])

        self.assertEqual(len(reverse_segments), 2)
        self.assertEqual(reverse_segments[0][-1, 1], -180.0)
        self.assertEqual(reverse_segments[1][0, 1], 180.0)
        self.assertEqual(len(both_segments), 2)
        for segment in both_segments:
            self.assertTrue(np.all(np.abs(np.diff(segment, axis=0)) <= 180.0))

    def test_multiple_crossings(self):
        coordinates = np.array([[170.0, 0.0], [179.0, 1.0], [-178.0, 2.0], [-175.0, 3.0], [179.0, 4.0], [160.0, 5.0]])

        segments = split_periodic_path_for_plotting(coordinates, [True, False])

        self.assertGreater(len(segments), 2)
        self.assertTrue(all(np.max(np.abs(np.diff(segment[:, 0]))) <= 180.0 for segment in segments))

    def test_periodic_detection_requires_both_trig_columns(self):
        table = pd.DataFrame(
            {
                "phi": [170.0],
                "phi_sin": [np.sin(np.deg2rad(170.0))],
                "phi_cos": [np.cos(np.deg2rad(170.0))],
                "psi": [1.0],
            }
        )

        self.assertEqual(periodic_dimensions_for_columns(table, ["phi", "psi"]), (True, False))
        self.assertEqual(
            periodic_dimensions_for_columns(
                table,
                ["phi", "psi"],
                explicit_periodic_columns=["psi"],
            ),
            (True, True),
        )

    def test_matplotlib_pathway_overlay_splits_but_uses_one_label(self):
        table = pd.DataFrame(
            {
                "cluster": [0, 0, 0, 0],
                "image": [0, 1, 2, 3],
                "path_label": ["path 1"] * 4,
                "phi": [170.0, 179.0, -178.0, -170.0],
                "phi_sin": np.sin(np.deg2rad([170.0, 179.0, -178.0, -170.0])),
                "phi_cos": np.cos(np.deg2rad([170.0, 179.0, -178.0, -170.0])),
                "y": [0.0, 1.0, 2.0, 3.0],
            }
        )
        figure, axis = plt.subplots()
        try:
            count = _plot_pathway_table(
                axis,
                table,
                ["phi", "y"],
                {"palette": "colorblind", "outline": False},
                source_name="paths.csv",
            )
            self.assertEqual(count, 1)
            self.assertEqual(len(axis.lines), 2)
            self.assertEqual(sum(line.get_label() == "path 1" for line in axis.lines), 1)
            self.assertTrue(all(np.max(np.abs(np.diff(line.get_xdata()))) <= 180.0 for line in axis.lines))
        finally:
            plt.close(figure)

    def test_direct_path_plot_splits_periodic_path(self):
        table = pd.DataFrame(
            {
                "path": [0, 0, 0, 0],
                "path_label": ["path 1"] * 4,
                "image": [0, 1, 2, 3],
                "phi": [170.0, 179.0, -178.0, -170.0],
                "phi_sin": np.sin(np.deg2rad([170.0, 179.0, -178.0, -170.0])),
                "phi_cos": np.cos(np.deg2rad([170.0, 179.0, -178.0, -170.0])),
                "y": [0.0, 1.0, 2.0, 3.0],
            }
        )
        captured = []

        def capture(figure, *args, **kwargs):
            captured.append(figure)

        from unittest.mock import patch

        with patch("cvdiscovery.cli.committor_paths.save_figure", side_effect=capture):
            plot_paths(table, ["phi", "y"], "unused.pdf")
        try:
            axis = captured[0].axes[0]
            self.assertEqual(len(axis.lines), 2)
            self.assertEqual(len(axis.get_legend().texts), 1)
        finally:
            plt.close(captured[0])

    def test_plotly_pathway_splits_periodic_path_and_legend(self):
        angles = np.array([170.0, 179.0, -178.0, -170.0])
        table = pd.DataFrame(
            {
                "cluster": [0] * 4,
                "image": [0, 1, 2, 3],
                "path_label": ["path 1"] * 4,
                "phi": angles,
                "phi_sin": np.sin(np.deg2rad(angles)),
                "phi_cos": np.cos(np.deg2rad(angles)),
                "y": [0.0, 1.0, 2.0, 3.0],
                "z": [0.0, 0.5, 1.0, 1.5],
            }
        )
        figure = go.Figure()

        count = _plot_pathway_table_3d(
            figure,
            table,
            ["phi", "y", "z"],
            {"palette": "colorblind", "outline": False},
            go,
            source_name="paths.csv",
        )

        self.assertEqual(count, 1)
        self.assertEqual(len(figure.data), 2)
        self.assertEqual([trace.showlegend for trace in figure.data], [True, False])
        self.assertTrue(
            all(np.max(np.abs(np.diff(np.asarray(trace.x, dtype=float)))) <= 180.0 for trace in figure.data)
        )


if __name__ == "__main__":
    unittest.main()
