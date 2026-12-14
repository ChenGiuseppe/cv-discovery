import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cvdiscovery.cli import md_cluster


class MdClusterIndexingTests(unittest.TestCase):
    def test_public_cluster_helpers_preserve_noise(self):
        self.assertEqual(md_cluster.public_cluster_index(0), 1)
        self.assertEqual(md_cluster.public_cluster_label(0), "Cluster 1")
        self.assertEqual(md_cluster.public_cluster_label(-1), "Noise")
        self.assertEqual(md_cluster.public_cluster_tag(0), "cluster_001")
        self.assertEqual(md_cluster.public_cluster_tag(-1), "noise")

    def test_cluster_plot_labels_are_one_based_without_mutating_labels(self):
        labels = np.array([-1, 0, 0, 1])
        original = labels.copy()
        captured = []
        with patch.object(
            md_cluster,
            "save_figure",
            side_effect=lambda fig, *args, **kwargs: captured.append(fig),
        ):
            md_cluster.plot_clusters(
                plot_X_raw=np.arange(8, dtype=float).reshape(4, 2),
                labels=labels,
                representative_indices=np.array([], dtype=int),
                representative_name="representative",
                plot_cvs=["x", "y"],
                method="test",
                outpath=Path("clusters.pdf"),
            )
        try:
            legend_labels = [
                text.get_text()
                for text in captured[0].axes[0].get_legend().get_texts()
            ]
            self.assertIn("Noise", legend_labels)
            self.assertIn("Cluster 1", legend_labels)
            self.assertIn("Cluster 2", legend_labels)
            np.testing.assert_array_equal(labels, original)
        finally:
            plt.close(captured[0])

    def test_save_labels_can_skip_wide_trajectory_table(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            outdir = Path(tmpdir)
            result = md_cluster.ClusteringResult(
                method="optics",
                labels=np.array([0, 1]),
                representative_indices=np.array([0, 1]),
                representative_name="representative",
            )
            output = md_cluster.save_labels(
                outdir=outdir,
                df=pd.DataFrame({"cv": [1.0, 2.0, 3.0, 4.0]}),
                cvs=["cv"],
                frame_indices=np.arange(4),
                finite_mask=np.array([True, False, True, False]),
                valid_csv_rows=np.array([0, 2]),
                valid_frames=np.array([0, 2]),
                result=result,
                n_dcd_frames=4,
                save_labels_trajectory=False,
            )

            self.assertIsNone(output)
            self.assertFalse((outdir / "labels_trajectory.csv").exists())
            labels = pd.read_csv(outdir / "labels_by_frame.csv")
            self.assertEqual(labels["cluster"].tolist(), [0, -1, 1, -1])


if __name__ == "__main__":
    unittest.main()
