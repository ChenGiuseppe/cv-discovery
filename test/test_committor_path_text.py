import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from unittest.mock import patch

from cvdiscovery.cli.committor_paths import plot_paths, public_path_label, write_individual_path_files


class CommittorPathTextTests(unittest.TestCase):
    def test_public_path_labels_are_one_based(self):
        self.assertEqual(public_path_label(0), "path 1")
        self.assertEqual(public_path_label(1), "path 2")

    def test_writes_one_headerless_cv_matrix_per_path(self):
        paths = {
            "path 0": np.array([[1.0, 2.0], [3.5, 4.25]]),
            "path 1": np.array([[5.0, 6.0]]),
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            written = write_individual_path_files(Path(tmpdir), paths)

            self.assertEqual([path.name for path in written], ["path_1.txt", "path_2.txt"])
            np.testing.assert_allclose(np.loadtxt(written[0]), paths["path 0"])
            np.testing.assert_allclose(
                np.loadtxt(written[1], ndmin=2), paths["path 1"]
            )
            self.assertEqual(len(written[0].read_text().splitlines()), 2)

    def test_replotting_legacy_path_table_uses_one_based_labels(self):
        table = pd.DataFrame(
            {
                "path": [0, 0, 1, 1],
                "path_label": ["path 0", "path 0", "path 1", "path 1"],
                "x": [0.0, 1.0, 0.0, 1.0],
                "y": [0.0, 1.0, 1.0, 2.0],
            }
        )
        captured = []
        with patch("cvdiscovery.cli.committor_paths.save_figure", side_effect=lambda fig, *args, **kwargs: captured.append(fig)):
            plot_paths(table, ["x", "y"], Path("legacy_paths.pdf"))
        try:
            self.assertEqual(
                [text.get_text() for text in captured[0].axes[0].get_legend().get_texts()],
                ["path 1", "path 2"],
            )
        finally:
            plt.close(captured[0])

    def test_writes_extended_paths_with_distinct_prefix(self):
        paths = {"path 0": np.array([[1.0, 2.0], [3.0, 4.0]])}

        with tempfile.TemporaryDirectory() as tmpdir:
            written = write_individual_path_files(
                Path(tmpdir),
                paths,
                prefix="extended_path",
            )

            self.assertEqual(written[0].name, "extended_path_1.txt")
            np.testing.assert_allclose(np.loadtxt(written[0]), paths["path 0"])


if __name__ == "__main__":
    unittest.main()
