from pathlib import Path
import tempfile
import unittest

import matplotlib.pyplot as plt

from cvdiscovery.rate import curves, separatrix


class LegendOptionsTests(unittest.TestCase):
    def test_handlelength_fraction_scales_default_handlelength_for_rate_plots(self):
        default_handlelength = plt.rcParams["legend.handlelength"]

        self.assertEqual(
            curves._legend_handlelength_kwargs({}),
            {"handlelength": default_handlelength / 3.0},
        )
        self.assertEqual(
            curves._legend_handlelength_kwargs({"handlelength_fraction": 0.5}),
            {"handlelength": default_handlelength * 0.5},
        )

    def test_handlelength_fraction_scales_default_handlelength_for_separatrix_plots(self):
        default_handlelength = plt.rcParams["legend.handlelength"]

        self.assertEqual(
            separatrix._legend_handlelength_kwargs({}),
            {"handlelength": default_handlelength / 3.0},
        )
        self.assertEqual(
            separatrix._legend_handlelength_kwargs({"handlelength_fraction": 0.25}),
            {"handlelength": default_handlelength * 0.25},
        )

    def test_handlelength_fraction_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "handlelength_fraction must be positive"):
            curves._legend_handlelength_kwargs({"handlelength_fraction": 0})
        with self.assertRaisesRegex(ValueError, "handlelength_fraction must be positive"):
            separatrix._legend_handlelength_kwargs({"handlelength_fraction": -0.5})

    def test_rate_separate_legend_accepts_handlelength_fraction(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            fig, ax = plt.subplots()
            try:
                ax.plot([0, 1], [0, 1], label="rate")
                path = curves._save_legend_figure(
                    ax,
                    {
                        "output_dir": tmp_dir,
                        "legend": {
                            "separate_figsize": [2, 1],
                            "fontsize": 7,
                            "ncols": 1,
                            "columnspacing": 0.8,
                            "handlelength_fraction": 0.4,
                        },
                    },
                    "rates.pdf",
                )
            finally:
                plt.close(fig)

            self.assertTrue(Path(path).exists())

    def test_separatrix_separate_legend_accepts_handlelength_fraction(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            fig, ax = plt.subplots()
            try:
                ax.plot([0, 1], [0, 1], label="separatrix")
                path = separatrix._save_legend_figure(
                    ax,
                    {
                        "output_dir": tmp_dir,
                        "output_path": "separatrix.pdf",
                        "legend": {
                            "separate_figsize": [2, 1],
                            "fontsize": 7,
                            "ncols": 1,
                            "columnspacing": 0.8,
                            "handlelength_fraction": 0.4,
                        },
                    },
                )
            finally:
                plt.close(fig)

            self.assertTrue(Path(path).exists())
