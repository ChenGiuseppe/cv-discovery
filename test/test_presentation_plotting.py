import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm, colors
from matplotlib.lines import Line2D

from cvdiscovery.plotting import (
    PRESENTATION_PRESETS,
    add_publication_colorbar,
    configure_committor_colorbar,
    plot_fontsize,
    plot_linewidth,
    plot_mode,
    plot_style_params,
    publication_subplots,
    resolve_presentation_spec,
    save_detached_colorbar,
    save_figure,
    save_standalone_legend,
)


def physical_bbox(fig, ax):
    bbox = ax.get_window_extent(fig.canvas.get_renderer())
    return np.array([bbox.width, bbox.height]) / fig.dpi


class PresentationGeometryTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "plot_style": {"mode": "presentation"},
            "presentation": {"format": "widescreen", "size": "full"},
        }

    def tearDown(self):
        plt.close("all")

    def test_mode_and_nominal_presets(self):
        self.assertEqual(plot_mode({}), "publication")
        self.assertEqual(plot_mode({"plot_style": {"mode": "presentation"}}), "presentation")
        expected = {
            "full": (9.6, 4.8),
            "wide": (9.6, 3.84),
            "two_thirds": (6.24, 4.0),
            "half": (4.64, 4.0),
            "half_wide": (4.64, 3.04),
            "third": (3.04, 3.2),
            "square": (4.4, 4.4),
        }
        self.assertEqual(PRESENTATION_PRESETS, expected)
        for name, dimensions in expected.items():
            spec = resolve_presentation_spec({"presentation": {"size": name}})
            self.assertEqual(spec.figure_size, dimensions)

    def test_presentation_typography_and_overrides(self):
        params, _ = plot_style_params(self.config)
        self.assertEqual(params["font.size"], 20)
        self.assertEqual(params["axes.labelsize"], 22)
        self.assertEqual(params["xtick.labelsize"], 18)
        self.assertEqual(params["legend.fontsize"], 18)
        self.assertEqual(params["lines.linewidth"], 2.0)
        self.assertEqual(params["axes.linewidth"], 1.35)
        self.assertEqual(params["xtick.major.width"], 1.35)
        self.assertEqual(plot_fontsize(self.config, "legend_fontsize"), 18)
        self.assertEqual(plot_linewidth(self.config), 2.0)

        override = {
            "plot_style": {
                "mode": "presentation",
                "font_size": 24,
                "axes_labelsize": 24,
                "tick_labelsize": 20,
                "legend_fontsize": 20,
                "linewidth": 2.5,
            }
        }
        params, _ = plot_style_params(override)
        self.assertEqual(params["font.size"], 24)
        self.assertEqual(params["axes.labelsize"], 24)
        self.assertEqual(params["xtick.labelsize"], 20)
        self.assertEqual(params["legend.fontsize"], 20)
        self.assertEqual(params["lines.linewidth"], 2.5)

    def test_legacy_figsize_does_not_replace_semantic_canvas(self):
        config = {**self.config, "figsize": [1.6, 1.4]}
        fig, ax = publication_subplots(config, figsize=(1.6, 1.4))
        self.assertEqual(tuple(fig.get_size_inches()), PRESENTATION_PRESETS["full"])
        plt.close(fig)
        config["presentation"] = {"size": "half", "figure_size": [10.0, 5.0]}
        fig, ax = publication_subplots(config, figsize=(1.6, 1.4))
        self.assertEqual(tuple(fig.get_size_inches()), (10.0, 5.0))

    def test_natural_fill_and_equal_multipanel_boxes(self):
        for shape in ((1, 1), (1, 2), (2, 1), (2, 2)):
            fig, axes = publication_subplots(self.config, *shape, squeeze=False)
            try:
                fig.canvas.draw()
                boxes = [physical_bbox(fig, ax) for ax in axes.flat]
                for box in boxes[1:]:
                    np.testing.assert_allclose(box, boxes[0])
                self.assertGreater(boxes[0][0], 2.0)
                self.assertGreater(boxes[0][1], 1.0)
            finally:
                plt.close(fig)

    def test_explicit_aspect_and_named_shapes(self):
        for size, expected_aspect in (("square", 1.0), ("wide", 2.0)):
            config = {"plot_style": {"mode": "presentation"}, "presentation": {"size": size}}
            fig, ax = publication_subplots(config, axes_aspect=expected_aspect)
            try:
                width, height = physical_bbox(fig, ax)
                self.assertAlmostEqual(width / height, expected_aspect, places=6)
            finally:
                plt.close(fig)

    def test_colorbars_preserve_axes_and_use_committor_ticks(self):
        plain, plain_ax = publication_subplots(self.config)
        decorated, decorated_ax = publication_subplots(
            self.config, colorbar_mode="integrated", colorbar_orientation="vertical"
        )
        mappable = cm.ScalarMappable(norm=colors.Normalize(0, 1), cmap="viridis")
        try:
            cb = add_publication_colorbar(decorated, mappable, ax=decorated_ax, config=self.config)
            configure_committor_colorbar(cb, self.config)
            plain.canvas.draw()
            decorated.canvas.draw()
            np.testing.assert_allclose(physical_bbox(plain, plain_ax), physical_bbox(decorated, decorated_ax))
            self.assertEqual(cb.ax.yaxis.get_major_locator().locs.tolist(), [0.0, 0.5, 1.0])
            self.assertGreater(decorated.get_size_inches()[0], plain.get_size_inches()[0])
        finally:
            plt.close(plain)
            plt.close(decorated)

    def test_horizontal_colorbar_and_deterministic_save(self):
        config = {**self.config, "presentation": {"size": "wide"}}
        fig, ax = publication_subplots(config, colorbar_mode="integrated", colorbar_orientation="horizontal")
        mappable = cm.ScalarMappable(norm=colors.Normalize(0, 1), cmap="viridis")
        try:
            cb = add_publication_colorbar(fig, mappable, ax=ax, config=config, label="q")
            configure_committor_colorbar(cb, config)
            ax.set_xlabel("A long coordinate label")
            captured = []
            with patch.object(fig, "savefig", side_effect=lambda *args, **kwargs: captured.append(kwargs)):
                save_figure(fig, "presentation.pdf", config)
            self.assertEqual(captured[0]["bbox_inches"], None)
            self.assertGreater(fig.get_size_inches()[1], PRESENTATION_PRESETS["wide"][1])
            self.assertEqual(cb.ax.xaxis.get_minor_locator().locs.tolist(), [0.25, 0.75])
        finally:
            plt.close(fig)

    def test_both_mode_and_detached_presentation_colorbar(self):
        config = {
            "plot_style": {"mode": "presentation"},
            "presentation": {"size": "half", "colorbar": {"mode": "both"}},
        }
        fig, ax = publication_subplots(config)
        mappable = cm.ScalarMappable(norm=colors.Normalize(0, 1), cmap="viridis")
        try:
            self.assertIsNotNone(fig._publication_geometry.colorbar_rect)
            add_publication_colorbar(fig, mappable, ax=ax, config=config)
        finally:
            plt.close(fig)
        captured = []
        with patch("cvdiscovery.plotting.save_figure", side_effect=lambda fig, *args, **kwargs: captured.append(fig)):
            save_detached_colorbar(mappable, "bar.pdf", config, orientation="vertical")
        self.assertEqual(tuple(captured[0].get_size_inches()), (0.84, 4.0))

    def test_invalid_presentation_values_are_rejected(self):
        invalid = [
            {"presentation": {"format": "letter"}},
            {"presentation": {"size": "hafl"}},
            {"presentation": {"figure_size": [-1, 2]}},
            {"presentation": {"axes_left": -1}},
            {"presentation": {"axes_aspect": 0}},
        ]
        for config in invalid:
            with self.assertRaises(ValueError):
                resolve_presentation_spec(config)

    def test_standalone_legend_uses_presentation_width_and_type(self):
        labels = ["first entry", "second entry"]
        handles = [Line2D([], [], label=label) for label in labels]
        captured = []
        with patch("cvdiscovery.plotting.save_figure", side_effect=lambda fig, *args, **kwargs: captured.append(fig)) as saver:
            save_standalone_legend(handles, labels, "legend.pdf", self.config, legend_config={"ncols": 2})
        fig = captured[0]
        try:
            self.assertAlmostEqual(fig.get_size_inches()[0], 9.6)
            self.assertEqual(fig.axes[0].get_legend().get_texts()[0].get_fontsize(), 18)
            self.assertEqual(saver.call_args.kwargs["bbox_inches"], "tight")
        finally:
            plt.close(fig)

    def test_standalone_legend_always_requests_tight_bounding_box(self):
        handles = [Line2D([], [], label="entry")]
        for config in (
            {},
            {"plot_style": {"mode": "presentation"}},
            {"plot_style": {"mode": "flexible"}},
        ):
            with self.subTest(mode=plot_mode(config)):
                with patch("cvdiscovery.plotting.save_figure") as saver:
                    save_standalone_legend(handles, ["entry"], "legend.pdf", config)
                self.assertEqual(saver.call_args.kwargs["bbox_inches"], "tight")


if __name__ == "__main__":
    unittest.main()
