import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import cm, colors

from cvdiscovery import plotting
from cvdiscovery.rate import curves
from cvdiscovery.plotting import (
    PUBLISHER_PROFILES,
    PublicationScalarFormatter,
    apply_publication_axis_formatting,
    add_publication_colorbar,
    configure_committor_colorbar,
    format_cv_label,
    get_cluster_label_override,
    get_cv_label,
    get_cv_labels,
    panel_width,
    plot_mode,
    plot_style_params,
    publication_subplots,
    resolve_publication_axes_aspect,
    resolve_publication_spec,
    save_standalone_legend,
    save_figure,
    validate_publication_figure,
)


def physical_bbox(fig, ax):
    bbox = ax.get_window_extent(fig.canvas.get_renderer())
    return np.array([bbox.width, bbox.height]) / fig.dpi


class PublicationGeometryTests(unittest.TestCase):
    def test_publication_is_the_default_and_flexible_is_explicit(self):
        self.assertEqual(plot_mode({}), "publication")
        self.assertEqual(plot_mode({"plot_style": {"mode": "flexible"}}), "flexible")

    def test_acs_reference_widths_and_gutter_formula(self):
        self.assertAlmostEqual(resolve_publication_spec({}, target="single").figure_width, 3.25)
        self.assertAlmostEqual(resolve_publication_spec({}, target="double").figure_width, 7.0)
        self.assertAlmostEqual(resolve_publication_spec({}, target="si").figure_width, 5.25)
        self.assertAlmostEqual(PUBLISHER_PROFILES["acs"].max_single_width, 3.33)
        for parent, target in ((3.25, "single"), (7.0, "double")):
            for fraction, slots in (("half", 2), ("third", 3), ("quarter", 4)):
                expected = (parent - (slots - 1) * 0.10) / slots
                self.assertAlmostEqual(
                    resolve_publication_spec({}, target=target, fraction=fraction).panel_width,
                    expected,
                )

        self.assertAlmostEqual(
            resolve_publication_spec({}, target="si", fraction="third").panel_width,
            panel_width(7.0, 0.10, "third"),
        )

    def test_explicit_publication_width_and_axes_reserves(self):
        config = {
            "publication": {
                "publisher": "acs",
                "target": "single",
                "fraction": "half",
                "figure_width": 3.25 / 2,
                "axes_aspect": 1.0,
                "axes_left": 0.70,
                "axes_right": 0.075,
                "axes_bottom": 0.30,
                "axes_top": 0.06,
                "fit_horizontal_margins": False,
            }
        }
        spec = resolve_publication_spec(config)
        self.assertAlmostEqual(spec.figure_width, 1.625)
        fig, ax = publication_subplots(config)
        fig.canvas.draw()
        self.assertTrue(np.allclose(physical_bbox(fig, ax), [0.85, 0.85]))
        plt.close(fig)

    def test_publication_font_settings_embed_type_42(self):
        params, _ = plot_style_params({})
        self.assertEqual(params["pdf.fonttype"], 42)
        self.assertEqual(params["ps.fonttype"], 42)
        self.assertIn(params["mathtext.fontset"], {"stix", "dejavuserif"})
        self.assertEqual(params["font.size"], 9)
        self.assertEqual(params["axes.labelsize"], 9)
        self.assertEqual(params["xtick.labelsize"], 9)
        self.assertEqual(params["ytick.labelsize"], 9)
        self.assertEqual(params["legend.fontsize"], 9)

        overridden, _ = plot_style_params({"plot_style": {"font_size": 12}})
        self.assertEqual(overridden["font.size"], 12)
        self.assertEqual(plotting.plot_fontsize({"plot_style": {"font_size": 12}}), 12)
        self.assertEqual(plotting.plot_fontsize({}, "contour_labelsize"), 8)
        self.assertEqual(
            plotting.plot_fontsize(
                {"plot_style": {"contour_labelsize": 7}}, "contour_labelsize"
            ),
            7,
        )

    def test_publication_font_resolution_order_and_mathtext(self):
        with patch.object(
            plotting,
            "_find_installed_font",
            side_effect=lambda family, **kwargs: (family, f"/{family}.ttf") if family == "Arial" else None,
        ):
            name, _, _ = plotting.resolve_publication_font({})
            params, _ = plotting.plot_style_params({})
            self.assertEqual(name, "Arial")
            self.assertEqual(params["mathtext.fontset"], "stix")

        with patch.object(
            plotting,
            "_find_installed_font",
            side_effect=lambda family, **kwargs: (family, f"/{family}.ttf") if family == "FreeSans" else None,
        ):
            name, _, _ = plotting.resolve_publication_font({})
            params, _ = plotting.plot_style_params({})
            self.assertEqual(name, "FreeSans")
            self.assertEqual(params["mathtext.fontset"], "stix")

        with patch.object(
            plotting,
            "_find_installed_font",
            side_effect=lambda family, **kwargs: (family, f"/{family}.ttf") if family == "DejaVu Sans" else None,
        ):
            name, _, _ = plotting.resolve_publication_font({})
            params, _ = plotting.plot_style_params({})
            self.assertEqual(name, "DejaVu Sans")
            self.assertEqual(params["mathtext.fontset"], "dejavuserif")

    def test_physical_cv_formatter_distinguishes_feature_mode(self):
        self.assertEqual(format_cv_label("Distance_4-6"), r"$d_{4,6}$")
        self.assertEqual(format_cv_label("Angle_4-6-8"), r"$\alpha_{4,6,8}$")
        self.assertEqual(format_cv_label("Dihedral_4-6-8-14"), r"$\phi_{4,6,8,14}$")
        self.assertEqual(
            format_cv_label("Dihedral_4-6-8-14_sin", mode="feature"),
            r"$\sin\phi_{4,6,8,14}$",
        )
        self.assertEqual(format_cv_label("custom_feature"), "custom_feature")

    def test_cv_label_overrides_are_exact_and_preserve_values(self):
        self.assertEqual(
            get_cv_label("Dihedral_4-6-8-14"),
            r"$\phi_{4,6,8,14}$",
        )
        config = {
            "plot_style": {
                "cv_label_overrides": {
                    "Dihedral_4-6-8-14": r"$\phi_1$",
                    "Distance_44-119": r"$d_{\mathrm{core}}$",
                    "custom_cv": "Membrane insertion",
                }
            }
        }
        self.assertEqual(get_cv_label("Dihedral_4-6-8-14", config), r"$\phi_1$")
        self.assertEqual(get_cv_label("Distance_44-119", config), r"$d_{\mathrm{core}}$")
        self.assertEqual(get_cv_label("custom_cv", config), "Membrane insertion")
        self.assertEqual(
            get_cv_label("Dihedral_14-16-18-24", config),
            r"$\phi_{14,16,18,24}$",
        )
        self.assertEqual(
            get_cv_label("Dihedral_4-6-8-14_sin", config, mode="feature"),
            r"$\sin\phi_{4,6,8,14}$",
        )
        self.assertEqual(
            get_cv_labels(["Dihedral_4-6-8-14", "Dihedral_14-16-18-24"], config),
            "$\\phi_1$\n$\\phi_{14,16,18,24}$",
        )

    def test_cv_label_overrides_are_validated(self):
        with self.assertRaisesRegex(ValueError, "cv_label_overrides.*mapping"):
            get_cv_label("CV_A", {"plot_style": {"cv_label_overrides": ["CV_A"]}})
        with self.assertRaisesRegex(ValueError, "cv_label_overrides.*strings"):
            get_cv_label("CV_A", {"plot_style": {"cv_label_overrides": {"CV_A": 1}}})

    def test_cluster_label_overrides_are_1_based_and_preserve_mathtext(self):
        config = {
            "plot_style": {
                "cluster_label_overrides": {1: "$x$", "2": "$q_{\\mathrm{proj}}$"}
            }
        }
        self.assertEqual(get_cluster_label_override(1, config), "$x$")
        self.assertEqual(get_cluster_label_override(2, config), "$q_{\\mathrm{proj}}$")
        self.assertIsNone(get_cluster_label_override(3, config))

        for invalid in ({"abc": "foo"}, {0: "foo"}, {1: 3}):
            with self.assertRaises(ValueError):
                get_cluster_label_override(1, {"plot_style": {"cluster_label_overrides": invalid}})

    def test_linear_publication_ticks_have_three_major_and_two_minor(self):
        config = {"publication": {"publisher": "acs", "target": "single", "fraction": "full"}}
        fig, ax = publication_subplots(config, figsize=(3.0, 2.0), axes_aspect=1.5)
        try:
            ax.plot([0, 10], [0, 10])
            fig._plot_config = config
            apply_publication_axis_formatting(fig)
            fig.canvas.draw()
            labels = [tick.get_text() for tick in ax.get_xticklabels() if tick.get_text()]
            self.assertLessEqual(len(labels), 3)
            self.assertGreaterEqual(len(labels), 2)
            self.assertEqual(getattr(ax.xaxis.get_minor_locator(), "ndivs", None), 2)
            major_locs = ax.xaxis.get_majorticklocs()
            minor_locs = ax.xaxis.get_minorticklocs()
            for left, right in zip(major_locs[:-1], major_locs[1:]):
                self.assertTrue(np.any(np.isclose(minor_locs, (left + right) / 2.0)))
            major = ax.xaxis.get_major_ticks()[0].tick1line.get_markersize()
            minor = ax.xaxis.get_minor_ticks()[0].tick1line.get_markersize()
            self.assertAlmostEqual(minor, 2 * major / 3)
        finally:
            plt.close(fig)

    def test_standalone_publication_legend_uses_preferred_width(self):
        from matplotlib.lines import Line2D

        handles = [Line2D([], [], label=f"entry {index}") for index in range(6)]
        captured = []
        with patch("cvdiscovery.plotting.save_figure", side_effect=lambda fig, *args, **kwargs: captured.append(fig)):
            save_standalone_legend(
                handles,
                [handle.get_label() for handle in handles],
                "legend.pdf",
                {},
                legend_config={"ncols": 6, "fontsize": 7},
            )
        self.assertEqual(len(captured), 1)
        self.assertAlmostEqual(captured[0].get_size_inches()[0], 3.25)
        self.assertEqual(validate_publication_figure(captured[0], warn=False), [])

    def test_standalone_legend_chooses_compact_safe_multiline_layout(self):
        from matplotlib.lines import Line2D

        labels = [f"candidate {index}\ncontinuation" for index in range(6)]
        handles = [Line2D([], [], label=label) for label in labels]

        captured = []
        with patch("cvdiscovery.plotting.save_figure", side_effect=lambda fig, *args, **kwargs: captured.append(fig)):
            save_standalone_legend(
                handles,
                labels,
                "legend.pdf",
                {},
                legend_config={"fontsize": 7, "max_ncols": 6},
            )
        fig = captured[0]
        try:
            self.assertGreater(fig._publication_legend_columns, 1)
            self.assertLess(fig.get_size_inches()[1], 1.0)
            self.assertEqual(validate_publication_figure(fig, warn=False), [])
        finally:
            plt.close(fig)

    def test_standalone_legend_compacts_multiline_text(self):
        from matplotlib.lines import Line2D

        label = "first CV\nsecond CV"
        captured = []
        with patch("cvdiscovery.plotting.save_figure", side_effect=lambda fig, *args, **kwargs: captured.append(fig)):
            save_standalone_legend(
                [Line2D([], [], label=label)],
                [label],
                "legend.pdf",
                {},
                legend_config={"labelspacing": 0.2, "linespacing": 0.9},
            )
        fig = captured[0]
        try:
            legend = fig.axes[0].get_legend()
            self.assertAlmostEqual(legend.labelspacing, 0.2)
            self.assertAlmostEqual(legend.get_texts()[0]._linespacing, 0.9)
        finally:
            plt.close(fig)

    def test_convergence_labels_are_horizontal_without_changing_axes_height(self):
        config = {
            "publication": {"publisher": "acs", "target": "double", "fraction": "full"},
            "figsize": [1.6, 1.4],
            "convergence": {"figsize": [2.0, 2.0], "ylabel": "Convergence"},
            "output_path": "convergence.pdf",
        }
        frame = pd.DataFrame(
            {
                "converged": [True, True],
                "convergence_time": [1.0, 2.0],
                "rank": [1, 2],
                "label": [
                    r"$\phi_{24-26-28-34}$\n$\phi_{4-6-8-14}$",
                    r"$\phi_{14-16-18-24}$",
                ],
            }
        )
        captured = []
        with patch("cvdiscovery.rate.curves.save_figure", side_effect=lambda fig, *args, **kwargs: captured.append(fig)):
            curves._plot_convergence_summary(frame, config)
        fig = captured[0]
        standard, standard_ax = publication_subplots(
            config, figsize=(1.6, 1.4), axes_aspect=1.6 / 1.4
        )
        try:
            standard_height = standard_ax.get_position().height * standard.get_size_inches()[1]
        finally:
            plt.close(standard)
        convergence_ax = fig._publication_axes[0]
        convergence_height = convergence_ax.get_position().height * fig.get_size_inches()[1]
        self.assertAlmostEqual(convergence_height, standard_height, places=6)
        self.assertTrue(all(label.get_rotation() == 0 for label in convergence_ax.get_xticklabels()))
        self.assertGreater(fig.get_size_inches()[1], config["convergence"]["figsize"][1])

    def test_rate_geometry_uses_explicit_publication_aspect_over_legacy_figsize(self):
        config = {
            "publication": {
                "publisher": "acs",
                "target": "single",
                "fraction": "half",
                "axes_aspect": 1.6 / 1.4,
            },
            "figsize": [7.0, 2.8],
        }
        fig, ax = curves._rate_subplots(config, config["figsize"])
        try:
            width, height = physical_bbox(fig, ax)
            self.assertAlmostEqual(width / height, 1.6 / 1.4)
            self.assertAlmostEqual(height, width / (1.6 / 1.4))
            self.assertGreater(height, width / (7.0 / 2.8))
        finally:
            plt.close(fig)

    def test_convergence_plot_applies_cluster_label_override(self):
        config = {
            "publication": {"publisher": "acs", "target": "single", "fraction": "full"},
            "plot_style": {"cluster_label_overrides": {2: "$x,y$"}},
            "convergence": {"figsize": [2.0, 2.0]},
            "output_path": "convergence.pdf",
        }
        frame = pd.DataFrame(
            {
                "converged": [True],
                "convergence_time": [1.0],
                "rank": [1],
                "label": ["automatic label"],
                "source_type": ["cluster"],
                "cluster_index": [2],
            }
        )
        captured = []
        with patch.object(
            curves, "save_figure", side_effect=lambda fig, *args, **kwargs: captured.append(fig)
        ):
            curves._plot_convergence_summary(frame, config)
        try:
            labels = [
                label.get_text()
                for label in captured[0]._publication_axes[0].get_xticklabels()
            ]
            self.assertIn("$x,y$", labels)
        finally:
            plt.close(captured[0])

    def test_axes_are_stable_for_small_and_large_values(self):
        config = {"publication": {"publisher": "acs", "target": "single", "fraction": "full"}}
        positions = []
        for scale in (1.0, 1e8, 1e-8):
            fig, ax = publication_subplots(config, figsize=(7.0, 2.8), axes_aspect=2.5)
            ax.plot([0, 1], [0, scale])
            positions.append((fig.get_size_inches().copy(), ax.get_position().bounds))
            plt.close(fig)
        np.testing.assert_allclose(positions[0][0], positions[1][0])
        np.testing.assert_allclose(positions[0][1], positions[1][1])
        np.testing.assert_allclose(positions[0][1], positions[2][1])

    def test_formatter_uses_compact_shared_scientific_notation(self):
        formatter = PublicationScalarFormatter(axis_name="y")
        formatter.set_locs(np.array([100000.0, 150000.0, 200000.0]))
        self.assertEqual(formatter.get_offset(), r"$\times 10^{5}$")
        self.assertEqual([formatter(v) for v in (100000, 150000, 200000)], ["1", "1.5", "2"])
        formatter.set_locs(np.array([100.0, 200.0, 300.0]))
        self.assertEqual(formatter.get_offset(), r"$\times 10^{2}$")
        self.assertEqual([formatter(v) for v in (100, 200, 300)], ["1", "2", "3"])
        formatter.set_locs(np.array([0.01, 0.02, 0.03]))
        self.assertEqual(formatter.get_offset(), r"$\times 10^{-2}$")
        self.assertEqual([formatter(v) for v in (0.01, 0.02, 0.03)], ["1", "2", "3"])
        formatter.set_locs(np.array([-0.0, 0.25, 0.50, 0.75, 1.0]))
        self.assertEqual(formatter.get_offset(), "")
        self.assertEqual([formatter(v) for v in (-0.0, 0.25, 0.50, 0.75, 1.0)], ["0", "0.25", "0.5", "0.75", "1"])

    def test_x_axis_scientific_notation_starts_above_one_thousand(self):
        formatter = PublicationScalarFormatter(axis_name="x")
        formatter.set_locs(np.array([100.0, 200.0, 300.0]))
        self.assertEqual(formatter.get_offset(), "")
        self.assertEqual([formatter(v) for v in (100, 200, 300)], ["100", "200", "300"])
        formatter.set_locs(np.array([1000.0]))
        self.assertEqual(formatter.get_offset(), "")
        formatter.set_locs(np.array([2000.0, 4000.0, 6000.0]))
        self.assertEqual(formatter.get_offset(), r"$\times 10^{3}$")
        self.assertEqual([formatter(v) for v in (2000, 4000, 6000)], ["2", "4", "6"])

    def test_adaptive_precision_keeps_small_derivative_ticks_distinct(self):
        formatter = PublicationScalarFormatter(axis_name="y")
        formatter.set_locs(np.array([0.0, 0.002, 0.004, 0.006]))
        labels = [formatter(v) for v in (0.0, 0.002, 0.004, 0.006)]
        self.assertEqual(formatter.get_offset(), r"$\times 10^{-3}$")
        self.assertEqual(labels, ["0", "2", "4", "6"])

    def test_single_fractional_tick_is_not_rounded_to_zero(self):
        formatter = PublicationScalarFormatter(axis_name="y")
        formatter.set_locs([0.5])
        self.assertEqual(formatter(0.5), "0.5")
        formatter.set_locs([0.025])
        self.assertEqual(formatter(0.025), "2.5")
        self.assertEqual(formatter.get_offset(), r"$\times 10^{-2}$")

    def test_integrated_committor_colorbars_preserve_main_axes_geometry(self):
        config = {"publication": {"publisher": "acs", "target": "single", "fraction": "full"}}
        mappable = cm.ScalarMappable(norm=colors.Normalize(0, 1), cmap="viridis")
        fig_plain, ax_plain = publication_subplots(config, axes_aspect=1.35)
        fig_horizontal, ax_horizontal = publication_subplots(
            config, axes_aspect=1.35, colorbar_mode="integrated", colorbar_orientation="horizontal"
        )
        fig_vertical, ax_vertical = publication_subplots(
            config, axes_aspect=1.35, colorbar_mode="integrated", colorbar_orientation="vertical"
        )
        try:
            cb_horizontal = add_publication_colorbar(
                fig_horizontal, mappable, ax=ax_horizontal, config=config, label=r"$q$"
            )
            configure_committor_colorbar(cb_horizontal, config)
            cb_horizontal.ax.set_title(r"$q$", fontsize=9, pad=1.5)
            cb_vertical = add_publication_colorbar(
                fig_vertical, mappable, ax=ax_vertical, config=config, orientation="vertical"
            )
            configure_committor_colorbar(cb_vertical, config)
            for fig in (fig_plain, fig_horizontal, fig_vertical):
                fig.canvas.draw()

            def physical_bbox(fig, ax):
                bbox = ax.get_window_extent(fig.canvas.get_renderer())
                return np.array([bbox.width, bbox.height]) / fig.dpi

            np.testing.assert_allclose(physical_bbox(fig_plain, ax_plain), physical_bbox(fig_horizontal, ax_horizontal))
            np.testing.assert_allclose(physical_bbox(fig_plain, ax_plain), physical_bbox(fig_vertical, ax_vertical))
            self.assertGreater(
                cb_horizontal.ax.get_window_extent(fig_horizontal.canvas.get_renderer()).y0,
                ax_horizontal.get_window_extent(fig_horizontal.canvas.get_renderer()).y1,
            )
            cb_box = cb_horizontal.ax.get_window_extent(fig_horizontal.canvas.get_renderer())
            self.assertAlmostEqual(cb_box.height / fig_horizontal.dpi, 0.05, places=6)
            gap = (cb_box.y0 - ax_horizontal.get_window_extent(fig_horizontal.canvas.get_renderer()).y1) / fig_horizontal.dpi
            self.assertAlmostEqual(gap, 0.02, places=6)
            self.assertGreater(fig_vertical.get_size_inches()[0], fig_plain.get_size_inches()[0])
            self.assertEqual(cb_horizontal.ax.xaxis.get_major_locator().locs.tolist(), [0.0, 0.5, 1.0])
            self.assertEqual(cb_horizontal.ax.xaxis.get_minor_locator().locs.tolist(), [0.25, 0.75])
            self.assertEqual(cb_vertical.ax.yaxis.get_major_locator().locs.tolist(), [0.0, 0.5, 1.0])
            self.assertEqual(cb_vertical.ax.yaxis.get_minor_locator().locs.tolist(), [0.25, 0.75])
            # Rendered-margin fitting must preserve the same physical axes
            # dimensions after the figure is prepared for saving.
            for fig in (fig_plain, fig_horizontal, fig_vertical):
                with patch.object(fig, "savefig"):
                    save_figure(fig, "figure.pdf", config)
                fig.canvas.draw()
            np.testing.assert_allclose(
                physical_bbox(fig_plain, ax_plain), physical_bbox(fig_horizontal, ax_horizontal), atol=1e-6
            )
            np.testing.assert_allclose(
                physical_bbox(fig_plain, ax_plain), physical_bbox(fig_vertical, ax_vertical), atol=1e-6
            )
            renderer = fig_horizontal.canvas.get_renderer()
            main_bbox = ax_horizontal.get_window_extent(renderer)
            visible_labels = [
                tick.label1
                for tick in cb_horizontal.ax.xaxis.get_major_ticks()
                if tick.label1.get_visible()
            ]
            visible_bottom = min(
                label.get_window_extent(renderer).y0 for label in visible_labels
            )
            self.assertGreaterEqual(
                (visible_bottom - main_bbox.y1) / fig_horizontal.dpi,
                0.019,
            )
        finally:
            plt.close(fig_plain)
            plt.close(fig_horizontal)
            plt.close(fig_vertical)

    def test_committor_scientific_formatting_can_be_disabled_per_figure(self):
        config = {"publication": {"publisher": "acs", "target": "single", "fraction": "full"}}
        fig, ax = publication_subplots(config, axes_aspect=1.35)
        try:
            ax.set_xlim(-120, 120)
            ax.set_ylim(-120, 120)
            fig._plot_config = config
            fig._publication_scientific = {"x": False, "y": False}
            apply_publication_axis_formatting(fig)
            fig.canvas.draw()
            self.assertEqual(ax.xaxis.get_major_formatter().get_offset(), "")
            self.assertIn("100", [label.get_text() for label in ax.get_xticklabels()])
            self.assertIn("100", [label.get_text() for label in ax.get_yticklabels()])
        finally:
            plt.close(fig)

    def test_committor_uses_normal_single_panel_aspect_resolution(self):
        config = {
            "plot": {"figsize": [2.0, 1.6]},
            "publication": {
                "publisher": "acs",
                "target": "single",
                "fraction": "full",
                "colorbar": {
                    "mode": "integrated",
                    "integrated_orientation": "horizontal",
                    "integrated_height": 0.05,
                    "integrated_gap": 0.02,
                },
            },
        }
        mappable = cm.ScalarMappable(norm=colors.Normalize(0, 1), cmap="viridis")
        normal, normal_ax = publication_subplots(
            config, figsize=(2.0, 1.6), colorbar_mode="none"
        )
        committor, committor_ax = publication_subplots(
            config,
            figsize=(2.0, 1.6),
            axes_aspect=resolve_publication_axes_aspect(config, figsize=(2.0, 1.6)),
            colorbar_mode="integrated",
            colorbar_orientation="horizontal",
        )
        try:
            cb = add_publication_colorbar(committor, mappable, ax=committor_ax, config=config, label=r"$q$")
            configure_committor_colorbar(cb, config)
            cb.ax.set_title(r"$q$", fontsize=9, pad=1.5)
            for fig in (normal, committor):
                with patch.object(fig, "savefig"):
                    save_figure(fig, "figure.pdf", config)
                fig.canvas.draw()
            np.testing.assert_allclose(
                physical_bbox(normal, normal_ax), physical_bbox(committor, committor_ax), atol=1e-6
            )

            explicit = {
                **config,
                "publication": {**config["publication"], "axes_aspect": 1.7},
            }
            self.assertAlmostEqual(
                resolve_publication_axes_aspect(explicit, figsize=(2.0, 1.6)), 1.7
            )
        finally:
            plt.close(normal)
            plt.close(committor)

    def test_publication_outer_margin_fit_stays_compact(self):
        config = {"publication": {"publisher": "acs", "target": "single", "fraction": "full"}}
        fig, ax = publication_subplots(config, figsize=(2.0, 1.6))
        try:
            ax.set_xlabel("Coordinate")
            ax.set_ylabel("Probability")
            ax.set_xlim(-120, 120)
            ax.set_ylim(-120, 120)
            with patch.object(fig, "savefig"):
                save_figure(fig, "figure.pdf", config)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            bounds = fig.bbox
            artists = [ax.xaxis.label, ax.yaxis.label]
            artists.extend(label for label in ax.get_xticklabels() + ax.get_yticklabels() if label.get_visible())
            artists.extend(
                offset for offset in (ax.xaxis.get_offset_text(), ax.yaxis.get_offset_text())
                if offset.get_text()
            )
            boxes = [ax.get_window_extent(renderer)]
            boxes.extend(artist.get_window_extent(renderer) for artist in artists)
            margins = (
                (min(box.x0 for box in boxes) - bounds.x0) / fig.dpi,
                (bounds.x1 - max(box.x1 for box in boxes)) / fig.dpi,
                (min(box.y0 for box in boxes) - bounds.y0) / fig.dpi,
                (bounds.y1 - max(box.y1 for box in boxes)) / fig.dpi,
            )
            self.assertTrue(all(margin >= -1e-6 for margin in margins))
            self.assertTrue(all(margin <= 0.18 for margin in margins), margins)
        finally:
            plt.close(fig)

    def test_publication_and_flexible_save_defaults_are_separate(self):
        fig, ax = publication_subplots({}, figsize=(7, 2.8), axes_aspect=2.5)
        try:
            with patch.object(fig, "savefig") as savefig:
                save_figure(fig, "figure.pdf", {})
            self.assertEqual(savefig.call_args.kwargs.get("bbox_inches"), None)
        finally:
            plt.close(fig)

    def test_margin_fitting_grows_canvas_without_changing_main_axes_size(self):
        config = {"publication": {"publisher": "acs", "target": "single", "fraction": "full"}}
        fig, ax = publication_subplots(config, axes_aspect=1.35)
        ax.set_xlabel(r"$\dot{C}[q_\mathrm{proj};\tau]/p_A$ (ps$^{-1}$)")
        ax.set_ylabel("Std. dev. of q")
        fig.canvas.draw()
        before = np.array([ax.get_window_extent(fig.canvas.get_renderer()).width,
                           ax.get_window_extent(fig.canvas.get_renderer()).height]) / fig.dpi
        try:
            with patch.object(fig, "savefig"):
                save_figure(fig, "figure.pdf", config)
            after = np.array([ax.get_window_extent(fig.canvas.get_renderer()).width,
                              ax.get_window_extent(fig.canvas.get_renderer()).height]) / fig.dpi
            np.testing.assert_allclose(after, before, atol=1e-6)
            self.assertEqual(validate_publication_figure(fig, warn=False), [])
        finally:
            plt.close(fig)

        fig, ax = publication_subplots(
            {"plot_style": {"mode": "flexible"}}, figsize=(7, 2.8)
        )
        try:
            with patch.object(fig, "savefig") as savefig:
                save_figure(fig, "figure.pdf", {"plot_style": {"mode": "flexible"}})
            self.assertEqual(savefig.call_args.kwargs["bbox_inches"], "tight")
        finally:
            plt.close(fig)
