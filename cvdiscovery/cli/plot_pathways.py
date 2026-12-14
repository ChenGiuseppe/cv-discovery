#!/usr/bin/env python3
"""Plot configured pathways without a trajectory-derived background."""

from __future__ import annotations

import argparse
import copy

import matplotlib.patheffects as path_effects
import numpy as np

from cvdiscovery.plotting import (
    get_cv_label,
    plot_fontsize,
    plot_linewidth,
    plot_mode,
    publication_subplots,
    resolve_publication_axes_aspect,
    save_figure,
    set_plot_style,
)
from cvdiscovery.cli.plot_committor import (
    _apply_presentation_committor_style,
    compute_free_energy,
    get_free_energy_levels,
    load_external_config,
    plot_pathways,
)


def plot(config):
    cfg = copy.deepcopy(config)
    plot_cvs = cfg.get("plot_cvs")
    if not plot_cvs or len(plot_cvs) != 2:
        raise ValueError("'plot_cvs' must contain exactly two CV names.")
    if not cfg.get("pathways"):
        raise ValueError("'pathways' must be configured.")

    linewidth_scale = _apply_presentation_committor_style(cfg)
    set_plot_style(cfg)
    figsize = tuple(cfg.get("plot", {}).get("figsize", [4.0, 3.5]))
    axes_aspect = (
        resolve_publication_axes_aspect(cfg, figsize=figsize)
        if plot_mode(cfg) == "publication"
        else cfg.get("presentation", {}).get("axes_aspect", figsize[0] / figsize[1])
    )
    fig, ax = publication_subplots(cfg, axes_aspect=axes_aspect)
    fig._publication_scientific = {"x": False, "y": False}

    free_energy = cfg.get("free_energy", {})
    if free_energy.get("overlay", False):
        if not free_energy.get("file"):
            raise ValueError("Pathway-only PMF overlays require 'free_energy.file'.")
        values, xedges, yedges = compute_free_energy(np.empty((0, 2)), cfg)
        x, y = np.meshgrid(
            0.5 * (xedges[:-1] + xedges[1:]),
            0.5 * (yedges[:-1] + yedges[1:]),
        )
        levels = get_free_energy_levels(values, cfg)
        linewidth = free_energy.get(
            "linewidths", plot_linewidth(cfg, "contour_linewidth", 0.8)
        )
        if free_energy.get("outline", True):
            ax.contour(
                x,
                y,
                values.T,
                levels=levels,
                colors=free_energy.get("outline_color", "white"),
                linewidths=free_energy.get("outline_linewidths", linewidth + 1.0),
                alpha=free_energy.get("alpha", 0.8),
            )
        contour = ax.contour(
            x,
            y,
            values.T,
            levels=levels,
            colors=free_energy.get("colors", "lightgray"),
            linewidths=linewidth,
            alpha=free_energy.get("alpha", 0.8),
        )
        if free_energy.get("annotate", True):
            labels = ax.clabel(
                contour,
                fmt=free_energy.get("fmt", "%0.1f"),
                inline=True,
                fontsize=free_energy.get(
                    "label_fontsize", plot_fontsize(cfg, "contour_labelsize")
                ),
                colors=free_energy.get("colors", "lightgray"),
            )
            if free_energy.get("label_outline", True):
                effects = [
                    path_effects.withStroke(
                        linewidth=free_energy.get("label_outline_linewidth", 2.5),
                        foreground=free_energy.get("outline_color", "white"),
                    )
                ]
                for label in labels:
                    label.set_path_effects(effects)

    plot_pathways(ax, cfg["pathways"], plot_cvs, linewidth_scale=linewidth_scale)

    axes = cfg.get("axes", {})
    ax.set_xlabel(axes.get("x_label") or get_cv_label(plot_cvs[0], cfg, mode="feature"))
    ax.set_ylabel(axes.get("y_label") or get_cv_label(plot_cvs[1], cfg, mode="feature"))
    if axes.get("xlim") is not None:
        ax.set_xlim(axes["xlim"])
    if axes.get("ylim") is not None:
        ax.set_ylim(axes["ylim"])

    save_figure(fig, cfg["output_path"], cfg)
    print(f"Saved → {cfg['output_path']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML or JSON plotting configuration.")
    args = parser.parse_args(argv)
    plot(load_external_config(args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
