"""Replot a stored reference C_q rate curve and its stored linear fit."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from cvdiscovery.plotting import (
    plot_fontsize,
    plot_linewidth,
    publication_subplots,
    save_figure,
    set_plot_style,
)


def load_config(path: Path) -> dict:
    with path.open() as handle:
        cfg = yaml.safe_load(handle) or {}
    required = ("data_path", "fit_results_path", "columns", "fit", "output_path")
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ValueError(f"Missing required configuration keys: {', '.join(missing)}")
    return cfg


def load_stored_results(cfg: dict) -> tuple[pd.DataFrame, pd.Series]:
    columns = cfg["columns"]
    data = pd.read_csv(cfg["data_path"], usecols=[columns["x"], columns["y"]])
    fit_results = pd.read_csv(cfg["fit_results_path"])
    method = cfg["fit"].get("method", columns["y"])
    if "method_col" in fit_results.columns:
        fit_results = fit_results[fit_results["method_col"] == method]
    if len(fit_results) != 1:
        raise ValueError(f"Expected one stored fit row for {method!r}; found {len(fit_results)}")
    return data, fit_results.iloc[0]


def _rate_text(rate: float, sigma: float, exponent: int) -> str:
    scale = 10.0**exponent
    return (
        "$k_{AB}(q)=$\n"
        rf"$({rate / scale:.2f}\pm{sigma / scale:.2f})"
        rf"\times10^{{{exponent}}}$ ps$^{{-1}}$"
    )


def plot(cfg: dict) -> Path:
    set_plot_style(cfg)
    data, fit = load_stored_results(cfg)
    columns = cfg["columns"]
    fit_cfg = cfg["fit"]

    x = data[columns["x"]].to_numpy(dtype=float)
    y = data[columns["y"]].to_numpy(dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]

    slope = abs(float(fit[fit_cfg.get("value_col", "slope_ps_inv")]))
    sigma = float(fit[fit_cfg.get("std_col", "bootstrap_std_slope_ps_inv")])
    intercept = float(fit[fit_cfg.get("intercept_col", "intercept")])
    n_std = float(fit_cfg.get("n_std", 2.0))
    exponent = int(fit_cfg["display_exponent"])

    xlim = [float(value) for value in cfg.get("xlim", [x.min(), x.max()])]
    fit_xlim = cfg.get(
        "fit_xlim",
        [float(fit.get("fit_start_ps", xlim[0])), float(fit.get("fit_end_ps", xlim[1]))],
    )
    fit_x = np.linspace(float(fit_xlim[0]), float(fit_xlim[1]), 300)
    fit_y = intercept + slope * fit_x
    lower = intercept + (slope - n_std * sigma) * fit_x
    upper = intercept + (slope + n_std * sigma) * fit_x

    fig, ax = publication_subplots(cfg, axes_aspect=1.0)
    linewidth = plot_linewidth(cfg)
    ax.plot(x, y, color="C0", linewidth=linewidth, label="Computed")
    ax.fill_between(fit_x, lower, upper, color="darkorange", alpha=0.22, linewidth=0)
    ax.plot(
        fit_x,
        fit_y,
        color="darkorange",
        linestyle="--",
        linewidth=linewidth,
        label="Fit",
    )
    ax.set_xlim(*xlim)
    if "ylim" in cfg:
        ax.set_ylim(*cfg["ylim"])
    else:
        ax.set_ylim(bottom=0.0)
    if "xticks" in cfg:
        ax.set_xticks(cfg["xticks"])
    ax.set_xlabel(cfg.get("x_label", r"$\tau$ (ps)"))
    ax.set_ylabel(cfg.get("y_label", r"$C[q;\tau]/p_A$"))
    ax.text(
        0.05,
        0.95,
        _rate_text(slope, sigma, exponent),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=plot_fontsize(cfg, "annotation_fontsize", 6),
        linespacing=0.9,
    )
    ax.legend(
        frameon=False,
        fontsize=plot_fontsize(cfg, "legend_fontsize", 6),
        loc=cfg.get("legend_loc", "lower right"),
    )

    output_path = Path(cfg["output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, output_path, cfg)
    plt.close(fig)
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    data, fit = load_stored_results(cfg)
    if args.check:
        print(f"Valid stored C_q data: {len(data)} points; stored fit rows: {len(fit.to_frame().T)}")
        return 0
    print(f"Saved -> {plot(cfg)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
