"""Plot committor/logit rate curves from CSV outputs."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import warnings

import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter

from cvdiscovery.plotting import (
    expand_publication_bottom_margin,
    fit_publication_horizontal_tick_labels,
    get_cv_label,
    get_cv_labels,
    get_cluster_label_override,
    plot_fontsize,
    plot_linewidth,
    plot_mode,
    publication_subplots,
    save_figure,
    save_standalone_legend,
    set_plot_style,
    validate_cv_label_overrides,
)
from cvdiscovery.rate.trend_filter import (
    TrendFilterResult,
    interval_derivative_to_points,
    trend_filter_curve,
    trend_filter_config,
    warn_deprecated_option,
)

_CV_TYPE_PREFIX_RE = re.compile(
    r"^(Dihedral|Distance|Angle|Dihed|Dist|Pair)(?:[_\-\s]*)",
    re.IGNORECASE,
)
_TRIG_TOKEN_RE = re.compile(r"(^|[_\-\s])(?:sin|cos)(?=$|[_\-\s])", re.IGNORECASE)

CONFIG = {
    "font_path": None,
    "publication": {"publisher": "acs", "target": "double", "fraction": "full"},
    "reference": {
        "path": None,
        "y_col": "C_q",
        "label": "High dimensional",
    },
    "clusters": {
        "range": [1, 10],
        "skip": [],
        "data_path_template": None,
        "cvs_path_template": None,
        "cvs_col": "selected_cv",
        "y_col": "C_q",
        "cv_strip_prefixes": ["_sin", "_cos", "Dihedral_", "Angle_", "Bond_"],
    },
    "additional_curves": [],
    "reference2": None,
    "hline": {
        "enabled": True,
        "y": 1.23e-5,
        "std": None,
        "n_std": 3,
        "absolute": True,
        "fit_results_path": None,
        "label": "Reference",
        "color": "lightgrey",
        "alpha": 0.2,
        "scale_by_tau_divisor": False,
    },
    "smoothing": {
        "enabled": True,
        "sigma": 25,
        "sigma_ps": None,
        "window_frac": 0.2,
        "plot_smoothed": False,
    },
    "trend_filter": {
        "lambda_min": 1e-4,
        "lambda_max": 1e3,
        "n_lambda": 40,
        "lambda_selection": "bic",
        "robust": True,
        "huber_k": 1.345,
        "n_std": 2.0,
        "min_sustained_points": 1,
        "min_sustained_duration": 0.0,
        "ignore_initial_match": False,
        "uncertainty_mode": "reference",
        "reference_mode": "curve",
        "plot_raw": True,
        "save_fit_outputs": True,
    },
    "convergence": {
        "enabled": True,
        "threshold": 1e-7,
        "include_references": False,
        "ylabel": "Convergence time (ps)",
        "ylim": None,
        "yticks": None,
        "xtick_labelsize": None,
        "xtick_rotation": None,
        "figsize": None,
        "annotation_fontsize_delta": -2,
        "second_deriv_floor": None,
        "second_deriv_ylim": None,
        "output_path": None,
        "plot_output_path": None,
        "second_deriv_output_path": None,
        "selected_cvs_output_path": None,
    },
    "x_col": "tau(ps)",
    "tau_divisor": 1.0,
    "x_label": r"$\tau$ (ps)",
    "y0_label": r"$C[q;\tau]/p_A$",
    "y1_label": r"$\dot{C}[q;\tau]/p_A$",
    "xlim": None,
    "y0_ylim": None,
    "y1_ylim": None,
    "figsize": [7, 2.8],
    "inset": None,
    "slope_inset": None,
    "legend": {
        "enabled": True,
        "save_separate": False,
        "separate_figsize": [7, 1.0],
        "fontsize": 9,
        "ncols": 2,
        "columnspacing": 0.8,
        "labelspacing": 0.25,
        "linespacing": 1.0,
        "handlelength_fraction": 1.0 / 3.0,
        "loc": "lower left",
    },
    "output_path": "Figures/rate_curves.pdf",
    "output_dir": "./output",
    "rate_summary_output_path": None,
}

# The narrow publication slope panel has substantial logarithmic y tick labels.
# Keep a small rendered gap from those labels without changing the shared
# publication label spacing used by the curve and other plot types.
_RATE_SLOPE_YLABEL_PAD = 0.5


def _set_rate_slope_ylabel(ax, label):
    ax.set_ylabel(label, labelpad=_RATE_SLOPE_YLABEL_PAD)


def _rate_subplots(cfg, figsize):
    """Create a rate figure without overriding publication axes geometry."""
    return publication_subplots(cfg, figsize=figsize)


def smooth_correlation(y, sigma=25):
    """Gaussian-smooth a time correlation curve."""
    if sigma is None or sigma <= 0:
        return np.asarray(y, dtype=float)
    return gaussian_filter1d(y, sigma=sigma)


def _smoothing_sigma_for_t(t, smooth_cfg):
    sigma_ps = smooth_cfg.get("sigma_ps")
    if sigma_ps is None:
        return smooth_cfg.get("sigma", 25)

    dt = _constant_spacing(t)
    return float(sigma_ps) / dt


def _constant_spacing(t):
    t = np.asarray(t, dtype=float)
    if t.size < 2:
        raise ValueError("At least two time points are required.")

    deltas = np.diff(t)
    if np.any(deltas <= 0):
        raise ValueError("Time values must be strictly increasing.")
    if not np.allclose(deltas, deltas[0]):
        raise ValueError("Time values must be evenly spaced for Savitzky-Golay derivatives.")
    return float(deltas[0])


def calc_slopes(t, y, sigma=25, window_frac=0.2, smooth=True):
    """Estimate the first derivative with trend filtering.

    ``sigma``, ``window_frac``, and ``smooth`` are retained for callers that
    imported the old moving-window helper. They no longer control the derivative
    algorithm.
    """
    if sigma is not None:
        warn_deprecated_option("sigma", "trend_filter.lambda_min/lambda_max")
    if window_frac is not None:
        warn_deprecated_option("window_frac", "trend_filter.lambda_min/lambda_max")
    if smooth is not None:
        warn_deprecated_option("smooth", "trend_filter.robust")
    result = trend_filter_curve(t, y)
    return result.point_derivative


def _savgol_window_size(n_points, window_frac, min_size=5):
    if n_points < min_size:
        return None

    window_size = max(min_size, int(n_points * window_frac))
    if window_size % 2 == 0:
        window_size += 1
    if window_size > n_points:
        window_size = n_points if n_points % 2 == 1 else n_points - 1
    return window_size if window_size >= min_size else None


def calc_second_derivs(t, y, sigma=25, window_frac=0.2, smooth=True):
    """Deprecated compatibility shim for the removed second-derivative criterion."""
    warn_deprecated_option("calc_second_derivs", "derivative agreement with the reference")
    return np.full(len(t), np.nan)


def smooth_curve_and_slopes(t, y, smooth_cfg):
    """Return the curve to plot and slopes calculated from the requested curve."""
    y_plot, slopes, _ = smooth_curve_and_derivatives(t, y, smooth_cfg)
    return y_plot, slopes


def smooth_curve_and_derivatives(t, y, smooth_cfg):
    """Return the trend-filtered curve plus derivative estimates.

    The function name is preserved for older imports. ``smooth_cfg`` may now
    carry trend-filter keys; moving-window smoothing keys are deprecated.
    """
    for key in ("enabled", "sigma", "sigma_ps", "window_frac", "plot_smoothed"):
        if key in smooth_cfg and smooth_cfg.get(key) is not None:
            warn_deprecated_option(f"smoothing.{key}", "trend_filter")
    result = trend_filter_curve(t, y, config=smooth_cfg)
    return result.fitted, result.point_derivative, np.full(len(result.x), np.nan)


def _clean_cv_label(cv, strip_prefixes):
    label = str(cv)
    for prefix in strip_prefixes:
        if prefix.startswith("*") and not prefix.endswith("*"):
            suffix = prefix[1:]
            label = re.sub(
                rf"(?:[_\-\s]*){re.escape(suffix)}$",
                "",
                label,
                flags=re.IGNORECASE,
            )
        elif prefix.endswith("*") and not prefix.startswith("*"):
            prefix_text = prefix[:-1]
            label = re.sub(
                rf"^{re.escape(prefix_text)}(?:[_\-\s]*)",
                "",
                label,
                flags=re.IGNORECASE,
            )
        elif "*" not in prefix:
            label = label.replace(prefix, "")

    label = _CV_TYPE_PREFIX_RE.sub("", label)
    label = _TRIG_TOKEN_RE.sub(r"\1", label)
    return label.strip("_- ")


def make_label(cvs, strip_prefixes, config=None):
    cv_values = cvs.tolist() if hasattr(cvs, "tolist") else list(cvs)
    overrides = validate_cv_label_overrides(config)
    cleaned = []
    for cv in cv_values:
        raw_name = str(cv)
        formatted = get_cv_label(raw_name, config, mode="physical_cv")
        if raw_name in overrides or formatted != raw_name:
            cleaned.append(formatted)
        else:
            cleaned.append(_clean_cv_label(cv, strip_prefixes))
    return "\n".join(str(cv) for cv in sorted(set(cleaned)) if cv)


def _cluster_label(cvs, strip_prefixes, cluster_index, config=None):
    override = get_cluster_label_override(cluster_index, config)
    if override is not None:
        return override
    clusters_cfg = config.get("clusters", {}) if isinstance(config, dict) else {}
    overrides = clusters_cfg.get("label_overrides") or {}
    if not isinstance(overrides, dict):
        raise ValueError(
            "clusters.label_overrides must be a mapping of cluster indices to labels."
        )
    override = overrides.get(cluster_index, overrides.get(str(cluster_index)))
    if override is not None:
        if not isinstance(override, str):
            raise ValueError("clusters.label_overrides values must be strings.")
        return override
    label = make_label(cvs, strip_prefixes, config=config)
    return label or f"Cluster {cluster_index}"


def _style_cycle(length: int):
    palette = sns.color_palette("colorblind", 10)
    linestyles = ["-", "--", ":", "-."]
    return [
        (palette[index % len(palette)], linestyles[index // len(palette)])
        for index in range(length)
    ]


def _scaled_tau(data, x_col, tau_divisor):
    return data[x_col].values / tau_divisor


def _normalize_tau_divisor(tau_divisor):
    tau_divisor = float(tau_divisor)
    if tau_divisor <= 0:
        raise ValueError("tau_divisor must be positive.")
    return tau_divisor


def _normalize_figsize(figsize):
    if len(figsize) != 2:
        raise ValueError("figsize must contain exactly two values: [width, height].")
    width, height = (float(value) for value in figsize)
    if width <= 0 or height <= 0:
        raise ValueError("figsize values must be positive.")
    return [width, height]


def _output_path_with_suffix(output_path, suffix):
    root, ext = os.path.splitext(output_path)
    return f"{root}_{suffix}{ext or '.pdf'}"


def _output_path_with_extension(output_path, suffix, extension):
    root, _ = os.path.splitext(output_path)
    return f"{root}_{suffix}{extension}"


def _resolve_output_path(cfg, path):
    if path is None:
        return None
    if os.path.isabs(path):
        return path
    output_dir = cfg.get("output_dir")
    if not output_dir:
        return path
    return os.path.join(output_dir, path)


def _rate_summary_path(cfg):
    return _resolve_output_path(cfg, cfg.get("rate_summary_output_path") or _output_path_with_extension(
        cfg["output_path"],
        "rates",
        ".csv",
    ))


def _convergence_output_path(cfg):
    conv_cfg = cfg.get("convergence", {})
    return _resolve_output_path(cfg, conv_cfg.get("output_path") or _output_path_with_extension(
        cfg["output_path"],
        "convergence",
        ".csv",
    ))


def _converged_cvs_output_path(cfg):
    conv_cfg = cfg.get("convergence", {})
    return _resolve_output_path(cfg, conv_cfg.get("selected_cvs_output_path") or _output_path_with_extension(
        cfg["output_path"],
        "converged_cvs",
        ".csv",
    ))


def _convergence_plot_path(cfg):
    conv_cfg = cfg.get("convergence", {})
    return _resolve_output_path(cfg, conv_cfg.get("plot_output_path") or _output_path_with_suffix(
        cfg["output_path"],
        "convergence",
    ))


def _second_deriv_output_path(cfg):
    conv_cfg = cfg.get("convergence", {})
    return _resolve_output_path(cfg, conv_cfg.get("second_deriv_output_path") or _output_path_with_suffix(
        cfg["output_path"],
        "second_deriv",
    ))


def _derivative_agreement_plot_path(cfg):
    conv_cfg = cfg.get("convergence", {})
    return _resolve_output_path(cfg, conv_cfg.get("derivative_agreement_plot_path") or _output_path_with_suffix(
        cfg["output_path"],
        "derivative_agreement",
    ))


def _rate_summary_row(source_type, source_path, y_col, label, t, slopes, cluster_index=None):
    rates = np.abs(np.asarray(slopes, dtype=float))
    t = np.asarray(t, dtype=float)
    valid = np.isfinite(rates) & np.isfinite(t)
    finite_rates = rates[valid]
    finite_t = t[valid]

    if finite_rates.size == 0:
        rate = np.nan
        rate_std = np.nan
        tau_min = np.nan
        tau_max = np.nan
    else:
        rate = float(np.mean(finite_rates))
        rate_std = float(np.std(finite_rates, ddof=1)) if finite_rates.size > 1 else 0.0
        tau_min = float(np.min(finite_t))
        tau_max = float(np.max(finite_t))

    return {
        "source_type": source_type,
        "cluster_index": cluster_index,
        "label": label,
        "source_path": source_path,
        "y_col": y_col,
        "tau_min": tau_min,
        "tau_max": tau_max,
        "n_rate_points": int(finite_rates.size),
        "rate_ps_inv": rate,
        "rate_std_ps_inv": rate_std,
    }


_VAR_COL_BY_Y_COL = {
    "C_B": "var_B",
    "C_q": "var_q",
    "C_xi": "var_xi",
}


def _trend_filter_cfg(cfg):
    trend_cfg = dict(cfg.get("trend_filter", {}))
    for key in ("lambda_min", "lambda_max", "n_lambda", "lambda_selection", "robust", "huber_k"):
        if key in cfg:
            trend_cfg[key] = cfg[key]
    return trend_cfg


def _curve_trend_filter_cfg(cfg, curve_cfg):
    trend_cfg = _trend_filter_cfg(cfg)
    for key in ("lambda_min", "lambda_max", "n_lambda", "lambda_selection", "robust", "huber_k"):
        if key in curve_cfg:
            trend_cfg[key] = curve_cfg[key]
    return trend_cfg


def _n_std(cfg):
    return float(
        cfg.get(
            "n_std",
            cfg.get("trend_filter", {}).get(
                "n_std",
                cfg.get("hline", {}).get("n_std", 2.0),
            ),
        )
    )


def _config_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _hline_scales_by_tau_divisor(hline_cfg):
    return _config_bool(hline_cfg.get("scale_by_tau_divisor", False))


def _effective_hline_config(cfg):
    hline_cfg = cfg.get("hline")
    if hline_cfg is None:
        return None
    hline_cfg = dict(hline_cfg)
    hline_cfg["_tau_divisor"] = _normalize_tau_divisor(cfg.get("tau_divisor", 1.0))
    trend_cfg = cfg.get("trend_filter")
    if isinstance(trend_cfg, dict) and str(trend_cfg.get("reference_mode", "curve")).lower() == "hline":
        if "n_std" in trend_cfg and trend_cfg["n_std"] is not None:
            hline_cfg["n_std"] = trend_cfg["n_std"]
    return hline_cfg


def _fraction_from_percent_or_unit(value, name):
    fraction = _as_finite_float(value, name)
    if fraction > 1:
        fraction /= 100.0
    if fraction < 0 or fraction > 1:
        raise ValueError(f"{name} must be between 0 and 1, or between 0 and 100 as a percentage.")
    return fraction


def _fraction_pair(value, name):
    if value is None:
        value = [0.0, 0.1]
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be a two-value list.")
    pair = [
        _fraction_from_percent_or_unit(value[0], f"{name}[0]"),
        _fraction_from_percent_or_unit(value[1], f"{name}[1]"),
    ]
    if pair[0] >= pair[1]:
        raise ValueError(f"{name} start must be smaller than its end.")
    return pair


def _value_pair(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be a two-value list.")
    pair = [_as_finite_float(value[0], f"{name}[0]"), _as_finite_float(value[1], f"{name}[1]")]
    if pair[0] >= pair[1]:
        raise ValueError(f"{name} start must be smaller than its end.")
    return pair


def _inset_size(value):
    if value is None:
        value = [0.38, 0.38]
    if isinstance(value, (int, float)):
        value = [value, value]
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("inset size must be a number or a two-value list.")
    size = [
        _fraction_from_percent_or_unit(value[0], "inset size[0]"),
        _fraction_from_percent_or_unit(value[1], "inset size[1]"),
    ]
    if size[0] <= 0 or size[1] <= 0:
        raise ValueError("inset size values must be greater than zero.")
    return size


def _axis_range_from_fraction(axis_limits, fractions, scale="linear"):
    lo, hi = axis_limits
    if scale == "log":
        if lo <= 0 or hi <= 0:
            raise ValueError("logarithmic inset ranges require positive parent-axis limits.")
        lo, hi = np.log10([lo, hi])
        values = [lo + fractions[0] * (hi - lo), lo + fractions[1] * (hi - lo)]
        return np.power(10.0, values).tolist()
    span = hi - lo
    return [lo + fractions[0] * span, lo + fractions[1] * span]


def _normalize_inset_config(cfg, key="inset"):
    inset_cfg = cfg.get(key)
    if inset_cfg is None or inset_cfg is False:
        return None
    if isinstance(inset_cfg, bool):
        inset_cfg = {}
    elif not isinstance(inset_cfg, dict):
        raise ValueError(f"{key} must be a mapping, true, or false.")
    else:
        inset_cfg = dict(inset_cfg)
    if not inset_cfg.get("enabled", True):
        return None

    size = _inset_size(_first_config_value(inset_cfg, ("size", "size_percent", "size_pct", "size_fraction")))
    bounds = _first_config_value(inset_cfg, ("bounds", "bbox", "rect"))
    if bounds is not None:
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 4:
            raise ValueError("inset bounds must be a four-value list: [left, bottom, width, height].")
        bounds = [_fraction_from_percent_or_unit(v, f"inset bounds[{i}]") for i, v in enumerate(bounds)]
    else:
        position = _first_config_value(inset_cfg, ("position", "loc", "lower_left"), [0.58, 0.08])
        if not isinstance(position, (list, tuple)) or len(position) != 2:
            raise ValueError("inset position must be a two-value list: [left, bottom].")
        bounds = [
            _fraction_from_percent_or_unit(position[0], "inset position[0]"),
            _fraction_from_percent_or_unit(position[1], "inset position[1]"),
            size[0],
            size[1],
        ]
    if bounds[2] <= 0 or bounds[3] <= 0:
        raise ValueError("inset bounds width and height must be greater than zero.")
    if bounds[0] + bounds[2] > 1 or bounds[1] + bounds[3] > 1:
        raise ValueError("inset bounds must fit inside the parent axes.")

    return {**inset_cfg, "bounds": bounds}


def _inset_limits(parent_ax, inset_cfg):
    mode = str(_first_config_value(inset_cfg, ("range_mode", "mode"), "")).lower()
    percent_mode = mode in {"percent", "percentage", "fraction", "relative"}
    direct_mode = mode in {"direct", "data", "axis", "ps"}

    x_percent = _first_config_value(inset_cfg, ("xlim_percent", "x_range_percent", "x_percent", "x_fraction"))
    y_percent = _first_config_value(inset_cfg, ("ylim_percent", "y_range_percent", "y_percent", "y_fraction"))
    x_direct = _first_config_value(inset_cfg, ("xlim", "x_range"))
    y_direct = _first_config_value(inset_cfg, ("ylim", "y_range"))

    def fractional_limits(axis, fractions, scale=None):
        return _axis_range_from_fraction(
            axis.get_view_interval(),
            fractions,
            scale or axis.get_scale(),
        )

    xscale = inset_cfg.get("xscale", parent_ax.get_xscale())
    yscale = inset_cfg.get("yscale", parent_ax.get_yscale())

    if percent_mode:
        xlim = fractional_limits(
            parent_ax.xaxis,
            _fraction_pair(x_percent if x_percent is not None else x_direct, "inset x range"),
            xscale,
        )
        ylim = fractional_limits(
            parent_ax.yaxis,
            _fraction_pair(y_percent if y_percent is not None else y_direct, "inset y range"),
            yscale,
        )
    elif direct_mode:
        xlim = (
            _value_pair(x_direct, "inset x range")
            if x_direct is not None
            else fractional_limits(parent_ax.xaxis, _fraction_pair(x_percent, "inset x range"), xscale)
        )
        ylim = (
            _value_pair(y_direct, "inset y range")
            if y_direct is not None
            else fractional_limits(parent_ax.yaxis, _fraction_pair(y_percent, "inset y range"), yscale)
        )
    else:
        xlim = (
            _value_pair(x_direct, "inset x range")
            if x_direct is not None
            else fractional_limits(parent_ax.xaxis, _fraction_pair(x_percent, "inset x range"), xscale)
        )
        ylim = (
            _value_pair(y_direct, "inset y range")
            if y_direct is not None
            else fractional_limits(parent_ax.yaxis, _fraction_pair(y_percent, "inset y range"), yscale)
        )
    return xlim, ylim


def _copy_lines_to_inset(parent_ax, inset_ax):
    for line in parent_ax.get_lines():
        inset_ax.plot(
            line.get_xdata(),
            line.get_ydata(),
            color=line.get_color(),
            linestyle=line.get_linestyle(),
            linewidth=line.get_linewidth(),
            marker=line.get_marker(),
            markersize=line.get_markersize(),
            markerfacecolor=line.get_markerfacecolor(),
            markeredgecolor=line.get_markeredgecolor(),
            alpha=line.get_alpha(),
            zorder=line.get_zorder(),
        )

    # Rate-slope reference values are drawn as collections (hlines and an
    # optional uncertainty band), so reproduce those along with ordinary
    # Line2D rate curves.
    for collection in parent_ax.collections:
        if isinstance(collection, LineCollection):
            inset_ax.add_collection(
                LineCollection(
                    collection.get_segments(),
                    colors=collection.get_colors(),
                    linewidths=collection.get_linewidths(),
                    linestyles=collection.get_linestyles(),
                    alpha=collection.get_alpha(),
                    zorder=collection.get_zorder(),
                )
            )
        elif isinstance(collection, PolyCollection):
            inset_ax.add_collection(
                PolyCollection(
                    [path.vertices for path in collection.get_paths()],
                    facecolors=collection.get_facecolors(),
                    edgecolors=collection.get_edgecolors(),
                    linewidths=collection.get_linewidths(),
                    linestyles=collection.get_linestyles(),
                    hatch=collection.get_hatch(),
                    alpha=collection.get_alpha(),
                    zorder=collection.get_zorder(),
                )
            )


class _InsetScalarFormatter(ticker.ScalarFormatter):
    """Scientific formatter with predictable precision for compact insets."""

    def __init__(self, precision=3):
        super().__init__(useMathText=True)
        self.precision = int(precision)
        self.set_scientific(True)
        self.set_powerlimits((0, 0))
        self.set_useOffset(False)

    def _set_format(self):
        self.format = rf"$\mathdefault{{%1.{self.precision}f}}$"


def _configure_inset_ticks(inset_ax, inset_cfg):
    """Keep narrow log insets readable with a bounded set of major ticks."""
    for axis_name in ("x", "y"):
        axis = getattr(inset_ax, f"{axis_name}axis")
        scale = getattr(inset_ax, f"get_{axis_name}scale")()
        ticks = _first_config_value(inset_cfg, (f"{axis_name}ticks", f"{axis_name}_ticks"))
        if ticks is None and scale == "log":
            ticks = 3
        if ticks is None:
            continue

        if isinstance(ticks, int):
            if ticks < 2:
                raise ValueError(f"inset {axis_name}ticks must be at least 2.")
            lower, upper = axis.get_view_interval()
            if scale == "log":
                values = np.geomspace(lower, upper, ticks)
            else:
                values = np.linspace(lower, upper, ticks)
        elif isinstance(ticks, (list, tuple, np.ndarray)):
            values = np.asarray(ticks, dtype=float)
            if values.ndim != 1 or len(values) == 0 or not np.all(np.isfinite(values)):
                raise ValueError(f"inset {axis_name}ticks must contain finite values.")
        else:
            raise ValueError(f"inset {axis_name}ticks must be an integer or a list of values.")

        axis.set_major_locator(ticker.FixedLocator(values))
        labels = _first_config_value(
            inset_cfg,
            (f"{axis_name}ticklabels", f"{axis_name}_ticklabels"),
        )
        if labels is not None:
            if not isinstance(labels, (list, tuple)) or len(labels) != len(values):
                raise ValueError(f"inset {axis_name}ticklabels must match {axis_name}ticks.")
            axis.set_major_formatter(ticker.FixedFormatter(labels))
        elif scale == "log":
            precision = int(inset_cfg.get(f"{axis_name}tick_precision", 3))
            if precision < 0:
                raise ValueError(f"inset {axis_name}tick_precision cannot be negative.")
            axis.set_major_formatter(_InsetScalarFormatter(precision=precision))
            if axis_name == "y":
                lower, upper = axis.get_view_interval()
                exponent = int(np.floor(np.log10(np.sqrt(lower * upper))))
                axis.offsetText.set_visible(False)
                inset_ax.text(
                    0.96,
                    0.96,
                    rf"$\times10^{{{exponent}}}$",
                    transform=inset_ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=inset_cfg.get(
                        "tick_labelsize",
                        max(1, plt.rcParams["font.size"] - 2),
                    ),
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4, "alpha": 0.8},
                    zorder=20,
                )
            else:
                axis.offsetText.set_ha("right")
                axis.offsetText.set_x(1.0)
        axis.set_minor_locator(ticker.NullLocator())


def _add_curve_inset(parent_ax, cfg, key="inset"):
    inset_cfg = _normalize_inset_config(cfg, key=key)
    if inset_cfg is None:
        return None
    inset_ax = parent_ax.inset_axes(inset_cfg["bounds"])
    _copy_lines_to_inset(parent_ax, inset_ax)
    inset_ax.set_xscale(inset_cfg.get("xscale", parent_ax.get_xscale()))
    inset_ax.set_yscale(inset_cfg.get("yscale", parent_ax.get_yscale()))
    xlim, ylim = _inset_limits(parent_ax, inset_cfg)
    inset_ax.set_xlim(xlim)
    inset_ax.set_ylim(ylim)
    _configure_inset_ticks(inset_ax, inset_cfg)
    tick_labelsize = inset_cfg.get(
        "tick_labelsize",
        plot_fontsize(cfg, "inset_tick_labelsize", max(1, plt.rcParams["font.size"] - 2)),
    )
    inset_ax.tick_params(labelsize=tick_labelsize, width=plt.rcParams.get("axes.linewidth", 0.8))
    inset_ax.set_xlabel("")
    inset_ax.set_ylabel("")
    if inset_cfg.get("mark", inset_cfg.get("indicate_zoom", True)):
        parent_ax.indicate_inset_zoom(
            inset_ax,
            edgecolor=inset_cfg.get("mark_color", "0.35"),
            linewidth=inset_cfg.get("mark_linewidth", 0.8),
        )
    return inset_ax


def _curve_variance(data, curve_cfg, y_col):
    var_col = curve_cfg.get("var_col") or _VAR_COL_BY_Y_COL.get(y_col)
    if var_col and var_col in data.columns:
        return data[var_col].to_numpy(dtype=float), var_col
    return None, None


def _safe_stem(*parts):
    text = "_".join(str(part) for part in parts if part is not None and str(part) != "")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_") or "curve"


def _fit_curve_record(
    data,
    x_col,
    y_col,
    cfg,
    curve_cfg,
    source_type,
    source_path,
    label,
    tau_divisor=1.0,
    cluster_index=None,
    color=None,
    linestyle="-",
    linewidth=None,
    zorder=None,
):
    t = _scaled_tau(data, x_col, tau_divisor)
    y = data[y_col].to_numpy(dtype=float)
    variance, var_col = _curve_variance(data, curve_cfg, y_col)
    if variance is not None and tau_divisor != 1.0:
        # y variance is unchanged by x scaling; no adjustment is needed.
        variance = np.asarray(variance, dtype=float)
    result = trend_filter_curve(t, y, variance=variance, config=_curve_trend_filter_cfg(cfg, curve_cfg))
    signed_derivative = result.derivative / tau_divisor
    derivative_std = result.derivative_std / tau_divisor

    record = {
        "source_type": source_type,
        "cluster_index": cluster_index,
        "label": label,
        "source_path": source_path,
        "y_col": y_col,
        "var_col": var_col,
        "t": result.x,
        "raw_y": result.y,
        "fit_y": result.fitted,
        "rate_x": result.x_mid,
        "rate": np.abs(signed_derivative),
        "signed_derivative": signed_derivative,
        "derivative_std": derivative_std,
        "x_left": result.x_left,
        "x_right": result.x_right,
        "fit_result": result,
        "best_lambda": result.best_lambda,
        "uncertainty_mode": cfg.get("trend_filter", {}).get("uncertainty_mode", "reference"),
        "color": color,
        "linestyle": linestyle,
        "linewidth": plot_linewidth(curve_cfg, default=plot_linewidth(cfg)) if linewidth is None else linewidth,
        "zorder": zorder,
    }
    return record


def _save_trend_filter_outputs(record, cfg):
    trend_cfg = cfg.get("trend_filter", {})
    if not trend_cfg.get("save_fit_outputs", True):
        return []

    output_dir = cfg.get("output_dir") or "."
    stem = _safe_stem(record["source_type"], record["cluster_index"], record["label"], record["y_col"])
    base_dir = os.path.join(output_dir, "trend_filter")
    os.makedirs(base_dir, exist_ok=True)
    result: TrendFilterResult = record["fit_result"]

    fitted_path = os.path.join(base_dir, f"{stem}_fitted.csv")
    derivative_path = os.path.join(base_dir, f"{stem}_derivative.csv")
    lambda_path = os.path.join(base_dir, f"{stem}_lambda_scan.csv")

    pd.DataFrame(
        {
            "x": result.x,
            "y": result.y,
            "fitted": result.fitted,
            "residual": result.residuals,
        }
    ).to_csv(fitted_path, index=False)
    pd.DataFrame(
        {
            "x_mid": result.x_mid,
            "x_left": result.x_left,
            "x_right": result.x_right,
            "derivative": record["signed_derivative"],
            "abs_derivative": record["rate"],
            "derivative_std": record["derivative_std"],
        }
    ).to_csv(derivative_path, index=False)
    result.lambda_summary.to_csv(lambda_path, index=False)
    return [fitted_path, derivative_path, lambda_path]


def _first_config_value(cfg, keys, default=None):
    for key in keys:
        if key in cfg and cfg[key] is not None:
            return cfg[key]
    return default


def _as_finite_float(value, name):
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return value


def _select_fit_results_row(fit_results, hline_cfg):
    if fit_results.empty:
        raise ValueError("Reference fit-results file is empty.")

    method_col = hline_cfg.get("method_col")
    if method_col is not None:
        fit_results = fit_results[fit_results["method_col"] == method_col]
        if fit_results.empty:
            raise ValueError(f"No fit-results row found for method_col={method_col!r}.")

    sort_col = hline_cfg.get("fit_results_sort_col")
    if sort_col:
        if sort_col not in fit_results.columns:
            raise ValueError(f"fit_results_sort_col={sort_col!r} is not in the fit-results file.")
        ascending = bool(hline_cfg.get("fit_results_sort_ascending", True))
        fit_results = fit_results.sort_values(sort_col, ascending=ascending)

    return fit_results.iloc[-1]


def _reference_line_from_config(hline_cfg):
    fit_results_path = _first_config_value(
        hline_cfg,
        ("fit_results_path", "fit_results_file", "fit_results", "path"),
    )
    n_std = _as_finite_float(hline_cfg.get("n_std", 3), "n_std")

    if fit_results_path:
        fit_results = pd.read_csv(fit_results_path)
        row = _select_fit_results_row(fit_results, hline_cfg)
        value_col = hline_cfg.get("value_col", "slope_ps_inv")
        std_col = hline_cfg.get("std_col", "bootstrap_std_slope_ps_inv")
        if value_col not in row.index:
            raise ValueError(f"Reference fit-results file is missing {value_col!r}.")

        value = _as_finite_float(row[value_col], value_col)
        if hline_cfg.get("absolute", True):
            value = abs(value)
        std = None
        if std_col in row.index and pd.notna(row[std_col]):
            std = abs(_as_finite_float(row[std_col], std_col))

        return _scale_reference_line(
            {
                "value": value,
                "std": std,
                "n_std": n_std,
                "source_path": fit_results_path,
                "source_type": "fit_results",
            },
            hline_cfg,
        )

    value = _as_finite_float(hline_cfg["y"], "hline.y")
    if hline_cfg.get("absolute", True):
        value = abs(value)
    std = hline_cfg.get("std")
    if std is not None:
        std = abs(_as_finite_float(std, "hline.std"))

    return _scale_reference_line(
        {
            "value": value,
            "std": std,
            "n_std": n_std,
            "source_path": None,
            "source_type": "config",
        },
        hline_cfg,
    )


def _scale_reference_line(ref, hline_cfg):
    tau_divisor = _normalize_tau_divisor(hline_cfg.get("_tau_divisor", hline_cfg.get("tau_divisor", 1.0)))
    ref = dict(ref)
    ref["scaled_by_tau_divisor"] = False
    ref["tau_divisor"] = tau_divisor
    if not _hline_scales_by_tau_divisor(hline_cfg) or tau_divisor == 1.0:
        return ref

    ref["value"] /= tau_divisor
    if ref["std"] is not None:
        ref["std"] /= tau_divisor
    ref["scaled_by_tau_divisor"] = True
    return ref


def _plot_reference_line(ax, hline_cfg, x_min, x_max, cfg=None):
    ref = _reference_line_from_config(hline_cfg)
    y = ref["value"]
    std = ref["std"]
    n_std = ref["n_std"]
    color = hline_cfg.get("color", "lightgrey")
    label = hline_cfg.get("label", "Reference")

    if std is not None:
        error = n_std * std
        lower = y - error
        upper = y + error
        if upper <= 0:
            raise ValueError("Reference error band is non-positive and cannot be shown on a log scale.")
        lower = max(lower, np.finfo(float).tiny)
        fill_alpha = hline_cfg.get("alpha", 0.2)
        ax.fill_between(
            [x_min, x_max],
            [lower, lower],
            [upper, upper],
            facecolor=to_rgba(color, fill_alpha),
            edgecolor=to_rgba(color, 1.0),
            hatch=hline_cfg.get("hatch"),
            linewidth=0,
            label=hline_cfg.get("error_label", rf"{label} $\pm{{{n_std:g}}}\sigma$"),
            zorder=hline_cfg.get("zorder", -11),
        )

    ax.hlines(
        y,
        x_min,
        x_max,
        lw=hline_cfg.get("lw") or plot_linewidth(cfg),
        color=color,
        label=label,
        zorder=hline_cfg.get("zorder", -10),
    )
    return ref


def _first_sequence_value(values, default):
    try:
        return values[0] if len(values) else default
    except TypeError:
        return default


def _legend_proxy_handle(handle):
    if isinstance(handle, Line2D):
        return Line2D(
            [],
            [],
            color=handle.get_color(),
            linestyle=handle.get_linestyle(),
            linewidth=handle.get_linewidth(),
            marker=handle.get_marker(),
            markersize=handle.get_markersize(),
        )

    if isinstance(handle, LineCollection):
        color = _first_sequence_value(handle.get_colors(), "k")
        linewidth = _first_sequence_value(handle.get_linewidths(), 1.0)
        return Line2D([], [], color=color, linewidth=linewidth)

    if isinstance(handle, PolyCollection):
        facecolor = _first_sequence_value(handle.get_facecolors(), "none")
        edgecolor = _first_sequence_value(handle.get_edgecolors(), "none")
        return Patch(
            facecolor=facecolor,
            edgecolor=edgecolor,
            hatch=handle.get_hatch(),
            alpha=handle.get_alpha(),
            linewidth=0,
        )

    if hasattr(handle, "get_color"):
        return Line2D([], [], color=handle.get_color())

    return Patch()


def _legend_handlelength_kwargs(leg_cfg):
    fraction = leg_cfg.get("handlelength_fraction", 1.0 / 3.0)
    if fraction is None:
        return {}
    fraction = float(fraction)
    if fraction <= 0:
        raise ValueError("legend.handlelength_fraction must be positive")
    return {"handlelength": plt.rcParams["legend.handlelength"] * fraction}


def _save_legend_figure(ax, cfg, output_path):
    leg_cfg = cfg["legend"]
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return None
    handles = [_legend_proxy_handle(handle) for handle in handles]

    legend_path = _resolve_output_path(
        cfg,
        leg_cfg.get("output_path") or _output_path_with_suffix(output_path, "legend"),
    )
    handle_kwargs = _legend_handlelength_kwargs(leg_cfg)
    save_standalone_legend(
        handles,
        labels,
        legend_path,
        cfg,
        legend_config=leg_cfg,
        handlelength=handle_kwargs.get("handlelength"),
    )
    return legend_path


def _normalize_reference_config(ref_cfg, strip=None, config=None):
    """Return a reference config using the same keys as ``reference``."""
    if not ref_cfg:
        return None

    normalized = dict(ref_cfg)
    if "path" not in normalized and "data_path" in normalized:
        normalized["path"] = normalized["data_path"]

    if "label" not in normalized and normalized.get("cvs_path") and normalized.get("cvs_col") and strip is not None:
        cvs = pd.read_csv(normalized["cvs_path"])[normalized["cvs_col"]].values
        normalized["label"] = make_label(cvs, strip, config=config)

    return normalized


def plot_reference(
    axs,
    ref_cfg,
    x_col,
    smooth_cfg,
    tau_divisor=1.0,
    summary_rows=None,
    curve_records=None,
    source_type="reference",
):
    if not ref_cfg:
        return None

    ref_cfg = _normalize_reference_config(ref_cfg, config=smooth_cfg)
    if not ref_cfg.get("path"):
        return None
    ref = pd.read_csv(ref_cfg["path"])
    plot_kw = {
        "label": ref_cfg["label"],
        "color": ref_cfg.get("color", "k"),
        "linestyle": ref_cfg.get("linestyle", ":"),
        "linewidth": ref_cfg.get("linewidth") or plot_linewidth(smooth_cfg),
        "zorder": ref_cfg.get("zorder", 100),
    }
    fit_cfg = smooth_cfg if "trend_filter" in smooth_cfg else {"trend_filter": smooth_cfg}
    record = _fit_curve_record(
        ref,
        x_col,
        ref_cfg["y_col"],
        fit_cfg,
        ref_cfg,
        source_type=source_type,
        source_path=ref_cfg["path"],
        label=ref_cfg["label"],
        tau_divisor=tau_divisor,
        color=plot_kw["color"],
        linestyle=plot_kw["linestyle"],
        linewidth=plot_kw["linewidth"],
        zorder=plot_kw["zorder"],
    )
    if fit_cfg.get("trend_filter", {}).get("plot_raw", True):
        raw_kw = dict(plot_kw)
        raw_kw["label"] = None
        raw_kw["alpha"] = ref_cfg.get("raw_alpha", 0.25)
        raw_kw["linewidth"] = plot_kw["linewidth"]
        axs[0].plot(record["t"], record["raw_y"], **raw_kw)
    axs[0].plot(record["t"], record["fit_y"], **plot_kw)
    axs[1].plot(record["rate_x"], record["rate"], **plot_kw)
    if summary_rows is not None:
        summary_rows.append(
            _rate_summary_row(
                source_type,
                ref_cfg["path"],
                ref_cfg["y_col"],
                ref_cfg["label"],
                record["rate_x"],
                record["rate"],
            )
        )
    if curve_records is not None:
        curve_records.append(record)
    return record["t"]


def plot_clusters(
    axs,
    cfg,
    x_col,
    smooth_cfg,
    tau_divisor=1.0,
    summary_rows=None,
    curve_records=None,
):
    cl_cfg = cfg["clusters"]
    if not cl_cfg.get("data_path_template") or not cl_cfg.get("cvs_path_template"):
        return None
    strip = cl_cfg["cv_strip_prefixes"]
    y_col = cl_cfg["y_col"]
    start, end = cl_cfg["range"]
    skip = set(cl_cfg.get("skip", []))
    colors_and_styles = _style_cycle(end - start + 1)
    last_t = None

    for cluster_index in range(start, end + 1):
        if cluster_index in skip:
            continue

        data = pd.read_csv(cl_cfg["data_path_template"].format(i=cluster_index))
        cvs = pd.read_csv(cl_cfg["cvs_path_template"].format(i=cluster_index))[cl_cfg["cvs_col"]].values
        label = _cluster_label(cvs, strip, cluster_index, config=cfg)

        color, linestyle = colors_and_styles[cluster_index - start]
        record = _fit_curve_record(
            data,
            x_col,
            y_col,
            cfg,
            cl_cfg,
            source_type="cluster",
            source_path=cl_cfg["data_path_template"].format(i=cluster_index),
            label=label,
            tau_divisor=tau_divisor,
            cluster_index=cluster_index,
            color=color,
            linestyle=linestyle,
            linewidth=plot_linewidth(cl_cfg, default=plot_linewidth(cfg)),
        )
        last_t = record["t"]

        if cfg.get("trend_filter", {}).get("plot_raw", True):
            axs[0].plot(record["t"], record["raw_y"], color=color, linestyle=linestyle, lw=record["linewidth"], alpha=0.25)
        axs[0].plot(record["t"], record["fit_y"], label=label, color=color, linestyle=linestyle, lw=record["linewidth"])
        axs[1].plot(record["rate_x"], record["rate"], label=label, color=color, linestyle=linestyle, lw=record["linewidth"])
        if summary_rows is not None:
            summary_rows.append(
                _rate_summary_row(
                    "cluster",
                    cl_cfg["data_path_template"].format(i=cluster_index),
                    y_col,
                    label,
                    record["rate_x"],
                    record["rate"],
                    cluster_index=cluster_index,
                )
            )
        if curve_records is not None:
            curve_records.append(record)

    return last_t


def plot_additional_curves(
    axs,
    cfg,
    x_col,
    tau_divisor=1.0,
    summary_rows=None,
    curve_records=None,
):
    """Plot explicitly configured curves that do not share a path template."""
    curves = cfg.get("additional_curves") or []
    if not isinstance(curves, list):
        raise ValueError("additional_curves must be a list of curve configurations.")
    if not curves:
        return None

    cluster_cfg = cfg.get("clusters", {})
    strip = cluster_cfg.get("cv_strip_prefixes", [])
    start, end = cluster_cfg.get("range", [1, 0])
    style_offset = max(0, int(end) - int(start) + 1)
    styles = _style_cycle(style_offset + len(curves))[style_offset:]
    last_t = None

    for index, raw_curve_cfg in enumerate(curves, start=1):
        if not isinstance(raw_curve_cfg, dict):
            raise ValueError("Each additional_curves entry must be a mapping.")
        raw_curve_cfg = dict(raw_curve_cfg)
        if raw_curve_cfg.get("cvs_path") and not raw_curve_cfg.get("cvs_col"):
            raw_curve_cfg["cvs_col"] = "selected_cv"
        curve_cfg = _normalize_reference_config(raw_curve_cfg, strip=strip, config=cfg)
        source_path = curve_cfg.get("path")
        if not source_path:
            raise ValueError(f"additional_curves[{index - 1}].path is required.")
        y_col = curve_cfg.get("y_col", cluster_cfg.get("y_col", "C_q"))
        label = curve_cfg.get("label") or os.path.splitext(os.path.basename(source_path))[0]
        data = pd.read_csv(source_path)
        if x_col not in data.columns:
            raise ValueError(f"{source_path} is missing x column '{x_col}'.")
        if y_col not in data.columns:
            raise ValueError(f"{source_path} is missing y column '{y_col}'.")

        default_color, default_linestyle = styles[index - 1]
        color = curve_cfg.get("color", default_color)
        linestyle = curve_cfg.get("linestyle", default_linestyle)
        linewidth = float(curve_cfg.get("linewidth") or plot_linewidth(cfg))
        record = _fit_curve_record(
            data,
            x_col,
            y_col,
            cfg,
            curve_cfg,
            source_type="additional",
            source_path=source_path,
            label=label,
            tau_divisor=tau_divisor,
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            zorder=curve_cfg.get("zorder"),
        )
        record["include_in_convergence"] = bool(curve_cfg.get("include_in_convergence", False))
        last_t = record["t"]

        plot_kw = {
            "color": color,
            "linestyle": linestyle,
            "lw": linewidth,
        }
        if record.get("zorder") is not None:
            plot_kw["zorder"] = record["zorder"]
        if cfg.get("trend_filter", {}).get("plot_raw", True):
            axs[0].plot(
                record["t"],
                record["raw_y"],
                alpha=curve_cfg.get("raw_alpha", 0.25),
                **plot_kw,
            )
        axs[0].plot(record["t"], record["fit_y"], label=label, **plot_kw)
        axs[1].plot(record["rate_x"], record["rate"], label=label, **plot_kw)

        if summary_rows is not None:
            summary_rows.append(
                _rate_summary_row(
                    "additional",
                    source_path,
                    y_col,
                    label,
                    record["rate_x"],
                    record["rate"],
                )
            )
        if curve_records is not None:
            curve_records.append(record)

    return last_t


def plot_second_reference(
    axs,
    ref2_cfg,
    x_col,
    smooth_cfg,
    strip,
    tau_divisor=1.0,
    summary_rows=None,
    curve_records=None,
):
    if not ref2_cfg:
        return None

    return plot_reference(
        axs,
        _normalize_reference_config(ref2_cfg, strip=strip, config=smooth_cfg),
        x_col,
        smooth_cfg,
        tau_divisor,
        summary_rows=summary_rows,
        curve_records=curve_records,
        source_type="reference2",
    )


def _plot_second_derivatives(curve_records, cfg):
    conv_cfg = cfg.get("convergence", {})
    threshold = float(conv_cfg.get("threshold", 1e-7))
    second_deriv_floor = conv_cfg.get("second_deriv_floor")
    if second_deriv_floor is not None:
        second_deriv_floor = _as_finite_float(second_deriv_floor, "convergence.second_deriv_floor")
        if second_deriv_floor <= 0:
            raise ValueError("convergence.second_deriv_floor must be positive.")
    figsize = _normalize_figsize(cfg.get("figsize", [7, 2.8]))
    fig, ax = _rate_subplots(cfg, figsize)

    for record in curve_records:
        second_deriv = np.asarray(record["second_deriv"], dtype=float)
        if second_deriv_floor is not None:
            second_deriv = np.where(
                np.isfinite(second_deriv),
                np.maximum(second_deriv, second_deriv_floor),
                second_deriv,
            )
        plot_kw = {
            "label": record["label"],
            "color": record["color"],
            "linestyle": record["linestyle"],
            "lw": record["linewidth"],
        }
        if record.get("zorder") is not None:
            plot_kw["zorder"] = record["zorder"]
        ax.plot(record["t"], second_deriv, **plot_kw)

    ax.axhline(threshold, color="lightgray", lw=plot_linewidth(cfg, "guide_linewidth", 1.5), zorder=-1)
    annotation_fontsize = max(
        1,
        plt.rcParams["font.size"] + conv_cfg.get("annotation_fontsize_delta", -2),
    )
    ax.text(
        0.9,
        threshold,
        "convergence",
        color="k",
        fontsize=annotation_fontsize,
        ha="right",
        va="bottom",
        transform=ax.get_yaxis_transform(),
    )
    ax.set_yscale("log")
    ax.set_xlabel(cfg["x_label"])
    ax.set_ylabel(r"$|\ddot{C}[q;\tau]/p_A|$")
    if cfg.get("xlim"):
        ax.set_xlim(cfg["xlim"])
    if conv_cfg.get("second_deriv_ylim"):
        ax.set_ylim(conv_cfg["second_deriv_ylim"])
    leg_cfg = cfg["legend"]
    if leg_cfg.get("enabled", True) and not leg_cfg.get("save_separate", False):
        ax.legend(
            fancybox=False,
            fontsize=leg_cfg["fontsize"],
            ncols=leg_cfg["ncols"],
            columnspacing=leg_cfg["columnspacing"],
            loc=leg_cfg["loc"],
            **_legend_handlelength_kwargs(leg_cfg),
        )

    path = _second_deriv_output_path(cfg)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    save_figure(fig, path, cfg)
    plt.close(fig)
    return path


def _reference_interval(hline_cfg):
    if not hline_cfg or not hline_cfg.get("enabled", True):
        return None

    ref = _reference_line_from_config(hline_cfg)
    std = ref["std"] if ref["std"] is not None else 0.0
    error = ref["n_std"] * std
    ref["lower"] = ref["value"] - error
    ref["upper"] = ref["value"] + error
    return ref


def _convergence_rows(curve_records, cfg, ref_interval):
    conv_cfg = cfg.get("convergence", {})
    trend_cfg = cfg.get("trend_filter", {})
    n_std = _n_std(cfg)
    min_sustained_points = int(trend_cfg.get("min_sustained_points", 1))
    min_sustained_duration = float(trend_cfg.get("min_sustained_duration", 0.0))
    ignore_initial_match = bool(trend_cfg.get("ignore_initial_match", False))
    include_references = bool(conv_cfg.get("include_references", False))
    reference_mode = str(trend_cfg.get("reference_mode", "curve")).lower()
    reference = None if reference_mode == "hline" else _primary_reference_record(curve_records)
    rows = []

    if reference is None and ref_interval is None:
        return pd.DataFrame(rows)

    for record in curve_records:
        is_cluster = record["source_type"] == "cluster"
        is_reference = record["source_type"] in {"reference", "reference2"}
        include_additional = bool(record.get("include_in_convergence", False))
        if not is_cluster and not (is_reference and include_references) and not include_additional:
            continue

        comparison = _derivative_comparison(record, reference, ref_interval, n_std)
        finite = comparison["finite"]
        match = comparison["match"]
        runs = _matching_runs(
            record,
            match,
            comparison["abs_diff"],
            finite=finite,
            ignore_initial_match=ignore_initial_match,
        )
        best_run = runs[0] if runs else None
        total_duration = _finite_interval_duration(record, finite)
        sustained_duration = best_run["duration"] if best_run else 0.0
        ranking_score = sustained_duration / total_duration if total_duration > 0 else 0.0
        converged = (
            best_run is not None
            and best_run["n_points"] >= min_sustained_points
            and best_run["duration"] >= min_sustained_duration
        )

        row = {
            "source_type": record["source_type"],
            "cluster_index": record["cluster_index"],
            "label": record["label"],
            "source_path": record["source_path"],
            "y_col": record["y_col"],
            "converged": converged,
            "convergence_time": np.nan,
            "convergence_index": np.nan,
            "best_match_start": np.nan,
            "best_match_end": np.nan,
            "ranking_score": ranking_score,
            "sustained_match_duration": sustained_duration,
            "sustained_match_points": best_run["n_points"] if best_run else 0,
            "matching_fraction": _safe_fraction(np.sum(match & finite), np.sum(finite)),
            "mean_abs_derivative_mismatch": _safe_mean(comparison["abs_diff"][finite]),
            "mean_derivative_threshold": _safe_mean(comparison["threshold"][finite]),
            "n_std": n_std,
            "min_sustained_duration": min_sustained_duration,
            "ignore_initial_match": ignore_initial_match,
            "uncertainty_mode": cfg.get("trend_filter", {}).get("uncertainty_mode", "reference"),
            "reference_mode": reference_mode,
            "reference_label": reference["label"] if reference is not None else ref_interval.get("label", "horizontal_reference"),
            "reference_rate": np.nan,
            "reference_std": np.nan,
            "reference_n_std": np.nan,
            "reference_ci_lower": np.nan,
            "reference_ci_upper": np.nan,
        }

        if ref_interval is not None:
            row.update(
                {
                    "reference_rate": ref_interval["value"],
                    "reference_std": ref_interval["std"],
                    "reference_n_std": ref_interval["n_std"],
                    "reference_ci_lower": ref_interval["lower"],
                    "reference_ci_upper": ref_interval["upper"],
                }
            )

        if best_run is not None:
            row.update(
                {
                    "best_match_start": best_run["x_start"],
                    "best_match_end": best_run["x_end"],
                    "mean_matching_mismatch": best_run["mean_abs_mismatch"],
                }
            )
            # A transient match is a diagnostic, not a convergence event.
            if converged:
                row["convergence_time"] = best_run["x_start"]
                row["convergence_index"] = best_run["start_index"]

        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Ranking score is the fraction of the candidate's valid x-interval covered
    # by its longest sustained derivative-matching region.  Ties keep the old
    # convergence spirit: earlier onset wins, then smaller derivative mismatch.
    df = df.sort_values(
        ["converged", "ranking_score", "best_match_start", "mean_abs_derivative_mismatch", "label"],
        ascending=[False, False, True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    return df


def _cluster_index_token(value):
    if pd.isna(value):
        raise ValueError("A converged cluster is missing its cluster_index.")
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.notna(numeric) and float(numeric).is_integer():
        return str(int(numeric))
    return str(value)


def _save_converged_cvs(convergence_df, cfg):
    """Write the ordered union of converged-cluster CVs for downstream training."""
    output_path = _converged_cvs_output_path(cfg)
    cluster_cfg = cfg.get("clusters", {})
    template = cluster_cfg.get("cvs_path_template")
    cvs_col = cluster_cfg.get("cvs_col", "selected_cv")

    converged = convergence_df.copy()
    required_columns = {"source_type", "cluster_index", "converged"}
    if not converged.empty and required_columns.issubset(converged.columns):
        converged = converged[converged["source_type"] == "cluster"]
        converged = converged[converged["converged"].map(lambda value: _config_bool(value))]
        if "rank" in converged.columns:
            converged = converged.sort_values("rank", kind="mergesort")
    else:
        converged = pd.DataFrame(columns=list(required_columns))

    selected_cvs = []
    selected_clusters = []
    seen = set()
    for _, row in converged.iterrows():
        cluster_token = _cluster_index_token(row["cluster_index"])
        if not template:
            raise ValueError(
                "clusters.cvs_path_template is required to save converged CVs."
            )
        cvs_path = template.format(i=cluster_token, cluster_index=cluster_token)
        cvs = pd.read_csv(cvs_path)
        if cvs_col not in cvs.columns:
            raise ValueError(f"{cvs_path} is missing CV column '{cvs_col}'.")
        selected_clusters.append(cluster_token)
        for cv in cvs[cvs_col].dropna().astype(str):
            if cv not in seen:
                selected_cvs.append(cv)
                seen.add(cv)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    pd.DataFrame({"selected_cv": selected_cvs}).to_csv(output_path, index=False)
    return {
        "path": output_path,
        "cvs": selected_cvs,
        "clusters": selected_clusters,
    }


def _primary_reference_record(curve_records):
    for source_type in ("reference", "reference2"):
        for record in curve_records:
            if record["source_type"] == source_type:
                return record
    return None


def _derivative_comparison(record, reference, ref_interval, n_std):
    candidate = np.asarray(record["signed_derivative"], dtype=float)
    candidate_std = np.asarray(record["derivative_std"], dtype=float)
    finite = np.isfinite(candidate) & np.isfinite(candidate_std)

    if reference is not None:
        x = np.asarray(record["rate_x"], dtype=float)
        ref_x = np.asarray(reference["rate_x"], dtype=float)
        ref_deriv = np.asarray(reference["signed_derivative"], dtype=float)
        ref_std = np.asarray(reference["derivative_std"], dtype=float)
        ref_valid = np.isfinite(ref_x) & np.isfinite(ref_deriv) & np.isfinite(ref_std)
        if not np.any(ref_valid):
            aligned_ref = np.full_like(candidate, np.nan)
            threshold = np.full_like(candidate, np.nan)
            finite = np.zeros_like(candidate, dtype=bool)
            diff = candidate - aligned_ref
            return {
                "reference_derivative": aligned_ref,
                "threshold": threshold,
                "diff": diff,
                "abs_diff": np.abs(diff),
                "finite": finite,
                "match": finite,
            }
        common = finite & (x >= np.min(ref_x[ref_valid])) & (x <= np.max(ref_x[ref_valid]))
        aligned_ref = np.full_like(candidate, np.nan)
        aligned_ref_std = np.full_like(candidate_std, np.nan)
        aligned_ref[common] = np.interp(x[common], ref_x[ref_valid], ref_deriv[ref_valid])
        aligned_ref_std[common] = np.interp(x[common], ref_x[ref_valid], ref_std[ref_valid])
        uncertainty_mode = record.get("uncertainty_mode", "reference")
        if uncertainty_mode == "combined":
            threshold = n_std * np.sqrt(candidate_std**2 + aligned_ref_std**2)
        elif uncertainty_mode == "candidate":
            threshold = n_std * candidate_std
        else:
            threshold = n_std * aligned_ref_std
        finite = common & np.isfinite(aligned_ref) & np.isfinite(threshold)
    elif ref_interval is not None:
        aligned_ref = np.full_like(candidate, ref_interval["value"])
        candidate_for_diff = np.abs(candidate)
        ref_std = ref_interval["std"] if ref_interval["std"] is not None else 0.0
        uncertainty_mode = record.get("uncertainty_mode", "reference")
        if uncertainty_mode == "combined":
            threshold = n_std * np.sqrt(candidate_std**2 + ref_std**2)
        elif uncertainty_mode == "candidate":
            threshold = n_std * candidate_std
        else:
            threshold = np.full_like(candidate, n_std * ref_std)
    else:
        aligned_ref = np.full_like(candidate, np.nan)
        threshold = np.full_like(candidate, np.nan)
        finite = np.zeros_like(candidate, dtype=bool)

    threshold = np.where(np.isfinite(threshold) & (threshold > 0), threshold, np.finfo(float).eps)
    if ref_interval is not None and reference is None:
        diff = candidate_for_diff - aligned_ref
    else:
        diff = candidate - aligned_ref
    abs_diff = np.abs(diff)
    match = finite & (abs_diff <= threshold)
    return {
        "reference_derivative": aligned_ref,
        "threshold": threshold,
        "diff": diff,
        "abs_diff": abs_diff,
        "finite": finite,
        "match": match,
    }


def _matching_runs(record, match, abs_diff, finite=None, ignore_initial_match=False):
    runs = []
    indices = np.where(match)[0]
    if indices.size == 0:
        return runs

    first_valid_index = None
    if finite is not None and np.any(finite):
        first_valid_index = int(np.where(finite)[0][0])

    starts = [indices[0]]
    ends = []
    for prev, cur in zip(indices[:-1], indices[1:]):
        if cur != prev + 1:
            ends.append(prev)
            starts.append(cur)
    ends.append(indices[-1])

    x_left = np.asarray(record["x_left"], dtype=float)
    x_right = np.asarray(record["x_right"], dtype=float)
    for start, end in zip(starts, ends):
        if ignore_initial_match and first_valid_index is not None and start == first_valid_index:
            continue
        local = abs_diff[start : end + 1]
        runs.append(
            {
                "start_index": int(start),
                "end_index": int(end),
                "x_start": float(x_left[start]),
                "x_end": float(x_right[end]),
                "duration": float(x_right[end] - x_left[start]),
                "n_points": int(end - start + 1),
                "mean_abs_mismatch": _safe_mean(local),
            }
        )
    return sorted(runs, key=lambda row: (-row["duration"], row["x_start"], row["mean_abs_mismatch"]))


def _finite_interval_duration(record, finite):
    if not np.any(finite):
        return 0.0
    x_left = np.asarray(record["x_left"], dtype=float)
    x_right = np.asarray(record["x_right"], dtype=float)
    return float(np.sum(x_right[finite] - x_left[finite]))


def _safe_fraction(num, den):
    den = float(den)
    return float(num) / den if den > 0 else 0.0


def _safe_mean(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if values.size else np.nan


def _plot_convergence_summary(convergence_df, cfg):
    conv_cfg = cfg.get("convergence", {})
    figsize = conv_cfg.get("figsize") or cfg.get("figsize", [7, 2.8])
    figsize = _normalize_figsize(figsize)
    deterministic = plot_mode(cfg) != "flexible"
    publication = plot_mode(cfg) == "publication"
    aspect = conv_cfg.get("axes_aspect")
    if aspect is None:
        aspect = cfg.get("publication", {}).get("axes_aspect")
    if aspect is None and not publication:
        aspect = cfg.get("presentation", {}).get("axes_aspect")
    if aspect is None and publication:
        aspect = float(cfg.get("figsize", figsize)[0]) / float(cfg.get("figsize", figsize)[1])
    if deterministic:
        # The convergence export is a standalone counterpart to each normal
        # rate/slope panel. Use the same one-panel geometry and aspect policy;
        # candidate labels may only grow the outer canvas below.
        fig, axes = publication_subplots(
            cfg, nrows=1, ncols=1, figsize=figsize,
            axes_aspect=None if aspect is None else float(aspect), squeeze=False
        )
        ax = axes[0, 0]
    else:
        fig, ax = publication_subplots(cfg, figsize=figsize, axes_aspect=aspect)
    ylabel = conv_cfg.get("ylabel", "Convergence time (ps)")
    xtick_labelsize = conv_cfg.get("xtick_labelsize")
    xtick_rotation = conv_cfg.get("xtick_rotation")
    if xtick_rotation is None:
        xtick_rotation = 0 if deterministic else 45

    if convergence_df.empty:
        path = _convergence_plot_path(cfg)
        ax.set_xlabel("CV")
        ax.set_ylabel(ylabel)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        save_figure(fig, path, cfg)
        plt.close(fig)
        return path

    ordered = convergence_df[convergence_df["converged"]].copy()
    if ordered.empty:
        path = _convergence_plot_path(cfg)
        ax.set_xlabel("CV")
        ax.set_ylabel(ylabel)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        save_figure(fig, path, cfg)
        plt.close(fig)
        return path

    # Convergence tables normally already carry the rate-curve display label,
    # but applying the presentation override here also keeps standalone
    # convergence re-plots consistent with the current configuration.
    if "cluster_index" in ordered.columns:
        has_source_type = "source_type" in ordered.columns
        for row_index, row in ordered.iterrows():
            if has_source_type and row.get("source_type") != "cluster":
                continue
            cluster_index = row.get("cluster_index")
            if pd.isna(cluster_index):
                continue
            override = get_cluster_label_override(int(cluster_index), cfg)
            if override is not None:
                ordered.at[row_index, "label"] = override

    if "rank" in ordered.columns:
        ordered = ordered.sort_values(["rank"], kind="mergesort").reset_index(drop=True)
    else:
        ordered["_sort_time"] = ordered["convergence_time"].fillna(np.inf)
        ordered = ordered.sort_values(["_sort_time", "label"], kind="mergesort").reset_index(drop=True)
    x = np.arange(len(ordered))
    y = ordered["convergence_time"].to_numpy(dtype=float)
    ax.plot(x, y, marker="o", lw=plot_linewidth(cfg))

    ax.set_xticks(x)
    labels = [
        get_cv_labels(str(label).splitlines(), cfg, mode="physical_cv")
        for label in ordered["label"]
    ]
    tick_labels = ax.set_xticklabels(
        labels,
        rotation=xtick_rotation,
        ha=conv_cfg.get("xtick_ha", "center"),
        fontsize=xtick_labelsize or plot_fontsize(cfg, "xtick_labelsize", 9),
    )
    if xtick_rotation == 0 and "xtick_ha" not in conv_cfg:
        fit_publication_horizontal_tick_labels(fig, tick_labels)
    ax.set_xlabel("CV")
    ax.set_ylabel(ylabel)
    if conv_cfg.get("yticks") is not None:
        ax.set_yticks(conv_cfg["yticks"])
    if conv_cfg.get("ylim") is not None:
        ax.set_ylim(conv_cfg["ylim"])
    if deterministic:
        expand_publication_bottom_margin(fig, [*ax.get_xticklabels(), ax.xaxis.label])

    path = _convergence_plot_path(cfg)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    save_figure(fig, path, cfg)
    plt.close(fig)
    return path


def _plot_derivative_agreement(curve_records, cfg, ref_interval=None):
    trend_cfg = cfg.get("trend_filter", {})
    reference_mode = str(trend_cfg.get("reference_mode", "curve")).lower()
    reference = None if reference_mode == "hline" else _primary_reference_record(curve_records)
    if reference is None and ref_interval is None:
        return None

    n_std = _n_std(cfg)
    ignore_initial_match = bool(trend_cfg.get("ignore_initial_match", False))
    figsize = _normalize_figsize(cfg.get("figsize", [7, 2.8]))
    fig, ax = _rate_subplots(cfg, figsize)

    if reference is not None:
        ref_kw = {
            "label": f"{reference['label']} derivative",
            "color": reference["color"],
            "linestyle": reference["linestyle"],
            "lw": reference["linewidth"],
            "zorder": 100,
        }
        ax.plot(reference["rate_x"], reference["signed_derivative"], **ref_kw)
    elif ref_interval is not None:
        ax.axhline(ref_interval["value"], color="lightgray", lw=plot_linewidth(cfg, "guide_linewidth", 1.5), zorder=-1, label="reference rate")

    for record in curve_records:
        if record["source_type"] != "cluster" and not record.get("include_in_convergence", False):
            continue
        comparison = _derivative_comparison(record, reference, ref_interval, n_std)
        plot_kw = {
            "label": record["label"],
            "color": record["color"],
            "linestyle": record["linestyle"],
            "lw": record["linewidth"],
        }
        y = np.abs(record["signed_derivative"]) if reference_mode == "hline" else record["signed_derivative"]
        ax.plot(record["rate_x"], y, **plot_kw)
        for run in _matching_runs(
            record,
            comparison["match"],
            comparison["abs_diff"],
            finite=comparison["finite"],
            ignore_initial_match=ignore_initial_match,
        ):
            ax.axvspan(run["x_start"], run["x_end"], color=record["color"], alpha=0.08, linewidth=0)

    ax.axhline(0, color="lightgray", lw=plot_linewidth(cfg, "zero_linewidth", 1), zorder=-1)
    ax.set_xlabel(cfg["x_label"])
    ax.set_ylabel(cfg["y1_label"])
    if cfg.get("xlim"):
        ax.set_xlim(cfg["xlim"])
    leg_cfg = cfg["legend"]
    if leg_cfg.get("enabled", True) and not leg_cfg.get("save_separate", False):
        ax.legend(
            fancybox=False,
            fontsize=leg_cfg["fontsize"],
            ncols=leg_cfg["ncols"],
            columnspacing=leg_cfg["columnspacing"],
            loc=leg_cfg["loc"],
            **_legend_handlelength_kwargs(leg_cfg),
        )

    path = _derivative_agreement_plot_path(cfg)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    save_figure(fig, path, cfg)
    plt.close(fig)
    return path


def _deep_update(base, overrides):
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_update(merged[key], value)
        else:
            merged[key] = value
    return merged


def plot(cfg):
    set_plot_style(cfg)

    smooth_cfg = cfg["smoothing"]
    trend_cfg = trend_filter_config(cfg.get("trend_filter", {}))
    smoothing_enabled = smooth_cfg.get("enabled", True)
    sigma = smooth_cfg.get("sigma", 25)
    sigma_ps = smooth_cfg.get("sigma_ps")
    window_frac = smooth_cfg.get("window_frac", 0.2)
    plot_smoothed = smooth_cfg.get("plot_smoothed", False)
    sigma_text = f"sigma_ps={sigma_ps}" if sigma_ps is not None else f"sigma={sigma}"
    warnings.warn(
        "smoothing/window options are deprecated for rate-curve derivatives; "
        "trend_filter settings now control denoising and derivative estimation.",
        DeprecationWarning,
        stacklevel=2,
    )
    print(
        "Trend-filtering rate curves before derivative comparison: "
        f"lambda_selection={trend_cfg.lambda_selection}, "
        f"lambda=[{trend_cfg.lambda_min:g}, {trend_cfg.lambda_max:g}], "
        f"n_lambda={trend_cfg.n_lambda}, robust={trend_cfg.robust}. "
        f"Deprecated smoothing config was present ({sigma_text}, window_frac={window_frac}, "
        f"plot_smoothed={plot_smoothed})."
    )

    figsize = _normalize_figsize(cfg.get("figsize", [7, 2.8]))
    curve_fig, curve_ax = _rate_subplots(cfg, figsize)
    slope_fig, slope_ax = _rate_subplots(cfg, figsize)
    axs = [curve_ax, slope_ax]

    x_col = cfg["x_col"]
    tau_divisor = _normalize_tau_divisor(cfg.get("tau_divisor", 1.0))
    if tau_divisor != 1.0:
        hline_scale_text = (
            "horizontal references are also divided when hline.scale_by_tau_divisor is true"
            if _hline_scales_by_tau_divisor(cfg.get("hline") or {})
            else "horizontal references are unchanged unless hline.scale_by_tau_divisor is true"
        )
        print(
            f"Dividing {x_col} by {tau_divisor:g} before plotting; "
            f"curve-derived rates are divided by the same divisor, while {hline_scale_text}."
        )
    rate_summary_rows = []
    curve_records = []
    ref_t = plot_reference(
        axs,
        cfg.get("reference"),
        x_col,
        cfg,
        tau_divisor,
        summary_rows=rate_summary_rows,
        curve_records=curve_records,
    )
    last_t = plot_clusters(
        axs,
        cfg,
        x_col,
        cfg,
        tau_divisor,
        summary_rows=rate_summary_rows,
        curve_records=curve_records,
    )
    if last_t is None and ref_t is not None:
        last_t = ref_t

    ref2_t = plot_second_reference(
        axs,
        cfg.get("reference2"),
        x_col,
        cfg,
        cfg["clusters"]["cv_strip_prefixes"],
        tau_divisor,
        summary_rows=rate_summary_rows,
        curve_records=curve_records,
    )
    if ref2_t is not None:
        last_t = ref2_t

    additional_t = plot_additional_curves(
        axs,
        cfg,
        x_col,
        tau_divisor,
        summary_rows=rate_summary_rows,
        curve_records=curve_records,
    )
    if additional_t is not None:
        last_t = additional_t

    hline_cfg = _effective_hline_config(cfg)
    if hline_cfg and hline_cfg.get("enabled", True) and last_t is not None:
        ref_line = _plot_reference_line(
            axs[1],
            hline_cfg,
            last_t.min(),
            last_t.max(),
            cfg,
        )
        rate_summary_rows.append(
            {
                "source_type": "horizontal_reference",
                "cluster_index": None,
                "label": hline_cfg.get("label", "Reference"),
                "source_path": ref_line["source_path"],
                "y_col": None,
                "tau_min": float(last_t.min()),
                "tau_max": float(last_t.max()),
                "n_rate_points": 1,
                "rate_ps_inv": ref_line["value"],
                "rate_std_ps_inv": ref_line["std"],
                "n_std": ref_line["n_std"],
                "reference_source_type": ref_line["source_type"],
            }
        )

    axs[1].set_yscale("log")

    leg_cfg = cfg["legend"]
    if leg_cfg.get("enabled", True) and not leg_cfg.get("save_separate", False):
        for ax in axs:
            ax.legend(
                fancybox=False,
                fontsize=leg_cfg["fontsize"],
                ncols=leg_cfg["ncols"],
                columnspacing=leg_cfg["columnspacing"],
                loc=leg_cfg["loc"],
                **_legend_handlelength_kwargs(leg_cfg),
            )

    y0_label = cfg["y0_label"]
    if smoothing_enabled and plot_smoothed:
        y0_label = f"Smoothed {y0_label}"
    axs[0].set_ylabel(y0_label)
    _set_rate_slope_ylabel(axs[1], cfg["y1_label"])
    axs[0].set_xlabel(cfg["x_label"])
    axs[1].set_xlabel(cfg["x_label"])

    if cfg.get("xlim"):
        axs[0].set_xlim(cfg["xlim"])
        axs[1].set_xlim(cfg["xlim"])
    if cfg.get("y0_ylim"):
        axs[0].set_ylim(cfg["y0_ylim"])
    if cfg.get("y1_ylim"):
        axs[1].set_ylim(cfg["y1_ylim"])
    _add_curve_inset(axs[0], cfg)
    _add_curve_inset(axs[1], cfg, key="slope_inset")

    curve_path = _resolve_output_path(cfg, _output_path_with_suffix(cfg["output_path"], "curve"))
    slope_path = _resolve_output_path(cfg, _output_path_with_suffix(cfg["output_path"], "slope"))
    rate_summary_path = _rate_summary_path(cfg)
    second_deriv_path = None
    convergence_path = None
    convergence_plot_path = None
    derivative_agreement_path = None
    converged_cvs_result = None
    conv_cfg = cfg.get("convergence", {})
    if conv_cfg.get("enabled", True):
        ref_interval = _reference_interval(hline_cfg)
        convergence_df = _convergence_rows(curve_records, cfg, ref_interval)
        convergence_path = _convergence_output_path(cfg)
        os.makedirs(os.path.dirname(convergence_path) or ".", exist_ok=True)
        convergence_df.to_csv(convergence_path, index=False)
        converged_cvs_result = _save_converged_cvs(convergence_df, cfg)
        convergence_plot_path = _plot_convergence_summary(convergence_df, cfg)
        derivative_agreement_path = _plot_derivative_agreement(curve_records, cfg, ref_interval)
    saved_fit_paths = []
    for record in curve_records:
        saved_fit_paths.extend(_save_trend_filter_outputs(record, cfg))
    legend_path = None
    if leg_cfg.get("save_separate", False):
        legend_path = _save_legend_figure(axs[1], cfg, cfg["output_path"])

    os.makedirs(os.path.dirname(curve_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(rate_summary_path) or ".", exist_ok=True)
    save_figure(curve_fig, curve_path, cfg)
    save_figure(slope_fig, slope_path, cfg)
    pd.DataFrame(rate_summary_rows).to_csv(rate_summary_path, index=False)
    plt.close(curve_fig)
    plt.close(slope_fig)
    print(f"Saved -> {curve_path}")
    print(f"Saved -> {slope_path}")
    print(f"Saved -> {rate_summary_path}")
    if second_deriv_path is not None:
        print(f"Saved -> {second_deriv_path}")
    if convergence_path is not None:
        print(f"Saved -> {convergence_path}")
    if converged_cvs_result is not None:
        cluster_text = ", ".join(converged_cvs_result["clusters"]) or "none"
        cv_text = ", ".join(converged_cvs_result["cvs"]) or "none"
        print(f"Selected converged clusters: {cluster_text}")
        print(f"Selected converged CVs: {cv_text}")
        print(f"Saved -> {converged_cvs_result['path']}")
    if convergence_plot_path is not None:
        print(f"Saved -> {convergence_plot_path}")
    if derivative_agreement_path is not None:
        print(f"Saved -> {derivative_agreement_path}")
    if saved_fit_paths:
        print(f"Saved -> {len(saved_fit_paths)} trend-filter diagnostic files")
    if legend_path is not None:
        print(f"Saved -> {legend_path}")


def load_external_config(path):
    with open(path) as f:
        if path.endswith(".json"):
            return json.load(f)
        return yaml.safe_load(f)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot rate curves.")
    parser.add_argument(
        "--config",
        default=None,
        help="Path to a YAML or JSON config file. Values override the defaults in CONFIG.",
    )
    parser.add_argument(
        "--smooth-tcf",
        dest="smooth_tcf",
        action="store_true",
        default=None,
        help="Smooth time correlation functions before calculating slopes.",
    )
    parser.add_argument(
        "--no-smooth-tcf",
        dest="smooth_tcf",
        action="store_false",
        help="Calculate slopes from raw time correlation functions.",
    )
    parser.add_argument(
        "--plot-smoothed-tcf",
        action="store_true",
        help="Plot the smoothed time correlation functions in the left panel.",
    )
    parser.add_argument(
        "--smooth-sigma",
        type=float,
        default=None,
        help="Deprecated: Gaussian sigma from the old moving-window derivative path.",
    )
    parser.add_argument(
        "--slope-window-frac",
        type=float,
        default=None,
        help="Deprecated: old Savitzky-Golay derivative window fraction.",
    )
    parser.add_argument(
        "--lambda-min",
        type=float,
        default=None,
        help="Minimum trend-filter regularization lambda.",
    )
    parser.add_argument(
        "--lambda-max",
        type=float,
        default=None,
        help="Maximum trend-filter regularization lambda.",
    )
    parser.add_argument(
        "--n-lambda",
        type=int,
        default=None,
        help="Number of lambdas scanned for trend filtering.",
    )
    parser.add_argument(
        "--lambda-selection",
        default=None,
        help="Trend-filter lambda selection rule: bic, min, max, or a numeric lambda.",
    )
    parser.add_argument(
        "--no-robust",
        action="store_true",
        help="Use squared loss instead of robust Huber loss for trend filtering.",
    )
    parser.add_argument(
        "--huber-k",
        type=float,
        default=None,
        help="Huber threshold multiplier for robust trend filtering.",
    )
    parser.add_argument(
        "--n-std",
        type=float,
        default=None,
        help="Derivative-agreement tolerance multiplier.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for generated plots and CSV files. Default: ./output.",
    )
    parser.add_argument(
        "--tau-divisor",
        type=float,
        default=None,
        help="Divide the tau column by this value before plotting and slope calculation.",
    )
    parser.add_argument(
        "--figsize",
        type=float,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        default=None,
        help="Figure size in inches for each output figure.",
    )
    parser.add_argument(
        "--rate-summary-output",
        default=None,
        help="CSV path for the rate and standard-deviation summary.",
    )
    parser.add_argument(
        "--reference-std",
        type=float,
        default=None,
        help="Standard deviation for the horizontal reference line.",
    )
    parser.add_argument(
        "--reference-n-std",
        type=float,
        default=None,
        help="Multiplier for the horizontal reference standard deviation band.",
    )
    parser.add_argument(
        "--reference-fit-results",
        default=None,
        help="Fit-results CSV used to override the horizontal reference line and standard deviation.",
    )
    parser.add_argument(
        "--convergence-threshold",
        type=float,
        default=None,
        help="Deprecated: second-derivative convergence threshold is no longer used.",
    )
    parser.add_argument(
        "--no-convergence",
        action="store_true",
        help="Skip second-derivative and convergence-summary outputs.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    cfg = copy.deepcopy(CONFIG)
    if args.config:
        overrides = load_external_config(args.config)
        cfg = _deep_update(cfg, overrides)
    if args.smooth_tcf is not None:
        cfg["smoothing"]["enabled"] = args.smooth_tcf
        warn_deprecated_option("--smooth-tcf/--no-smooth-tcf", "--lambda-min/--lambda-max")
    if args.plot_smoothed_tcf:
        cfg["smoothing"]["plot_smoothed"] = True
        warn_deprecated_option("--plot-smoothed-tcf", "trend_filter.plot_raw")
    if args.smooth_sigma is not None:
        cfg["smoothing"]["sigma"] = args.smooth_sigma
        warn_deprecated_option("--smooth-sigma", "--lambda-min/--lambda-max")
    if args.slope_window_frac is not None:
        cfg["smoothing"]["window_frac"] = args.slope_window_frac
        warn_deprecated_option("--slope-window-frac", "--lambda-min/--lambda-max")
    if args.lambda_min is not None:
        cfg.setdefault("trend_filter", {})["lambda_min"] = args.lambda_min
    if args.lambda_max is not None:
        cfg.setdefault("trend_filter", {})["lambda_max"] = args.lambda_max
    if args.n_lambda is not None:
        cfg.setdefault("trend_filter", {})["n_lambda"] = args.n_lambda
    if args.lambda_selection is not None:
        cfg.setdefault("trend_filter", {})["lambda_selection"] = args.lambda_selection
    if args.no_robust:
        cfg.setdefault("trend_filter", {})["robust"] = False
    if args.huber_k is not None:
        cfg.setdefault("trend_filter", {})["huber_k"] = args.huber_k
    if args.n_std is not None:
        cfg.setdefault("trend_filter", {})["n_std"] = args.n_std
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir
    if args.tau_divisor is not None:
        cfg["tau_divisor"] = args.tau_divisor
    if args.figsize is not None:
        cfg["figsize"] = _normalize_figsize(args.figsize)
    if args.rate_summary_output is not None:
        cfg["rate_summary_output_path"] = args.rate_summary_output
    if args.reference_std is not None:
        cfg.setdefault("hline", {})["std"] = args.reference_std
    if args.reference_n_std is not None:
        cfg.setdefault("hline", {})["n_std"] = args.reference_n_std
    if args.reference_fit_results is not None:
        cfg.setdefault("hline", {})["fit_results_path"] = args.reference_fit_results
    if args.convergence_threshold is not None:
        cfg.setdefault("convergence", {})["threshold"] = args.convergence_threshold
        warn_deprecated_option("--convergence-threshold", "--n-std")
    if args.no_convergence:
        cfg.setdefault("convergence", {})["enabled"] = False

    plot(cfg)
    return 0
