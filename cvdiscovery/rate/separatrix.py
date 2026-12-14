"""Plot and rank separatrix q distributions from projected-committor outputs."""

from __future__ import annotations

import argparse
import copy
import json
import os
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from cvdiscovery.plotting import (
    expand_publication_bottom_margin,
    fit_publication_horizontal_tick_labels,
    get_cluster_label_override,
    plot_fontsize,
    plot_linewidth,
    plot_mode,
    publication_subplots,
    save_figure,
    save_standalone_legend,
    set_plot_style,
)
from cvdiscovery.rate.curves import (
    _configure_inset_ticks,
    _inset_limits,
    _normalize_inset_config,
    make_label,
)


CONFIG = {
    "font_path": None,
    "clusters": {
        "range": [1, 10],
        "skip": [],
        "data_path_template": "./output/projected_rate/cluster_{i}_committor_projected_values.csv",
        "cvs_path_template": "./inputs/cvs_with_cluster_only_{i}.csv",
        "cvs_col": "selected_cv",
        "cv_strip_prefixes": ["_sin", "_cos", "Dihedral_", "Angle_", "Bond_"],
    },
    "additional_sets": [],
    "columns": {
        "q_full": "q_full",
        "q_projected": "q_projected",
    },
    "separatrix": {
        "level": 0.5,
        "dq": 0.1,
    },
    "histogram": {
        "bins": 60,
        "range": [0.0, 1.0],
        "density": True,
        "weighted": False,
        "weight_column": "weight",
    },
    "modality": {
        "min_samples": 20,
        "smooth_sigma_bins": 1.0,
        "peak_prominence_fraction": 0.05,
        "peak_height_fraction": 0.05,
    },
    "legend": {
        "enabled": True,
        "save_separate": False,
        "separate_figsize": [7, 1.0],
        "fontsize": 7,
        "ncols": 2,
        "columnspacing": 0.8,
        "labelspacing": 0.25,
        "linespacing": 1.0,
        "handlelength_fraction": 1.0 / 3.0,
        "loc": "best",
    },
    "convergence": {
        "enabled": True,
        "ylabel": r"Std. dev. of $q$",
        "xtick_labelsize": None,
        "xtick_rotation": None,
        "figsize": None,
        "output_path": None,
        "plot_output_path": None,
    },
    "x_label": r"$q$",
    "y_label": "Probab. density",
    "x_ticks": {
        "major": [0.0, 0.5, 1.0],
        "labels": ["0", "0.5", "1.0"],
        "minor": [0.25, 0.75],
    },
    "title": "auto",
    "title_annotation": {
        "enabled": True,
        "x": 0.5,
        "y": 0.98,
        "ha": "center",
        "va": "top",
    },
    "xlim": [0.0, 1.0],
    "ylim": None,
    "inset": None,
    "figsize": [3.0, 2.4],
    "output_dir": "./output",
    "output_path": "separatrix_q_distributions.pdf",
}


@dataclass
class SeparatrixRecord:
    cluster_index: int
    label: str
    source_path: str
    cvs_path: str
    q_values: np.ndarray
    hist_edges: np.ndarray
    hist_density: np.ndarray
    summary: dict[str, Any]
    style: dict[str, Any] | None = None


def _deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    for key, value in (updates or {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_external_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    path = str(path)
    with open(path) as fh:
        if path.endswith(".json"):
            return json.load(fh) or {}
        return yaml.safe_load(fh) or {}


def _normalize_figsize(figsize) -> list[float]:
    if len(figsize) != 2:
        raise ValueError("figsize must contain exactly two values: [width, height].")
    width, height = (float(value) for value in figsize)
    if width <= 0 or height <= 0:
        raise ValueError("figsize values must be positive.")
    return [width, height]


def _output_path_with_suffix(output_path: str, suffix: str) -> str:
    root, ext = os.path.splitext(output_path)
    return f"{root}_{suffix}{ext or '.pdf'}"


def _output_path_with_extension(output_path: str, suffix: str, extension: str) -> str:
    root, _ = os.path.splitext(output_path)
    return f"{root}_{suffix}{extension}"


def _resolve_output_path(cfg: dict[str, Any], path: str | None) -> str | None:
    if path is None:
        return None
    if os.path.isabs(path):
        return path
    output_dir = cfg.get("output_dir")
    if not output_dir:
        return path
    return os.path.join(output_dir, path)


def _summary_output_path(cfg: dict[str, Any]) -> str:
    return _resolve_output_path(
        cfg,
        cfg.get("summary_output_path")
        or _output_path_with_extension(cfg["output_path"], "summary", ".csv"),
    )


def _convergence_output_path(cfg: dict[str, Any]) -> str:
    conv_cfg = cfg.get("convergence", {})
    return _resolve_output_path(
        cfg,
        conv_cfg.get("output_path")
        or _output_path_with_extension(cfg["output_path"], "convergence", ".csv"),
    )


def _convergence_plot_path(cfg: dict[str, Any]) -> str:
    conv_cfg = cfg.get("convergence", {})
    return _resolve_output_path(
        cfg,
        conv_cfg.get("plot_output_path") or _output_path_with_suffix(cfg["output_path"], "convergence"),
    )


def _legend_output_path(cfg: dict[str, Any]) -> str:
    leg_cfg = cfg.get("legend", {})
    return _resolve_output_path(
        cfg,
        leg_cfg.get("output_path") or _output_path_with_suffix(cfg["output_path"], "legend"),
    )


def _plot_title(cfg: dict[str, Any]) -> str | None:
    title = cfg.get("title", "auto")
    if title is None or title is False:
        return None
    if str(title).lower() != "auto":
        return str(title)

    sep_cfg = cfg.get("separatrix", {})
    level = float(sep_cfg.get("level", 0.5))
    dq = float(sep_cfg.get("dq", 0.1))
    return rf"$q_{{\mathrm{{proj}}}}\in[{level - dq:g}, {level + dq:g}]$"


def _annotate_title(ax, title: str, cfg: dict[str, Any]) -> None:
    ann_cfg = cfg.get("title_annotation", {})
    if ann_cfg is False or (isinstance(ann_cfg, dict) and not ann_cfg.get("enabled", True)):
        ax.set_title(title)
        return
    if not isinstance(ann_cfg, dict):
        ann_cfg = {}
    ax.annotate(
        title,
        xy=(float(ann_cfg.get("x", 0.5)), float(ann_cfg.get("y", 0.98))),
        xycoords="axes fraction",
        ha=ann_cfg.get("ha", "center"),
        va=ann_cfg.get("va", "top"),
        fontsize=plot_fontsize(cfg, "title_fontsize"),
        zorder=ann_cfg.get("zorder", 10),
    )


def _style_cycle(length: int):
    palette = sns.color_palette("colorblind", 10)
    linestyles = ["-", "--", ":", "-."]
    return [
        (palette[index % len(palette)], linestyles[index // len(palette)])
        for index in range(max(length, 1))
    ]


def _cluster_label(cvs_path: str, cvs_col: str, strip_prefixes: list[str], cluster_index: int, config=None) -> str:
    override = get_cluster_label_override(cluster_index, config)
    if override is not None:
        return override
    cvs = pd.read_csv(cvs_path)[cvs_col].values
    label = make_label(cvs, strip_prefixes, config=config)
    return label or f"Cluster {cluster_index}"


def _histogram_edges(hist_cfg: dict[str, Any]) -> np.ndarray | int:
    bins = hist_cfg.get("bins", 60)
    hist_range = hist_cfg.get("range", [0.0, 1.0])
    if hist_range is None:
        return bins
    if len(hist_range) != 2:
        raise ValueError("histogram.range must be null or a two-value list.")
    return np.linspace(float(hist_range[0]), float(hist_range[1]), int(bins) + 1)


def _config_with_histogram_override(
    cfg: dict[str, Any], set_cfg: dict[str, Any]
) -> dict[str, Any]:
    """Apply a per-record histogram override without mutating the main config."""
    local_cfg = dict(cfg)
    local_histogram = dict(cfg.get("histogram", {}))
    override = set_cfg.get("histogram", {})
    if override is not None:
        if not isinstance(override, dict):
            raise ValueError("additional_sets histogram override must be a mapping.")
        local_histogram.update(override)
    local_cfg["histogram"] = local_histogram
    return local_cfg


def _select_separatrix_q_and_weights(
    values: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray | None]:
    cols = cfg.get("columns", {})
    q_full_col = cols.get("q_full", "q_full")
    q_projected_col = cols.get("q_projected", "q_projected")
    for col in (q_full_col, q_projected_col):
        if col not in values.columns:
            raise ValueError(f"Projected values file is missing required column {col!r}.")

    sep_cfg = cfg.get("separatrix", {})
    level = float(sep_cfg.get("level", 0.5))
    dq = float(sep_cfg.get("dq", 0.1))
    if dq < 0:
        raise ValueError("separatrix.dq must be non-negative.")

    q_full = values[q_full_col].to_numpy(dtype=float)
    q_projected = values[q_projected_col].to_numpy(dtype=float)
    mask = (
        np.isfinite(q_full)
        & np.isfinite(q_projected)
        & (q_projected >= level - dq)
        & (q_projected <= level + dq)
    )

    hist_cfg = cfg.get("histogram", {})
    if not bool(hist_cfg.get("weighted", False)):
        return q_full[mask], None

    weight_col = str(hist_cfg.get("weight_column", "weight"))
    if weight_col not in values.columns:
        raise ValueError(
            f"Weighted separatrix plotting requires weight column {weight_col!r}."
        )
    weights = values[weight_col].to_numpy(dtype=float)
    valid_weights = np.isfinite(weights) & (weights >= 0)
    selected = mask & valid_weights
    selected_q = q_full[selected]
    selected_weights = weights[selected]
    if selected_q.size and not np.any(selected_weights > 0):
        raise ValueError("Selected separatrix window has zero total histogram weight.")
    return selected_q, selected_weights


def _select_separatrix_q(values: pd.DataFrame, cfg: dict[str, Any]) -> np.ndarray:
    """Return selected q values, retaining the historical unweighted API."""
    q_values, _ = _select_separatrix_q_and_weights(values, cfg)
    return q_values


def _modality_config(cfg: dict[str, Any]) -> dict[str, Any]:
    modality_cfg = dict(cfg.get("modality", {}))
    legacy_fit_cfg = cfg.get("fit", {})
    if "min_samples" not in modality_cfg and "min_samples" in legacy_fit_cfg:
        modality_cfg["min_samples"] = legacy_fit_cfg["min_samples"]
    return modality_cfg


def _count_local_maxima(hist_density: np.ndarray, hist_edges: np.ndarray, cfg: dict[str, Any]):
    modality_cfg = _modality_config(cfg)
    density = np.asarray(hist_density, dtype=float)
    if density.size == 0 or not np.any(np.isfinite(density)):
        return np.array([], dtype=int), np.array([], dtype=float), density

    density = np.nan_to_num(density, nan=0.0, posinf=0.0, neginf=0.0)
    smooth_sigma = float(modality_cfg.get("smooth_sigma_bins", 1.0))
    smoothed = gaussian_filter1d(density, sigma=smooth_sigma) if smooth_sigma > 0 else density

    max_height = float(np.max(smoothed)) if smoothed.size else 0.0
    if max_height <= 0:
        return np.array([], dtype=int), np.array([], dtype=float), smoothed

    prominence = float(modality_cfg.get("peak_prominence_fraction", 0.05)) * max_height
    min_height = float(modality_cfg.get("peak_height_fraction", 0.05)) * max_height
    peak_indices, _ = find_peaks(smoothed, prominence=prominence, height=min_height)

    centers = 0.5 * (hist_edges[:-1] + hist_edges[1:])
    peak_positions = centers[peak_indices] if peak_indices.size else np.array([], dtype=float)
    return peak_indices, peak_positions, smoothed


def _analyze_modality(
    q_values: np.ndarray,
    hist_density: np.ndarray,
    hist_edges: np.ndarray,
    cfg: dict[str, Any],
    weights: np.ndarray | None = None,
):
    modality_cfg = _modality_config(cfg)
    min_samples = int(modality_cfg.get("min_samples", 20))

    q_values = np.asarray(q_values, dtype=float)
    finite_q = np.isfinite(q_values)
    q_values = q_values[finite_q]
    n_selected = int(q_values.size)
    weighted = weights is not None
    if weighted:
        weights = np.asarray(weights, dtype=float)
        if len(weights) != len(finite_q):
            raise ValueError("Modality weights must have the same length as q_values.")
        weights = weights[finite_q]
        weight_sum = float(np.sum(weights))
        weight_square_sum = float(np.sum(weights**2))
        mean = float(np.sum(weights * q_values) / weight_sum) if weight_sum > 0 else np.nan
        q_std = (
            float(np.sqrt(np.sum(weights * (q_values - mean) ** 2) / weight_sum))
            if weight_sum > 0
            else np.nan
        )
        effective_sample_size = (
            weight_sum**2 / weight_square_sum if weight_square_sum > 0 else 0.0
        )
    else:
        weight_sum = float(n_selected)
        effective_sample_size = float(n_selected)
        mean = float(np.mean(q_values)) if n_selected else np.nan
        q_std = float(np.std(q_values, ddof=1)) if n_selected > 1 else np.nan
    peak_indices, peak_positions, _ = _count_local_maxima(hist_density, hist_edges, cfg)
    n_local_maxima = int(len(peak_indices))
    success = False
    failure_reason = ""

    if n_selected < min_samples:
        failure_reason = "too_few_samples"
    elif n_local_maxima != 1:
        failure_reason = "not_one_local_maximum"
    else:
        success = True

    return {
        "n_selected": n_selected,
        "weighted": weighted,
        "weight_sum": weight_sum,
        "effective_sample_size": effective_sample_size,
        "mean_q_full": mean,
        "q_std": q_std,
        "n_local_maxima": n_local_maxima,
        "local_maxima_positions": ";".join(f"{position:g}" for position in peak_positions),
        "unimodal_success": bool(success),
        "failure_reason": failure_reason,
    }


def _load_cluster_records(cfg: dict[str, Any]) -> list[SeparatrixRecord]:
    cl_cfg = cfg["clusters"]
    start, end = cl_cfg["range"]
    skip = set(cl_cfg.get("skip", []))
    hist_cfg = cfg.get("histogram", {})
    bins = _histogram_edges(hist_cfg)
    density = bool(hist_cfg.get("density", True))

    records: list[SeparatrixRecord] = []
    for cluster_index in range(int(start), int(end) + 1):
        if cluster_index in skip:
            continue

        data_path = cl_cfg.get("projected_values_path_template", cl_cfg.get("data_path_template")).format(
            i=cluster_index
        )
        cvs_path = cl_cfg["cvs_path_template"].format(i=cluster_index)
        values = pd.read_csv(data_path)
        q_values, weights = _select_separatrix_q_and_weights(values, cfg)
        hist_density, hist_edges = np.histogram(
            q_values, bins=bins, density=density, weights=weights
        )
        hist_density = np.nan_to_num(hist_density, nan=0.0, posinf=0.0, neginf=0.0)
        label = _cluster_label(cvs_path, cl_cfg["cvs_col"], cl_cfg.get("cv_strip_prefixes", []), cluster_index, config=cfg)
        summary = _analyze_modality(q_values, hist_density, hist_edges, cfg, weights)
        summary.update(
            {
                "cluster_index": cluster_index,
                "label": label,
                "source_path": data_path,
                "cvs_path": cvs_path,
            }
        )
        records.append(
            SeparatrixRecord(
                cluster_index=cluster_index,
                label=label,
                source_path=data_path,
                cvs_path=cvs_path,
                q_values=q_values,
                hist_edges=hist_edges,
                hist_density=hist_density,
                summary=summary,
                style=dict(cl_cfg.get("styles", {}).get(cluster_index,
                           cl_cfg.get("styles", {}).get(str(cluster_index), {}))),
            )
        )

    additional_sets = cfg.get("additional_sets") or []
    if not isinstance(additional_sets, list):
        raise ValueError("additional_sets must be a list of projected-value configurations.")

    previous_data_path = None
    previous_values = None
    for offset, raw_set_cfg in enumerate(additional_sets, start=1):
        if not isinstance(raw_set_cfg, dict):
            raise ValueError("Each additional_sets entry must be a mapping.")
        set_cfg = dict(raw_set_cfg)
        data_path = set_cfg.get("path", set_cfg.get("data_path"))
        if not data_path:
            raise ValueError(f"additional_sets[{offset - 1}].path is required.")

        cvs_path = set_cfg.get("cvs_path", "")
        label = set_cfg.get("label")
        if not label and cvs_path:
            label = _cluster_label(
                cvs_path,
                set_cfg.get("cvs_col", cl_cfg.get("cvs_col", "selected_cv")),
                set_cfg.get("cv_strip_prefixes", cl_cfg.get("cv_strip_prefixes", [])),
                int(end) + offset,
                config=cfg,
            )
        if not label:
            label = os.path.splitext(os.path.basename(data_path))[0]

        data_path = str(data_path)
        if data_path == previous_data_path:
            values = previous_values
        else:
            values = pd.read_csv(data_path)
            previous_data_path = data_path
            previous_values = values

        local_cfg = _config_with_histogram_override(cfg, set_cfg)
        local_hist_cfg = local_cfg.get("histogram", {})
        local_bins = _histogram_edges(local_hist_cfg)
        local_density = bool(local_hist_cfg.get("density", density))
        q_values, weights = _select_separatrix_q_and_weights(values, local_cfg)
        hist_density, hist_edges = np.histogram(
            q_values, bins=local_bins, density=local_density, weights=weights
        )
        hist_density = np.nan_to_num(hist_density, nan=0.0, posinf=0.0, neginf=0.0)
        cluster_index = int(end) + offset
        summary = _analyze_modality(q_values, hist_density, hist_edges, local_cfg, weights)
        summary.update(
            {
                "cluster_index": cluster_index,
                "label": str(label),
                "source_path": str(data_path),
                "cvs_path": str(cvs_path),
            }
        )
        records.append(
            SeparatrixRecord(
                cluster_index=cluster_index,
                label=str(label),
                source_path=str(data_path),
                cvs_path=str(cvs_path),
                q_values=q_values,
                hist_edges=hist_edges,
                hist_density=hist_density,
                summary=summary,
                style=dict(set_cfg.get("style", {})),
            )
        )
    return records


def _rank_summary(records: list[SeparatrixRecord]) -> pd.DataFrame:
    rows = [record.summary for record in records]
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df["_success_sort"] = ~df["unimodal_success"].astype(bool)
    df["_std_sort"] = df["q_std"].replace([np.inf, -np.inf], np.nan).fillna(np.inf)
    df = df.sort_values(
        ["_success_sort", "_std_sort", "cluster_index"],
        kind="mergesort",
    ).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    success_mask = df["unimodal_success"].astype(bool)
    unimodal_rank = np.full(len(df), np.nan)
    unimodal_rank[success_mask.to_numpy()] = np.arange(1, int(success_mask.sum()) + 1)
    df["unimodal_rank"] = unimodal_rank
    return df.drop(columns=["_success_sort", "_std_sort"])


def _legend_handlelength_kwargs(leg_cfg: dict[str, Any]) -> dict[str, float]:
    fraction = leg_cfg.get("handlelength_fraction", 1.0 / 3.0)
    if fraction is None:
        return {}
    fraction = float(fraction)
    if fraction <= 0:
        raise ValueError("legend.handlelength_fraction must be positive")
    return {"handlelength": plt.rcParams["legend.handlelength"] * fraction}


def _save_legend_figure(ax, cfg: dict[str, Any]) -> str | None:
    leg_cfg = cfg.get("legend", {})
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return None
    proxies = [_legend_proxy_handle(handle) for handle in handles]
    path = _legend_output_path(cfg)
    handle_kwargs = _legend_handlelength_kwargs(leg_cfg)
    save_standalone_legend(
        proxies,
        labels,
        path,
        cfg,
        legend_config=leg_cfg,
        handlelength=handle_kwargs.get("handlelength"),
    )
    return path


def _first_color(value, default="k"):
    if value is None:
        return default
    arr = np.asarray(value)
    if arr.ndim > 1 and len(arr):
        return arr[0]
    return value


def _legend_proxy_handle(handle):
    if hasattr(handle, "get_color"):
        color = handle.get_color()
    elif hasattr(handle, "get_edgecolor"):
        color = _first_color(handle.get_edgecolor())
    elif hasattr(handle, "get_facecolor"):
        color = _first_color(handle.get_facecolor())
    else:
        color = "k"

    linestyle = handle.get_linestyle() if hasattr(handle, "get_linestyle") else "-"
    linewidth = handle.get_linewidth() if hasattr(handle, "get_linewidth") else 2
    return Line2D([], [], color=color, linestyle=linestyle, linewidth=linewidth)


def _configure_q_axis_ticks(ax, cfg: dict[str, Any]) -> None:
    """Apply explicit committor ticks, preserving endpoint labels."""
    tick_cfg = cfg.get("x_ticks")
    if tick_cfg is None:
        return
    major = tick_cfg.get("major", [])
    labels = tick_cfg.get("labels")
    if labels is not None and len(labels) != len(major):
        raise ValueError("x_ticks.labels must have the same length as x_ticks.major.")
    ax.set_xticks(major, labels=labels)
    ax.set_xticks(tick_cfg.get("minor", []), minor=True)


def _draw_distributions(ax, records: list[SeparatrixRecord], cfg: dict[str, Any]) -> None:
    """Draw the configured histogram stairs on a main or inset axis."""
    styles = _style_cycle(len(records))
    linewidth = plot_linewidth(cfg)
    for record, (default_color, default_linestyle) in zip(records, styles):
        record_style = record.style or {}
        linestyle = record_style.get("linestyle", default_linestyle)
        if isinstance(linestyle, list):
            linestyle = (linestyle[0], tuple(linestyle[1]))
        ax.stairs(
            record.hist_density,
            record.hist_edges,
            label=record.label,
            color=record_style.get("color", default_color),
            linestyle=linestyle,
            linewidth=float(record_style.get("linewidth", linewidth)),
            alpha=float(record_style.get("alpha", 1.0)),
            zorder=float(record_style.get("zorder", 2.0)),
            fill=False,
        )


def _add_distribution_inset(parent_ax, records: list[SeparatrixRecord], cfg: dict[str, Any]):
    """Add a configurable zoom containing the same separatrix distributions."""
    inset_cfg = _normalize_inset_config(cfg)
    if inset_cfg is None:
        return None

    inset_ax = parent_ax.inset_axes(inset_cfg["bounds"])
    _draw_distributions(inset_ax, records, cfg)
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
    inset_ax.tick_params(
        labelsize=tick_labelsize,
        width=plt.rcParams.get("axes.linewidth", 0.8),
    )
    inset_ax.set_xlabel("")
    inset_ax.set_ylabel("")
    if inset_cfg.get("mark", inset_cfg.get("indicate_zoom", True)):
        parent_ax.indicate_inset_zoom(
            inset_ax,
            edgecolor=inset_cfg.get("mark_color", "0.35"),
            linewidth=inset_cfg.get("mark_linewidth", 0.8),
        )
    return inset_ax


def _plot_distributions(records: list[SeparatrixRecord], cfg: dict[str, Any]) -> tuple[str, str | None]:
    figsize = _normalize_figsize(cfg.get("figsize", [3.0, 2.4]))
    fig, ax = publication_subplots(cfg, figsize=figsize, axes_aspect=figsize[0] / figsize[1])
    _draw_distributions(ax, records, cfg)

    ax.set_xlabel(cfg.get("x_label", r"$q$"))
    ax.set_ylabel(cfg.get("y_label", "Probab. density"))
    title = _plot_title(cfg)
    if title:
        _annotate_title(ax, title, cfg)
    if cfg.get("xlim") is not None:
        ax.set_xlim(*cfg["xlim"])
    _configure_q_axis_ticks(ax, cfg)
    if cfg.get("ylim") is not None:
        ax.set_ylim(*cfg["ylim"])
    _add_distribution_inset(ax, records, cfg)

    leg_cfg = cfg.get("legend", {})
    if leg_cfg.get("enabled", True) and not leg_cfg.get("save_separate", False):
        ax.legend(
            fancybox=False,
            fontsize=leg_cfg.get("fontsize", 7),
            ncols=leg_cfg.get("ncols", 2),
            columnspacing=leg_cfg.get("columnspacing", 0.8),
            loc=leg_cfg.get("loc", "best"),
            **_legend_handlelength_kwargs(leg_cfg),
        )

    output_path = _resolve_output_path(cfg, cfg["output_path"])
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    save_figure(fig, output_path, cfg)
    legend_path = _save_legend_figure(ax, cfg) if leg_cfg.get("save_separate", False) else None
    plt.close(fig)
    return output_path, legend_path


def _plot_convergence(summary: pd.DataFrame, cfg: dict[str, Any]) -> str:
    conv_cfg = cfg.get("convergence", {})
    figsize = conv_cfg.get("figsize") or cfg.get("figsize", [3.0, 2.4])
    figsize = _normalize_figsize(figsize)
    deterministic = plot_mode(cfg) != "flexible"
    publication = plot_mode(cfg) == "publication"
    aspect = conv_cfg.get("axes_aspect") or cfg.get("publication", {}).get("axes_aspect")
    if aspect is None and not publication:
        aspect = cfg.get("presentation", {}).get("axes_aspect")
    if aspect is None and publication:
        aspect = float(cfg.get("figsize", figsize)[0]) / float(cfg.get("figsize", figsize)[1])
    fig, ax = publication_subplots(
        cfg, figsize=figsize, axes_aspect=None if aspect is None else float(aspect)
    )

    successful = summary[summary["unimodal_success"].astype(bool)].copy() if not summary.empty else summary
    if not successful.empty:
        successful = successful.sort_values(["unimodal_rank"], kind="mergesort").reset_index(drop=True)
        x = np.arange(len(successful))
        y = successful["q_std"].to_numpy(dtype=float)
        ax.plot(x, y, marker="o", lw=plot_linewidth(cfg))
        ax.set_xticks(x)
        rotation = conv_cfg.get("xtick_rotation")
        if rotation is None:
            rotation = 0 if deterministic else 45
        labels = [str(label) for label in successful["label"]]
        tick_labels = ax.set_xticklabels(
            labels,
            rotation=rotation,
            ha=conv_cfg.get("xtick_ha", "center"),
            fontsize=conv_cfg.get("xtick_labelsize") or plot_fontsize(cfg, "xtick_labelsize"),
        )
        if rotation == 0 and "xtick_ha" not in conv_cfg:
            fit_publication_horizontal_tick_labels(fig, tick_labels)
    else:
        ax.set_xticks([])

    ax.set_xlabel("CV")
    ax.set_ylabel(conv_cfg.get("ylabel", r"Std. dev. of $q$"))
    if deterministic:
        expand_publication_bottom_margin(fig, [*ax.get_xticklabels(), ax.xaxis.label])
    path = _convergence_plot_path(cfg)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    save_figure(fig, path, cfg)
    plt.close(fig)
    return path


def plot(cfg: dict[str, Any]) -> pd.DataFrame:
    set_plot_style(cfg)
    records = _load_cluster_records(cfg)
    summary = _rank_summary(records)

    summary_path = _summary_output_path(cfg)
    os.makedirs(os.path.dirname(summary_path) or ".", exist_ok=True)
    summary.to_csv(summary_path, index=False)

    convergence_path = None
    convergence_plot_path = None
    conv_cfg = cfg.get("convergence", {})
    if conv_cfg.get("enabled", True):
        convergence_path = _convergence_output_path(cfg)
        os.makedirs(os.path.dirname(convergence_path) or ".", exist_ok=True)
        summary.to_csv(convergence_path, index=False)
        convergence_plot_path = _plot_convergence(summary, cfg)

    output_path, legend_path = _plot_distributions(records, cfg)
    print(f"Saved -> {output_path}")
    print(f"Saved -> {summary_path}")
    if convergence_path is not None:
        print(f"Saved -> {convergence_path}")
    if convergence_plot_path is not None:
        print(f"Saved -> {convergence_plot_path}")
    if legend_path is not None:
        print(f"Saved -> {legend_path}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot projected-separatrix q distributions.")
    parser.add_argument(
        "--config",
        default=None,
        help="Path to a YAML or JSON config file. Values override the defaults in CONFIG.",
    )
    parser.add_argument("--output-dir", default=None, help="Directory for generated plots and CSV files.")
    parser.add_argument("--output-path", default=None, help="Main separatrix distribution figure path.")
    parser.add_argument("--separatrix-level", type=float, default=None, help="Projected q separatrix level.")
    parser.add_argument("--separatrix-dq", type=float, default=None, help="Half-width around projected q level.")
    parser.add_argument("--min-samples", type=int, default=None, help="Minimum selected samples for modality analysis.")
    parser.add_argument("--smooth-sigma-bins", type=float, default=None, help="Histogram smoothing sigma in bins.")
    parser.add_argument(
        "--peak-prominence-fraction",
        type=float,
        default=None,
        help="Minimum peak prominence as a fraction of the maximum smoothed density.",
    )
    parser.add_argument("--figsize", type=float, nargs=2, metavar=("WIDTH", "HEIGHT"), default=None)
    parser.add_argument("--no-convergence", action="store_true", help="Skip narrowness summary plot output.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = copy.deepcopy(CONFIG)
    if args.config:
        cfg = _deep_update(cfg, load_external_config(args.config))
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir
    if args.output_path is not None:
        cfg["output_path"] = args.output_path
    if args.separatrix_level is not None:
        cfg.setdefault("separatrix", {})["level"] = args.separatrix_level
    if args.separatrix_dq is not None:
        cfg.setdefault("separatrix", {})["dq"] = args.separatrix_dq
    if args.min_samples is not None:
        cfg.setdefault("modality", {})["min_samples"] = args.min_samples
    if args.smooth_sigma_bins is not None:
        cfg.setdefault("modality", {})["smooth_sigma_bins"] = args.smooth_sigma_bins
    if args.peak_prominence_fraction is not None:
        cfg.setdefault("modality", {})["peak_prominence_fraction"] = args.peak_prominence_fraction
    if args.figsize is not None:
        cfg["figsize"] = _normalize_figsize(args.figsize)
    if args.no_convergence:
        cfg.setdefault("convergence", {})["enabled"] = False
    plot(cfg)
    return 0


__all__ = ["CONFIG", "build_parser", "load_external_config", "main", "plot"]
