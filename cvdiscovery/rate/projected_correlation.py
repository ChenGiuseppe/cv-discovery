"""Compare projected and full-dimensional committors across CV candidates.

This module is deliberately a post-processing analysis.  It reads the
``*_committor_projected_values.csv`` files written by the projected-rate
workflow and never recomputes either committor.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from cvdiscovery.plotting import (
    get_cluster_label_override,
    publication_subplots,
    save_figure,
    set_plot_style,
)
from cvdiscovery.rate.curves import make_label


CONFIG: dict[str, Any] = {
    "font_path": None,
    "publication": {"publisher": "acs", "target": "double", "fraction": "full"},
    "clusters": {
        "range": [1, 10],
        "skip": [],
        "data_path_template": "./output/projected_rate/cluster_{i}_committor_projected_values.csv",
        "cvs_path_template": "./inputs/cvs_with_cluster_only_{i}.csv",
        "cvs_col": "selected_cv",
        "cv_strip_prefixes": ["_sin", "_cos", "Dihedral_", "Angle_", "Bond_"],
    },
    "additional_sets": [],
    "columns": {"q_full": "q_full", "q_projected": "q_projected"},
    "correlation": {
        "method": "pearson",
        "weighted": "auto",
        "weight_column": None,
        "weight_column_candidates": ["weight", "weights"],
        "display_metric": "auto",
    },
    "plot": {
        "output_path": "projected_committor_correlations.pdf",
        "figsize": None,
        "ncols": 3,
        "subplot_size": [1.8, 1.8],
        "x_label": r"$q_{\mathrm{proj}}$",
        "y_label": r"$q_{\mathrm{full}}$",
        "xlim": [0.0, 1.0],
        "ylim": [0.0, 1.0],
        "equal_aspect": True,
        "point_size": 4.0,
        "alpha": 0.25,
        "rasterized": True,
        "max_points_per_panel": 30000,
        "sampling_seed": 12345,
        "identity_line": {
            "enabled": True,
            "linestyle": "--",
            "linewidth": 0.8,
            "color": "0.5",
            "zorder": 0,
        },
        "annotation": {
            "enabled": True,
            "fontsize": 7,
            "x": 0.03,
            "y": 0.97,
            "ha": "left",
            "va": "top",
            "show_candidate_label": True,
            "show_correlation": True,
            "show_n_samples": False,
            "max_label_length": 50,
        },
        "tick_fontsize": 7,
        "wspace": 0.18,
        "hspace": 0.25,
    },
    "output_dir": "./output",
    "summary_output_path": None,
    "plot_layout": {"bbox_inches": "tight", "pad_inches": 0.1},
}


@dataclass
class ProjectedCorrelationRecord:
    source_type: str
    cluster_index: int | None
    label: str
    source_path: Path
    cvs_path: Path | None
    q_projected: np.ndarray
    q_full: np.ndarray
    weights: np.ndarray | None
    summary: dict[str, Any]


def _deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    for key, value in (updates or {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_external_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load a YAML or JSON configuration file."""
    path = str(path)
    with open(path) as handle:
        if path.lower().endswith(".json"):
            return json.load(handle) or {}
        return yaml.safe_load(handle) or {}


def _as_path(value: str | os.PathLike[str]) -> Path:
    return Path(value).expanduser()


def _require_file(path: Path, kind: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Configured {kind} does not exist: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Configured {kind} is not a file: {path}")


def _clean_label(cvs_path: Path, cvs_col: str, prefixes: list[str], cluster_index: int, config=None) -> str:
    _require_file(cvs_path, "CV file")
    override = get_cluster_label_override(cluster_index, config)
    if override is not None:
        return override
    cvs = pd.read_csv(cvs_path)
    if cvs_col not in cvs.columns:
        raise ValueError(f"CV file {cvs_path} is missing configured column {cvs_col!r}.")
    label = make_label(cvs[cvs_col].to_numpy(), prefixes, config=config)
    return f"Cluster {cluster_index}: {label}" if label else f"Cluster {cluster_index}"


def _additional_label(entry: dict[str, Any], cvs_path: Path | None, defaults: dict[str, Any]) -> str:
    label = entry.get("label")
    if not label:
        raise ValueError("Each additional_sets entry requires a non-empty 'label'.")
    # The explicit label is intentionally kept as the main label: it is the
    # stable identity of a converged or otherwise non-numbered CV set.
    return str(label)


def _cluster_indices(cluster_cfg: dict[str, Any]) -> list[int]:
    value = cluster_cfg.get("range", [1, 10])
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("clusters.range must contain exactly two integer values.")
    try:
        start, stop = (int(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ValueError("clusters.range must contain exactly two integer values.") from exc
    if start > stop:
        raise ValueError("clusters.range start must not exceed stop.")
    skip = set(cluster_cfg.get("skip", []) or [])
    return [index for index in range(start, stop + 1) if index not in skip]


def _weight_settings(cfg: dict[str, Any]) -> tuple[str, str | None, list[str]]:
    correlation = cfg.get("correlation", {})
    weighted = correlation.get("weighted", "auto")
    if isinstance(weighted, str):
        weighted = weighted.lower()
    if weighted not in (True, False, "auto"):
        raise ValueError("correlation.weighted must be true, false, or 'auto'.")
    display = str(correlation.get("display_metric", "auto")).lower()
    if display not in {"auto", "pearson", "weighted_pearson"}:
        raise ValueError("correlation.display_metric must be auto, pearson, or weighted_pearson.")
    method = str(correlation.get("method", "pearson")).lower()
    if method != "pearson":
        raise ValueError("correlation.method currently supports only 'pearson'.")
    explicit = correlation.get("weight_column")
    candidates = correlation.get("weight_column_candidates", ["weight", "weights"])
    if candidates is None:
        candidates = []
    if not isinstance(candidates, (list, tuple)):
        raise ValueError("correlation.weight_column_candidates must be a list.")
    return weighted, explicit, [str(item) for item in candidates]


def _resolve_weight_column(
    values: pd.DataFrame,
    source_path: Path,
    weighted: str,
    explicit: str | None,
    candidates: list[str],
) -> str | None:
    if explicit is not None:
        if explicit not in values.columns:
            raise ValueError(f"Configured weight column {explicit!r} is missing from {source_path}.")
        return str(explicit) if weighted is not False else None
    if weighted is False:
        return None
    for candidate in candidates:
        if candidate in values.columns:
            return candidate
    if weighted is True:
        raise ValueError(
            f"No usable weight column found in {source_path}; searched {candidates!r}."
        )
    return None


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Return ordinary Pearson r, or NaN when either input is constant."""
    if len(x) < 2:
        return float("nan")
    x_centered = x - np.mean(x)
    y_centered = y - np.mean(y)
    denominator = np.sqrt(np.sum(x_centered**2) * np.sum(y_centered**2))
    if denominator == 0:
        return float("nan")
    return float(np.sum(x_centered * y_centered) / denominator)


def weighted_pearson(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
    """Return the explicitly weighted Pearson coefficient.

    Inputs are expected to contain finite, nonnegative weights with a positive
    total.  Invalid or degenerate input returns NaN rather than adding noise.
    """
    if len(x) < 2 or len(x) != len(y) or len(x) != len(weights):
        return float("nan")
    weight_sum = np.sum(weights)
    if not np.isfinite(weight_sum) or weight_sum <= 0:
        return float("nan")
    mean_x = np.sum(weights * x) / weight_sum
    mean_y = np.sum(weights * y) / weight_sum
    cov_xy = np.sum(weights * (x - mean_x) * (y - mean_y)) / weight_sum
    var_x = np.sum(weights * (x - mean_x) ** 2) / weight_sum
    var_y = np.sum(weights * (y - mean_y) ** 2) / weight_sum
    if var_x == 0 or var_y == 0:
        return float("nan")
    return float(cov_xy / np.sqrt(var_x * var_y))


def _constant_status(x: np.ndarray, y: np.ndarray) -> str | None:
    x_constant = len(x) > 0 and np.all(x == x[0])
    y_constant = len(y) > 0 and np.all(y == y[0])
    if x_constant and y_constant:
        return "constant_both"
    if x_constant:
        return "constant_q_projected"
    if y_constant:
        return "constant_q_full"
    return None


def _read_record(
    *,
    source_type: str,
    cluster_index: int | None,
    label: str,
    source_path: Path,
    cvs_path: Path | None,
    cfg: dict[str, Any],
) -> ProjectedCorrelationRecord:
    _require_file(source_path, "projected-values file")
    values = pd.read_csv(source_path)
    columns = cfg.get("columns", {})
    q_full_col = columns.get("q_full", "q_full")
    q_projected_col = columns.get("q_projected", "q_projected")
    required = [q_full_col, q_projected_col]
    missing = [column for column in required if column not in values.columns]
    if missing:
        raise ValueError(f"Projected-values file {source_path} is missing required columns: {missing}")
    try:
        q_full_raw = values[q_full_col].to_numpy(dtype=float)
        q_projected_raw = values[q_projected_col].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Projected-values file {source_path} has non-numeric committor columns.") from exc

    finite = np.isfinite(q_full_raw) & np.isfinite(q_projected_raw)
    q_full = q_full_raw[finite]
    q_projected = q_projected_raw[finite]
    weighted, explicit_weight, weight_candidates = _weight_settings(cfg)
    weight_column = _resolve_weight_column(
        values, source_path, weighted, explicit_weight, weight_candidates
    )
    weights = None
    weight_summary: dict[str, Any] = {
        "weight_column": weight_column,
        "weighted_n_finite": np.nan,
        "weight_sum": np.nan,
        "weighted_pearson_r": np.nan,
        "weighted_pearson_r_squared": np.nan,
    }
    if weight_column is not None:
        try:
            weights_raw = values[weight_column].to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            if weighted is True:
                raise ValueError(f"Weight column {weight_column!r} in {source_path} is not numeric.") from exc
            weights_raw = None
        if weights_raw is not None:
            weights = weights_raw[finite]
            if weighted is True and np.any(weights_raw < 0):
                raise ValueError(f"Weight column {weight_column!r} in {source_path} contains negative weights.")
            weights_finite = finite & np.isfinite(weights_raw) & (weights_raw >= 0)
            selected_weights = weights_raw[weights_finite]
            weighted_q_projected = q_projected_raw[weights_finite]
            weighted_q_full = q_full_raw[weights_finite]
            positive_count = int(np.count_nonzero(selected_weights > 0))
            weight_sum = float(np.sum(selected_weights))
            weight_summary.update(
                weighted_n_finite=int(selected_weights.size), weight_sum=weight_sum
            )
            if weighted is True and (positive_count < 2 or weight_sum <= 0):
                raise ValueError(
                    f"Weight column {weight_column!r} in {source_path} needs at least two positive "
                    "weights and a positive weight sum."
                )
            if positive_count >= 2 and weight_sum > 0:
                weighted_r = weighted_pearson(
                    weighted_q_projected, weighted_q_full, selected_weights
                )
                if np.isfinite(weighted_r):
                    weight_summary.update(
                        weighted_pearson_r=weighted_r,
                        weighted_pearson_r_squared=weighted_r**2,
                    )

    ordinary_r = _pearson(q_projected, q_full)
    if len(q_full) < 2:
        status = "insufficient_finite_pairs"
    else:
        status = _constant_status(q_projected, q_full) or "ok"
    summary = {
        "n_total": int(len(q_full_raw)),
        "n_finite": int(len(q_full)),
        "n_nonfinite_excluded": int(len(q_full_raw) - len(q_full)),
        "pearson_r": ordinary_r,
        "pearson_r_squared": ordinary_r**2 if np.isfinite(ordinary_r) else np.nan,
        "status": status,
        **weight_summary,
    }
    return ProjectedCorrelationRecord(
        source_type=source_type,
        cluster_index=cluster_index,
        label=label,
        source_path=source_path,
        cvs_path=cvs_path,
        q_projected=q_projected,
        q_full=q_full,
        weights=weights,
        summary=summary,
    )


def load_records(cfg: dict[str, Any]) -> list[ProjectedCorrelationRecord]:
    """Load all numbered candidates followed by configured additional sets."""
    cluster_cfg = cfg.get("clusters", {})
    data_template = cluster_cfg.get("data_path_template")
    cvs_template = cluster_cfg.get("cvs_path_template")
    if not data_template or not cvs_template:
        raise ValueError("clusters.data_path_template and clusters.cvs_path_template are required.")
    cvs_col = cluster_cfg.get("cvs_col", "selected_cv")
    prefixes = list(cluster_cfg.get("cv_strip_prefixes", []) or [])
    records: list[ProjectedCorrelationRecord] = []
    for index in _cluster_indices(cluster_cfg):
        data_path = _as_path(str(data_template).format(i=index))
        cvs_path = _as_path(str(cvs_template).format(i=index))
        label = _clean_label(cvs_path, cvs_col, prefixes, index, config=cfg)
        records.append(
            _read_record(
                source_type="cluster",
                cluster_index=index,
                label=label,
                source_path=data_path,
                cvs_path=cvs_path,
                cfg=cfg,
            )
        )
    for entry in cfg.get("additional_sets", []) or []:
        if not isinstance(entry, dict):
            raise ValueError("Each additional_sets entry must be a mapping.")
        if not entry.get("label") or not entry.get("data_path"):
            raise ValueError("Each additional_sets entry requires 'label' and 'data_path'.")
        cvs_path = _as_path(entry["cvs_path"]) if entry.get("cvs_path") else None
        if cvs_path is not None:
            _require_file(cvs_path, "CV file")
            additional_cvs_col = entry.get("cvs_col", cvs_col)
            additional_prefixes = list(entry.get("cv_strip_prefixes", prefixes) or [])
            # Validate optional CV metadata when supplied, while preserving
            # the explicit additional-set label as the panel identity.
            _clean_label(cvs_path, additional_cvs_col, additional_prefixes, 0, config=cfg)
        records.append(
            _read_record(
                source_type="additional",
                cluster_index=None,
                label=_additional_label(entry, cvs_path, cluster_cfg),
                source_path=_as_path(entry["data_path"]),
                cvs_path=cvs_path,
                cfg=cfg,
            )
        )
    if not records:
        raise ValueError("No projected committor candidates were configured.")
    return records


def _positive_pair(value: Any, field: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{field} must contain exactly two positive finite values.")
    result = tuple(float(item) for item in value)
    if not all(np.isfinite(item) and item > 0 for item in result):
        raise ValueError(f"{field} must contain exactly two positive finite values.")
    return result


def _finite_pair(value: Any, field: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{field} must contain exactly two finite values.")
    result = tuple(float(item) for item in value)
    if not all(np.isfinite(item) for item in result) or result[0] >= result[1]:
        raise ValueError(f"{field} must contain two finite values in increasing order.")
    return result


def _validate_plot_config(cfg: dict[str, Any], n_candidates: int) -> tuple[int, tuple[float, float]]:
    plot_cfg = cfg.get("plot", {})
    ncols = plot_cfg.get("ncols", 3)
    if isinstance(ncols, bool) or not isinstance(ncols, (int, np.integer)) or ncols <= 0:
        raise ValueError("plot.ncols must be a positive integer.")
    ncols = int(ncols)
    subplot_size = _positive_pair(plot_cfg.get("subplot_size", [1.8, 1.8]), "plot.subplot_size")
    figsize = plot_cfg.get("figsize")
    if figsize is None:
        nrows = int(math.ceil(n_candidates / ncols))
        resolved = (ncols * subplot_size[0], nrows * subplot_size[1])
    else:
        resolved = _positive_pair(figsize, "plot.figsize")
    alpha = float(plot_cfg.get("alpha", 0.25))
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("plot.alpha must be between zero and one.")
    point_size = float(plot_cfg.get("point_size", 4.0))
    if not np.isfinite(point_size) or point_size <= 0:
        raise ValueError("plot.point_size must be positive.")
    for field in ("wspace", "hspace"):
        spacing = float(plot_cfg.get(field, 0.0))
        if not np.isfinite(spacing) or spacing < 0:
            raise ValueError(f"plot.{field} must be finite and nonnegative.")
    max_points = plot_cfg.get("max_points_per_panel", 30000)
    if max_points is not None and (
        isinstance(max_points, bool) or not isinstance(max_points, (int, np.integer)) or max_points <= 0
    ):
        raise ValueError("plot.max_points_per_panel must be null or a positive integer.")
    for field in ("xlim", "ylim"):
        limits = plot_cfg.get(field)
        if limits is not None:
            _finite_pair(limits, f"plot.{field}")
    return ncols, resolved


def select_plot_indices(n_valid: int, max_points: int | None, seed: int, candidate_order: int) -> np.ndarray:
    """Select deterministic, order-specific plotting rows without replacement."""
    if max_points is None or n_valid <= max_points:
        return np.arange(n_valid, dtype=int)
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("plot.sampling_seed must be an integer.")
    sequence = np.random.SeedSequence([int(seed), int(candidate_order)])
    rng = np.random.default_rng(sequence)
    return np.sort(rng.choice(n_valid, size=int(max_points), replace=False))


def _display_metric(record: ProjectedCorrelationRecord, cfg: dict[str, Any]) -> tuple[str, float]:
    display = str(cfg.get("correlation", {}).get("display_metric", "auto")).lower()
    weighted_r = record.summary.get("weighted_pearson_r", np.nan)
    ordinary_r = record.summary.get("pearson_r", np.nan)
    if display == "weighted_pearson" and not np.isfinite(weighted_r):
        return "weighted_pearson", float("nan")
    if display == "auto" and np.isfinite(weighted_r):
        return "weighted_pearson", float(weighted_r)
    return "pearson", float(ordinary_r)


def _short_label(label: str, max_length: int) -> str:
    if max_length <= 0 or len(label) <= max_length:
        return label
    return label[: max(1, max_length - 3)] + "..."


def _annotation(record: ProjectedCorrelationRecord, cfg: dict[str, Any]) -> str:
    ann = cfg.get("plot", {}).get("annotation", {})
    metric, correlation = _display_metric(record, cfg)
    lines: list[str] = []
    if ann.get("show_candidate_label", True):
        lines.append(_short_label(str(record.label), int(ann.get("max_label_length", 50))))
    if ann.get("show_correlation", True):
        value = f"{correlation:.3f}" if np.isfinite(correlation) else "undefined"
        lines.append(("weighted r" if metric == "weighted_pearson" else "r") + f" = {value}")
    if record.summary.get("status") != "ok":
        status = record.summary["status"]
        if status.startswith("constant_"):
            lines.append({
                "constant_q_projected": "constant q_proj",
                "constant_q_full": "constant q_full",
                "constant_both": "constant q_proj and q_full",
            }.get(status, status))
        elif status == "insufficient_finite_pairs":
            lines.append("insufficient finite pairs")
    if ann.get("show_n_samples", False):
        lines.append(f"n = {record.summary['n_finite']}")
    return "\n".join(lines)


def _summary_frame(
    records: list[ProjectedCorrelationRecord], plotted_counts: list[int], cfg: dict[str, Any]
) -> pd.DataFrame:
    rows = []
    for order, (record, n_plotted) in enumerate(zip(records, plotted_counts, strict=True), start=1):
        row = {
            "candidate_order": order,
            "source_type": record.source_type,
            "cluster_index": record.cluster_index,
            "label": record.label,
            "source_path": str(record.source_path),
            "cvs_path": str(record.cvs_path) if record.cvs_path is not None else "",
            "n_plotted": n_plotted,
            **record.summary,
        }
        metric, correlation = _display_metric(record, cfg)
        row["displayed_metric"] = metric
        row["displayed_correlation"] = correlation
        rows.append(row)
    columns = [
        "candidate_order", "source_type", "cluster_index", "label", "source_path", "cvs_path",
        "n_total", "n_finite", "n_nonfinite_excluded", "n_plotted", "pearson_r", "pearson_r_squared",
        "weight_column", "weighted_n_finite", "weight_sum", "weighted_pearson_r",
        "weighted_pearson_r_squared", "displayed_metric", "displayed_correlation", "status",
    ]
    return pd.DataFrame(rows).reindex(columns=columns)


def _resolve_output_path(cfg: dict[str, Any], path: str | os.PathLike[str] | None) -> Path | None:
    if path is None:
        return None
    path = _as_path(path)
    if path.is_absolute():
        return path
    return _as_path(cfg.get("output_dir", ".")) / path


def _summary_path(cfg: dict[str, Any], output_path: Path) -> Path:
    configured = cfg.get("summary_output_path")
    if configured:
        return _resolve_output_path(cfg, configured)  # type: ignore[return-value]
    return output_path.with_name(f"{output_path.stem}_summary.csv")


def plot(cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Load candidates, create the aggregate PDF, and write its summary CSV."""
    cfg = _deep_update(copy.deepcopy(CONFIG), cfg or {})
    records = load_records(cfg)
    ncols, figsize = _validate_plot_config(cfg, len(records))
    plot_cfg = cfg.get("plot", {})
    set_plot_style(cfg)
    nrows = int(math.ceil(len(records) / ncols))
    fig, axes = publication_subplots(
        cfg, nrows, ncols, figsize=figsize, axes_aspect=1.0,
        sharex=True, sharey=True, squeeze=False
    )
    axes_flat = axes.ravel()
    xlim = plot_cfg.get("xlim")
    ylim = plot_cfg.get("ylim")
    max_points = plot_cfg.get("max_points_per_panel", 30000)
    seed = plot_cfg.get("sampling_seed", 12345)
    plotted_counts: list[int] = []
    for order, (ax, record) in enumerate(zip(axes_flat[: len(records)], records, strict=True)):
        indices = select_plot_indices(len(record.q_full), max_points, seed, order)
        plotted_counts.append(int(len(indices)))
        ax.scatter(
            record.q_projected[indices], record.q_full[indices],
            s=float(plot_cfg.get("point_size", 4.0)),
            alpha=float(plot_cfg.get("alpha", 0.25)),
            rasterized=bool(plot_cfg.get("rasterized", True)),
            zorder=1,
        )
        identity = plot_cfg.get("identity_line", {}) or {}
        if identity.get("enabled", True):
            line_limits = xlim if xlim is not None else ylim
            if line_limits is None:
                finite_values = np.concatenate([record.q_projected, record.q_full])
                finite_values = finite_values[np.isfinite(finite_values)]
                line_limits = [float(np.min(finite_values)), float(np.max(finite_values))] if len(finite_values) else [0, 1]
            ax.plot(
                line_limits, line_limits,
                linestyle=identity.get("linestyle", "--"),
                linewidth=float(identity.get("linewidth", 0.8)),
                color=identity.get("color", "0.5"),
                zorder=identity.get("zorder", 0),
            )
        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)
        if plot_cfg.get("equal_aspect", True):
            ax.set_aspect("equal", adjustable="box")
        ax.tick_params(labelsize=plot_cfg.get("tick_fontsize", 7))
        ann = plot_cfg.get("annotation", {})
        if ann.get("enabled", True):
            ax.annotate(
                _annotation(record, cfg),
                xy=(float(ann.get("x", 0.03)), float(ann.get("y", 0.97))),
                xycoords="axes fraction", ha=ann.get("ha", "left"), va=ann.get("va", "top"),
                fontsize=float(ann.get("fontsize", 7)), zorder=10,
            )
        row = order // ncols
        col = order % ncols
        if row == nrows - 1:
            ax.set_xlabel(plot_cfg.get("x_label", r"$q_{\mathrm{proj}}$"))
        if col == 0:
            ax.set_ylabel(plot_cfg.get("y_label", r"$q_{\mathrm{full}}$"))
    for ax in axes_flat[len(records):]:
        ax.set_visible(False)
    fig.subplots_adjust(wspace=float(plot_cfg.get("wspace", 0.18)), hspace=float(plot_cfg.get("hspace", 0.25)))
    output_path = _resolve_output_path(cfg, plot_cfg.get("output_path"))
    if output_path is None:
        raise ValueError("plot.output_path must be configured.")
    summary_path = _summary_path(cfg, output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, output_path, cfg)
    summary = _summary_frame(records, plotted_counts, cfg)
    summary.to_csv(summary_path, index=False)
    plt.close(fig)
    print(f"Saved -> {output_path}")
    print(f"Saved -> {summary_path}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot projected versus full committor correlations.")
    parser.add_argument("--config", default=None, help="Path to a YAML or JSON config file.")
    parser.add_argument("--output-dir", default=None, help="Directory for generated outputs.")
    parser.add_argument("--output-path", default=None, help="Main PDF output path.")
    parser.add_argument("--ncols", type=int, default=None, help="Number of subplot columns.")
    parser.add_argument("--max-points-per-panel", type=int, default=None, help="Maximum plotted points per panel.")
    parser.add_argument("--figsize", type=float, nargs=2, metavar=("WIDTH", "HEIGHT"), default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = copy.deepcopy(CONFIG)
    if args.config:
        cfg = _deep_update(cfg, load_external_config(args.config))
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir
    if args.output_path is not None:
        cfg.setdefault("plot", {})["output_path"] = args.output_path
    if args.ncols is not None:
        cfg.setdefault("plot", {})["ncols"] = args.ncols
    if args.max_points_per_panel is not None:
        cfg.setdefault("plot", {})["max_points_per_panel"] = args.max_points_per_panel
    if args.figsize is not None:
        cfg.setdefault("plot", {})["figsize"] = list(args.figsize)
    plot(cfg)
    return 0


__all__ = [
    "CONFIG", "ProjectedCorrelationRecord", "build_parser", "load_external_config",
    "load_records", "main", "plot", "select_plot_indices", "weighted_pearson",
]

# Familiar private aliases make the small numerical and sampling helpers easy
# to reuse in focused tests without making them part of the workflow API.
_weighted_pearson = weighted_pearson
_select_plot_indices = select_plot_indices
