"""Aggregate and rank local separatrix-normal analyses."""

from __future__ import annotations

import argparse
import copy
import os
import re
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml

from cvdiscovery.plotting import get_cv_label, plot_fontsize, plot_linewidth, publication_subplots, save_figure, set_plot_style
from cvdiscovery.rate.separatrix_normal import _weighted_coordinate_profile


CONFIG: dict[str, Any] = {
    "font_path": None,
    "publication": {"publisher": "acs", "target": "double", "fraction": "full"},
    "existing_results": {"summary_path": None},
    "clusters": {"range": [1, 10], "skip": [], "summary_path_template": "./output/separatrix_normal/cluster_{i}_committor_separatrix_normal_summary.csv"},
    "cv_search": {"rate_convergence_path": None, "projected_separatrix_summary_path": None, "require_rate_converged_for_recommendation": True},
    "additional_sets": [],
    "ranking": {"primary_metric": "validation_mse_from_half", "require_normal_success": True, "prefer_validated": True, "tie_breaker_smaller_set": True},
    "plot": {
        "figsize": [3.0, 2.4],
        "ylabel": "Validation MSE from q = 0.5",
        "max_label_length": 80,
        "annotation_fontsize": 7,
        "annotation_vertical_step": 8,
        "annotation_max_attempts": 40,
    },
    "distribution_plot": {
        "enabled": True,
        "output_path": None,
        "figsize": [3.0, 2.4],
        "bins": 60,
        "range": [0.0, 1.0],
        "x_label": r"$q$",
        "y_label": "Weighted cond. probability",
        "title": None,
        "legend": {
            "enabled": True,
            "save_separate": False,
            "output_path": None,
            "separate_figsize": [7.0, 1.4],
            "fontsize": 7,
            "ncols": 2,
            "columnspacing": 0.8,
            "loc": "best",
            "separate_loc": "center",
        },
    },
    "coefficients_plot": {
        "enabled": True,
        "output_path": None,
        "ncols": 3,
        "figsize": None,
        "subplot_size": [2.2, 1.7],
        "bar_width": 0.8,
        "y_label": "Standardised coefficient",
        "ylabel_x": 0.02,
        "left": 0.12,
        "right": 0.98,
        "bottom": 0.20,
        "top": 0.98,
        "panel_label_fontsize": 7,
        "tick_fontsize": 6,
        "max_label_length": 28,
        "xtick_rotation": 75,
        "wspace": 0.08,
        "hspace": 0.25,
    },
    "coordinate_plot": {
        "enabled": True,
        "output_path": None,
        "ncols": 3,
        "figsize": None,
        "subplot_size": [2.2, 1.7],
        "bins": 50,
        "x_label": r"$s$",
        "y_label": r"$\langle q\rangle_{\pi,s}$",
        "ylabel_x": 0.02,
        "left": 0.12,
        "right": 0.98,
        "bottom": 0.18,
        "top": 0.98,
        "panel_label_fontsize": 7,
        "tick_fontsize": 6,
        "max_label_length": 28,
        "marker_size": 2.5,
        "wspace": 0.08,
        "hspace": 0.18,
        "y_range": [0.0, 1.0],
        "legend": {
            "enabled": True,
            "fontsize": 7,
            "ncols": 4,
            "loc": "lower center",
        },
    },
    "output_dir": "./output/separatrix_normal/search",
    "output_path": "separatrix_normal_search.pdf",
    "summary_output_path": None,
    "recommended_cvs_output_path": None,
}


def _deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in (update or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _resolve_path(cfg: dict[str, Any], raw: str | os.PathLike[str] | None) -> Path | None:
    if raw is None:
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = Path(cfg.get("output_dir", ".")) / path
    return path


def _output_paths(cfg: dict[str, Any]) -> tuple[Path, Path, Path]:
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = Path(cfg["output_path"])
    if not output_path.is_absolute():
        output_path = output_dir / output_path
    root = output_path.with_suffix("")
    summary = Path(cfg["summary_output_path"]) if cfg.get("summary_output_path") else root.with_name(root.name + "_summary").with_suffix(".csv")
    recommended = Path(cfg["recommended_cvs_output_path"]) if cfg.get("recommended_cvs_output_path") else root.with_name(root.name + "_recommended_cvs").with_suffix(".csv")
    if not summary.is_absolute():
        summary = output_dir / summary
    if not recommended.is_absolute():
        recommended = output_dir / recommended
    summary.parent.mkdir(parents=True, exist_ok=True)
    recommended.parent.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path, summary, recommended


def _read_one_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Separatrix-normal summary does not exist: {path}")
    data = pd.read_csv(path)
    if data.empty:
        raise ValueError(f"Separatrix-normal summary is empty: {path}")
    row = data.iloc[0].to_dict()
    row.setdefault("source_path", "")
    row["normal_summary_path"] = str(path)
    return row


def _load_normal_summaries(cfg: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    cluster_cfg = cfg["clusters"]
    start, end = cluster_cfg["range"]
    for index in range(int(start), int(end) + 1):
        if index in set(cluster_cfg.get("skip", [])):
            continue
        path = Path(str(cluster_cfg["summary_path_template"]).format(i=index))
        row = _read_one_summary(path)
        row.update({"cluster_index": index, "source_type": "cluster"})
        rows.append(row)
    for item in cfg.get("additional_sets", []):
        if "summary_path" not in item:
            raise ValueError("Each additional_sets entry needs summary_path.")
        row = _read_one_summary(Path(item["summary_path"]))
        if item.get("label") is not None:
            row["label"] = item["label"]
        if item.get("cvs_path") is not None:
            row["cvs_path"] = item["cvs_path"]
        row.update({"cluster_index": np.nan, "source_type": "additional"})
        if "rate_converged" in item:
            row["configured_rate_converged"] = item["rate_converged"]
        rows.append(row)
    if not rows:
        raise ValueError("No cluster or additional separatrix-normal summaries were configured.")
    return pd.DataFrame(rows)


_CLUSTER_INDEX_PATTERN = re.compile(r"cluster[_-](\d+)", re.IGNORECASE)


def _finite_numeric(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if np.isfinite(numeric) else None


def _candidate_cluster_index(row: dict[str, Any]) -> int | float | None:
    explicit = _finite_numeric(row.get("cluster_index"))
    if explicit is not None:
        return int(explicit) if explicit.is_integer() else explicit
    for raw in (row.get("label"), Path(str(row.get("normal_summary_path", ""))).name):
        match = _CLUSTER_INDEX_PATTERN.search(str(raw))
        if match:
            return int(match.group(1))
    return None


def _order_candidates_by_cluster_index(frame: pd.DataFrame) -> pd.DataFrame:
    """Order comparison panels by numeric cluster index without mutating frame."""
    ordered = frame.copy()
    cluster_indices = [_candidate_cluster_index(row.to_dict()) for _, row in ordered.iterrows()]
    ranks = pd.to_numeric(ordered["normal_rank"], errors="coerce") if "normal_rank" in ordered else pd.Series(np.nan, index=ordered.index)
    ordered["_panel_cluster_missing"] = [index is None for index in cluster_indices]
    ordered["_panel_cluster_index"] = [np.nan if index is None else float(index) for index in cluster_indices]
    noncluster_ranks = ranks.where(ordered["_panel_cluster_missing"])
    ordered["_panel_noncluster_rank_missing"] = ~np.isfinite(noncluster_ranks.to_numpy(float))
    ordered["_panel_noncluster_rank"] = noncluster_ranks
    ordered["_panel_original_order"] = np.arange(len(ordered))
    ordered = ordered.sort_values(
        ["_panel_cluster_missing", "_panel_cluster_index", "_panel_noncluster_rank_missing", "_panel_noncluster_rank", "_panel_original_order"],
        kind="stable",
    )
    return ordered.drop(columns=["_panel_cluster_missing", "_panel_cluster_index", "_panel_noncluster_rank_missing", "_panel_noncluster_rank", "_panel_original_order"])


def _candidate_panel_label(row: dict[str, Any], max_length: int) -> str:
    cluster_index = _candidate_cluster_index(row)
    label = str(row.get("label", "<unnamed candidate>"))
    if cluster_index is not None:
        canonical = f"cluster_{int(cluster_index)}" if float(cluster_index).is_integer() else f"cluster_{cluster_index:g}"
        label = canonical if label.strip().lower() == canonical.lower() else f"{canonical}  {label}"
    if len(label) > max_length:
        label = label[: max_length - 1] + "…"
    return label


def _is_nonempty_path(value: Any) -> bool:
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return bool(str(value).strip()) and str(value).strip().lower() != "nan"


def _resolve_existing_summary_paths(frame: pd.DataFrame, summary_path: Path) -> pd.DataFrame:
    """Resolve paths stored in an aggregate summary against that summary's directory."""
    resolved = frame.copy()
    base = summary_path.parent
    for column in ("normal_summary_path", "values_path", "coefficients_path"):
        if column not in resolved.columns:
            continue
        def resolve(value: Any) -> Any:
            if not _is_nonempty_path(value):
                return value
            path = Path(str(value))
            return str(path if path.is_absolute() else base / path)
        resolved[column] = resolved[column].map(resolve)
    return resolved


def _load_existing_search_summary(path: Path) -> pd.DataFrame:
    """Load and validate a previously written aggregate search summary."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Existing separatrix-normal search summary does not exist: {path}")
    try:
        frame = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Existing separatrix-normal search summary is empty: {path}") from exc
    if frame.empty:
        raise ValueError(f"Existing separatrix-normal search summary is empty: {path}")
    required = {"label", "normal_rank", "selection_metric", "normal_summary_path"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Existing separatrix-normal search summary {path} is missing required columns: {missing}")
    ranks = pd.to_numeric(frame["normal_rank"], errors="coerce")
    invalid = ~np.isfinite(ranks.to_numpy(float))
    if invalid.any():
        bad_rows = np.flatnonzero(invalid).tolist()
        raise ValueError(f"Existing separatrix-normal search summary {path} has nonfinite normal_rank values in rows: {bad_rows}")
    frame["normal_rank"] = ranks
    if "recommended" not in frame.columns:
        frame["recommended"] = False
    else:
        frame["recommended"] = frame["recommended"].map(_as_bool)
    if "recommendation_eligible" not in frame.columns:
        frame["recommendation_eligible"] = False
    else:
        frame["recommendation_eligible"] = frame["recommendation_eligible"].map(_as_bool)
    frame = _resolve_existing_summary_paths(frame, path)
    for index, raw in frame["normal_summary_path"].items():
        if not _is_nonempty_path(raw):
            raise ValueError(f"Candidate row {index} in existing summary {path} has no normal_summary_path.")
    return frame.sort_values("normal_rank", kind="stable").reset_index(drop=True)


def _merge_search_table(frame: pd.DataFrame, path_raw: str | None, prefix: str, key: str = "cluster_index") -> pd.DataFrame:
    if not path_raw:
        return frame
    path = Path(path_raw)
    if not path.exists():
        raise FileNotFoundError(f"Configured search-result CSV does not exist: {path}")
    imported = pd.read_csv(path)
    if key not in imported.columns:
        raise ValueError(f"Search-result CSV {path} must contain {key!r}.")
    columns = [key] + [column for column in imported.columns if column != key]
    imported = imported[columns].rename(columns={column: f"{prefix}{column}" for column in columns if column != key})
    return frame.merge(imported, on=key, how="left")


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y"}
    return bool(value) and not (isinstance(value, float) and np.isnan(value))


def _numeric(frame: pd.DataFrame, column: str, default=np.nan) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce") if column in frame else pd.Series(default, index=frame.index, dtype=float)


def _rank(frame: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    ranking = cfg["ranking"]
    primary = str(ranking.get("primary_metric", "validation_mse_from_half"))
    validation_metric = _numeric(frame, primary)
    train_metric = _numeric(frame, "train_mse_from_half")
    validated = _numeric(frame, "validation_mse_from_half").notna() & frame.get("validation_available", False).map(_as_bool) if "validation_available" in frame else pd.Series(False, index=frame.index)
    frame["selection_metric_source"] = np.where(validated, "validation", "train")
    frame["selection_metric"] = validation_metric.where(validated, train_metric)
    normal_success = frame.get("success", False).map(_as_bool) if "success" in frame else pd.Series(False, index=frame.index)
    eligible = np.isfinite(frame["selection_metric"].to_numpy(float))
    if ranking.get("require_normal_success", True):
        eligible &= normal_success.to_numpy()
    rate_path = cfg["cv_search"].get("rate_convergence_path")
    rate_available = bool(rate_path) and "rate_converged" in frame.columns
    rate_required = bool(cfg["cv_search"].get("require_rate_converged_for_recommendation", True))
    rate_ok = frame.get("rate_converged", False).map(_as_bool).to_numpy() if "rate_converged" in frame else np.ones(len(frame), dtype=bool)
    cluster_rows = frame["source_type"].eq("cluster").to_numpy() if "source_type" in frame else np.ones(len(frame), dtype=bool)
    if rate_required:
        eligible &= ~(cluster_rows & rate_available) | rate_ok
        if "source_type" in frame.columns:
            additional_flags = (~cluster_rows) & frame["rate_converged"].notna().to_numpy() if "rate_converged" in frame else np.zeros(len(frame), dtype=bool)
            eligible &= ~additional_flags | rate_ok
    frame["recommendation_eligible"] = eligible
    frame["_validated_sort"] = (~validated).astype(int)
    frame["_metric_sort"] = frame["selection_metric"].fillna(np.inf)
    frame["_std_sort"] = _numeric(frame, "validation_std_q").where(validated, _numeric(frame, "train_std_q")).fillna(np.inf)
    frame["_size_sort"] = _numeric(frame, "n_cvs_active").fillna(np.inf)
    frame["_cluster_sort"] = _numeric(frame, "cluster_index").fillna(np.inf)
    eligible_indices = frame.index[frame["recommendation_eligible"]].tolist()
    eligible_indices.sort(key=lambda i: (int(frame.loc[i, "_validated_sort"]) if ranking.get("prefer_validated", True) else 0, float(frame.loc[i, "_metric_sort"]), float(frame.loc[i, "_std_sort"]), float(frame.loc[i, "_size_sort"]) if ranking.get("tie_breaker_smaller_set", True) else 0, float(frame.loc[i, "_cluster_sort"]), str(frame.loc[i].get("label", ""))))
    ineligible_indices = [i for i in frame.index if i not in set(eligible_indices)]
    ineligible_indices.sort(key=lambda i: (float(frame.loc[i, "_metric_sort"]), float(frame.loc[i, "_cluster_sort"]), str(frame.loc[i].get("label", ""))))
    order = eligible_indices + ineligible_indices
    frame = frame.loc[order].reset_index(drop=True)
    frame["normal_rank"] = np.arange(1, len(frame) + 1)
    frame["recommended"] = False
    if eligible_indices:
        frame.loc[0, "recommended"] = True
    return frame.drop(columns=["_validated_sort", "_metric_sort", "_std_sort", "_size_sort", "_cluster_sort"], errors="ignore")


def _write_recommended(frame: pd.DataFrame, path: Path) -> None:
    selected: list[str] = []
    recommended = frame[frame["recommended"].astype(bool)]
    if not recommended.empty:
        for cv in str(recommended.iloc[0].get("cvs", "")).split(";"):
            cv = cv.strip()
            if cv and cv not in selected:
                selected.append(cv)
    pd.DataFrame({"selected_cv": selected}).to_csv(path, index=False)
    if not selected:
        warnings.warn("No eligible separatrix-normal candidate was found; recommendation CSV is empty.", UserWarning)


def _bbox_overlap_area(first, second) -> float:
    left = max(first.x0, second.x0)
    right = min(first.x1, second.x1)
    bottom = max(first.y0, second.y0)
    top = min(first.y1, second.y1)
    return max(0.0, right - left) * max(0.0, top - bottom)


def _annotation_offsets(max_attempts: int, vertical_step_points: float):
    offsets = []
    for index in range(max(1, int(max_attempts))):
        if index == 0:
            vertical = vertical_step_points / 2.0
        else:
            magnitude = vertical_step_points * ((index + 1) // 2 + 0.5)
            vertical = magnitude if index % 2 else -magnitude
        offsets.append((4.0, vertical))
    return offsets


def _place_non_overlapping_annotations(
    fig,
    ax,
    points,
    labels=None,
    *,
    fontsize=9,
    max_attempts=40,
    vertical_step_points=8,
):
    """Place point labels using rendered bounding boxes and deterministic offsets."""
    if labels is None:
        labels = [point[2] for point in points]
        points = [(point[0], point[1]) for point in points]

    candidates = []
    for point, label in zip(points, labels):
        x, y = float(point[0]), float(point[1])
        if np.isfinite(x) and np.isfinite(y):
            candidates.append((x, y, str(label)))

    annotations = []
    accepted_boxes = []
    renderer = None
    vertical_offsets = _annotation_offsets(max_attempts, vertical_step_points)
    for x, y, label in candidates:
        annotation = ax.annotate(
            label,
            (x, y),
            xytext=(4.0, 4.0),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=fontsize,
            annotation_clip=False,
            zorder=5,
            arrowprops={"arrowstyle": "-", "linewidth": 0.5, "color": "0.5"},
        )
        best = None
        for horizontal_offset, sign in ((4.0, 1), (-4.0, -1)):
            offsets = vertical_offsets if sign == 1 else [(xoff, yoff) for xoff, yoff in vertical_offsets]
            for attempt, (_, vertical_offset) in enumerate(offsets):
                ha = "left" if sign == 1 else "right"
                va = "bottom" if vertical_offset >= 0 else "top"
                annotation.set_position((horizontal_offset, vertical_offset))
                annotation.set_ha(ha)
                annotation.set_va(va)
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                bbox = annotation.get_window_extent(renderer).expanded(1.02, 1.08)
                overlap = sum(_bbox_overlap_area(bbox, previous) for previous in accepted_boxes)
                candidate = (overlap, attempt + (0 if sign == 1 else max_attempts), bbox, horizontal_offset, vertical_offset, ha, va)
                if best is None or candidate[0] < best[0]:
                    best = candidate
                if overlap == 0:
                    break
            if best is not None and best[0] == 0:
                break
        assert best is not None
        _, _, bbox, horizontal_offset, vertical_offset, ha, va = best
        annotation.set_position((horizontal_offset, vertical_offset))
        annotation.set_ha(ha)
        annotation.set_va(va)
        if horizontal_offset == 4.0 and abs(vertical_offset) <= vertical_step_points / 2:
            annotation.arrowprops = None
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        accepted_boxes.append(annotation.get_window_extent(renderer).expanded(1.02, 1.08))
        annotations.append(annotation)
        if best[0] > 0:
            warnings.warn(f"Could not place candidate label without overlap: {label!r}", UserWarning)
    return annotations


def _plot(frame: pd.DataFrame, cfg: dict[str, Any], output_path: Path) -> None:
    set_plot_style(cfg)
    plot_cfg = cfg["plot"]
    figsize = tuple(plot_cfg.get("figsize", [3.0, 2.4]))
    fig, ax = publication_subplots(cfg, figsize=figsize, axes_aspect=figsize[0] / figsize[1])
    try:
        x = np.arange(len(frame))
        metric = pd.to_numeric(frame["selection_metric"], errors="coerce").to_numpy(float)
        colors = ["C2" if bool(row["recommended"]) else "C0" if bool(row["recommendation_eligible"]) else "0.65" for _, row in frame.iterrows()]
        finite = np.isfinite(metric)
        ax.scatter(x[finite], metric[finite], c=np.asarray(colors)[finite], s=28, zorder=3)
        ax.margins(x=0.05, y=0.12)

        annotation_rows = list(frame.index[frame["recommended"].astype(bool)])
        annotation_rows.extend(index for index in frame.index if index not in annotation_rows)
        points, labels = [], []
        for index in annotation_rows:
            row = frame.loc[index]
            if not np.isfinite(metric[index]):
                continue
            label = str(row.get("label", f"candidate {index + 1}"))
            active = row.get("n_cvs_active", "?")
            max_length = int(plot_cfg.get("max_label_length", 80))
            if len(label) > max_length:
                label = label[: max_length - 1] + "…"
            if _as_bool(row.get("rate_converged", False)):
                label += " [rate]"
            points.append((x[index], metric[index]))
            labels.append(f"{label} ({active})")

        ax.set_xticks(x)
        ax.set_xticklabels([str(rank) for rank in frame["normal_rank"]])
        ax.set_xlabel("Candidate normal rank")
        ax.set_ylabel(plot_cfg.get("ylabel", "Validation MSE from q = 0.5"))
        ax.grid(axis="y", alpha=0.25)
        _place_non_overlapping_annotations(
            fig,
            ax,
            points,
            labels,
            fontsize=plot_fontsize(cfg, "annotation_fontsize"),
            max_attempts=int(plot_cfg.get("annotation_max_attempts", 40)),
            vertical_step_points=float(plot_cfg.get("annotation_vertical_step", 8)),
        )
        save_figure(fig, output_path, cfg)
    finally:
        plt.close(fig)


def _distribution_output_path(cfg: dict[str, Any], ranking_output_path: Path) -> Path:
    configured = cfg.get("distribution_plot", {}).get("output_path")
    if configured:
        path = Path(configured)
        return path if path.is_absolute() else Path(cfg["output_dir"]) / path
    root = ranking_output_path.with_suffix("")
    return root.with_name(root.name + "_q_distributions").with_suffix(".pdf")


def _distribution_legend_output_path(cfg: dict[str, Any], distribution_path: Path) -> Path:
    configured = cfg.get("distribution_plot", {}).get("legend", {}).get("output_path")
    if configured:
        path = Path(configured)
        return path if path.is_absolute() else Path(cfg["output_dir"]) / path
    root = distribution_path.with_suffix("")
    return root.with_name(root.name + "_legend").with_suffix(".pdf")


def _validate_distribution_config(cfg: dict[str, Any]) -> None:
    plot_cfg = cfg["distribution_plot"]
    bins = plot_cfg.get("bins", 60)
    try:
        bins_value = float(bins)
    except (TypeError, ValueError) as exc:
        raise ValueError("distribution_plot.bins must be a positive integer.") from exc
    if isinstance(bins, bool) or not np.isfinite(bins_value) or bins_value != int(bins_value) or int(bins_value) <= 0:
        raise ValueError("distribution_plot.bins must be a positive integer.")
    hist_range = plot_cfg.get("range", [0.0, 1.0])
    if hist_range is None:
        raise ValueError("distribution_plot.range must contain exactly two values.")
    try:
        range_length = len(hist_range)
    except TypeError as exc:
        raise ValueError("distribution_plot.range must contain exactly two values.") from exc
    if range_length != 2:
        raise ValueError("distribution_plot.range must contain exactly two values.")
    try:
        q_min, q_max = (float(value) for value in hist_range)
    except (TypeError, ValueError) as exc:
        raise ValueError("distribution_plot.range must contain finite numbers.") from exc
    if not np.isfinite(q_min) or not np.isfinite(q_max) or q_min >= q_max:
        raise ValueError("distribution_plot.range must contain finite values with lower < upper.")
    figsize = plot_cfg.get("figsize", [3.0, 2.4])
    if figsize is None:
        raise ValueError("distribution_plot.figsize must contain exactly two values.")
    try:
        figsize_length = len(figsize)
    except TypeError as exc:
        raise ValueError("distribution_plot.figsize must contain exactly two values.") from exc
    if figsize_length != 2:
        raise ValueError("distribution_plot.figsize must contain exactly two values.")
    try:
        width, height = (float(value) for value in figsize)
    except (TypeError, ValueError) as exc:
        raise ValueError("distribution_plot.figsize must contain finite positive values.") from exc
    if not np.isfinite(width) or not np.isfinite(height) or width <= 0 or height <= 0:
        raise ValueError("distribution_plot.figsize must contain finite positive values.")


def _normal_values_path(row: dict[str, Any]) -> Path:
    label = str(row.get("label", "<unnamed candidate>"))
    summary_path = Path(str(row["normal_summary_path"]))
    raw = row.get("values_path")
    raw_valid = raw is not None and str(raw).strip() and str(raw).lower() != "nan"
    candidates = []
    if raw_valid:
        raw_path = Path(str(raw))
        candidates.append(raw_path)
        if not raw_path.is_absolute():
            candidates.append(summary_path.parent / raw_path)
    else:
        name = summary_path.name
        if name.endswith("_separatrix_normal_summary.csv"):
            values_name = name.replace("_separatrix_normal_summary.csv", "_separatrix_normal_values.csv")
        elif name.endswith("_summary.csv"):
            values_name = name[:-len("_summary.csv")] + "_values.csv"
        else:
            values_name = summary_path.stem + "_values.csv"
        candidates.append(summary_path.with_name(values_name))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    expected = candidates[-1] if candidates else summary_path.with_name(summary_path.stem + "_values.csv")
    raise FileNotFoundError(f"Values CSV for candidate {label!r} could not be resolved; expected {expected}.")


def _normal_coefficients_path(row: dict[str, Any]) -> Path:
    """Resolve a candidate coefficient CSV, including summaries from older runs."""
    label = str(row.get("label", "<unnamed candidate>"))
    summary_path = Path(str(row["normal_summary_path"]))
    candidates: list[Path] = []
    raw = row.get("coefficients_path")
    if _is_nonempty_path(raw):
        raw_path = Path(str(raw))
        candidates.append(raw_path)
        if not raw_path.is_absolute():
            candidates.append(summary_path.parent / raw_path)

    name = summary_path.name
    if name.endswith("_separatrix_normal_summary.csv"):
        coefficients_name = name.replace("_separatrix_normal_summary.csv", "_separatrix_normal_coefficients.csv")
    elif name.endswith("_summary.csv"):
        coefficients_name = name[:-len("_summary.csv")] + "_coefficients.csv"
    else:
        coefficients_name = summary_path.stem + "_coefficients.csv"
    candidates.append(summary_path.with_name(coefficients_name))

    seen: set[Path] = set()
    unique_candidates = [candidate for candidate in candidates if not (candidate in seen or seen.add(candidate))]
    for candidate in unique_candidates:
        if candidate.exists():
            return candidate
    expected = ", ".join(str(candidate) for candidate in unique_candidates)
    raise FileNotFoundError(
        f"Coefficient CSV for candidate {label!r} could not be resolved from summary {summary_path}; "
        f"expected one of: {expected}."
    )


def _load_candidate_coefficients(row: dict[str, Any]) -> dict[str, Any]:
    """Load signed standardized coefficients in the order stored by the candidate."""
    path = _normal_coefficients_path(row)
    try:
        coefficients = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        label = str(row.get("label", "<unnamed candidate>"))
        raise ValueError(f"Coefficient CSV for candidate {label!r} at {path} is empty and has no required columns.") from exc
    required = {"cv", "coefficient_standardized"}
    missing = sorted(required.difference(coefficients.columns))
    label = str(row.get("label", "<unnamed candidate>"))
    if missing:
        raise ValueError(f"Coefficient CSV for candidate {label!r} at {path} is missing columns: {missing}")
    if coefficients.empty:
        raise ValueError(f"Coefficient CSV for candidate {label!r} at {path} contains no data rows.")
    values = pd.to_numeric(coefficients["coefficient_standardized"], errors="coerce")
    invalid = ~np.isfinite(values.to_numpy(float))
    if invalid.any():
        bad_rows = np.flatnonzero(invalid).tolist()
        raise ValueError(
            f"Coefficient CSV for candidate {label!r} at {path} has nonnumeric or nonfinite "
            f"coefficient_standardized values in rows: {bad_rows}"
        )
    cv_labels = coefficients["cv"].astype(str).tolist()
    coefficient_values = values.to_numpy(float)
    rank = row.get("normal_rank", np.nan)
    return {
        "label": label,
        "normal_rank": rank,
        "rank": rank,
        "path": path,
        "coefficients_path": path,
        "cv": cv_labels,
        "cv_labels": cv_labels,
        "coefficient_standardized": coefficient_values,
        "coefficient_values": coefficient_values,
    }


def _weighted_probability_histogram(q: np.ndarray, weights: np.ndarray, edges: np.ndarray, label: str):
    q = np.asarray(q, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid = np.isfinite(q) & np.isfinite(weights) & (weights >= 0)
    in_range = valid & (q >= edges[0]) & (q <= edges[-1])
    excluded = int(np.count_nonzero(valid & ~in_range))
    q, weights = q[in_range], weights[in_range]
    total = float(np.sum(weights))
    if total <= 0 or not np.isfinite(total):
        raise ValueError(f"Candidate {label!r} has zero total conditional weight in the configured distribution range.")
    if excluded:
        warnings.warn(f"Excluded {excluded} out-of-range q values for candidate {label!r}.", UserWarning)
    counts, _ = np.histogram(q, bins=edges, weights=weights)
    return counts / float(np.sum(counts)), excluded


def _load_candidate_distribution(row: dict[str, Any], cfg: dict[str, Any], edges: np.ndarray) -> dict[str, Any]:
    path = _normal_values_path(row)
    values = pd.read_csv(path)
    required = {"split", "q_full", "conditional_weight"}
    missing = sorted(required.difference(values.columns))
    if missing:
        raise ValueError(f"Values CSV for candidate {row.get('label', '<unnamed>')!r} is missing columns: {missing}")
    split = values["split"].astype(str).str.lower()
    weight = pd.to_numeric(values["conditional_weight"], errors="coerce")
    validation_mask = split.eq("validation") & np.isfinite(weight.to_numpy()) & (weight.to_numpy() > 0)
    train_mask = split.eq("train") & np.isfinite(weight.to_numpy()) & (weight.to_numpy() > 0)
    if _as_bool(row.get("validation_available", False)) and validation_mask.any():
        selected_split, mask = "validation", validation_mask
    elif train_mask.any():
        selected_split, mask = "train", train_mask
    else:
        label = str(row.get("label", "<unnamed candidate>"))
        raise ValueError(f"Candidate {label!r} has neither validation nor training rows with finite positive conditional weight.")
    q = pd.to_numeric(values.loc[mask, "q_full"], errors="coerce").to_numpy(float)
    weights = weight.loc[mask].to_numpy(float)
    probability, excluded = _weighted_probability_histogram(q, weights, edges, str(row.get("label", "<unnamed candidate>")))
    return {"label": str(row.get("label", "<unnamed candidate>")), "split": selected_split, "probability": probability, "edges": edges, "path": path, "excluded": excluded}


def _style_cycle(length: int):
    palette = sns.color_palette("colorblind", 10)
    linestyles = ["-", "--", ":", "-."]
    return [(palette[index % len(palette)], linestyles[(index // len(palette)) % len(linestyles)]) for index in range(max(length, 1))]


def _plot_distributions(frame: pd.DataFrame, cfg: dict[str, Any], ranking_output_path: Path) -> tuple[Path, Path | None]:
    _validate_distribution_config(cfg)
    plot_cfg = cfg["distribution_plot"]
    q_min, q_max = (float(value) for value in plot_cfg["range"])
    edges = np.linspace(q_min, q_max, int(plot_cfg["bins"]) + 1)
    records = []
    for index, (_, row) in enumerate(frame.iterrows()):
        record = _load_candidate_distribution(row.to_dict(), cfg, edges)
        frame.loc[index, "distribution_split"] = record["split"]
        records.append(record)
    output_path = _distribution_output_path(cfg, ranking_output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    set_plot_style(cfg)
    figsize = tuple(plot_cfg.get("figsize", [3.0, 2.4]))
    fig, ax = publication_subplots(cfg, figsize=figsize, axes_aspect=figsize[0] / figsize[1])
    legend_handles, legend_labels = [], []
    try:
        for record, (color, linestyle) in zip(records, _style_cycle(len(records))):
            ax.stairs(record["probability"], record["edges"], label=record["label"], color=color, linestyle=linestyle, linewidth=plot_linewidth(cfg), fill=False)
        ax.set_xlabel(plot_cfg.get("x_label", r"$q$"))
        ax.set_ylabel(plot_cfg.get("y_label", "Weighted cond. probability"))
        if plot_cfg.get("title"):
            ax.set_title(plot_cfg["title"])
        ax.set_xlim(q_min, q_max)
        leg_cfg = plot_cfg.get("legend", {})
        if leg_cfg.get("enabled", True) and not leg_cfg.get("save_separate", False):
            ax.legend(fontsize=leg_cfg.get("fontsize", 7), ncols=leg_cfg.get("ncols", 2), columnspacing=leg_cfg.get("columnspacing", 0.8), loc=leg_cfg.get("loc", "best"), frameon=False)
        if leg_cfg.get("enabled", True) and leg_cfg.get("save_separate", False):
            legend_handles, legend_labels = ax.get_legend_handles_labels()
        save_figure(fig, output_path, cfg)
    finally:
        plt.close(fig)

    legend_path = None
    leg_cfg = plot_cfg.get("legend", {})
    if leg_cfg.get("enabled", True) and leg_cfg.get("save_separate", False):
        if legend_handles:
            legend_path = _distribution_legend_output_path(cfg, output_path)
            legend_path.parent.mkdir(parents=True, exist_ok=True)
            legend_size = tuple(leg_cfg.get("separate_figsize", [7.0, 1.4]))
            legend_fig, legend_ax = publication_subplots(cfg, figsize=legend_size, axes_aspect=legend_size[0] / legend_size[1])
            try:
                legend_ax.axis("off")
                legend_ax.legend(legend_handles, legend_labels, fontsize=leg_cfg.get("fontsize", 7), ncols=leg_cfg.get("ncols", 2), columnspacing=leg_cfg.get("columnspacing", 0.8), loc=leg_cfg.get("separate_loc", "center"), frameon=False)
                save_figure(legend_fig, legend_path, cfg)
            finally:
                plt.close(legend_fig)
    return output_path, legend_path


def _coefficients_output_path(cfg: dict[str, Any], ranking_output_path: Path) -> Path:
    configured = cfg.get("coefficients_plot", {}).get("output_path")
    if configured:
        path = Path(configured)
        return path if path.is_absolute() else Path(cfg["output_dir"]) / path
    root = ranking_output_path.with_suffix("")
    return root.with_name(root.name + "_coefficients").with_suffix(".pdf")


def _validate_coefficients_config(cfg: dict[str, Any]) -> None:
    plot_cfg = cfg.get("coefficients_plot", {})
    ncols = plot_cfg.get("ncols", 3)
    if isinstance(ncols, bool) or not isinstance(ncols, (int, np.integer)) or int(ncols) <= 0:
        raise ValueError("coefficients_plot.ncols must be a positive integer.")
    subplot_size = plot_cfg.get("subplot_size", [2.2, 1.7])
    try:
        subplot_size_length = len(subplot_size)
    except TypeError as exc:
        raise ValueError("coefficients_plot.subplot_size must contain exactly two positive finite values.") from exc
    if subplot_size is None or subplot_size_length != 2:
        raise ValueError("coefficients_plot.subplot_size must contain exactly two positive finite values.")
    try:
        width, height = (float(value) for value in subplot_size)
    except (TypeError, ValueError) as exc:
        raise ValueError("coefficients_plot.subplot_size must contain exactly two positive finite values.") from exc
    if not np.isfinite(width) or not np.isfinite(height) or width <= 0 or height <= 0:
        raise ValueError("coefficients_plot.subplot_size must contain exactly two positive finite values.")
    figsize = plot_cfg.get("figsize")
    if figsize is not None:
        try:
            figsize_length = len(figsize)
        except TypeError as exc:
            raise ValueError("coefficients_plot.figsize must contain exactly two positive finite values.") from exc
        if figsize_length != 2:
            raise ValueError("coefficients_plot.figsize must contain exactly two positive finite values.")
        try:
            explicit_width, explicit_height = (float(value) for value in figsize)
        except (TypeError, ValueError) as exc:
            raise ValueError("coefficients_plot.figsize must contain exactly two positive finite values.") from exc
        if not np.isfinite(explicit_width) or not np.isfinite(explicit_height) or explicit_width <= 0 or explicit_height <= 0:
            raise ValueError("coefficients_plot.figsize must contain exactly two positive finite values.")
    try:
        bar_width = float(plot_cfg.get("bar_width", 0.8))
    except (TypeError, ValueError) as exc:
        raise ValueError("coefficients_plot.bar_width must be finite and strictly positive.") from exc
    if not np.isfinite(bar_width) or bar_width <= 0:
        raise ValueError("coefficients_plot.bar_width must be finite and strictly positive.")
    for key in ("wspace", "hspace"):
        try:
            value = float(plot_cfg.get(key, 0.0))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"coefficients_plot.{key} must be finite and nonnegative.") from exc
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"coefficients_plot.{key} must be finite and nonnegative.")
    _validate_shared_label_layout(plot_cfg, "coefficients_plot")


def _validate_shared_label_layout(plot_cfg: dict[str, Any], prefix: str) -> None:
    defaults = {"ylabel_x": 0.02, "left": 0.12, "right": 0.98, "bottom": 0.12, "top": 0.98}
    values = {}
    for key, default in defaults.items():
        try:
            value = float(plot_cfg.get(key, default))
        except (TypeError, ValueError) as exc:
            if key == "ylabel_x":
                raise ValueError(f"{prefix}.ylabel_x must be finite and between 0 and 1.") from exc
            raise ValueError(f"{prefix}.{key} must be a finite value between 0 and 1.") from exc
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            if key == "ylabel_x":
                raise ValueError(f"{prefix}.ylabel_x must be finite and between 0 and 1.")
            raise ValueError(f"{prefix}.{key} must be a finite value between 0 and 1.")
        values[key] = value
    if values["left"] >= values["right"]:
        raise ValueError(f"{prefix}.left must be smaller than {prefix}.right.")
    if values["bottom"] >= values["top"]:
        raise ValueError(f"{prefix}.bottom must be smaller than {prefix}.top.")


def _resolve_multipanel_figsize(plot_cfg: dict[str, Any], ncols: int, nrows: int) -> tuple[float, float]:
    explicit = plot_cfg.get("figsize")
    if explicit is not None:
        return float(explicit[0]), float(explicit[1])
    width, height = (float(value) for value in plot_cfg.get("subplot_size", [2.2, 1.7]))
    return ncols * width, nrows * height


def _save_explicit_layout_figure(fig, output_path: Path, cfg: dict[str, Any]) -> None:
    """Save a manually spaced multipanel figure without a second tight-layout pass."""
    layout = cfg.get("plot_layout") if isinstance(cfg, dict) else None
    save_cfg = cfg
    if isinstance(layout, dict) and layout.get("tight_layout", False):
        save_cfg = copy.deepcopy(cfg)
        save_cfg.setdefault("plot_layout", {})["tight_layout"] = False
    save_figure(fig, output_path, save_cfg)


def _plot_coefficients_comparison(
    frame: pd.DataFrame,
    cfg: dict[str, Any],
    ranking_output_path: Path,
) -> Path:
    """Plot signed standardized coefficient vectors for all ranked candidates."""
    _validate_coefficients_config(cfg)
    plot_cfg = cfg.get("coefficients_plot", {})
    ordered = _order_candidates_by_cluster_index(frame)
    records = [_load_candidate_coefficients(row.to_dict()) for _, row in ordered.iterrows()]
    if not records:
        raise ValueError("Coefficient comparison requires at least one candidate.")
    ncols = int(plot_cfg.get("ncols", 3))
    nrows = int(np.ceil(len(records) / ncols))
    figsize = _resolve_multipanel_figsize(plot_cfg, ncols, nrows)
    bar_width = float(plot_cfg.get("bar_width", 0.8))
    max_n_coefficients = max(len(record["coefficient_values"]) for record in records)
    common_xlim = (-0.5, max_n_coefficients - 0.5)
    output_path = _coefficients_output_path(cfg, ranking_output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    set_plot_style(cfg)
    # A caller that supplies only the historical explicit multipanel figsize
    # is treated as a legacy layout request.  Normal application configs carry
    # the publication block (and therefore use the publication path).
    figure_cfg = cfg
    if "publication" not in cfg and "plot_style" not in cfg and plot_cfg.get("figsize") is not None:
        figure_cfg = copy.deepcopy(cfg)
        figure_cfg["plot_style"] = {"mode": "flexible"}
    fig, axes = publication_subplots(
        figure_cfg,
        nrows,
        ncols,
        figsize=figsize,
        axes_aspect=figsize[0] / figsize[1],
        sharey=True,
        squeeze=False,
    )
    try:
        all_values = np.concatenate([record["coefficient_values"] for record in records]) if records else np.array([], dtype=float)
        max_abs = float(np.max(np.abs(all_values))) if len(all_values) else 0.0
        limit = 1.05 * max_abs if max_abs > 0 else 1.0
        max_label_length = max(1, int(plot_cfg.get("max_label_length", 28)))
        for index, record in enumerate(records):
            row_index, column_index = divmod(index, ncols)
            ax = axes[row_index, column_index]
            values = record["coefficient_values"]
            x = np.arange(len(values))
            ax.bar(x, values, width=bar_width, color="C0")
            ax.set_xlim(common_xlim)
            ax.axhline(0, color="k", lw=plot_linewidth(cfg))
            ax.set_xticks(x)
            ax.set_xticklabels(
                [get_cv_label(label, cfg, mode="feature") for label in record["cv_labels"]],
                rotation=float(plot_cfg.get("xtick_rotation", 75)),
                ha="right",
                fontsize=plot_cfg.get("tick_fontsize", 6),
            )
            ax.tick_params(axis="y", labelsize=plot_cfg.get("tick_fontsize", 6), labelleft=column_index == 0)
            ax.set_ylim(-limit, limit)
            ax.text(
                0.02,
                0.98,
                _candidate_panel_label(ordered.iloc[index].to_dict(), max_label_length),
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=plot_cfg.get("panel_label_fontsize", 7),
            )
        for index in range(len(records), nrows * ncols):
            axes.flat[index].set_visible(False)
        fig.supylabel(
            str(plot_cfg.get("y_label", "Standardised coefficient")),
            x=float(plot_cfg.get("ylabel_x", 0.02)),
            fontsize=plot_fontsize(cfg, "axes_labelsize", 12.0),
        )
        fig.subplots_adjust(
            left=float(plot_cfg.get("left", 0.12)),
            right=float(plot_cfg.get("right", 0.98)),
            bottom=float(plot_cfg.get("bottom", 0.20)),
            top=float(plot_cfg.get("top", 0.98)),
            wspace=float(plot_cfg.get("wspace", 0.25)),
            hspace=float(plot_cfg.get("hspace", 0.55)),
        )
        _save_explicit_layout_figure(fig, output_path, figure_cfg)
    finally:
        plt.close(fig)
    return output_path


def _coordinate_output_path(cfg: dict[str, Any], ranking_output_path: Path) -> Path:
    configured = cfg.get("coordinate_plot", {}).get("output_path")
    if configured:
        path = Path(configured)
        return path if path.is_absolute() else Path(cfg["output_dir"]) / path
    root = ranking_output_path.with_suffix("")
    return root.with_name(root.name + "_coordinates").with_suffix(".pdf")


def _validate_coordinate_config(cfg: dict[str, Any]) -> None:
    plot_cfg = cfg.get("coordinate_plot", {})
    ncols = plot_cfg.get("ncols", 3)
    if isinstance(ncols, bool) or not isinstance(ncols, (int, np.integer)) or int(ncols) <= 0:
        raise ValueError("coordinate_plot.ncols must be a positive integer.")
    for key in ("figsize", "subplot_size"):
        values = plot_cfg.get(key, [2.2, 1.7] if key == "subplot_size" else None)
        if key == "figsize" and values is None:
            continue
        try:
            length = len(values)
        except TypeError as exc:
            raise ValueError(f"coordinate_plot.{key} must contain exactly two positive finite values.") from exc
        if length != 2:
            raise ValueError(f"coordinate_plot.{key} must contain exactly two positive finite values.")
        try:
            width, height = (float(value) for value in values)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"coordinate_plot.{key} must contain exactly two positive finite values.") from exc
        if not np.isfinite(width) or not np.isfinite(height) or width <= 0 or height <= 0:
            raise ValueError(f"coordinate_plot.{key} must contain exactly two positive finite values.")
    bins = plot_cfg.get("bins", 50)
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or int(bins) < 2:
        raise ValueError("coordinate_plot.bins must be an integer greater than or equal to 2.")
    defaults = {"marker_size": 2.5, "panel_label_fontsize": 7, "tick_fontsize": 6}
    for key in ("marker_size", "panel_label_fontsize", "tick_fontsize"):
        try:
            value = float(plot_cfg.get(key, defaults[key]))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"coordinate_plot.{key} must be finite and strictly positive.") from exc
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"coordinate_plot.{key} must be finite and strictly positive.")
    max_label_length = plot_cfg.get("max_label_length", 28)
    if isinstance(max_label_length, bool) or not isinstance(max_label_length, (int, np.integer)) or int(max_label_length) <= 0:
        raise ValueError("coordinate_plot.max_label_length must be a positive integer.")
    for key in ("wspace", "hspace"):
        try:
            value = float(plot_cfg.get(key, 0.0))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"coordinate_plot.{key} must be finite and nonnegative.") from exc
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"coordinate_plot.{key} must be finite and nonnegative.")
    y_range = plot_cfg.get("y_range", [0.0, 1.0])
    try:
        y_length = len(y_range)
    except TypeError as exc:
        raise ValueError("coordinate_plot.y_range must contain exactly two finite values with lower < upper.") from exc
    if y_length != 2:
        raise ValueError("coordinate_plot.y_range must contain exactly two finite values with lower < upper.")
    try:
        y_min, y_max = (float(value) for value in y_range)
    except (TypeError, ValueError) as exc:
        raise ValueError("coordinate_plot.y_range must contain exactly two finite values with lower < upper.") from exc
    if not np.isfinite(y_min) or not np.isfinite(y_max) or y_min >= y_max:
        raise ValueError("coordinate_plot.y_range must contain exactly two finite values with lower < upper.")
    legend = plot_cfg.get("legend", {})
    if legend.get("enabled", True):
        legend_ncols = legend.get("ncols", 4)
        if isinstance(legend_ncols, bool) or not isinstance(legend_ncols, (int, np.integer)) or int(legend_ncols) <= 0:
            raise ValueError("coordinate_plot.legend.ncols must be a positive integer.")
    _validate_shared_label_layout(plot_cfg, "coordinate_plot")


def _load_candidate_summary_row(row: dict[str, Any]) -> tuple[dict[str, Any], Path]:
    label = str(row.get("label", "<unnamed candidate>"))
    raw_path = row.get("normal_summary_path")
    if not _is_nonempty_path(raw_path):
        raise ValueError(f"Candidate {label!r} has no normal_summary_path for coordinate metadata.")
    summary_path = Path(str(raw_path))
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary for candidate {label!r} does not exist: {summary_path}")
    try:
        summary = pd.read_csv(summary_path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Summary for candidate {label!r} is empty: {summary_path}") from exc
    if summary.empty:
        raise ValueError(f"Summary for candidate {label!r} is empty: {summary_path}")
    return summary.iloc[0].to_dict(), summary_path


def _load_candidate_coordinate(row: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    label = str(row.get("label", "<unnamed candidate>"))
    values_path = _normal_values_path(row)
    try:
        values = pd.read_csv(values_path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Values CSV for candidate {label!r} at {values_path} is empty.") from exc
    required = {"split", "q_full", "equilibrium_weight", "projected_coordinate"}
    missing = sorted(required.difference(values.columns))
    if missing:
        raise ValueError(f"Values CSV for candidate {label!r} at {values_path} is missing columns: {missing}")
    numeric = {}
    for column in ("q_full", "equilibrium_weight", "projected_coordinate"):
        numeric[column] = pd.to_numeric(values[column], errors="coerce")
    if "plane_offset" in values.columns:
        numeric["plane_offset"] = pd.to_numeric(values["plane_offset"], errors="coerce")

    summary_row = None
    summary_path = None
    def summary_metadata() -> tuple[dict[str, Any], Path]:
        nonlocal summary_row, summary_path
        if summary_row is None:
            summary_row, summary_path = _load_candidate_summary_row(row)
        return summary_row, summary_path

    finite_offsets = numeric.get("plane_offset", pd.Series(dtype=float)).dropna().to_numpy(float)
    if len(finite_offsets):
        if not np.allclose(finite_offsets, finite_offsets[0], rtol=1e-10, atol=1e-12):
            raise ValueError(f"Candidate {label!r} has inconsistent plane_offset values in {values_path}.")
        offset = float(finite_offsets[0])
    else:
        offset = _finite_numeric(row.get("plane_offset_standardized"))
        if offset is None:
            candidate_summary, summary_file = summary_metadata()
            offset = _finite_numeric(candidate_summary.get("plane_offset_standardized"))
            if offset is None:
                raise ValueError(f"Candidate {label!r} has no finite plane offset in values or summary {summary_file}.")

    level = _finite_numeric(row.get("level"))
    if level is None:
        candidate_summary, summary_file = summary_metadata()
        level = _finite_numeric(candidate_summary.get("level"))
        if level is None:
            raise ValueError(f"Candidate {label!r} has no finite target level in summary {summary_file}.")

    profiles: dict[str, dict[str, np.ndarray]] = {}
    split_names = values["split"].astype(str).str.lower()
    for split in ("train", "validation"):
        valid = (
            split_names.eq(split).to_numpy()
            & np.isfinite(numeric["projected_coordinate"].to_numpy(float))
            & np.isfinite(numeric["q_full"].to_numpy(float))
            & np.isfinite(numeric["equilibrium_weight"].to_numpy(float))
            & (numeric["equilibrium_weight"].to_numpy(float) > 0)
        )
        if not np.any(valid):
            continue
        centers, means = _weighted_coordinate_profile(
            numeric["projected_coordinate"].to_numpy(float)[valid],
            numeric["q_full"].to_numpy(float)[valid],
            numeric["equilibrium_weight"].to_numpy(float)[valid],
            int(cfg.get("coordinate_plot", {}).get("bins", 50)),
        )
        if len(centers):
            profiles[split] = {"centers": centers, "means": means}
    if not profiles:
        raise ValueError(f"Candidate {label!r} has no usable train or validation rows in {values_path}.")
    return {
        "label": label,
        "cluster_index": _candidate_cluster_index(row),
        "normal_rank": row.get("normal_rank", np.nan),
        "values_path": values_path,
        "level": level,
        "offset": offset,
        "profiles": profiles,
    }


def _plot_coordinate_comparison(
    frame: pd.DataFrame,
    cfg: dict[str, Any],
    ranking_output_path: Path,
) -> Path:
    _validate_coordinate_config(cfg)
    plot_cfg = cfg.get("coordinate_plot", {})
    ordered = _order_candidates_by_cluster_index(frame)
    records = [_load_candidate_coordinate(row.to_dict(), cfg) for _, row in ordered.iterrows()]
    if not records:
        raise ValueError("Coordinate comparison requires at least one candidate.")
    ncols = int(plot_cfg.get("ncols", 3))
    nrows = int(np.ceil(len(records) / ncols))
    figsize = _resolve_multipanel_figsize(plot_cfg, ncols, nrows)
    y_min, y_max = (float(value) for value in plot_cfg.get("y_range", [0.0, 1.0]))
    output_path = _coordinate_output_path(cfg, ranking_output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    set_plot_style(cfg)
    figure_cfg = cfg
    if "publication" not in cfg and "plot_style" not in cfg and plot_cfg.get("figsize") is not None:
        figure_cfg = copy.deepcopy(cfg)
        figure_cfg["plot_style"] = {"mode": "flexible"}
    fig, axes = publication_subplots(
        figure_cfg, nrows, ncols, figsize=figsize, axes_aspect=figsize[0] / figsize[1],
        sharex=False, sharey=True, squeeze=False
    )
    try:
        handles: dict[str, Any] = {}
        bottom_row_by_column = {
            column: max(row for row, candidate_column in (divmod(index, ncols) for index in range(len(records))) if candidate_column == column)
            for column in range(ncols)
            if any(divmod(index, ncols)[1] == column for index in range(len(records)))
        }
        for index, record in enumerate(records):
            row_index, column_index = divmod(index, ncols)
            ax = axes[row_index, column_index]
            for split, color, display in (("train", "C0", "Train"), ("validation", "C1", "Validation")):
                if split not in record["profiles"]:
                    continue
                profile = record["profiles"][split]
                line = ax.plot(profile["centers"], profile["means"], marker="o", ms=float(plot_cfg.get("marker_size", 2.5)), lw=plot_linewidth(cfg), color=color, label=display)[0]
                handles.setdefault(display, line)
            plane = ax.axvline(record["offset"], color="k", linestyle=":", linewidth=plot_linewidth(cfg), label="Optimised plane")
            level_line = ax.axhline(record["level"], color="k", linestyle="--", linewidth=plot_linewidth(cfg), label=fr"$q={record['level']:g}$")
            handles.setdefault("Optimised plane", plane)
            handles.setdefault(fr"$q={record['level']:g}$", level_line)
            ax.set_ylim(y_min, y_max)
            if row_index == bottom_row_by_column[column_index]:
                ax.set_xlabel(plot_cfg.get("x_label", r"$s$"))
            ax.tick_params(axis="both", labelsize=plot_cfg.get("tick_fontsize", 6), labelleft=column_index == 0)
            ax.text(0.02, 0.98, _candidate_panel_label(ordered.iloc[index].to_dict(), int(plot_cfg.get("max_label_length", 28))), transform=ax.transAxes, ha="left", va="top", fontsize=plot_cfg.get("panel_label_fontsize", 7))
        for index in range(len(records), nrows * ncols):
            axes.flat[index].set_visible(False)
        legend_cfg = plot_cfg.get("legend", {})
        if legend_cfg.get("enabled", True):
            fig.legend(list(handles.values()), list(handles.keys()), fontsize=legend_cfg.get("fontsize", 7), ncols=legend_cfg.get("ncols", 4), loc=legend_cfg.get("loc", "lower center"), frameon=False)
            bottom = 0.20
        else:
            bottom = 0.10
        fig.supylabel(
            str(plot_cfg.get("y_label", r"$\langle q\rangle_{\pi,s}$")),
            x=float(plot_cfg.get("ylabel_x", 0.02)),
            fontsize=plot_fontsize(cfg, "axes_labelsize", 12.0),
        )
        fig.subplots_adjust(
            left=float(plot_cfg.get("left", 0.12)),
            right=float(plot_cfg.get("right", 0.98)),
            bottom=float(plot_cfg.get("bottom", bottom)),
            top=float(plot_cfg.get("top", 0.98)),
            wspace=float(plot_cfg.get("wspace", 0.25)),
            hspace=float(plot_cfg.get("hspace", 0.35)),
        )
        _save_explicit_layout_figure(fig, output_path, figure_cfg)
    finally:
        plt.close(fig)
    return output_path


def analyze_normal_search(config: dict[str, Any]) -> pd.DataFrame:
    """Merge, rank, plot, and recommend among normal-direction candidates."""
    cfg = _deep_merge(CONFIG, config)
    existing_summary_raw = cfg.get("existing_results", {}).get("summary_path")
    existing_mode = existing_summary_raw is not None
    if existing_mode:
        frame = _load_existing_search_summary(Path(existing_summary_raw))
    else:
        frame = _load_normal_summaries(cfg)
        search_cfg = cfg["cv_search"]
        frame = _merge_search_table(frame, search_cfg.get("rate_convergence_path"), "rate_")
        frame = _merge_search_table(frame, search_cfg.get("projected_separatrix_summary_path"), "projected_")
        if "rate_converged" not in frame.columns and "configured_rate_converged" in frame.columns:
            frame["rate_converged"] = frame["configured_rate_converged"]
        frame = _rank(frame, cfg)
    output_path, summary_path, recommended_path = _output_paths(cfg)
    _plot(frame, cfg, output_path)
    distribution_path = None
    legend_path = None
    if cfg["distribution_plot"].get("enabled", True):
        distribution_path, legend_path = _plot_distributions(frame, cfg, output_path)
    coefficients_path = None
    if cfg.get("coefficients_plot", {}).get("enabled", True):
        coefficients_path = _plot_coefficients_comparison(frame, cfg, output_path)
    coordinate_path = None
    if cfg.get("coordinate_plot", {}).get("enabled", True):
        coordinate_path = _plot_coordinate_comparison(frame, cfg, output_path)
    if not existing_mode:
        _write_recommended(frame, recommended_path)
        frame.to_csv(summary_path, index=False)
    print(f"Saved -> {output_path}")
    if distribution_path is not None:
        print(f"Saved -> {distribution_path}")
    if legend_path is not None:
        print(f"Saved -> {legend_path}")
    if coefficients_path is not None:
        print(f"Saved -> {coefficients_path}")
    if coordinate_path is not None:
        print(f"Saved -> {coordinate_path}")
    if not existing_mode:
        print(f"Saved -> {summary_path}")
        print(f"Saved -> {recommended_path}")
    return frame


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rank local separatrix-normal analyses from CV-search outputs.")
    parser.add_argument("--config", required=True, help="Aggregate YAML configuration")
    args = parser.parse_args(argv)
    with open(args.config) as handle:
        config = yaml.safe_load(handle) or {}
    analyze_normal_search(config)
    return 0


__all__ = [
    "CONFIG",
    "analyze_normal_search",
    "main",
    "_bbox_overlap_area",
    "_distribution_output_path",
    "_coefficients_output_path",
    "_coordinate_output_path",
    "_load_existing_search_summary",
    "_load_candidate_coordinate",
    "_load_candidate_distribution",
    "_load_candidate_coefficients",
    "_normal_coefficients_path",
    "_order_candidates_by_cluster_index",
    "_place_non_overlapping_annotations",
    "_plot_coefficients_comparison",
    "_plot_coordinate_comparison",
    "_plot_distributions",
    "_rank",
    "_style_cycle",
    "_validate_coordinate_config",
]
