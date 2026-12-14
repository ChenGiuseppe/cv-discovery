"""Projected-committor rate calculation.

Estimate lower-dimensional committors as weighted conditional expectations of
a high-dimensional committor trajectory, then reuse the standard rate pipeline.
"""

from __future__ import annotations

import os
import gc
from pathlib import Path
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm

from cvdiscovery.inputs.utils import _get_cvs
from cvdiscovery.plotting import plot_fontsize, plot_linewidth, publication_subplots, save_figure, set_plot_style
from cvdiscovery.rate.plotting import plot_bootstrap_errors, plot_slopes, plot_time_corr
from cvdiscovery.rate.rate import (
    _bootstrap_rate_fits,
    _fit_rate_window,
    _get_bootstrap_config,
    _get_fit_window,
    _load_trajectories,
    calc_committors,
    calc_logit,
    calc_populations,
    calc_time_corr,
)
from cvdiscovery.rate.trend_filter import trend_filter_curve
from cvdiscovery.rate.utils import get_device, load_data


def _slice_like_rate(traj: pd.DataFrame, stride: int, n_frames: int) -> pd.DataFrame:
    """Match cvdiscovery.rate.utils.load_data slicing semantics."""
    return traj.iloc[:n_frames:stride].reset_index(drop=False).rename(columns={"index": "frame_index"})


def _weight_column(columns) -> str | None:
    """Return the supported trajectory-weight column, if present."""
    if "weight" in columns:
        return "weight"
    if "weights" in columns:
        return "weights"
    return None


def _standardize(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = np.nanmean(values, axis=0)
    scale = np.nanstd(values, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    return (values - center) / scale, center, scale


def _kernel_weights(distances: np.ndarray, projection_cfg: dict[str, Any]) -> np.ndarray:
    kernel = str(projection_cfg.get("kernel", "gaussian")).lower()
    distances = np.asarray(distances, dtype=float)

    if kernel == "uniform":
        return np.ones_like(distances, dtype=float)

    if kernel in {"inverse", "inverse_distance", "idw"}:
        eps = float(projection_cfg.get("epsilon", 1.0e-12))
        power = float(projection_cfg.get("power", 2.0))
        return 1.0 / np.maximum(distances, eps) ** power

    if kernel != "gaussian":
        raise ValueError("projection.kernel must be 'gaussian', 'uniform', or 'inverse_distance'.")

    bandwidth = projection_cfg.get("bandwidth", "auto")
    if bandwidth in (None, "auto"):
        finite_positive = distances[np.isfinite(distances) & (distances > 0)]
        sigma = float(np.median(finite_positive)) if finite_positive.size else 1.0
    else:
        sigma = float(bandwidth)
    if sigma <= 0:
        raise ValueError("projection.bandwidth must be positive.")
    return np.exp(-0.5 * (distances / sigma) ** 2)


def project_committor_knn(
    subset_positions: np.ndarray,
    q_full: np.ndarray,
    weights: np.ndarray,
    projection_cfg: dict[str, Any] | None = None,
    show_progress: bool = False,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Estimate E[q_full | subset_positions] with weighted local KNN averages."""
    projection_cfg = projection_cfg or {}
    subset_positions = np.asarray(subset_positions, dtype=float)
    q_full = np.asarray(q_full, dtype=float).reshape(-1)
    weights = np.asarray(weights, dtype=float).reshape(-1)

    if subset_positions.ndim == 1:
        subset_positions = subset_positions.reshape(-1, 1)
    if len(subset_positions) != len(q_full) or len(q_full) != len(weights):
        raise ValueError("subset_positions, q_full, and weights must have the same length.")
    if len(q_full) < 2:
        raise ValueError("At least two samples are required for projected committor estimation.")

    finite_rows = (
        np.all(np.isfinite(subset_positions), axis=1)
        & np.isfinite(q_full)
        & np.isfinite(weights)
        & (weights >= 0)
    )
    if not np.all(finite_rows):
        raise ValueError("Projected committor inputs contain non-finite rows or negative weights.")

    standardize = bool(projection_cfg.get("standardize", True))
    if standardize:
        search_positions, _, _ = _standardize(subset_positions)
    else:
        search_positions = subset_positions

    exclude_self = bool(projection_cfg.get("exclude_self", True))
    requested_neighbors = int(projection_cfg.get("n_neighbors", min(200, len(q_full) - int(exclude_self))))
    if requested_neighbors <= 0:
        raise ValueError("projection.n_neighbors must be positive.")

    query_neighbors = min(len(q_full), requested_neighbors + int(exclude_self))
    nbrs = NearestNeighbors(n_neighbors=query_neighbors, algorithm=projection_cfg.get("algorithm", "auto"))
    if show_progress:
        tqdm.write(f"  [projected_rate] fitting KNN index for {len(q_full)} frames")
    nbrs.fit(search_positions)
    if show_progress:
        tqdm.write(f"  [projected_rate] querying {query_neighbors} nearest neighbors")
    distances, indices = nbrs.kneighbors(search_positions)
    if show_progress:
        tqdm.write("  [projected_rate] averaging projected committor")

    projected = np.empty(len(q_full), dtype=float)
    effective_neighbors = np.empty(len(q_full), dtype=int)
    denominator = np.empty(len(q_full), dtype=float)

    row_iter = tqdm(
        range(len(q_full)),
        desc="KNN projection rows",
        unit="frame",
        mininterval=1.0,
        disable=not show_progress,
        leave=False,
    )
    for row_index in row_iter:
        row_distances = distances[row_index]
        row_indices = indices[row_index]
        if exclude_self:
            keep = row_indices != row_index
            row_distances = row_distances[keep]
            row_indices = row_indices[keep]

        if len(row_indices) > requested_neighbors:
            row_distances = row_distances[:requested_neighbors]
            row_indices = row_indices[:requested_neighbors]

        local_weights = weights[row_indices] * _kernel_weights(row_distances, projection_cfg)
        denom = float(np.sum(local_weights))
        if denom <= 0 or not np.isfinite(denom):
            projected[row_index] = np.nan
        else:
            projected[row_index] = float(np.sum(local_weights * q_full[row_indices]) / denom)
        effective_neighbors[row_index] = len(row_indices)
        denominator[row_index] = denom

    clip = projection_cfg.get("clip", [0.0, 1.0])
    if clip is not None:
        if len(clip) != 2:
            raise ValueError("projection.clip must be null or a two-value list.")
        projected = np.clip(projected, float(clip[0]), float(clip[1]))

    diagnostics = pd.DataFrame(
        {
            "effective_neighbors": effective_neighbors,
            "weight_denominator": denominator,
            "q_full": q_full,
            "q_projected": projected,
            "abs_delta": np.abs(projected - q_full),
        }
    )
    return projected, diagnostics


@dataclass
class _FullCommittorResult:
    q_full: np.ndarray
    q_full_mean: np.ndarray
    q_full_std: np.ndarray | None = None
    member_predictions: list[np.ndarray] | None = None
    member_labels: list[str] | None = None
    ensemble_enabled: bool = False


def _ensemble_statistics(member_predictions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-frame ensemble mean and population standard deviation."""
    predictions = np.asarray(member_predictions, dtype=float)
    if predictions.ndim != 2 or predictions.shape[0] < 1:
        raise ValueError("Ensemble predictions must be a non-empty 2D array.")
    return np.mean(predictions, axis=0), np.std(predictions, axis=0, ddof=0)


def _resolve_ensemble_models(config: dict[str, Any]) -> tuple[list[str], list[str]]:
    ensemble_cfg = config.get("model_ensemble")
    if not isinstance(ensemble_cfg, dict) or not bool(ensemble_cfg.get("enabled", False)):
        return [], []

    if config.get("model_fn"):
        raise ValueError("projected_rate.model_fn cannot be combined with an enabled model_ensemble.")
    if config.get("q_full_column"):
        raise ValueError("projected_rate.q_full_column cannot be combined with an enabled model_ensemble.")

    has_manifest = bool(ensemble_cfg.get("manifest"))
    has_model_fns = "model_fns" in ensemble_cfg and ensemble_cfg.get("model_fns") is not None
    if has_manifest == has_model_fns:
        raise ValueError(
            "projected_rate.model_ensemble requires exactly one of manifest or model_fns."
        )

    model_paths: list[str] = []
    member_labels: list[str] = []
    if has_manifest:
        manifest_path = Path(ensemble_cfg["manifest"])
        if not manifest_path.exists():
            raise FileNotFoundError(f"Ensemble manifest does not exist: {manifest_path}")
        try:
            manifest = pd.read_csv(manifest_path)
        except Exception as exc:
            raise ValueError(f"Could not read ensemble manifest {manifest_path}: {exc}") from exc
        required = {"seed", "model_fn", "cpu_model_fn"}
        missing = sorted(required.difference(manifest.columns))
        if missing:
            raise ValueError(
                f"Ensemble manifest {manifest_path} is missing required columns: {', '.join(missing)}"
            )
        if manifest.empty:
            raise ValueError(f"Ensemble manifest {manifest_path} contains no models.")
        manifest_seeds = []
        for row_index, row in manifest.iterrows():
            seed_value = pd.to_numeric(pd.Series([row["seed"]]), errors="coerce").iloc[0]
            if not np.isfinite(seed_value) or float(seed_value) != int(seed_value) or int(seed_value) < 0:
                raise ValueError(f"Invalid non-negative integer seed in ensemble manifest row {row_index}.")
            manifest_seeds.append(int(seed_value))
            model_value = str(row["model_fn"]).strip()
            if not model_value or model_value.lower() == "nan":
                raise ValueError(f"Empty model_fn in ensemble manifest row {row_index}.")
            cpu_model_value = str(row["cpu_model_fn"]).strip()
            if not cpu_model_value or cpu_model_value.lower() == "nan":
                raise ValueError(f"Empty cpu_model_fn in ensemble manifest row {row_index}.")
            model_path = Path(model_value)
            if not model_path.is_absolute():
                model_path = manifest_path.parent / model_path
            model_paths.append(str(model_path))
            member_labels.append(f"seed_{int(seed_value)}")
        if len(set(manifest_seeds)) != len(manifest_seeds):
            raise ValueError(f"Ensemble manifest {manifest_path} contains duplicate seeds.")
    else:
        raw_model_fns = ensemble_cfg.get("model_fns")
        if not isinstance(raw_model_fns, list) or not raw_model_fns:
            raise ValueError("projected_rate.model_ensemble.model_fns must be a non-empty list.")
        for model_index, model_value in enumerate(raw_model_fns):
            if not isinstance(model_value, (str, os.PathLike)) or not str(model_value).strip():
                raise ValueError(f"Empty model path for ensemble member {model_index}.")
            model_paths.append(str(model_value))
            member_labels.append(f"model_{model_index}")

    normalized_paths = [str(Path(path).expanduser().resolve()) for path in model_paths]
    if len(set(normalized_paths)) != len(normalized_paths):
        raise ValueError("projected_rate.model_ensemble contains duplicate model paths.")
    if len(normalized_paths) < 2:
        raise ValueError("projected_rate.model_ensemble requires at least two models.")
    missing_paths = [path for path in normalized_paths if not Path(path).is_file()]
    if missing_paths:
        raise FileNotFoundError(
            "Ensemble model file(s) do not exist: " + ", ".join(missing_paths)
        )
    return normalized_paths, member_labels


def _save_member_predictions(config: dict[str, Any]) -> bool:
    ensemble_cfg = config.get("model_ensemble")
    return isinstance(ensemble_cfg, dict) and bool(ensemble_cfg.get("save_member_predictions", False))


def _calc_full_committor_details(
    config: dict[str, Any], traj: pd.DataFrame, full_cvs: list[str], stride: int, n_frames: int
) -> _FullCommittorResult:
    sliced = _slice_like_rate(traj, stride, n_frames)
    model_paths, member_labels = _resolve_ensemble_models(config)
    ensemble_enabled = bool(model_paths)
    q_column = config.get("q_full_column")
    if q_column:
        if q_column not in sliced.columns:
            raise ValueError(f"q_full_column={q_column!r} is not present in the trajectory.")
        q_full = sliced[q_column].to_numpy(dtype=float)
        return _FullCommittorResult(q_full=q_full, q_full_mean=q_full)

    if not ensemble_enabled and not config.get("model_fn"):
        raise ValueError("projected_rate requires either model_fn or q_full_column.")

    positions_inputs, states, _ = load_data(full_cvs, traj, stride, n_frames)
    method = str(config.get("full_method", config.get("method", "committor"))).lower()
    device = get_device(config)
    paths = model_paths if ensemble_enabled else [str(config["model_fn"])]
    predictions = []
    for model_path in paths:
        model = torch.jit.load(model_path, map_location=device).to(device)
        model.eval()
        if method == "logit":
            prediction = calc_logit(model, positions_inputs, states, device)
        elif method in {"committor", "projected_committor"}:
            prediction = calc_committors(model, positions_inputs, states, device)
        else:
            raise ValueError("full_method must be 'committor' or 'logit'.")
        predictions.append(np.asarray(prediction, dtype=float))
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not ensemble_enabled:
        q_full = predictions[0]
        return _FullCommittorResult(q_full=q_full, q_full_mean=q_full)

    member_array = np.asarray(predictions, dtype=float)
    q_full_mean, q_full_std = _ensemble_statistics(member_array)
    return _FullCommittorResult(
        q_full=q_full_mean,
        q_full_mean=q_full_mean,
        q_full_std=q_full_std,
        member_predictions=predictions,
        member_labels=member_labels,
        ensemble_enabled=True,
    )


def _calc_full_committor(config: dict[str, Any], traj: pd.DataFrame, full_cvs: list[str], stride: int, n_frames: int):
    """Backward-compatible array-returning wrapper around full committor inference."""
    return _calc_full_committor_details(config, traj, full_cvs, stride, n_frames).q_full


def _write_projection_outputs(
    out_dir: str,
    output_base: str,
    sliced: pd.DataFrame,
    subset_cvs: list[str],
    q_full: np.ndarray,
    q_projected: np.ndarray,
    diagnostics: pd.DataFrame,
    projection_cfg: dict[str, Any],
    q_full_mean: np.ndarray | None = None,
    q_full_std: np.ndarray | None = None,
    member_predictions: list[np.ndarray] | None = None,
    member_labels: list[str] | None = None,
    ensemble_enabled: bool = False,
    save_member_predictions: bool = False,
) -> None:
    values = sliced[["frame_index", "label"]].copy() if "label" in sliced.columns else sliced[["frame_index"]].copy()
    weight_col = _weight_column(sliced.columns)
    if weight_col is not None:
        values[weight_col] = sliced[weight_col].to_numpy()
    for cv in subset_cvs:
        values[cv] = sliced[cv].to_numpy()
    values["q_full"] = q_full
    if ensemble_enabled:
        values["q_full_mean"] = np.asarray(q_full_mean, dtype=float)
        values["q_full_std"] = np.asarray(q_full_std, dtype=float)
        if save_member_predictions and member_predictions is not None:
            for member_prediction, member_label in zip(member_predictions, member_labels or []):
                values[f"q_full_{member_label}"] = member_prediction
    values["q_projected"] = q_projected
    values.to_csv(os.path.join(out_dir, f"{output_base}_projected_values.csv"), index=False)

    summary = {
        "n_samples": len(q_projected),
        "n_cvs": len(subset_cvs),
        "cvs": ";".join(subset_cvs),
        "estimator": projection_cfg.get("estimator", "knn"),
        "kernel": projection_cfg.get("kernel", "gaussian"),
        "n_neighbors": projection_cfg.get("n_neighbors", min(200, max(len(q_projected) - 1, 1))),
        "exclude_self": bool(projection_cfg.get("exclude_self", True)),
        "q_full_min": float(np.nanmin(q_full)),
        "q_full_max": float(np.nanmax(q_full)),
        "q_projected_min": float(np.nanmin(q_projected)),
        "q_projected_max": float(np.nanmax(q_projected)),
        "mean_abs_delta": float(np.nanmean(np.abs(q_projected - q_full))),
        "mean_effective_neighbors": float(diagnostics["effective_neighbors"].mean()),
        "min_weight_denominator": float(diagnostics["weight_denominator"].min()),
        "ensemble_enabled": bool(ensemble_enabled),
    }
    if ensemble_enabled:
        finite_std = np.asarray(q_full_std, dtype=float)
        finite_std = finite_std[np.isfinite(finite_std)]
        summary.update(
            {
                "n_ensemble_models": len(member_predictions or []),
                "mean_q_full_std": float(np.mean(finite_std)) if finite_std.size else np.nan,
                "median_q_full_std": float(np.median(finite_std)) if finite_std.size else np.nan,
                "max_q_full_std": float(np.max(finite_std)) if finite_std.size else np.nan,
                "q_full_std_p90": float(np.percentile(finite_std, 90)) if finite_std.size else np.nan,
                "q_full_std_p95": float(np.percentile(finite_std, 95)) if finite_std.size else np.nan,
            }
        )
    pd.DataFrame([summary]).to_csv(os.path.join(out_dir, f"{output_base}_projection_diagnostics.csv"), index=False)


def _plot_separatrix_q_full_histogram(
    out_dir: str,
    output_base: str,
    q_full: np.ndarray,
    q_projected: np.ndarray,
    config: dict[str, Any],
    weights: np.ndarray | None = None,
    q_full_std: np.ndarray | None = None,
    frame_index: np.ndarray | None = None,
    member_predictions: list[np.ndarray] | None = None,
    member_labels: list[str] | None = None,
    weight_column: str = "weight",
) -> pd.DataFrame:
    level = float(config.get("separatrix_level", 0.5))
    dq = float(config.get("separatrix_dq", config.get("dq", 0.1)))
    if dq < 0:
        raise ValueError("projected_rate.separatrix_dq must be non-negative.")

    finite = np.isfinite(q_full) & np.isfinite(q_projected)
    in_window = finite & (q_projected >= level - dq) & (q_projected <= level + dq)
    selected_q_full = np.asarray(q_full, dtype=float)[in_window]
    selected_q_full_std = None
    if q_full_std is not None:
        q_full_std = np.asarray(q_full_std, dtype=float).reshape(-1)
        if len(q_full_std) != len(q_full):
            raise ValueError("q_full_std must have the same length as q_full.")
        selected_q_full_std = q_full_std[in_window]

    weighted = bool(config.get("separatrix_hist_weighted", False))
    selected_weights = None
    if weighted:
        if weights is None:
            raise ValueError(
                "separatrix_hist_weighted=true requires trajectory weights."
            )
        weights = np.asarray(weights, dtype=float).reshape(-1)
        if len(weights) != len(q_full):
            raise ValueError("Histogram weights must have the same length as q_full.")
        if not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("Histogram weights must be finite and non-negative.")
        selected_weights = weights[in_window]
        if selected_weights.size and not np.any(selected_weights > 0):
            raise ValueError("Selected separatrix window has zero total histogram weight.")

    bins = config.get("separatrix_hist_bins", config.get("hist_bins", 20))
    hist_range = config.get("separatrix_hist_range", [0.0, 1.0])
    if hist_range is not None:
        if len(hist_range) != 2:
            raise ValueError("projected_rate.separatrix_hist_range must be null or a two-value list.")
        hist_range = (float(hist_range[0]), float(hist_range[1]))

    if selected_q_full.size:
        counts, edges = np.histogram(
            selected_q_full,
            bins=bins,
            range=hist_range,
            weights=selected_weights,
        )
    else:
        counts, edges = np.histogram([], bins=bins, range=hist_range)

    weight_sum = float(np.sum(selected_weights)) if selected_weights is not None else float(selected_q_full.size)
    weight_square_sum = float(np.sum(selected_weights**2)) if selected_weights is not None else float(selected_q_full.size)
    effective_sample_size = (
        weight_sum**2 / weight_square_sum
        if weight_square_sum > 0
        else 0.0
    )

    histogram = pd.DataFrame(
        {
            "bin_left": edges[:-1],
            "bin_right": edges[1:],
            "count": counts,
            "separatrix_level": level,
            "separatrix_dq": dq,
            "n_selected": selected_q_full.size,
            "weighted": weighted,
            "weight_sum": weight_sum,
            "effective_sample_size": effective_sample_size,
        }
    )
    histogram.to_csv(os.path.join(out_dir, f"{output_base}_separatrix_q_full_histogram.csv"), index=False)

    if selected_q_full_std is not None:
        finite_std = selected_q_full_std[np.isfinite(selected_q_full_std)]
        finite_q = selected_q_full[np.isfinite(selected_q_full)]
        if selected_weights is not None and finite_q.size:
            selected_finite_mask = np.isfinite(selected_q_full)
            stat_weights = selected_weights[selected_finite_mask]
            weight_total = float(np.sum(stat_weights))
            mean_q = float(np.sum(stat_weights * finite_q) / weight_total) if weight_total > 0 else np.nan
            std_q = (
                float(np.sqrt(np.sum(stat_weights * (finite_q - mean_q) ** 2) / weight_total))
                if weight_total > 0 else np.nan
            )
        else:
            mean_q = float(np.mean(finite_q)) if finite_q.size else np.nan
            std_q = float(np.std(finite_q, ddof=0)) if finite_q.size else np.nan

        summary = pd.DataFrame([{
            "n_selected": int(selected_q_full.size),
            "separatrix_level": level,
            "separatrix_dq": dq,
            "mean_q_full": mean_q,
            "std_q_full": std_q,
            "mean_q_full_ensemble_std": float(np.mean(finite_std)) if finite_std.size else np.nan,
            "median_q_full_ensemble_std": float(np.median(finite_std)) if finite_std.size else np.nan,
            "q_full_ensemble_std_p90": float(np.percentile(finite_std, 90)) if finite_std.size else np.nan,
            "max_q_full_ensemble_std": float(np.max(finite_std)) if finite_std.size else np.nan,
        }])
        summary.to_csv(
            os.path.join(out_dir, f"{output_base}_separatrix_ensemble_summary.csv"),
            index=False,
        )

        selected_values = pd.DataFrame({
            "frame_index": (
                np.asarray(frame_index)[in_window]
                if frame_index is not None
                else np.flatnonzero(in_window)
            ),
            "q_projected": np.asarray(q_projected, dtype=float)[in_window],
            "q_full_mean": selected_q_full,
            "q_full_std": selected_q_full_std,
        })
        if selected_weights is not None:
            selected_values[weight_column] = selected_weights
        if member_predictions is not None:
            for member_prediction, member_label in zip(member_predictions, member_labels or []):
                selected_values[f"q_full_{member_label}"] = np.asarray(member_prediction)[in_window]
        selected_values.to_csv(
            os.path.join(out_dir, f"{output_base}_separatrix_ensemble_values.csv"),
            index=False,
        )

    side = 3
    figsize = (side, side / 1.2)
    fig, ax = publication_subplots(config, figsize=figsize, axes_aspect=figsize[0] / figsize[1])
    ax.hist(
        selected_q_full,
        bins=edges,
        weights=selected_weights,
        color="C0",
        edgecolor="white",
        linewidth=plot_linewidth(config, "hist_linewidth", 0.8),
    )
    ax.set_xlabel(r"$q$")
    ax.set_ylabel("Weighted count" if weighted else "Count")
    ax.set_title(rf"$q_{{proj}}\in[{level - dq:g}, {level + dq:g}]$")
    if selected_q_full.size == 0:
        ax.text(
            0.5,
            0.5,
            "No points in window",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=plot_fontsize(config, "empty_message_fontsize", 9),
        )
    save_figure(fig, os.path.join(out_dir, f"{output_base}_separatrix_q_full_histogram.pdf"), config)
    plt.close(fig)

    return histogram


def calc_separatrix_analysis(config: dict[str, Any], traj: pd.DataFrame | None = None) -> list[Path]:
    """Write separatrix histograms from existing projected-committor outputs."""
    del traj

    out_dir = Path(config.get("output_dir", config.get("out_dir", "./output")))
    font_path = config.get("font_path", None)
    set_plot_style(config)

    projected_values_path = config.get("projected_values_path")
    if projected_values_path:
        values_paths = [Path(projected_values_path)]
    else:
        label = config.get("label")
        expected_path = out_dir / f"{label}_committor_projected_values.csv" if label else None
        if expected_path is not None and expected_path.exists():
            values_paths = [expected_path]
        else:
            values_paths = sorted(out_dir.glob("*_projected_values.csv"))

    if not values_paths:
        raise FileNotFoundError(f"No *_projected_values.csv files found in {out_dir}.")

    written_paths: list[Path] = []
    for values_path in values_paths:
        if not values_path.exists():
            raise FileNotFoundError(f"Projected values file does not exist: {values_path}")

        output_base = values_path.name.removesuffix("_projected_values.csv")
        value_columns = ["q_full", "q_projected"]
        available_columns = pd.read_csv(values_path, nrows=0).columns
        ensemble_std_column = "q_full_std" if "q_full_std" in available_columns else None
        frame_column = "frame_index" if "frame_index" in available_columns else None
        if ensemble_std_column is not None:
            value_columns.append(ensemble_std_column)
        if frame_column is not None:
            value_columns.append(frame_column)
        weight_col = None
        if bool(config.get("separatrix_hist_weighted", False)):
            weight_col = _weight_column(available_columns)
            if weight_col is None:
                raise ValueError(
                    f"separatrix_hist_weighted=true requires a 'weight' or 'weights' "
                    f"column in {values_path}."
                )
            value_columns.append(weight_col)
        values = pd.read_csv(values_path, usecols=value_columns)
        _plot_separatrix_q_full_histogram(
            str(out_dir),
            output_base,
            values["q_full"].to_numpy(),
            values["q_projected"].to_numpy(),
            config,
            values[weight_col].to_numpy() if weight_col is not None else None,
            values[ensemble_std_column].to_numpy() if ensemble_std_column is not None else None,
            values[frame_column].to_numpy() if frame_column is not None else None,
            weight_column=weight_col or "weight",
        )

        csv_path = out_dir / f"{output_base}_separatrix_q_full_histogram.csv"
        pdf_path = out_dir / f"{output_base}_separatrix_q_full_histogram.pdf"
        written_paths.extend([csv_path, pdf_path])
        tqdm.write(f"  [separatrix_analysis] wrote {csv_path.name} and {pdf_path.name}")

    return written_paths


def calc_projected_rate(config: dict[str, Any], traj: pd.DataFrame | None = None) -> None:
    """Compute rate curves from a projected lower-dimensional committor."""
    label = config.get("label", "projected")
    method = str(config.get("method", "committor")).lower()
    if method not in {"committor", "projected_committor"}:
        raise ValueError("projected_rate.method must be 'committor' or 'projected_committor'.")

    out_dir = config.get("output_dir", config.get("out_dir", "./output"))
    stride = int(config.get("stride", 1))
    n_frames = int(config.get("n_frames", -1))
    traj_fn_pat = config.get("traj_fn_pattern")
    subset_cvs_raw = config.get("cvs")
    full_cvs_raw = config.get("full_cvs", config.get("model_cvs"))
    if full_cvs_raw is None:
        raise ValueError("projected_rate requires full_cvs or model_cvs for the high-dimensional model input.")

    font_path = config.get("font_path", None)
    print_rate = config.get("print_rate", None)
    lag_step = int(config.get("lag_step", 1))
    finish = config.get("finish")
    save_freq = config.get("save_freq")
    timestep = config.get("timestep")
    projection_cfg = dict(config.get("projection", {}))
    show_progress = bool(config.get("progress", projection_cfg.get("progress", True)))
    estimator = str(projection_cfg.get("estimator", "knn")).lower()
    if estimator != "knn":
        raise ValueError("Only projection.estimator='knn' is currently supported.")

    conv = config.get("conv", 1.0e-2)
    set_plot_style(config)

    stage_bar = tqdm(total=11, desc=f"{label} projected_rate", unit="stage", disable=not show_progress)
    try:
        stage_bar.set_postfix_str("load trajectory")
        if traj is None:
            traj = _load_trajectories(traj_fn_pat)
        stage_bar.update()

        stage_bar.set_postfix_str("load cvs")
        full_cvs = _get_cvs(full_cvs_raw, traj)
        subset_cvs = _get_cvs(subset_cvs_raw, traj)
        subset_positions, states, weights = load_data(subset_cvs, traj, stride, n_frames)
        sliced = _slice_like_rate(traj, stride, n_frames)
        stage_bar.update()

        stage_bar.set_postfix_str("full committor")
        full_committor = _calc_full_committor_details(config, traj, full_cvs, stride, n_frames)
        q_full = full_committor.q_full
        if len(q_full) != len(states):
            raise ValueError("q_full length does not match the sliced trajectory length.")
        stage_bar.update()

        stage_bar.set_postfix_str("KNN projection")
        q_projected, projection_diagnostics = project_committor_knn(
            subset_positions,
            q_full,
            weights,
            projection_cfg,
            show_progress=show_progress,
        )
        if not np.all(np.isfinite(q_projected)):
            raise ValueError("Projected committor contains non-finite values.")
        stage_bar.update()

        stage_bar.set_postfix_str("time correlation")
        pA, _ = calc_populations(states, weights)
        I_traj = np.where(states == -1, 0, states)
        time_corrs = calc_time_corr(
            "committor",
            lag_step,
            finish,
            save_freq,
            timestep,
            stride,
            pA,
            weights,
            I_traj=I_traj,
            q_traj=q_projected,
        )
        stage_bar.update()

        stage_bar.set_postfix_str("write rate")
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        output_base = f"{label}_committor"
        time_corrs.to_csv(os.path.join(out_dir, f"{output_base}_rate.csv"), index=False)
        stage_bar.update()

        stage_bar.set_postfix_str("write projection")
        _write_projection_outputs(
            out_dir,
            output_base,
            sliced,
            subset_cvs,
            q_full,
            q_projected,
            projection_diagnostics,
            projection_cfg,
            q_full_mean=full_committor.q_full_mean,
            q_full_std=full_committor.q_full_std,
            member_predictions=full_committor.member_predictions,
            member_labels=full_committor.member_labels,
            ensemble_enabled=full_committor.ensemble_enabled,
            save_member_predictions=_save_member_predictions(config),
        )
        stage_bar.update()

        stage_bar.set_postfix_str("separatrix histogram")
        histogram_weight_col = _weight_column(sliced.columns)
        _plot_separatrix_q_full_histogram(
            out_dir,
            output_base,
            q_full,
            q_projected,
            config,
            sliced[histogram_weight_col].to_numpy()
            if histogram_weight_col is not None
            else None,
            q_full_std=full_committor.q_full_std,
            frame_index=sliced["frame_index"].to_numpy(),
            member_predictions=(
                full_committor.member_predictions
                if _save_member_predictions(config)
                else None
            ),
            member_labels=full_committor.member_labels,
            weight_column=histogram_weight_col or "weight",
        )
        stage_bar.update()

        stage_bar.set_postfix_str("fit window")
        method_cols = ["C_q"]
        fit_window = _get_fit_window(config)
        fit_results = None
        fit_results_for_plot = None
        bootstrap_config = None
        if fit_window is not None:
            fit_start_ps, fit_end_ps = fit_window
            fit_results = _fit_rate_window(time_corrs, method_cols, fit_start_ps, fit_end_ps)
            fit_results_for_plot = fit_results.copy()
            bootstrap_config = _get_bootstrap_config(config)
        stage_bar.update()

        stage_bar.set_postfix_str("bootstrap" if bootstrap_config is not None else "write fit")
        if fit_window is not None:
            if bootstrap_config is not None:
                bootstrap_rates, bootstrap_summary = _bootstrap_rate_fits(
                    "committor",
                    lag_step,
                    finish,
                    save_freq,
                    timestep,
                    stride,
                    method_cols,
                    states,
                    weights,
                    I_traj,
                    q_projected,
                    fit_start_ps,
                    fit_end_ps,
                    bootstrap_config,
                )
                bootstrap_rates.to_csv(os.path.join(out_dir, f"{output_base}_bootstrap_rates.csv"), index=False)
                bootstrap_summary.to_csv(os.path.join(out_dir, f"{output_base}_bootstrap_summary.csv"), index=False)
                plot_bootstrap_errors(bootstrap_summary, out_path=os.path.join(out_dir, output_base), layout_config=config)

                selected_summary = (
                    bootstrap_summary.sort_values("block_size")
                    .groupby("method_col", as_index=False)
                    .tail(1)
                )
                fit_results_for_plot = fit_results_for_plot.merge(
                    selected_summary[["method_col", "block_size", "bootstrap_std_slope_ps_inv", "bootstrap_n_replicates"]],
                    on="method_col",
                    how="left",
                )
                fit_results = fit_results.merge(selected_summary, on="method_col", how="left")

            fit_results.to_csv(os.path.join(out_dir, f"{output_base}_fit_results.csv"), index=False)
        stage_bar.update()

        stage_bar.set_postfix_str("plots")
        t = time_corrs["tau(ps)"].values
        slopes = {
            "C_q": trend_filter_curve(
                t,
                time_corrs["C_q"].values,
                variance=time_corrs["var_q"].values if "var_q" in time_corrs.columns else None,
                config=config.get("trend_filter", config),
            ).point_derivative
        }
        plot_slopes(conv, t, slopes, out_path=os.path.join(out_dir, output_base), layout_config=config)
        plot_time_corr(
            conv,
            finish,
            time_corrs,
            sec_derivs=None,
            out_path=os.path.join(out_dir, output_base),
            print_rate=print_rate,
            fit_results=fit_results_for_plot,
            layout_config=config,
        )
        stage_bar.update()
    finally:
        stage_bar.close()


__all__ = ["calc_projected_rate", "calc_separatrix_analysis", "project_committor_knn"]
