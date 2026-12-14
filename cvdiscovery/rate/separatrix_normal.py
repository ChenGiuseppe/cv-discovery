"""Optimisation of a supported local linear normal to a committor separatrix.

The input to this module is the projected-values CSV written by
``cvdiscovery.rate.projected``.  The existing projected committor is deliberately
used only for the optional descriptive baseline; the normal is fitted to the
reference ``q_full`` values.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.optimize import brentq, minimize_scalar

from cvdiscovery.plotting import get_cv_label, plot_fontsize, plot_linewidth, publication_subplots, save_figure, set_plot_style
from cvdiscovery.rate.utils import get_device


KNOWN_METADATA = {
    "frame_index", "step", "label", "weight", "weights", "log_weight",
    "q_full", "q_projected", "center", "Ka", "Kb", "rmsd_A", "rmsd_B",
}

DEFAULTS: dict[str, Any] = {
    "validation": {"enabled": True, "fraction": 0.20, "block_size": 1000, "seed": 12345},
    "standardization": {"scale_epsilon": 1.0e-12},
    "plane": {
        "level": 0.5, "kernel": "gaussian", "bandwidth": 0.10,
        "min_effective_samples": 20, "min_effective_fraction": 0.005,
        "min_kernel_mass": 1.0e-4, "mean_tolerance": 0.05,
        "denominator_epsilon": 1.0e-15,
    },
    "optimization": {
        "seed": 12345, "n_starts": 20, "adam_steps": 2000,
        "learning_rate": 0.01, "mean_penalty": 100.0, "support_penalty": 10.0,
        "mass_penalty": 10.0, "early_stopping_patience": 250,
        "early_stopping_tolerance": 1.0e-10, "trace_every": 10,
        "lbfgs_steps": 50, "offset_grid_size": 401, "offset_quantiles": [0.005, 0.995],
    },
    "baseline": {"enabled": True, "dq": 0.10},
    "plots": {"coordinate_bins": 50, "histogram_bins": 60},
    "transition_state_clustering": {
        "enabled": False,
        "features": None,
        "q_window": 0.10,
        "q_sigma": 0.05,
        "seed_stride": 1,
        "method": "dbscan",
        "dbscan": {"eps": 0.50, "min_samples": 20, "metric": "euclidean"},
        "support": {
            "min_seed_samples": 30,
            "min_seed_effective_samples": 10.0,
            "min_seed_weight_fraction": 0.01,
            "min_train_blocks": 2,
            "min_total_coverage": 0.50,
            "max_clusters": None,
        },
        "membership": {
            "radius": None,
            "radius_multiplier": 2.0,
            "cutoff_multiplier": 3.0,
            "minimum_membership": 1.0e-8,
            "normalize_across_clusters": False,
        },
        "merge": {
            "enabled": True,
            "normal_cosine_threshold": 0.98,
            "conditional_overlap_threshold": 0.80,
            "offset_bandwidth_threshold": 0.50,
        },
        "local_fit": {"plane": {}, "optimization": {}},
        "plots": {
            "enabled": True, "figsize": [3.0, 2.4], "histogram_bins": 60,
            "point_size": 8.0, "alpha": 0.65, "max_legend_columns": 2,
            "annotation_fontsize": 7,
        },
    },
}


def _merge_defaults(config: dict[str, Any]) -> dict[str, Any]:
    def merge(base, override):
        result = copy.deepcopy(base)
        for key, value in override.items():
            if isinstance(value, dict) and isinstance(result.get(key), dict):
                result[key] = merge(result[key], value)
            else:
                result[key] = value
        return result
    return merge(DEFAULTS, config)


def _validate_config(cfg: dict[str, Any]) -> None:
    plane, opt, validation = cfg["plane"], cfg["optimization"], cfg["validation"]
    level = float(plane["level"])
    if not 0 <= level <= 1:
        raise ValueError("plane.level must be in [0, 1].")
    if str(plane.get("kernel", "gaussian")).lower() != "gaussian":
        raise ValueError("plane.kernel currently supports only 'gaussian'.")
    if float(plane["bandwidth"]) <= 0:
        raise ValueError("plane.bandwidth must be positive.")
    if int(opt["n_starts"]) <= 0:
        raise ValueError("optimization.n_starts must be positive.")
    if int(opt["adam_steps"]) < 0 or int(opt["lbfgs_steps"]) < 0:
        raise ValueError("optimization step counts cannot be negative.")
    for key in ("mean_penalty", "support_penalty", "mass_penalty"):
        if float(opt[key]) < 0:
            raise ValueError(f"optimization.{key} cannot be negative.")
    fraction = float(validation["fraction"])
    if not 0 <= fraction < 1:
        raise ValueError("validation.fraction must be in [0, 1).")
    if int(validation["block_size"]) <= 0:
        raise ValueError("validation.block_size must be positive.")
    quantiles = opt["offset_quantiles"]
    if len(quantiles) != 2 or not (0 <= float(quantiles[0]) < float(quantiles[1]) <= 1):
        raise ValueError("optimization.offset_quantiles must satisfy 0 <= lower < upper <= 1.")
    if float(plane["denominator_epsilon"]) <= 0:
        raise ValueError("plane.denominator_epsilon must be positive.")
    clustering = cfg.get("transition_state_clustering", {})
    if not clustering.get("enabled", False):
        return
    def finite_positive(key, value):
        if not np.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f"transition_state_clustering.{key} must be finite and strictly positive.")
    finite_positive("q_window", clustering["q_window"])
    finite_positive("q_sigma", clustering["q_sigma"])
    stride = clustering["seed_stride"]
    if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or int(stride) <= 0:
        raise ValueError("transition_state_clustering.seed_stride must be a positive integer.")
    if clustering.get("method") != "dbscan":
        raise ValueError("transition_state_clustering.method must be exactly 'dbscan'.")
    dbscan = clustering["dbscan"]
    finite_positive("dbscan.eps", dbscan["eps"])
    if isinstance(dbscan["min_samples"], bool) or not isinstance(dbscan["min_samples"], (int, np.integer)) or int(dbscan["min_samples"]) <= 0:
        raise ValueError("transition_state_clustering.dbscan.min_samples must be a positive integer.")
    if not isinstance(dbscan.get("metric"), str) or not dbscan["metric"].strip():
        raise ValueError("transition_state_clustering.dbscan.metric must be a nonempty string.")
    support = clustering["support"]
    for key in ("min_seed_samples", "min_train_blocks"):
        value = support[key]
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) <= 0:
            raise ValueError(f"transition_state_clustering.support.{key} must be a positive integer.")
    if not np.isfinite(float(support["min_seed_effective_samples"])) or float(support["min_seed_effective_samples"]) < 0:
        raise ValueError("transition_state_clustering.support.min_seed_effective_samples must be finite and non-negative.")
    for key in ("min_seed_weight_fraction", "min_total_coverage"):
        if not 0 <= float(support[key]) <= 1:
            raise ValueError(f"transition_state_clustering.support.{key} must be in [0, 1].")
    max_clusters = support.get("max_clusters")
    if max_clusters is not None and (isinstance(max_clusters, bool) or not isinstance(max_clusters, (int, np.integer)) or int(max_clusters) <= 0):
        raise ValueError("transition_state_clustering.support.max_clusters must be None or a positive integer.")
    membership = clustering["membership"]
    if membership.get("radius") is not None:
        finite_positive("membership.radius", membership["radius"])
    finite_positive("membership.radius_multiplier", membership["radius_multiplier"])
    if not np.isfinite(float(membership["cutoff_multiplier"])) or float(membership["cutoff_multiplier"]) < 1:
        raise ValueError("transition_state_clustering.membership.cutoff_multiplier must be finite and >= 1.")
    if not 0 <= float(membership["minimum_membership"]) < 1:
        raise ValueError("transition_state_clustering.membership.minimum_membership must be in [0, 1).")
    merge = clustering["merge"]
    for key in ("normal_cosine_threshold", "conditional_overlap_threshold"):
        if not np.isfinite(float(merge[key])) or not 0 <= float(merge[key]) <= 1:
            raise ValueError(f"transition_state_clustering.merge.{key} must be in [0, 1].")
    if not np.isfinite(float(merge["offset_bandwidth_threshold"])) or float(merge["offset_bandwidth_threshold"]) < 0:
        raise ValueError("transition_state_clustering.merge.offset_bandwidth_threshold must be finite and non-negative.")
    plots = clustering["plots"]
    if isinstance(plots["histogram_bins"], bool) or not isinstance(plots["histogram_bins"], (int, np.integer)) or int(plots["histogram_bins"]) <= 0:
        raise ValueError("transition_state_clustering.plots.histogram_bins must be a positive integer.")
    figsize = plots["figsize"]
    if len(figsize) != 2 or not all(np.isfinite(float(value)) and float(value) > 0 for value in figsize):
        raise ValueError("transition_state_clustering.plots.figsize must contain exactly two positive finite values.")


def _resolve_projected_values_path(config: dict[str, Any]) -> Path:
    if config.get("projected_values_path"):
        path = Path(config["projected_values_path"])
    else:
        directory = config.get("projected_values_dir")
        label = config.get("label")
        if not directory or not label:
            raise ValueError("separatrix_normal needs projected_values_path or both projected_values_dir and label.")
        path = Path(directory) / f"{label}_committor_projected_values.csv"
    if not path.exists():
        raise FileNotFoundError(f"Projected-values CSV does not exist: {path}")
    return path


def _resolve_cvs(config: dict[str, Any], values: pd.DataFrame) -> tuple[list[str], str]:
    cvs = config.get("cvs")
    if isinstance(cvs, (str, os.PathLike)):
        cvs_path = Path(cvs)
        if not cvs_path.exists():
            raise FileNotFoundError(f"CV selector CSV does not exist: {cvs_path}")
        selector = pd.read_csv(cvs_path)
        if "selected_cv" not in selector.columns:
            raise ValueError(f"CV selector {cvs_path} must contain a selected_cv column.")
        selected = selector["selected_cv"].dropna().astype(str).tolist()
        cvs_path_text = str(cvs_path)
    elif cvs is not None:
        selected = [str(cv) for cv in cvs]
        cvs_path_text = ""
    else:
        selected = [str(col) for col in values.columns if col not in KNOWN_METADATA]
        cvs_path_text = ""
    if not selected:
        raise ValueError("At least one usable CV is required.")
    missing = [cv for cv in selected if cv not in values.columns]
    if missing:
        raise ValueError(f"Selected CVs are missing from projected-values CSV: {missing}")
    return selected, cvs_path_text


def _weighted_mean(values: np.ndarray, weights: np.ndarray, denominator_epsilon: float = 1e-15) -> float:
    denominator = float(np.sum(weights, dtype=np.float64))
    if denominator <= denominator_epsilon or not np.isfinite(denominator):
        return float("nan")
    return float(np.sum(weights * values, dtype=np.float64) / denominator)


def _plane_statistics(
    x: np.ndarray,
    q: np.ndarray,
    weights: np.ndarray,
    direction: np.ndarray,
    offset: float,
    bandwidth: float,
    *,
    denominator_epsilon: float = 1e-15,
    level: float = 0.5,
    min_ess: float = 0.0,
    min_kernel_mass: float = 0.0,
    bandwidth_effective: float | None = None,
    mean_penalty: float = 100.0,
    support_penalty: float = 10.0,
    mass_penalty: float = 10.0,
) -> dict[str, float | np.ndarray]:
    """Return weighted Gaussian-slab statistics for one plane.

    This helper is intentionally public enough for tests and downstream code.
    ``weights`` are equilibrium weights and need not be normalised.
    """
    x = np.asarray(x, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    s = x @ direction
    scale = math.sqrt(max(_weighted_variance(s, weights), 0.0))
    h_eff = max(float(bandwidth_effective) if bandwidth_effective is not None else float(bandwidth) * scale, np.finfo(float).eps)
    exponent = np.clip(-0.5 * ((s - float(offset)) / h_eff) ** 2, -80.0, 0.0)
    kernel = np.exp(exponent)
    conditional = weights * kernel
    denominator = float(np.sum(conditional, dtype=np.float64))
    if denominator <= denominator_epsilon or not np.isfinite(denominator):
        return {
            "mean_q": np.nan, "variance_q": np.nan, "std_q": np.nan,
            "mse_from_half": np.nan, "effective_sample_size": 0.0,
            "kernel_mass": 0.0, "projected_coordinate": s, "kernel": kernel,
            "conditional_weight": conditional, "bandwidth_effective": h_eff,
            "loss": np.inf,
        }
    mean_q = float(np.sum(conditional * q, dtype=np.float64) / denominator)
    variance = float(np.sum(conditional * (q - mean_q) ** 2, dtype=np.float64) / denominator)
    mse = float(np.sum(conditional * (q - level) ** 2, dtype=np.float64) / denominator)
    ess = float(denominator**2 / max(float(np.sum(conditional**2, dtype=np.float64)), denominator_epsilon))
    total = float(np.sum(weights, dtype=np.float64))
    kernel_mass = float(np.sum((weights / total) * kernel, dtype=np.float64)) if total > 0 else np.nan
    ess_penalty = max(0.0, (min_ess - ess) / min_ess) ** 2 if min_ess > 0 else 0.0
    mass_residual = max(0.0, (min_kernel_mass - kernel_mass) / min_kernel_mass) ** 2 if min_kernel_mass > 0 else 0.0
    loss = variance + mean_penalty * (mean_q - level) ** 2 + support_penalty * ess_penalty + mass_penalty * mass_residual
    return {
        "mean_q": mean_q, "variance_q": variance, "std_q": math.sqrt(max(variance, 0.0)),
        "mse_from_half": mse, "effective_sample_size": ess, "kernel_mass": kernel_mass,
        "projected_coordinate": s, "kernel": kernel, "conditional_weight": conditional,
        "bandwidth_effective": h_eff, "loss": loss,
    }


def _weighted_variance(values: np.ndarray, weights: np.ndarray) -> float:
    mean = _weighted_mean(values, weights)
    denominator = float(np.sum(weights, dtype=np.float64))
    if not np.isfinite(mean) or denominator <= 0:
        return float("nan")
    return float(np.sum(weights * (values - mean) ** 2, dtype=np.float64) / denominator)


def _minimum_effective_samples(configured_minimum: float, configured_fraction: float, n_rows: int) -> float:
    """Apply the configured ESS floor and the small-sample 25 percent cap."""
    return min(max(float(configured_minimum), float(configured_fraction) * int(n_rows)), 0.25 * int(n_rows))


def _assign_block_split(original_positions: np.ndarray, n_rows: int, validation_cfg: dict[str, Any]) -> tuple[np.ndarray, int, bool]:
    """Assign deterministic complete contiguous blocks to train/validation."""
    requested = int(validation_cfg["block_size"])
    effective = min(requested, max(1, n_rows // 2)) if n_rows >= 2 else requested
    block_ids = np.asarray(original_positions, dtype=np.int64) // effective
    unique = np.unique(block_ids)
    enabled = bool(validation_cfg.get("enabled", True))
    fraction = float(validation_cfg.get("fraction", 0.2))
    if not enabled or fraction <= 0 or len(unique) < 2:
        if enabled and fraction > 0 and len(unique) < 2:
            warnings.warn("Validation split is unavailable because fewer than two blocks remain.", UserWarning)
        return np.full(len(original_positions), "train", dtype=object), effective, False
    rng = np.random.default_rng(int(validation_cfg.get("seed", 12345)))
    shuffled = unique.copy()
    rng.shuffle(shuffled)
    n_validation = min(len(unique) - 1, max(1, int(round(fraction * len(unique)))))
    validation_blocks = shuffled[:n_validation]
    validation_mask = np.isin(block_ids, validation_blocks)
    # Fill the final object array directly.  np.where with string operands first
    # creates a fixed-width Unicode array (40 bytes per row for U10) and then
    # copies it to object dtype, which is needlessly expensive for long runs.
    split = np.empty(len(original_positions), dtype=object)
    split.fill("train")
    split[validation_mask] = "validation"
    return split, effective, True


@dataclass
class PreparedNormalData:
    """In-memory, shared inputs for the global and regional plane fits."""

    projected_path: Path
    values_input: pd.DataFrame
    values_clean: pd.DataFrame
    positions: np.ndarray
    frame_index: np.ndarray
    block_id: np.ndarray
    split: np.ndarray
    train_mask: np.ndarray
    validation_mask: np.ndarray
    validation_available: bool
    q: np.ndarray
    equilibrium_weight: np.ndarray
    cvs: list[str]
    cvs_path_text: str
    cv_values_original: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    active: np.ndarray
    x_standardized: np.ndarray
    effective_block_size: int


def _prepare_normal_data(config: dict[str, Any], cfg: dict[str, Any]) -> PreparedNormalData:
    projected_path = _resolve_projected_values_path(config)
    values = pd.read_csv(projected_path)
    if "q_full" not in values.columns:
        raise ValueError(f"Projected-values CSV is missing required q_full column: {projected_path}")
    cvs, cvs_path_text = _resolve_cvs(config, values)
    weight_col = "weight" if "weight" in values.columns else "weights" if "weights" in values.columns else None
    if weight_col is None:
        warnings.warn("No equilibrium weight column found; using unit weights.", UserWarning)
        raw_weights = np.ones(len(values), dtype=float)
    else:
        raw_weights = values[weight_col].to_numpy(dtype=float)
    if np.any(np.isfinite(raw_weights) & (raw_weights < 0)):
        raise ValueError("Equilibrium weights must be non-negative.")
    if not np.any(np.isfinite(raw_weights) & (raw_weights > 0)):
        raise ValueError("Equilibrium weights have zero total weight.")
    positions_all = np.arange(len(values), dtype=np.int64)
    frame_all = values["frame_index"].to_numpy() if "frame_index" in values else positions_all.copy()
    q_all = values["q_full"].to_numpy(dtype=float)
    z_all = values[cvs].to_numpy(dtype=float)
    finite_mask = np.isfinite(q_all) & np.isfinite(raw_weights) & (raw_weights >= 0) & np.all(np.isfinite(z_all), axis=1)
    if not np.any(finite_mask):
        raise ValueError("All rows were removed by finite q_full, weight, and CV filtering.")
    values_clean = values.iloc[np.flatnonzero(finite_mask)].copy().reset_index(drop=True)
    positions = positions_all[finite_mask]
    frame_index = frame_all[finite_mask]
    q = q_all[finite_mask].astype(np.float64)
    weights = raw_weights[finite_mask].astype(np.float64)
    z = z_all[finite_mask].astype(np.float64)
    if float(np.sum(weights)) <= 0 or not np.isfinite(np.sum(weights)):
        raise ValueError("Equilibrium weights have zero or non-finite total after filtering.")
    split, effective_block_size, validation_available = _assign_block_split(positions, len(positions), cfg["validation"])
    train_mask = split == "train"
    validation_mask = split == "validation"
    if not np.any(train_mask):
        raise ValueError("The deterministic block split produced no training rows.")
    train_weights = weights[train_mask]
    center = np.sum(train_weights[:, None] * z[train_mask], axis=0) / np.sum(train_weights)
    scale = np.sqrt(np.sum(train_weights[:, None] * (z[train_mask] - center) ** 2, axis=0) / np.sum(train_weights))
    active = scale > float(cfg["standardization"]["scale_epsilon"])
    for cv, is_active in zip(cvs, active):
        if not is_active:
            warnings.warn(f"CV {cv!r} is constant on the training set and is inactive.", UserWarning)
    if not np.any(active):
        raise ValueError("All selected CVs are inactive after standardization.")
    x_all = (z - center) / np.where(active, scale, 1.0)
    return PreparedNormalData(
        projected_path=projected_path, values_input=values, values_clean=values_clean,
        positions=positions, frame_index=frame_index,
        block_id=positions // effective_block_size, split=split,
        train_mask=train_mask, validation_mask=validation_mask,
        validation_available=validation_available, q=q,
        equilibrium_weight=weights, cvs=cvs, cvs_path_text=cvs_path_text,
        cv_values_original=z, center=center, scale=scale, active=active,
        x_standardized=x_all[:, active], effective_block_size=effective_block_size,
    )


def _weighted_regression_direction(x: np.ndarray, q: np.ndarray, weights: np.ndarray, level: float, rng: np.random.Generator) -> np.ndarray:
    sqrt_w = np.sqrt(weights / np.sum(weights))
    beta, *_ = np.linalg.lstsq(x * sqrt_w[:, None], (q - level) * sqrt_w, rcond=None)
    norm = float(np.linalg.norm(beta))
    if not np.isfinite(norm) or norm <= np.finfo(float).eps:
        beta = rng.normal(size=x.shape[1])
        norm = float(np.linalg.norm(beta))
    return beta / norm


def _torch_loss(x, q, weights, u, c, cfg, min_ess, n_rows):
    direction = u / torch.clamp(torch.linalg.vector_norm(u), min=1e-30)
    s = x @ direction
    wsum = torch.sum(weights)
    mean_s = torch.sum(weights * s) / wsum
    scale = torch.sqrt(torch.clamp(torch.sum(weights * (s - mean_s) ** 2) / wsum, min=1e-30))
    h_eff = float(cfg["plane"]["bandwidth"]) * scale
    exponent = torch.clamp(-0.5 * ((s - c) / h_eff) ** 2, min=-80.0, max=0.0)
    kernel = torch.exp(exponent)
    a = weights * kernel
    den = torch.clamp(torch.sum(a), min=float(cfg["plane"]["denominator_epsilon"]))
    mean_q = torch.sum(a * q) / den
    variance = torch.sum(a * (q - mean_q) ** 2) / den
    mse = torch.sum(a * (q - float(cfg["plane"]["level"])) ** 2) / den
    ess = den**2 / torch.clamp(torch.sum(a * a), min=1e-30)
    mass = torch.sum((weights / wsum) * kernel)
    support = torch.relu((min_ess - ess) / max(min_ess, 1e-30)) ** 2
    mass_penalty = torch.relu((float(cfg["plane"]["min_kernel_mass"]) - mass) / max(float(cfg["plane"]["min_kernel_mass"]), 1e-30)) ** 2
    loss = variance + float(cfg["optimization"]["mean_penalty"]) * (mean_q - float(cfg["plane"]["level"])) ** 2
    loss = loss + float(cfg["optimization"]["support_penalty"]) * support + float(cfg["optimization"]["mass_penalty"]) * mass_penalty
    return loss, {"mean_q": mean_q, "variance_q": variance, "mse_from_half": mse, "effective_sample_size": ess, "kernel_mass": mass, "bandwidth_effective": h_eff, "projection_scale": scale, "direction": direction, "offset": c}


def _metric_record(x, q, weights, direction, offset, cfg, min_ess, bandwidth_effective=None):
    return _plane_statistics(
        x, q, weights, direction, offset, float(cfg["plane"]["bandwidth"]),
        denominator_epsilon=float(cfg["plane"]["denominator_epsilon"]), level=float(cfg["plane"]["level"]),
        min_ess=min_ess, min_kernel_mass=float(cfg["plane"]["min_kernel_mass"]),
        bandwidth_effective=bandwidth_effective,
        mean_penalty=float(cfg["optimization"]["mean_penalty"]),
        support_penalty=float(cfg["optimization"]["support_penalty"]),
        mass_penalty=float(cfg["optimization"]["mass_penalty"]),
    )


def _refine_offset(x, q, weights, direction, cfg, min_ess, trace, start_index):
    opt = cfg["optimization"]
    quantiles = opt["offset_quantiles"]
    s = x @ direction
    lo, hi = np.quantile(s, quantiles)
    grid = np.linspace(lo, hi, int(opt["offset_grid_size"]))
    level = float(cfg["plane"]["level"])
    vals = []
    for c in grid:
        m = _metric_record(x, q, weights, direction, float(c), cfg, min_ess)
        vals.append(float(m["mean_q"] - level) if np.isfinite(m["mean_q"]) else np.nan)
    roots: list[float] = []
    for left, right, f_left, f_right in zip(grid[:-1], grid[1:], vals[:-1], vals[1:]):
        if not (np.isfinite(f_left) and np.isfinite(f_right)):
            continue
        if f_left == 0:
            roots.append(float(left))
        elif f_left * f_right < 0:
            try:
                root = brentq(lambda c: float(_metric_record(x, q, weights, direction, c, cfg, min_ess)["mean_q"] - level), left, right)
                roots.append(float(root))
            except (ValueError, RuntimeError):
                pass
    supported = []
    for c in roots:
        metric = _metric_record(x, q, weights, direction, c, cfg, min_ess)
        metric["min_ess"] = min_ess
        if _passes_support(metric, cfg, level_required=True):
            supported.append(c)
    root_found = bool(supported)
    if supported:
        offset = min(supported, key=lambda c: float(_metric_record(x, q, weights, direction, c, cfg, min_ess)["variance_q"]))
    else:
        def objective(c):
            m = _metric_record(x, q, weights, direction, float(c), cfg, min_ess)
            if not np.isfinite(m["mean_q"]):
                return np.inf
            ess_penalty = max(0.0, (min_ess - float(m["effective_sample_size"])) / max(min_ess, 1e-30)) ** 2
            mass_penalty = max(0.0, (float(cfg["plane"]["min_kernel_mass"]) - float(m["kernel_mass"])) / max(float(cfg["plane"]["min_kernel_mass"]), 1e-30)) ** 2
            return (float(m["mean_q"]) - level) ** 2 + ess_penalty + mass_penalty
        result = minimize_scalar(objective, bounds=(float(lo), float(hi)), method="bounded")
        if not result.success or not np.isfinite(result.x):
            offset = float(grid[int(np.nanargmin(np.abs(vals)))]) if np.any(np.isfinite(vals)) else float(np.nanmedian(s))
        else:
            offset = float(result.x)
    return offset, root_found, len(roots)


def _passes_support(metrics: dict[str, Any], cfg: dict[str, Any], level_required: bool = False) -> bool:
    if not all(np.isfinite(float(metrics.get(k, np.nan))) for k in ("mean_q", "variance_q", "mse_from_half", "effective_sample_size", "kernel_mass")):
        return False
    if level_required and abs(float(metrics["mean_q"]) - float(cfg["plane"]["level"])) > float(cfg["plane"]["mean_tolerance"]):
        return False
    return float(metrics["effective_sample_size"]) >= float(metrics.get("min_ess", 0.0)) and float(metrics["kernel_mass"]) >= float(cfg["plane"]["min_kernel_mass"])


def _normalise_weights(weights: np.ndarray) -> np.ndarray:
    total = float(np.sum(weights, dtype=np.float64))
    return weights / total if total > 0 else np.full_like(weights, np.nan)


def _baseline(values: pd.DataFrame, weights: np.ndarray, cfg: dict[str, Any], mask: np.ndarray) -> dict[str, float]:
    names = ["baseline_n_selected", "baseline_mean_q", "baseline_std_q", "baseline_mse_from_half", "baseline_effective_sample_size"]
    result = {name: np.nan for name in names}
    if not cfg["baseline"].get("enabled", True) or "q_projected" not in values:
        return result
    q_projected = values["q_projected"].to_numpy(dtype=float)[mask]
    q = values["q_full"].to_numpy(dtype=float)[mask]
    weights = np.asarray(weights, dtype=float)[mask]
    selected = np.isfinite(q_projected) & np.isfinite(q) & (np.abs(q_projected - float(cfg["plane"]["level"])) <= float(cfg["baseline"].get("dq", 0.1)))
    if not np.any(selected):
        result["baseline_n_selected"] = 0
        return result
    a = weights[selected]
    q = q[selected]
    den = float(np.sum(a))
    mean = float(np.sum(a * q) / den)
    result.update({
        "baseline_n_selected": int(selected.sum()), "baseline_mean_q": mean,
        "baseline_std_q": math.sqrt(max(float(np.sum(a * (q - mean) ** 2) / den), 0.0)),
        "baseline_mse_from_half": float(np.sum(a * (q - float(cfg["plane"]["level"])) ** 2) / den),
        "baseline_effective_sample_size": float(den**2 / max(float(np.sum(a * a)), 1e-30)),
    })
    return result


def _output_paths(projected_path: Path, config: dict[str, Any]) -> dict[str, Path]:
    name = projected_path.name
    suffix = "_projected_values.csv"
    prefix = name[:-len(suffix)] if name.endswith(suffix) else projected_path.stem
    out_dir = Path(config.get("out_dir", config.get("output_dir", projected_path.parent)))
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{prefix}_separatrix_normal"
    return {key: out_dir / f"{stem}_{tail}" for key, tail in {
        "summary_path": "summary.csv", "coefficients_path": "coefficients.csv", "values_path": "values.csv",
        "trace_path": "trace.csv", "q_distribution_path": "q_distribution.pdf", "coordinate_path": "coordinate.pdf",
        "coefficients_plot_path": "coefficients.pdf",
    }.items()}


def _plot_q_distribution(
    values: pd.DataFrame,
    cfg: dict[str, Any],
    output_path: Path,
    train_mask: np.ndarray,
    validation_mask: np.ndarray,
    level: float,
):
    """Plot the split-wise conditional distribution of the reference q."""
    colors = {"train": "C0", "validation": "C1"}
    hist_bins = int(cfg["plots"].get("histogram_bins", 60))
    figsize = tuple(cfg.get("figsize", [3.0, 2.4]))
    fig, ax = publication_subplots(cfg, figsize=figsize, axes_aspect=figsize[0] / figsize[1])
    try:
        for split, mask in (("train", train_mask), ("validation", validation_mask)):
            if not np.any(mask):
                continue
            q = values.loc[mask, "q_full"].to_numpy(float)
            w = values.loc[mask, "conditional_weight"].to_numpy(float)
            if np.sum(w) <= 0:
                continue
            weights_for_histogram = w / np.sum(w)
            ax.hist(
                q,
                bins=hist_bins,
                range=[0, 1],
                weights=weights_for_histogram,
                density=False,
                alpha=0.45,
                color=colors[split],
            )
            mean = float(np.sum(w * q) / np.sum(w))
            std = math.sqrt(max(float(np.sum(w * (q - mean) ** 2) / np.sum(w)), 0.0))
            ax.axvline(
                mean,
                color=colors[split],
                ls="--",
                lw=plot_linewidth(cfg),
                label=f"{split.title()} mean={mean:.3f}, std={std:.3f}",
            )
        ax.axvline(level, color="k", ls=":", lw=plot_linewidth(cfg), label=f"q={level:g}")
        ax.set(xlabel=r"$q$", ylabel="Weighted cond. probability")
        ax.legend(fontsize=plot_fontsize(cfg, "legend_fontsize"), frameon=False)
        save_figure(fig, output_path, cfg)
    finally:
        plt.close(fig)
    return fig, ax


def _weighted_coordinate_profile(
    s: np.ndarray,
    q: np.ndarray,
    weights: np.ndarray,
    bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return an equilibrium-weighted q profile along the normal coordinate."""
    s = np.asarray(s, dtype=float)
    q = np.asarray(q, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if len(s) == 0:
        return np.array([], dtype=float), np.array([], dtype=float)
    minimum, maximum = float(np.min(s)), float(np.max(s))
    edges = (
        np.linspace(minimum, maximum, min(int(bins), max(2, len(np.unique(s)))) + 1)
        if maximum > minimum
        else np.array([minimum - 0.5, maximum + 0.5])
    )
    which = np.clip(np.digitize(s, edges) - 1, 0, len(edges) - 2)
    centers, means = [], []
    for index in range(len(edges) - 1):
        keep = which == index
        if np.any(keep):
            centers.append(float(np.average(s[keep], weights=weights[keep])))
            means.append(float(np.average(q[keep], weights=weights[keep])))
    return np.asarray(centers, dtype=float), np.asarray(means, dtype=float)


def _plot_normal_coordinate(
    values: pd.DataFrame,
    cfg: dict[str, Any],
    output_path: Path,
    train_mask: np.ndarray,
    validation_mask: np.ndarray,
    level: float,
    offset: float,
    weight_symbol: str = r"\pi",
):
    """Plot the equilibrium-weighted reference q against the normal coordinate."""
    colors = {"train": "C0", "validation": "C1"}
    figsize = tuple(cfg.get("figsize", [3.0, 2.4]))
    fig, ax = publication_subplots(cfg, figsize=figsize, axes_aspect=figsize[0] / figsize[1])
    try:
        bins = int(cfg["plots"].get("coordinate_bins", 50))
        for split, mask in (("train", train_mask), ("validation", validation_mask)):
            if not np.any(mask):
                continue
            s = values.loc[mask, "projected_coordinate"].to_numpy(float)
            q = values.loc[mask, "q_full"].to_numpy(float)
            w = values.loc[mask, "equilibrium_weight"].to_numpy(float)
            centers, means = _weighted_coordinate_profile(s, q, w, bins)
            if len(centers):
                ax.plot(centers, means, marker="o", ms=2.5, lw=plot_linewidth(cfg), color=colors[split], label=split.title())
        ax.axvline(offset, color="k", ls=":", lw=plot_linewidth(cfg), label="Optimised plane")
        ax.axhline(level, color="k", ls="--", lw=plot_linewidth(cfg), label=f"q={level:g}")
        ax.set(xlabel=r"$s$", ylabel=fr"$\langle q\rangle_{{{weight_symbol},s}}$")
        ax.legend(fontsize=plot_fontsize(cfg, "legend_fontsize"), frameon=False)
        save_figure(fig, output_path, cfg)
    finally:
        plt.close(fig)
    return fig, ax


def _plot_coefficients(coefficients_path: Path, cfg: dict[str, Any], output_path: Path):
    coeff = pd.read_csv(coefficients_path).sort_values("abs_coefficient_standardized", ascending=False)
    figsize = tuple(cfg.get("figsize", [3.0, 2.4]))
    fig, ax = publication_subplots(cfg, figsize=figsize, axes_aspect=figsize[0] / figsize[1])
    try:
        ax.bar(np.arange(len(coeff)), coeff["coefficient_standardized"], color="C0")
        ax.set_xticks(
            np.arange(len(coeff)),
            [get_cv_label(value, cfg, mode="feature") for value in coeff["cv"]],
            rotation=75,
            ha="right",
        )
        ax.axhline(0, color="k", lw=0.7)
        ax.set(xlabel="Selected CV", ylabel="Standardised coefficient")
        save_figure(fig, output_path, cfg)
    finally:
        plt.close(fig)
    return fig, ax


def _write_plots(values: pd.DataFrame, cfg: dict[str, Any], paths: dict[str, Path], train_mask: np.ndarray, validation_mask: np.ndarray, level: float, offset: float) -> None:
    set_plot_style(cfg)
    _plot_q_distribution(values, cfg, paths["q_distribution_path"], train_mask, validation_mask, level)

    _plot_normal_coordinate(values, cfg, paths["coordinate_path"], train_mask, validation_mask, level, offset)

    _plot_coefficients(paths["coefficients_path"], cfg, paths["coefficients_plot_path"])


def _fit_plane(
    prepared: PreparedNormalData,
    cfg: dict[str, Any],
    *,
    fit_label: str = "global",
    spatial_membership: np.ndarray | None = None,
) -> dict[str, Any]:
    """Reuse the separatrix-normal optimizer on prepared, optionally local data."""
    membership = np.ones(len(prepared.q), dtype=float) if spatial_membership is None else np.asarray(spatial_membership, dtype=float)
    local_weights = prepared.equilibrium_weight * np.where(np.isfinite(membership), membership, 0.0)
    train_rows = prepared.train_mask & (local_weights > 0) & np.isfinite(local_weights)
    val_rows = prepared.validation_mask & (local_weights > 0) & np.isfinite(local_weights)
    if not np.any(train_rows):
        raise RuntimeError(f"{fit_label}: no positive local training weights.")
    x, q = prepared.x_standardized, prepared.q
    x_train, q_train, w_train = x[train_rows], q[train_rows], local_weights[train_rows]
    x_val, q_val, w_val = x[val_rows], q[val_rows], local_weights[val_rows]
    min_ess_train = _minimum_effective_samples(cfg["plane"]["min_effective_samples"], cfg["plane"]["min_effective_fraction"], len(q_train))
    min_ess_val = _minimum_effective_samples(cfg["plane"]["min_effective_samples"], cfg["plane"]["min_effective_fraction"], len(q_val)) if len(q_val) else np.nan
    opt, level = cfg["optimization"], float(cfg["plane"]["level"])
    rng = np.random.default_rng(int(opt["seed"]))
    regression_direction = _weighted_regression_direction(x_train, q_train, w_train, level, rng)
    n_starts = 1 if x_train.shape[1] == 1 else int(opt["n_starts"])
    directions = [regression_direction] + [rng.normal(size=x_train.shape[1]) for _ in range(n_starts - 1)]
    directions = [direction / np.linalg.norm(direction) for direction in directions]
    trace_rows, candidates = [], []
    device = get_device(cfg) if "device" in cfg else torch.device("cpu")
    tx = torch.as_tensor(x_train, dtype=torch.float64, device=device)
    tq = torch.as_tensor(q_train, dtype=torch.float64, device=device)
    tw = torch.as_tensor(w_train, dtype=torch.float64, device=device)
    for start_index, initial_direction in enumerate(directions):
        try:
            initial_offset, _, _ = _refine_offset(x_train, q_train, w_train, initial_direction, cfg, min_ess_train, [], start_index)
            u = torch.tensor(initial_direction, dtype=torch.float64, device=device, requires_grad=True)
            c = torch.tensor(initial_offset, dtype=torch.float64, device=device, requires_grad=True)
            optimizer = torch.optim.Adam([u, c], lr=float(opt["learning_rate"]))
            initial_loss, _ = _torch_loss(tx, tq, tw, u, c, cfg, min_ess_train, len(q_train))
            best_loss = float(initial_loss.detach().cpu()) if torch.isfinite(initial_loss) else np.inf
            best_u, best_c, no_improve, converged = u.detach().cpu().numpy().copy(), float(c.detach().cpu()), 0, False
            for iteration in range(int(opt["adam_steps"])):
                optimizer.zero_grad(set_to_none=True)
                loss, details = _torch_loss(tx, tq, tw, u, c, cfg, min_ess_train, len(q_train))
                if not torch.isfinite(loss): raise FloatingPointError("non-finite Adam loss")
                loss.backward(); optimizer.step()
                value = float(loss.detach().cpu())
                if np.isfinite(value) and value < best_loss:
                    no_improve = 0 if best_loss - value > float(opt["early_stopping_tolerance"]) else no_improve + 1
                    best_loss, best_u, best_c = value, u.detach().cpu().numpy().copy(), float(c.detach().cpu())
                else: no_improve += 1
                if iteration % max(1, int(opt["trace_every"])) == 0 or iteration == int(opt["adam_steps"]) - 1:
                    trace_rows.append(_trace_row(start_index, "adam", iteration, value, details))
                if no_improve >= int(opt["early_stopping_patience"]): converged = True; break
            if int(opt["lbfgs_steps"]) > 0:
                u.data.copy_(torch.as_tensor(best_u, dtype=torch.float64, device=device)); c.data.fill_(best_c)
                lbfgs = torch.optim.LBFGS([u, c], max_iter=int(opt["lbfgs_steps"]), line_search_fn="strong_wolfe")
                def closure():
                    lbfgs.zero_grad(set_to_none=True)
                    loss_value, _ = _torch_loss(tx, tq, tw, u, c, cfg, min_ess_train, len(q_train))
                    if torch.isfinite(loss_value): loss_value.backward()
                    return loss_value
                lbfgs.step(closure)
                candidate_loss, candidate_details = _torch_loss(tx, tq, tw, u, c, cfg, min_ess_train, len(q_train))
                if torch.isfinite(candidate_loss) and float(candidate_loss.detach().cpu()) < best_loss:
                    best_u, best_c, best_loss = u.detach().cpu().numpy().copy(), float(c.detach().cpu()), float(candidate_loss.detach().cpu())
                trace_rows.append(_trace_row(start_index, "lbfgs", int(opt["lbfgs_steps"]), best_loss, candidate_details)); converged = True
            direction = np.asarray(best_u, dtype=float); direction /= np.linalg.norm(direction)
            offset, root_found, n_roots = _refine_offset(x_train, q_train, w_train, direction, cfg, min_ess_train, trace_rows, start_index)
            train_metrics = _metric_record(x_train, q_train, w_train, direction, offset, cfg, min_ess_train); train_metrics["min_ess"] = min_ess_train
            val_metrics = _metric_record(x_val, q_val, w_val, direction, offset, cfg, min_ess_val) if len(q_val) else _nan_metrics(); val_metrics["min_ess"] = min_ess_val
            candidates.append({"start_index": start_index, "direction": direction, "offset": offset, "train": train_metrics, "validation": val_metrics, "root_found": root_found, "n_roots": n_roots, "converged": converged or int(opt["adam_steps"]) == 0, "loss": float(train_metrics["loss"])})
        except Exception as exc:
            trace_rows.append({"start_index": start_index, "optimizer": "failure", "iteration": np.nan, "loss": np.nan, "failure_reason": str(exc)})
    if not candidates: raise RuntimeError(f"Every {fit_label} separatrix-normal optimisation start failed.")
    def candidate_key(candidate):
        tm, vm = candidate["train"], candidate["validation"]
        train_pass = _passes_support(tm, cfg, True); val_pass = prepared.validation_available and _passes_support(vm, cfg, True)
        both = train_pass and (val_pass if prepared.validation_available else True)
        metric = float(vm["mse_from_half"] if prepared.validation_available else tm["mse_from_half"])
        std = float(vm["std_q"] if prepared.validation_available else tm["std_q"])
        return (0 if both else 1, 0 if val_pass else 1, metric if np.isfinite(metric) else np.inf, std if np.isfinite(std) else np.inf, float(tm["loss"]) if np.isfinite(tm["loss"]) else np.inf, candidate["start_index"])
    selected = min(candidates, key=candidate_key)
    direction, offset = selected["direction"].copy(), float(selected["offset"])
    s_train = x_train @ direction
    covariance = float(np.sum(w_train * (s_train - _weighted_mean(s_train, w_train)) * (q_train - _weighted_mean(q_train, w_train))) / np.sum(w_train))
    first = np.flatnonzero(np.abs(direction) > 1e-14)
    if covariance < -1e-14 or (abs(covariance) <= 1e-14 and len(first) and direction[first[0]] < 0): direction, offset = -direction, -offset
    projection_scale = math.sqrt(max(_weighted_variance(x_train @ direction, w_train), 0.0))
    bandwidth_effective = float(cfg["plane"]["bandwidth"]) * projection_scale
    train_metrics = _metric_record(x_train, q_train, w_train, direction, offset, cfg, min_ess_train, bandwidth_effective)
    val_metrics = _metric_record(x_val, q_val, w_val, direction, offset, cfg, min_ess_val, bandwidth_effective) if len(q_val) else _nan_metrics()
    train_metrics["min_ess"], val_metrics["min_ess"] = min_ess_train, min_ess_val
    original_coeff = np.zeros(len(prepared.cvs)); original_coeff[prepared.active] = direction / prepared.scale[prepared.active]
    rhs_original = float(offset + np.sum(original_coeff * prepared.center)); original_norm = float(np.linalg.norm(original_coeff))
    final_s = prepared.x_standardized @ direction
    stats = _plane_statistics(prepared.x_standardized, prepared.q, local_weights, direction, offset, float(cfg["plane"]["bandwidth"]), bandwidth_effective=bandwidth_effective, denominator_epsilon=float(cfg["plane"]["denominator_epsilon"]), level=level)
    plane_kernel, conditional = np.asarray(stats["kernel"]), np.asarray(stats["conditional_weight"])
    values = prepared.values_clean.copy(); values["original_row_position"] = prepared.positions; values["frame_index"] = prepared.frame_index; values["block_id"] = prepared.block_id; values["split"] = prepared.split; values["q_full"] = prepared.q
    if "q_projected" not in values: values["q_projected"] = np.nan
    values["equilibrium_weight"] = prepared.equilibrium_weight; values["spatial_membership"] = membership; values["local_fit_weight"] = local_weights; values["projected_coordinate"] = final_s; values["plane_offset"] = offset; values["signed_plane_distance"] = final_s - offset; values["plane_kernel_value"] = plane_kernel; values["kernel_value"] = plane_kernel; values["conditional_weight"] = conditional; values["conditional_weight_normalized_within_split"] = np.nan
    for split_name in ("train", "validation"):
        mask = prepared.split == split_name; total = float(np.sum(conditional[mask])); values.loc[mask, "conditional_weight_normalized_within_split"] = conditional[mask] / total if total > 0 else np.nan
    standardized_coeff = np.zeros(len(prepared.cvs)); standardized_coeff[prepared.active] = direction
    coefficients = pd.DataFrame({"cv": prepared.cvs, "active": prepared.active, "center": prepared.center, "scale": prepared.scale, "coefficient_standardized": standardized_coeff, "coefficient_original": original_coeff})
    coefficients["abs_coefficient_standardized"] = np.abs(coefficients["coefficient_standardized"]); coefficients["coefficient_original_unit"] = original_coeff / original_norm if original_norm > 0 else np.nan; coefficients["abs_rank"] = coefficients["abs_coefficient_standardized"].rank(method="min", ascending=False).astype(int)
    success = bool(_passes_support(train_metrics, cfg, True) and (not prepared.validation_available or not len(q_val) or _passes_support(val_metrics, cfg, True)))
    summary = {"label": fit_label, "source_path": str(prepared.projected_path), "cvs_path": prepared.cvs_path_text, "n_rows_input": len(prepared.values_input), "n_rows_removed": len(prepared.values_input) - len(prepared.values_clean), "n_rows_used": len(prepared.values_clean), "n_cvs_requested": len(prepared.cvs), "n_cvs_active": int(np.sum(prepared.active)), "cvs": ";".join(prepared.cvs), "active_cvs": ";".join(cv for cv, ok in zip(prepared.cvs, prepared.active) if ok), "validation_available": bool(prepared.validation_available), "train_n": int(len(q_train)), "validation_n": int(len(q_val)), "block_size_requested": int(cfg["validation"]["block_size"]), "block_size_effective": prepared.effective_block_size, "validation_fraction": float(cfg["validation"]["fraction"]), "seed": int(opt["seed"]), "level": level, "bandwidth_fraction": float(cfg["plane"]["bandwidth"]), "bandwidth_effective": bandwidth_effective, "projection_scale_train": projection_scale, "plane_offset_standardized": offset, "plane_rhs_original": rhs_original, "plane_rhs_original_unit": rhs_original / original_norm if original_norm > 0 else np.nan, "selected_start": selected["start_index"], "n_starts_attempted": len(directions), "n_starts_finite": len(candidates), "offset_root_found": bool(selected["root_found"]), "n_offset_roots": int(selected["n_roots"]), "optimizer_converged": bool(selected["converged"]), "success": success, "failure_reason": "" if success else "no optimisation start met training and validation support/centring criteria"}
    for prefix, metrics in (("train", train_metrics), ("validation", val_metrics)):
        for key in ("mean_q", "variance_q", "std_q", "mse_from_half", "effective_sample_size", "kernel_mass"):
            value = float(metrics[key]); summary[f"{prefix}_{key}"] = value if np.isfinite(value) else np.nan
    summary.update(_baseline(prepared.values_clean, prepared.equilibrium_weight, cfg, prepared.validation_mask if prepared.validation_available else np.ones(len(prepared.q), dtype=bool)))
    return {"success": success, "summary": summary, "coefficients": coefficients, "values": values, "trace": pd.DataFrame(trace_rows), "direction": direction, "offset": offset, "bandwidth_effective": bandwidth_effective, "train_metrics": train_metrics, "validation_metrics": val_metrics, "membership": membership, "conditional_weight": conditional, "train_rows": train_rows, "validation_rows": val_rows}


def _calc_separatrix_normal_legacy(config: dict[str, Any], traj: pd.DataFrame | None = None) -> dict[str, Any]:
    """Fit and write the best supported local linear separatrix normal."""
    del traj
    cfg = _merge_defaults(config)
    _validate_config(cfg)
    projected_path = _resolve_projected_values_path(config)
    values = pd.read_csv(projected_path)
    if "q_full" not in values.columns:
        raise ValueError(f"Projected-values CSV is missing required q_full column: {projected_path}")
    cvs, cvs_path_text = _resolve_cvs(config, values)
    weight_col = "weight" if "weight" in values.columns else "weights" if "weights" in values.columns else None
    if weight_col is None:
        warnings.warn("No equilibrium weight column found; using unit weights.", UserWarning)
        raw_weights = np.ones(len(values), dtype=float)
    else:
        raw_weights = values[weight_col].to_numpy(dtype=float)
    if np.any(np.isfinite(raw_weights) & (raw_weights < 0)):
        raise ValueError("Equilibrium weights must be non-negative.")
    if not np.any(np.isfinite(raw_weights) & (raw_weights > 0)):
        raise ValueError("Equilibrium weights have zero total weight.")
    original_positions = np.arange(len(values), dtype=np.int64)
    frame_index = values["frame_index"].to_numpy() if "frame_index" in values else original_positions.copy()
    q = values["q_full"].to_numpy(dtype=float)
    cv_matrix = values[cvs].to_numpy(dtype=float)
    finite_mask = np.isfinite(q) & np.isfinite(raw_weights) & (raw_weights >= 0) & np.all(np.isfinite(cv_matrix), axis=1)
    if not np.any(finite_mask):
        raise ValueError("All rows were removed by finite q_full, weight, and CV filtering.")
    values_clean = values.iloc[np.flatnonzero(finite_mask)].copy().reset_index(drop=True)
    positions = original_positions[finite_mask]
    frame_clean = frame_index[finite_mask]
    q = q[finite_mask].astype(np.float64)
    weights = raw_weights[finite_mask].astype(np.float64)
    z = cv_matrix[finite_mask].astype(np.float64)
    if float(np.sum(weights)) <= 0 or not np.isfinite(np.sum(weights)):
        raise ValueError("Equilibrium weights have zero or non-finite total after filtering.")

    split, effective_block_size, validation_available = _assign_block_split(positions, len(positions), cfg["validation"])
    train_mask = split == "train"
    validation_mask = split == "validation"
    if not np.any(train_mask):
        raise ValueError("The deterministic block split produced no training rows.")
    train_weights = weights[train_mask]
    center = np.sum(train_weights[:, None] * z[train_mask], axis=0) / np.sum(train_weights)
    scale = np.sqrt(np.sum(train_weights[:, None] * (z[train_mask] - center) ** 2, axis=0) / np.sum(train_weights))
    active = scale > float(cfg["standardization"]["scale_epsilon"])
    for cv, is_active in zip(cvs, active):
        if not is_active:
            warnings.warn(f"CV {cv!r} is constant on the training set and is inactive.", UserWarning)
    if not np.any(active):
        raise ValueError("All selected CVs are inactive after standardization.")
    x_all = (z - center) / np.where(active, scale, 1.0)
    x = x_all[:, active]
    x_train, q_train, w_train = x[train_mask], q[train_mask], train_weights
    x_val, q_val, w_val = x[validation_mask], q[validation_mask], weights[validation_mask]
    n_train = len(q_train)
    min_ess_train = _minimum_effective_samples(cfg["plane"]["min_effective_samples"], cfg["plane"]["min_effective_fraction"], n_train)
    min_ess_val = _minimum_effective_samples(cfg["plane"]["min_effective_samples"], cfg["plane"]["min_effective_fraction"], len(q_val)) if len(q_val) else np.nan

    opt = cfg["optimization"]
    rng = np.random.default_rng(int(opt["seed"]))
    regression_direction = _weighted_regression_direction(x_train, q_train, w_train, float(cfg["plane"]["level"]), rng)
    n_starts = 1 if x_train.shape[1] == 1 else int(opt["n_starts"])
    directions = [regression_direction]
    directions.extend([rng.normal(size=x_train.shape[1]) for _ in range(n_starts - 1)])
    directions = [d / np.linalg.norm(d) for d in directions]
    trace_rows: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    device = get_device(config) if "device" in config else torch.device("cpu")
    tx = torch.as_tensor(x_train, dtype=torch.float64, device=device)
    tq = torch.as_tensor(q_train, dtype=torch.float64, device=device)
    tw = torch.as_tensor(w_train, dtype=torch.float64, device=device)

    for start_index, initial_direction in enumerate(directions):
        try:
            initial_offset, _, _ = _refine_offset(x_train, q_train, w_train, initial_direction, cfg, min_ess_train, [], start_index)
            u = torch.tensor(initial_direction, dtype=torch.float64, device=device, requires_grad=True)
            c = torch.tensor(initial_offset, dtype=torch.float64, device=device, requires_grad=True)
            optimizer = torch.optim.Adam([u, c], lr=float(opt["learning_rate"]))
            initial_loss, initial_details = _torch_loss(tx, tq, tw, u, c, cfg, min_ess_train, n_train)
            best_loss = float(initial_loss.detach().cpu()) if torch.isfinite(initial_loss) else np.inf
            best_u = u.detach().cpu().numpy().copy() if np.isfinite(best_loss) else None
            best_c = float(c.detach().cpu()) if np.isfinite(best_loss) else None
            no_improve = 0
            converged = False
            for iteration in range(int(opt["adam_steps"])):
                optimizer.zero_grad(set_to_none=True)
                loss, details = _torch_loss(tx, tq, tw, u, c, cfg, min_ess_train, n_train)
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite Adam loss")
                loss.backward()
                optimizer.step()
                loss_value = float(loss.detach().cpu())
                if np.isfinite(loss_value) and loss_value < best_loss:
                    if best_loss - loss_value > float(opt["early_stopping_tolerance"]):
                        no_improve = 0
                    else:
                        no_improve += 1
                    best_loss, best_u, best_c = loss_value, u.detach().cpu().numpy().copy(), float(c.detach().cpu())
                else:
                    no_improve += 1
                every = max(1, int(opt["trace_every"]))
                if iteration % every == 0 or iteration == int(opt["adam_steps"]) - 1:
                    trace_rows.append(_trace_row(start_index, "adam", iteration, loss_value, details))
                if no_improve >= int(opt["early_stopping_patience"]):
                    converged = True
                    break
            if best_u is None:
                raise FloatingPointError("no finite Adam iterate")
            if int(opt["lbfgs_steps"]) > 0:
                u.data.copy_(torch.as_tensor(best_u, dtype=torch.float64, device=device))
                c.data.fill_(best_c)
                lbfgs = torch.optim.LBFGS([u, c], max_iter=int(opt["lbfgs_steps"]), line_search_fn="strong_wolfe")
                def closure():
                    lbfgs.zero_grad(set_to_none=True)
                    loss_value, _ = _torch_loss(tx, tq, tw, u, c, cfg, min_ess_train, n_train)
                    if torch.isfinite(loss_value):
                        loss_value.backward()
                    return loss_value
                lbfgs.step(closure)
                candidate_loss, candidate_details = _torch_loss(tx, tq, tw, u, c, cfg, min_ess_train, n_train)
                if torch.isfinite(candidate_loss) and float(candidate_loss.detach().cpu()) < best_loss:
                    best_u = u.detach().cpu().numpy().copy()
                    best_c = float(c.detach().cpu())
                    best_loss = float(candidate_loss.detach().cpu())
                trace_rows.append(_trace_row(start_index, "lbfgs", int(opt["lbfgs_steps"]), best_loss, candidate_details))
                converged = True
            direction = np.asarray(best_u, dtype=float)
            direction /= np.linalg.norm(direction)
            offset, root_found, n_roots = _refine_offset(x_train, q_train, w_train, direction, cfg, min_ess_train, trace_rows, start_index)
            train_metrics = _metric_record(x_train, q_train, w_train, direction, offset, cfg, min_ess_train)
            train_metrics["min_ess"] = min_ess_train
            val_metrics = _metric_record(x_val, q_val, w_val, direction, offset, cfg, min_ess_val) if len(q_val) else _nan_metrics()
            if len(q_val):
                val_metrics["min_ess"] = min_ess_val
            candidates.append({"start_index": start_index, "direction": direction, "offset": offset, "train": train_metrics, "validation": val_metrics, "root_found": root_found, "n_roots": n_roots, "converged": converged or int(opt["adam_steps"]) == 0, "loss": float(train_metrics["loss"]),})
        except Exception as exc:
            trace_rows.append({"start_index": start_index, "optimizer": "failure", "iteration": np.nan, "loss": np.nan, "failure_reason": str(exc)})

    if not candidates:
        raise RuntimeError("Every separatrix-normal optimisation start failed.")
    def candidate_key(candidate):
        tm, vm = candidate["train"], candidate["validation"]
        train_pass = _passes_support(tm, cfg, True)
        val_pass = validation_available and _passes_support(vm, cfg, True)
        both = train_pass and (val_pass if validation_available else True)
        metric = float(vm["mse_from_half"] if validation_available else tm["mse_from_half"])
        std = float(vm["std_q"] if validation_available else tm["std_q"])
        return (0 if both else 1, 0 if (validation_available and val_pass) else 1, metric if np.isfinite(metric) else np.inf, std if np.isfinite(std) else np.inf, float(tm["loss"]) if np.isfinite(tm["loss"]) else np.inf, candidate["start_index"])
    selected = min(candidates, key=candidate_key)
    direction, offset = selected["direction"].copy(), float(selected["offset"])
    s_train = x_train @ direction
    cov = float(np.sum(w_train * (s_train - _weighted_mean(s_train, w_train)) * (q_train - _weighted_mean(q_train, w_train))) / np.sum(w_train))
    if cov < -1e-14:
        direction, offset = -direction, -offset
    elif abs(cov) <= 1e-14:
        first = np.flatnonzero(np.abs(direction) > 1e-14)
        if len(first) and direction[first[0]] < 0:
            direction, offset = -direction, -offset
    projection_scale_train = math.sqrt(max(_weighted_variance(x_train @ direction, w_train), 0.0))
    bandwidth_effective_train = float(cfg["plane"]["bandwidth"]) * projection_scale_train
    train_metrics = _metric_record(x_train, q_train, w_train, direction, offset, cfg, min_ess_train, bandwidth_effective_train)
    val_metrics = _metric_record(x_val, q_val, w_val, direction, offset, cfg, min_ess_val, bandwidth_effective_train) if len(q_val) else _nan_metrics()
    train_metrics["min_ess"], val_metrics["min_ess"] = min_ess_train, min_ess_val
    active_scales = scale[active]
    original_coeff = np.zeros(len(cvs), dtype=float)
    original_coeff[active] = direction / active_scales
    rhs_original = float(offset + np.sum(original_coeff * center))
    original_norm = float(np.linalg.norm(original_coeff))
    rhs_unit = rhs_original / original_norm if original_norm > 0 else np.nan
    final_s = x @ direction
    final_kernel = _plane_statistics(x, q, weights, direction, offset, float(cfg["plane"]["bandwidth"]), bandwidth_effective=bandwidth_effective_train, denominator_epsilon=float(cfg["plane"]["denominator_epsilon"]), level=float(cfg["plane"]["level"]))["kernel"]
    conditional = weights * final_kernel
    clean_output = values_clean.copy()
    clean_output["original_row_position"] = positions
    clean_output["frame_index"] = frame_clean
    clean_output["block_id"] = positions // effective_block_size
    clean_output["split"] = split
    clean_output["q_full"] = q
    if "q_projected" not in clean_output:
        clean_output["q_projected"] = np.nan
    clean_output["equilibrium_weight"] = weights
    clean_output["projected_coordinate"] = final_s
    clean_output["plane_offset"] = offset
    clean_output["signed_plane_distance"] = final_s - offset
    clean_output["kernel_value"] = final_kernel
    clean_output["conditional_weight"] = conditional
    clean_output["conditional_weight_normalized_within_split"] = np.nan
    for split_name in ("train", "validation"):
        mask = clean_output["split"].to_numpy() == split_name
        total = float(np.sum(conditional[mask]))
        clean_output.loc[mask, "conditional_weight_normalized_within_split"] = conditional[mask] / total if total > 0 else np.nan
    paths = _output_paths(projected_path, config)
    standardized_coeff = np.zeros(len(cvs), dtype=float)
    standardized_coeff[active] = direction
    coeff_df = pd.DataFrame({"cv": cvs, "active": active, "center": center, "scale": scale, "coefficient_standardized": standardized_coeff, "coefficient_original": original_coeff})
    coeff_df["abs_coefficient_standardized"] = np.abs(coeff_df["coefficient_standardized"])
    coeff_df["coefficient_original_unit"] = original_coeff / original_norm if original_norm > 0 else np.nan
    coeff_df["abs_rank"] = coeff_df["abs_coefficient_standardized"].rank(method="min", ascending=False).astype(int)
    trace_df = pd.DataFrame(trace_rows)
    summary = {
        "label": config.get("label", projected_path.stem), "source_path": str(projected_path), "cvs_path": cvs_path_text,
        "n_rows_input": len(values), "n_rows_removed": int(len(values) - len(values_clean)), "n_rows_used": len(values_clean),
        "n_cvs_requested": len(cvs), "n_cvs_active": int(np.sum(active)), "cvs": ";".join(cvs), "active_cvs": ";".join(cv for cv, ok in zip(cvs, active) if ok),
        "validation_available": bool(validation_available), "train_n": len(q_train), "validation_n": len(q_val), "block_size_requested": int(cfg["validation"]["block_size"]), "block_size_effective": effective_block_size, "validation_fraction": float(cfg["validation"]["fraction"]), "seed": int(cfg["optimization"]["seed"]),
        "level": float(cfg["plane"]["level"]), "bandwidth_fraction": float(cfg["plane"]["bandwidth"]), "bandwidth_effective": bandwidth_effective_train, "projection_scale_train": projection_scale_train, "plane_offset_standardized": offset, "plane_rhs_original": rhs_original, "plane_rhs_original_unit": rhs_unit,
        "selected_start": selected["start_index"], "n_starts_attempted": len(directions), "n_starts_finite": len(candidates), "offset_root_found": bool(selected["root_found"]), "n_offset_roots": int(selected["n_roots"]), "optimizer_converged": bool(selected["converged"]),
        "success": bool(_passes_support(train_metrics, cfg, True) and (not validation_available or _passes_support(val_metrics, cfg, True))), "failure_reason": "" if bool(_passes_support(train_metrics, cfg, True) and (not validation_available or _passes_support(val_metrics, cfg, True))) else "no optimisation start met training and validation support/centring criteria",
    }
    summary["values_path"] = str(paths["values_path"])
    summary["coefficients_path"] = str(paths["coefficients_path"])
    for prefix, metrics in (("train", train_metrics), ("validation", val_metrics)):
        for source, target in (("mean_q", "mean_q"), ("variance_q", "variance_q"), ("std_q", "std_q"), ("mse_from_half", "mse_from_half"), ("effective_sample_size", "effective_sample_size"), ("kernel_mass", "kernel_mass")):
            summary[f"{prefix}_{target}"] = float(metrics[source]) if np.isfinite(float(metrics[source])) else np.nan
    baseline_mask = validation_mask if validation_available else np.ones(len(values_clean), dtype=bool)
    summary.update(_baseline(values_clean, weights, cfg, baseline_mask))
    coeff_df.to_csv(paths["coefficients_path"], index=False)
    clean_output[["original_row_position", "frame_index", "block_id", "split", "q_full", "q_projected", "equilibrium_weight", "projected_coordinate", "plane_offset", "signed_plane_distance", "kernel_value", "conditional_weight", "conditional_weight_normalized_within_split"] + cvs].to_csv(paths["values_path"], index=False)
    pd.DataFrame([summary]).to_csv(paths["summary_path"], index=False)
    trace_df.to_csv(paths["trace_path"], index=False)
    _write_plots(clean_output, cfg, paths, clean_output["split"].to_numpy() == "train", clean_output["split"].to_numpy() == "validation", float(cfg["plane"]["level"]), offset)
    return {**{key: path for key, path in paths.items()}, "success": bool(summary["success"]), "summary": summary}


def calc_separatrix_normal(config: dict[str, Any], traj: pd.DataFrame | None = None) -> dict[str, Any]:
    """Fit the global normal and optionally analyze candidate transition-state regions."""
    cfg = _merge_defaults(config)
    _validate_config(cfg)
    if not cfg["transition_state_clustering"].get("enabled", False):
        result = _calc_separatrix_normal_legacy(config, traj)
        result["summary"]["transition_state_clustering_enabled"] = False
        pd.DataFrame([result["summary"]]).to_csv(result["summary_path"], index=False)
        return result
    del traj
    prepared = _prepare_normal_data(config, cfg)
    fit = _fit_plane(prepared, cfg, fit_label=config.get("label", prepared.projected_path.stem))
    paths = _output_paths(prepared.projected_path, config)
    fit["summary"]["values_path"] = str(paths["values_path"])
    fit["summary"]["coefficients_path"] = str(paths["coefficients_path"])
    fit["coefficients"].to_csv(paths["coefficients_path"], index=False)
    columns = ["original_row_position", "frame_index", "block_id", "split", "q_full", "q_projected", "equilibrium_weight", "projected_coordinate", "plane_offset", "signed_plane_distance", "kernel_value", "conditional_weight", "conditional_weight_normalized_within_split"] + prepared.cvs
    fit["values"][columns].to_csv(paths["values_path"], index=False)
    pd.DataFrame([fit["summary"]]).to_csv(paths["summary_path"], index=False)
    fit["trace"].to_csv(paths["trace_path"], index=False)
    _write_plots(fit["values"], cfg, paths, prepared.train_mask, prepared.validation_mask, float(cfg["plane"]["level"]), fit["offset"])
    from cvdiscovery.rate.separatrix_normal_clusters import run_transition_state_clustering
    cluster_result = run_transition_state_clustering(prepared, cfg, config, paths, fit)
    fit["summary"].update({"transition_state_clustering_enabled": True, **{key: cluster_result.get(key, "") for key in ("transition_state_clustering_success", "transition_state_clustering_failure_reason", "n_dbscan_clusters_raw", "n_dbscan_clusters_supported", "n_transition_state_regions", "transition_state_coverage_fraction", "transition_state_unassigned_fraction", "transition_state_summary_path", "transition_state_assignments_path", "transition_state_similarity_path", "transition_state_q_distributions_path", "transition_state_map_path", "transition_state_coverage_plot_path", "transition_state_normal_similarity_plot_path", "transition_state_weight_overlap_plot_path")}})
    pd.DataFrame([fit["summary"]]).to_csv(paths["summary_path"], index=False)
    return {**paths, "success": bool(fit["success"]), "summary": fit["summary"], **cluster_result}


def _nan_metrics() -> dict[str, float]:
    return {key: np.nan for key in ("mean_q", "variance_q", "std_q", "mse_from_half", "effective_sample_size", "kernel_mass", "bandwidth_effective", "loss")}


def _trace_row(start_index, optimizer, iteration, loss, details):
    value = lambda key: float(details[key].detach().cpu()) if torch.is_tensor(details.get(key)) else float(details.get(key, np.nan))
    return {"start_index": start_index, "optimizer": optimizer, "iteration": iteration, "loss": float(loss), "variance": value("variance_q"), "std_q": np.sqrt(max(value("variance_q"), 0.0)), "mean_q": value("mean_q"), "mse_from_half": value("mse_from_half"), "effective_sample_size": value("effective_sample_size"), "kernel_mass": value("kernel_mass"), "offset": value("offset"), "projection_scale": value("projection_scale"), "bandwidth_effective": value("bandwidth_effective")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Optimise a local linear separatrix normal from projected values.")
    parser.add_argument("config", nargs="?", help="YAML config containing a separatrix_normal block")
    parser.add_argument("--config", dest="config_option")
    args = parser.parse_args(argv)
    path = args.config_option or args.config
    if not path:
        parser.error("a config path is required")
    with open(path) as handle:
        loaded = yaml.safe_load(handle) or {}
    calc_separatrix_normal(loaded.get("separatrix_normal", loaded))
    return 0


__all__ = ["calc_separatrix_normal", "_plane_statistics", "_assign_block_split", "_minimum_effective_samples", "PreparedNormalData", "_prepare_normal_data", "_fit_plane", "_weighted_coordinate_profile", "DEFAULTS"]
