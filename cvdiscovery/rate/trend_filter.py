"""Robust first-order trend filtering for rate-curve derivatives.

The public plotting/ranking code historically estimated local slopes with
moving windows.  This module keeps that surface area separate from the solver:
fit a denoised piecewise-linear curve, then use its interval slopes as the
derivative estimate.
"""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize


try:  # pragma: no cover - exercised only when CVXPY is installed.
    import cvxpy as cp
except Exception:  # pragma: no cover - the scipy solver below is the fallback.
    cp = None


@dataclass(frozen=True)
class TrendFilterConfig:
    lambda_min: float = 1e-4
    lambda_max: float = 1e3
    n_lambda: int = 40
    lambda_selection: str | float = "bic"
    robust: bool = True
    huber_k: float = 1.345
    solver: str = "auto"
    max_iter: int = 2000
    smooth_l1_eps: float = 1e-6


@dataclass
class TrendFilterResult:
    x: np.ndarray
    y: np.ndarray
    weights: np.ndarray
    fitted: np.ndarray
    residuals: np.ndarray
    derivative: np.ndarray
    derivative_std: np.ndarray
    x_mid: np.ndarray
    x_left: np.ndarray
    x_right: np.ndarray
    residual_sigma: float
    best_lambda: float
    lambda_summary: pd.DataFrame
    config: TrendFilterConfig

    @property
    def point_derivative(self) -> np.ndarray:
        return interval_derivative_to_points(self.derivative)


def robust_mad_sigma(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 3:
        return 1.0

    med = np.median(values)
    mad = np.median(np.abs(values - med))
    sigma = mad / 0.6745
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = np.std(values)
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = 1.0
    return float(sigma)


def trend_filter_config(values: dict | TrendFilterConfig | None = None) -> TrendFilterConfig:
    if values is None:
        return TrendFilterConfig()
    if isinstance(values, TrendFilterConfig):
        return values

    allowed = set(TrendFilterConfig.__dataclass_fields__)
    data = {key: values[key] for key in allowed if key in values}
    for key in ("lambda_min", "lambda_max", "huber_k", "smooth_l1_eps"):
        if key in data:
            data[key] = float(data[key])
    for key in ("n_lambda", "max_iter"):
        if key in data:
            data[key] = int(data[key])
    if "robust" in data and isinstance(data["robust"], str):
        data["robust"] = data["robust"].strip().lower() in {"1", "true", "yes", "on"}
    cfg = TrendFilterConfig(**data)
    if cfg.lambda_min <= 0 or cfg.lambda_max <= 0:
        raise ValueError("lambda_min and lambda_max must be positive.")
    if cfg.lambda_min > cfg.lambda_max:
        raise ValueError("lambda_min cannot exceed lambda_max.")
    if cfg.n_lambda < 1:
        raise ValueError("n_lambda must be at least one.")
    if cfg.huber_k <= 0:
        raise ValueError("huber_k must be positive.")
    return cfg


def prepare_curve_arrays(
    x,
    y,
    variance=None,
    weights=None,
):
    """Return sorted finite arrays, merging duplicate x values."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if variance is not None:
        variance = np.asarray(variance, dtype=float)
    if weights is not None:
        weights = np.asarray(weights, dtype=float)

    finite = np.isfinite(x) & np.isfinite(y)
    if variance is not None:
        finite &= np.isfinite(variance) | np.isnan(variance)
    if weights is not None:
        finite &= np.isfinite(weights) & (weights > 0)

    x = x[finite]
    y = y[finite]
    variance = variance[finite] if variance is not None else None
    weights = weights[finite] if weights is not None else None

    if x.size < 3:
        raise ValueError("Need at least three finite data points for trend filtering.")

    order = np.argsort(x)
    x = x[order]
    y = y[order]
    variance = variance[order] if variance is not None else None
    weights = weights[order] if weights is not None else None

    unique_x, inverse = np.unique(x, return_inverse=True)
    if unique_x.size != x.size:
        merged_y = np.zeros_like(unique_x)
        merged_var = np.full_like(unique_x, np.nan)
        merged_weights = np.ones_like(unique_x)
        for idx in range(unique_x.size):
            mask = inverse == idx
            local_weights = weights[mask] if weights is not None else None
            if local_weights is not None and np.sum(local_weights) > 0:
                merged_y[idx] = np.average(y[mask], weights=local_weights)
            else:
                merged_y[idx] = np.mean(y[mask])
            if variance is not None:
                valid_var = variance[mask][np.isfinite(variance[mask]) & (variance[mask] > 0)]
                if valid_var.size:
                    merged_var[idx] = np.mean(valid_var)
            if weights is not None:
                merged_weights[idx] = np.mean(local_weights)
        x = unique_x
        y = merged_y
        variance = merged_var if variance is not None else None
        weights = merged_weights if weights is not None else None

    if np.any(np.diff(x) <= 0):
        raise ValueError("x values must be strictly increasing after duplicate merging.")

    if weights is None:
        weights = weights_from_variance(variance, len(y))
    else:
        weights = np.asarray(weights, dtype=float)
        median = np.median(weights[np.isfinite(weights) & (weights > 0)])
        weights = weights / median if np.isfinite(median) and median > 0 else np.ones_like(y)

    return x, y, weights, variance


def weights_from_variance(variance, n_points: int) -> np.ndarray:
    if variance is None:
        return np.ones(n_points, dtype=float)

    variance = np.asarray(variance, dtype=float)
    valid = np.isfinite(variance) & (variance > 0)
    if not np.any(valid):
        return np.ones(n_points, dtype=float)

    fill = np.median(variance[valid])
    variance = np.where(valid, variance, fill)
    weights = 1.0 / variance
    median = np.median(weights[np.isfinite(weights) & (weights > 0)])
    return weights / median if np.isfinite(median) and median > 0 else np.ones(n_points)


def trend_filter_curve(
    x,
    y,
    variance=None,
    weights=None,
    config: dict | TrendFilterConfig | None = None,
    verbose: bool = False,
) -> TrendFilterResult:
    """Fit a robust piecewise-linear curve and return interval derivatives."""
    cfg = trend_filter_config(config)
    x, y, weights, variance = prepare_curve_arrays(x, y, variance=variance, weights=weights)

    x_range = x[-1] - x[0]
    if not np.isfinite(x_range) or x_range <= 0:
        raise ValueError("x values must span a positive range.")
    x_norm = (x - x[0]) / x_range

    y_center = np.median(y)
    y_scale = np.std(y)
    if not np.isfinite(y_scale) or y_scale <= 0:
        y_scale = 1.0
    y_scaled = (y - y_center) / y_scale

    lambda_grid = _lambda_grid(cfg)
    huber_m = _huber_threshold(y_scaled, cfg)
    records = []
    fits = []

    for lam in lambda_grid:
        f_scaled, objective, status, solver = _solve_trend_filter(
            x_norm,
            y_scaled,
            weights,
            lam,
            cfg,
            huber_m,
            verbose=verbose,
        )
        residual = y_scaled - f_scaled
        weighted_rss = float(np.sum(weights * residual**2))
        df_eff, n_jumps = count_effective_segments(x_norm, f_scaled)
        bic = len(y_scaled) * np.log(max(weighted_rss / len(y_scaled), 1e-12)) + df_eff * np.log(len(y_scaled))
        records.append(
            {
                "lambda": float(lam),
                "objective": objective,
                "weighted_rss": weighted_rss,
                "df_eff": df_eff,
                "n_slope_jumps": n_jumps,
                "bic": bic,
                "status": status,
                "solver": solver,
            }
        )
        fits.append(f_scaled)

    lambda_summary = pd.DataFrame(records)
    best_index = _select_lambda_index(lambda_summary, cfg.lambda_selection)
    best_lambda = float(lambda_summary.iloc[best_index]["lambda"])
    fitted = y_center + y_scale * fits[best_index]
    residuals = y - fitted
    derivative = np.diff(fitted) / np.diff(x)
    derivative_std = estimate_derivative_std(x, residuals, variance=variance)

    return TrendFilterResult(
        x=x,
        y=y,
        weights=weights,
        fitted=fitted,
        residuals=residuals,
        derivative=derivative,
        derivative_std=derivative_std,
        x_mid=0.5 * (x[:-1] + x[1:]),
        x_left=x[:-1],
        x_right=x[1:],
        residual_sigma=robust_mad_sigma(residuals),
        best_lambda=best_lambda,
        lambda_summary=lambda_summary,
        config=cfg,
    )


def estimate_derivative_std(x, residuals, variance=None) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    dx = np.diff(x)
    if variance is not None:
        variance = np.asarray(variance, dtype=float)
        valid = np.isfinite(variance) & (variance > 0)
        if np.any(valid):
            fill = np.median(variance[valid])
            variance = np.where(valid, variance, fill)
            deriv_std = np.sqrt(variance[:-1] + variance[1:]) / dx
            if np.all(np.isfinite(deriv_std) & (deriv_std > 0)):
                return deriv_std

    sigma = robust_mad_sigma(residuals)
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = robust_mad_sigma(np.diff(residuals)) / np.sqrt(2.0)
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = np.finfo(float).eps
    return np.sqrt(2.0) * sigma / dx


def interval_derivative_to_points(derivative) -> np.ndarray:
    derivative = np.asarray(derivative, dtype=float)
    if derivative.size == 0:
        return np.array([], dtype=float)
    if derivative.size == 1:
        return np.array([derivative[0], derivative[0]], dtype=float)
    points = np.empty(derivative.size + 1, dtype=float)
    points[0] = derivative[0]
    points[-1] = derivative[-1]
    points[1:-1] = 0.5 * (derivative[:-1] + derivative[1:])
    return points


def count_effective_segments(x_norm, f_scaled, jump_tol=None):
    slopes = np.diff(f_scaled) / np.diff(x_norm)
    jumps = np.abs(np.diff(slopes))
    if jump_tol is None:
        jump_tol = 1e-4 * max(np.max(np.abs(slopes)), 1.0)
    n_jumps = int(np.sum(jumps > jump_tol))
    return n_jumps + 2, n_jumps


def warn_deprecated_option(name: str, replacement: str | None = None) -> None:
    message = f"{name} is deprecated for rate derivative estimation; trend filtering is now used."
    if replacement:
        message += f" Use {replacement} instead."
    warnings.warn(message, DeprecationWarning, stacklevel=3)


def _lambda_grid(cfg: TrendFilterConfig) -> np.ndarray:
    if cfg.n_lambda == 1:
        return np.array([cfg.lambda_min], dtype=float)
    return np.logspace(np.log10(cfg.lambda_min), np.log10(cfg.lambda_max), cfg.n_lambda)


def _huber_threshold(y_scaled, cfg: TrendFilterConfig) -> float:
    diff_sigma = robust_mad_sigma(np.diff(y_scaled)) / np.sqrt(2.0)
    return cfg.huber_k * max(diff_sigma, 1e-4)


def _select_lambda_index(summary: pd.DataFrame, selection: str | float) -> int:
    if isinstance(selection, (int, float)):
        target = float(selection)
        return int(np.argmin(np.abs(summary["lambda"].to_numpy(dtype=float) - target)))

    selection = str(selection).lower()
    try:
        target = float(selection)
    except ValueError:
        target = None
    if target is not None and np.isfinite(target):
        return int(np.argmin(np.abs(summary["lambda"].to_numpy(dtype=float) - target)))
    if selection == "bic":
        return int(summary["bic"].idxmin())
    if selection in {"min", "smallest"}:
        return 0
    if selection in {"max", "largest"}:
        return len(summary) - 1
    raise ValueError("lambda_selection must be 'bic', 'min', 'max', or a numeric lambda.")


def _solve_trend_filter(
    x_norm,
    y_scaled,
    weights,
    lam,
    cfg: TrendFilterConfig,
    huber_m,
    verbose=False,
):
    if cfg.solver in {"auto", "cvxpy"} and cp is not None:
        try:
            return _solve_with_cvxpy(x_norm, y_scaled, weights, lam, cfg, huber_m, verbose)
        except Exception:
            if cfg.solver == "cvxpy":
                raise

    if cfg.solver == "cvxpy" and cp is None:
        raise RuntimeError("CVXPY solver requested but cvxpy is not installed.")
    return _solve_with_scipy(x_norm, y_scaled, weights, lam, cfg, huber_m)


def _solve_with_cvxpy(x_norm, y_scaled, weights, lam, cfg, huber_m, verbose):
    n = len(y_scaled)
    f = cp.Variable(n)
    dx = np.diff(x_norm)
    slopes = cp.multiply(1.0 / dx, f[1:] - f[:-1])
    slope_jumps = slopes[1:] - slopes[:-1]
    residual = cp.multiply(np.sqrt(weights), f - y_scaled)
    if cfg.robust:
        data_loss = cp.sum(cp.huber(residual, M=huber_m))
    else:
        data_loss = 0.5 * cp.sum_squares(residual)
    problem = cp.Problem(cp.Minimize(data_loss + lam * cp.norm1(slope_jumps)))

    last_error = None
    for solver in ("CLARABEL", "OSQP", "ECOS", "SCS"):
        if solver not in cp.installed_solvers():
            continue
        try:
            problem.solve(solver=solver, warm_start=True, verbose=verbose)
            if f.value is not None and problem.status in {"optimal", "optimal_inaccurate"}:
                return np.asarray(f.value, dtype=float), float(problem.value), problem.status, solver
        except Exception as exc:  # pragma: no cover - solver-specific.
            last_error = exc
    raise RuntimeError(f"CVXPY failed to solve trend filtering. Last error: {last_error}")


def _solve_with_scipy(x_norm, y_scaled, weights, lam, cfg, huber_m):
    dx = np.diff(x_norm)
    inv_dx = 1.0 / dx
    sqrt_w = np.sqrt(weights)
    eps = cfg.smooth_l1_eps

    def objective_and_grad(f):
        raw_residual = f - y_scaled
        residual = sqrt_w * raw_residual
        if cfg.robust:
            scaled = residual / huber_m
            root = np.sqrt(1.0 + scaled**2)
            data = np.sum(huber_m**2 * (root - 1.0))
            grad = weights * raw_residual / root
        else:
            data = 0.5 * np.sum(residual**2)
            grad = weights * raw_residual

        slopes = (f[1:] - f[:-1]) * inv_dx
        jumps = slopes[1:] - slopes[:-1]
        smooth_abs = np.sqrt(jumps**2 + eps**2)
        penalty = lam * np.sum(smooth_abs)
        jump_grad = lam * jumps / smooth_abs

        grad_penalty = np.zeros_like(f)
        grad_penalty[:-2] += jump_grad * inv_dx[:-1]
        grad_penalty[1:-1] -= jump_grad * (inv_dx[:-1] + inv_dx[1:])
        grad_penalty[2:] += jump_grad * inv_dx[1:]
        return data + penalty, grad + grad_penalty

    result = minimize(
        fun=lambda f: objective_and_grad(f),
        x0=y_scaled.copy(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": cfg.max_iter, "ftol": 1e-10, "gtol": 1e-8},
    )
    return np.asarray(result.x, dtype=float), float(result.fun), str(result.message), "scipy"
