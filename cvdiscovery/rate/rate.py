import torch
import pandas as pd
import numpy as np
from scipy.signal import savgol_filter
import os
import warnings
from scipy.ndimage import gaussian_filter1d

from cvdiscovery.plotting import set_plot_style
from cvdiscovery.rate.plotting import (
    plot_time_corr,
    plot_slopes,
    plot_bootstrap_errors,
)

from cvdiscovery.rate.utils import get_device, load_data
from cvdiscovery.rate.trend_filter import trend_filter_curve, warn_deprecated_option
from cvdiscovery.inputs.utils import _get_cvs
from cvdiscovery.inputs.utils import load_trajectories as _load_trajectories

def calc_committors(model, positions, states, device):
    """Calculate committor values using the provided model."""
    input_tensor = torch.as_tensor(positions, dtype=torch.float, device=device)
    with torch.no_grad():
        output_tensor = model(input_tensor).cpu().detach().numpy().flatten()
    #result = np.where(states == 0, 0.0, output_tensor)
    #result = np.where(states == 1, 1.0, result)
    return output_tensor

def calc_logit(model, positions, states, device):
    """Calculate committor values using the provided model."""
    input_tensor = torch.as_tensor(positions, dtype=torch.float, device=device)
    with torch.no_grad():
        output_tensor = model.forward_id(input_tensor).cpu().detach().numpy().flatten()
    output_tensor = (output_tensor - output_tensor.min()) / (output_tensor.max() - output_tensor.min()) # Normalize to [0, 1]
    #result = np.where(states == 0, 0.0, output_tensor)
    #result = np.where(states == 1, 1.0, result)
    return output_tensor


def _correlate_indicator(traj, pA, lags, weights):
    """Calculates C_B and var_B for indicator variables."""
    c_vals, v_vals = [], []
    mean_I = np.mean(traj)
    var_I = np.var(traj)
    
    for i in lags:
        HB_0 = traj[:len(traj) - i]
        HB_t = traj[i:]

        weights_0 = np.sqrt(weights[:len(traj) - i] * weights[i:])
        N = len(HB_0)
        
        # Correlation
        #cbb = np.mean(HB_0**2) - np.mean(HB_0 * HB_t)
        cbb = (np.sum(weights_0 * HB_0**2) - np.sum(weights_0 * HB_0 * HB_t)) / np.sum(weights_0)
        c_vals.append(cbb / pA)
        
        # Variance / Error Propagation
        term1 = 4 * mean_I**2 * var_I
        term2 = np.mean(HB_0**2 * HB_t**2) - np.mean(HB_0 * HB_t)**2
        term3 = 4 * mean_I * (np.mean(HB_0**2 * HB_t) - mean_I * np.mean(HB_0 * HB_t))
        #v_vals.append((term1 + term2 - term3) / (pA**2 * N))
        v_vals.append(np.nan)
        
    return c_vals, v_vals

def _correlate_indicator_blocks(traj, pA, lags, weights, blocks):
    """Calculate C_B from resampled blocks, excluding cross-block lag pairs."""
    c_vals, v_vals = [], []

    for i in lags:
        numerator = 0.0
        denominator = 0.0

        for block in blocks:
            if i >= len(block):
                continue

            block_traj = traj[block]
            block_weights = weights[block]
            if i == 0:
                HB_0 = block_traj
                HB_t = block_traj
                weights_0 = block_weights
            else:
                HB_0 = block_traj[:-i]
                HB_t = block_traj[i:]
                weights_0 = np.sqrt(block_weights[:-i] * block_weights[i:])

            numerator += np.sum(weights_0 * HB_0**2) - np.sum(weights_0 * HB_0 * HB_t)
            denominator += np.sum(weights_0)

        c_vals.append(numerator / denominator / pA if denominator > 0 else np.nan)
        v_vals.append(np.nan)

    return c_vals, v_vals

def _correlate_committor(traj, pA, lags, weights):
    """Calculates C_q and var_q for committor values."""
    c_vals, v_vals = [], []
    
    for i in lags:
        q_0 = traj[:len(traj) - i]
        q_t = traj[i:]

        weights_0 = np.sqrt(weights[:len(traj) - i] * weights[i:])
        #weights_0 = weights[:len(traj) - i] 
        N = len(q_0)
        
        cs_array = (q_0 - q_t) ** 2 / 2.0
        #avg_cs = np.mean(cs_array)
        avg_cs = np.sum(weights_0 * cs_array) / np.sum(weights_0)

        c_vals.append(avg_cs / pA)
        #v_vals.append((np.mean(cs_array**2) - avg_cs**2) / (N * pA**2))
        v_vals.append(np.nan)
        
    return c_vals, v_vals

def _correlate_committor_blocks(traj, pA, lags, weights, blocks):
    """Calculate C_q from resampled blocks, excluding cross-block lag pairs."""
    c_vals, v_vals = [], []

    for i in lags:
        numerator = 0.0
        denominator = 0.0

        for block in blocks:
            if i >= len(block):
                continue

            block_traj = traj[block]
            block_weights = weights[block]
            if i == 0:
                q_0 = block_traj
                q_t = block_traj
                weights_0 = block_weights
            else:
                q_0 = block_traj[:-i]
                q_t = block_traj[i:]
                weights_0 = np.sqrt(block_weights[:-i] * block_weights[i:])

            cs_array = (q_0 - q_t) ** 2 / 2.0
            numerator += np.sum(weights_0 * cs_array)
            denominator += np.sum(weights_0)

        c_vals.append(numerator / denominator / pA if denominator > 0 else np.nan)
        v_vals.append(np.nan)

    return c_vals, v_vals

def calc_populations(states, weights):
    """Calculate populations pA and pB from the state trajectory."""
    IA = np.where(states == 0, 1.0, 0)
    IB = np.where(states == 1, 1.0, 0)

    avg_pA = np.average(IA,
                        weights=weights
                        )
    avg_pB = np.average(IB, weights=weights
            )
    print(IA.sum(), IB.sum())
    pB = avg_pB / (avg_pA + avg_pB)
    pA = avg_pA / (avg_pA + avg_pB)
    print(avg_pA, avg_pB)
    return pA, pB

def _calc_populations_quiet(states, weights):
    IA = np.where(states == 0, 1.0, 0)
    IB = np.where(states == 1, 1.0, 0)

    avg_pA = np.average(IA, weights=weights)
    avg_pB = np.average(IB, weights=weights)
    total = avg_pA + avg_pB
    if total == 0:
        return np.nan, np.nan
    return avg_pA / total, avg_pB / total

def calc_time_corr(method, lag_step, finish, save_freq, timestep, stride, pA, weights, I_traj=None, q_traj=None, blocks=None):
    # --- 1. Setup ---

    lags = np.arange(0, finish * lag_step + 1, lag_step)
    
    # Time conversion logic (convert from steps to ps)
    time_factor = 1e-3 * float(save_freq) * float(timestep) * stride
    times = lags * time_factor
    
    data = {"tau(ps)": times}

    # --- 2. Execution ---
    if method in ["indicator", "both"] and I_traj is not None:
        if blocks is None:
            c_b, var_b = _correlate_indicator(I_traj, pA, lags, weights)
        else:
            c_b, var_b = _correlate_indicator_blocks(I_traj, pA, lags, weights, blocks)
        data["C_B"] = c_b
        data["var_B"] = var_b
        
    if method in ["committor", "both"] and q_traj is not None:
        if blocks is None:
            c_q, var_q = _correlate_committor(q_traj, pA, lags, weights)
        else:
            c_q, var_q = _correlate_committor_blocks(q_traj, pA, lags, weights, blocks)
        data["C_q"] = c_q
        data["var_q"] = var_q

    if method == "logit" and q_traj is not None:
        if blocks is None:
            c_q, var_q = _correlate_committor(q_traj, pA, lags, weights)
        else:
            c_q, var_q = _correlate_committor_blocks(q_traj, pA, lags, weights, blocks)
        data["C_xi"] = c_q
        data["var_xi"] = var_q
    # --- 3. Wrap up ---
    return pd.DataFrame(data)

def calc_local_slopes(t, y, n_neighbors=5):
    """
    Computes the slope at each point using a moving linear regression.
    
    Parameters:
    t (array): Time values
    y (array): Time-series values
    n_neighbors (int): Number of points to include in the window
    
    Returns:
    slopes (array): The calculated slope for each point (padded with NaNs at edges)
    """
    warn_deprecated_option("n_neighbors", "trend_filter.lambda_min/lambda_max")
    return trend_filter_curve(t, y).point_derivative

def calc_fast_slopes(t, y, sigma=10):
    warn_deprecated_option("sigma", "trend_filter.lambda_min/lambda_max")
    result = trend_filter_curve(t, y)
    return result.point_derivative, np.full(len(result.x), np.nan)

def _get_fit_window(config):
    fit_window = config.get("fit_window_ps", config.get("fit_window", None))
    if fit_window is not None:
        if len(fit_window) != 2:
            raise ValueError("'fit_window' must contain exactly two values: [start_ps, end_ps].")
        fit_start_ps, fit_end_ps = fit_window
    else:
        fit_start_ps = config.get("fit_start_ps", config.get("fit_start", None))
        fit_end_ps = config.get("fit_end_ps", config.get("fit_end", None))

    if fit_start_ps is None and fit_end_ps is None:
        return None
    if fit_start_ps is None or fit_end_ps is None:
        raise ValueError("Both fit_start_ps and fit_end_ps must be provided to fit a rate.")

    fit_start_ps = float(fit_start_ps)
    fit_end_ps = float(fit_end_ps)
    if fit_start_ps >= fit_end_ps:
        raise ValueError("fit_start_ps must be smaller than fit_end_ps.")
    return fit_start_ps, fit_end_ps

def _fit_rate_window(time_corrs, method_cols, fit_start_ps, fit_end_ps):
    t = time_corrs["tau(ps)"].values
    fit_mask = (t >= fit_start_ps) & (t <= fit_end_ps)
    rows = []

    for col in method_cols:
        y = time_corrs[col].values
        valid = fit_mask & np.isfinite(t) & np.isfinite(y)
        n_points = int(np.sum(valid))
        if n_points < 2:
            intercept = np.nan
            slope = np.nan
            r_squared = np.nan
        else:
            slope, intercept = np.polyfit(t[valid], y[valid], 1)
            y_fit = intercept + slope * t[valid]
            ss_res = np.sum((y[valid] - y_fit) ** 2)
            ss_tot = np.sum((y[valid] - np.mean(y[valid])) ** 2)
            r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

        rows.append({
            "method_col": col,
            "fit_start_ps": fit_start_ps,
            "fit_end_ps": fit_end_ps,
            "n_points": n_points,
            "intercept": intercept,
            "slope_ps_inv": slope,
            "r_squared": r_squared,
        })

    return pd.DataFrame(rows)

def _get_bootstrap_config(config):
    bootstrap = config.get("bootstrap", None)
    if bootstrap is False:
        return None
    if bootstrap is None:
        bootstrap = {}
    elif bootstrap is True:
        bootstrap = {}
    elif bootstrap.get("enabled") is False:
        return None

    block_sizes = bootstrap.get("block_sizes", config.get("block_sizes", None))
    block_size = bootstrap.get("block_size", config.get("block_size", None))
    chunk_counts = bootstrap.get(
        "chunk_counts",
        bootstrap.get("chunk_count", config.get("chunk_counts", config.get("chunk_count", None))),
    )
    if chunk_counts is None:
        chunk_counts = bootstrap.get("n_chunks", config.get("n_chunks", None))

    if block_sizes is None and block_size is None and chunk_counts is None:
        return None
    if block_sizes is None:
        block_sizes = [] if block_size is None else [block_size]
    elif np.isscalar(block_sizes):
        block_sizes = [block_sizes]
    if np.isscalar(chunk_counts) and chunk_counts is not None:
        chunk_counts = [chunk_counts]
    elif chunk_counts is None:
        chunk_counts = []

    block_sizes = [int(size) for size in block_sizes]
    chunk_counts = [int(count) for count in chunk_counts]
    n_replicates = int(bootstrap.get("n_replicates", bootstrap.get("n_bootstrap", config.get("n_bootstrap", 200))))
    if n_replicates < 2:
        raise ValueError("Bootstrap requires at least two replicates.")

    return {
        "block_sizes": block_sizes,
        "chunk_counts": chunk_counts,
        "n_replicates": n_replicates,
        "overlap": bool(bootstrap.get("overlap", config.get("bootstrap_overlap", False))),
        "random_seed": bootstrap.get("random_seed", config.get("random_seed", None)),
    }

def _resample_block_indices(n_frames, block_size, overlap, rng):
    blocks = _resample_blocks(n_frames, block_size, overlap, rng)
    return np.concatenate(blocks)

def _resample_blocks(n_frames, block_size, overlap, rng):
    if block_size <= 0:
        raise ValueError("Bootstrap block sizes must be positive.")
    if block_size > n_frames:
        raise ValueError("Bootstrap block size cannot exceed the trajectory length.")

    step = 1 if overlap else block_size
    starts = np.arange(0, n_frames - block_size + 1, step)
    if len(starts) == 0:
        raise ValueError("No bootstrap blocks could be generated.")

    n_blocks = int(np.ceil(n_frames / block_size))
    sampled_starts = rng.choice(starts, size=n_blocks, replace=True)
    blocks = []
    remaining = n_frames
    for start in sampled_starts:
        length = min(block_size, remaining)
        blocks.append(np.arange(start, start + length))
        remaining -= length
        if remaining <= 0:
            break
    return blocks

def _split_contiguous_chunks(n_frames, chunk_count):
    if chunk_count <= 0:
        raise ValueError("Bootstrap chunk_count must be positive.")
    if chunk_count > n_frames:
        raise ValueError("Bootstrap chunk_count cannot exceed the trajectory length.")

    return [chunk for chunk in np.array_split(np.arange(n_frames), chunk_count) if len(chunk) > 0]

def _resample_chunk_blocks(n_frames, chunk_count, rng):
    chunks = _split_contiguous_chunks(n_frames, chunk_count)
    sampled_chunk_indices = rng.choice(np.arange(len(chunks)), size=len(chunks), replace=True)
    return [chunks[index] for index in sampled_chunk_indices]

def _local_block_ranges(blocks):
    ranges = []
    offset = 0
    for block in blocks:
        stop = offset + len(block)
        ranges.append(np.arange(offset, stop))
        offset = stop
    return ranges

def _bootstrap_lag_diagnostics(n_frames, lags, times, blocks, fit_start_ps, fit_end_ps):
    fit_mask = (times >= fit_start_ps) & (times <= fit_end_ps)
    fit_lags = lags[fit_mask]
    total_pairs = 0
    valid_pairs = 0
    lags_with_pairs = 0

    for lag in fit_lags:
        possible = max(n_frames - int(lag), 0)
        valid = sum(max(len(block) - int(lag), 0) for block in blocks)
        total_pairs += possible
        valid_pairs += valid
        if valid > 0:
            lags_with_pairs += 1

    pair_fraction = valid_pairs / total_pairs if total_pairs > 0 else np.nan
    return pair_fraction, lags_with_pairs, len(fit_lags)

def _bootstrap_rate_fits(
    method,
    lag_step,
    finish,
    save_freq,
    timestep,
    stride,
    method_cols,
    states,
    weights,
    I_traj,
    q_traj,
    fit_start_ps,
    fit_end_ps,
    bootstrap_config,
):
    rng = np.random.default_rng(bootstrap_config["random_seed"])
    rows = []
    n_frames = len(states)
    lags = np.arange(0, finish * lag_step + 1, lag_step)
    time_factor = 1e-3 * float(save_freq) * float(timestep) * stride
    times = lags * time_factor

    bootstrap_specs = [
        {
            "unit": "block_size",
            "block_size": int(block_size),
            "chunk_count": 0,
            "sampler": lambda block_size=block_size: _resample_blocks(
                n_frames,
                int(block_size),
                bootstrap_config["overlap"],
                rng,
            ),
        }
        for block_size in bootstrap_config["block_sizes"]
    ]
    bootstrap_specs.extend(
        {
            "unit": "chunk_count",
            "block_size": int(np.ceil(n_frames / chunk_count)),
            "chunk_count": int(chunk_count),
            "sampler": lambda chunk_count=chunk_count: _resample_chunk_blocks(
                n_frames,
                int(chunk_count),
                rng,
            ),
        }
        for chunk_count in bootstrap_config["chunk_counts"]
    )

    for spec in bootstrap_specs:
        for replicate in range(bootstrap_config["n_replicates"]):
            sampled_blocks = spec["sampler"]()
            indices = np.concatenate(sampled_blocks)
            local_blocks = _local_block_ranges(sampled_blocks)
            lag_pair_fraction, fit_lags_with_pairs, n_fit_lags = _bootstrap_lag_diagnostics(
                n_frames,
                lags,
                times,
                local_blocks,
                fit_start_ps,
                fit_end_ps,
            )
            boot_states = states[indices]
            boot_weights = weights[indices]
            boot_I_traj = I_traj[indices] if I_traj is not None else None
            boot_q_traj = q_traj[indices] if q_traj is not None else None
            boot_pA, _ = _calc_populations_quiet(boot_states, boot_weights)

            if not np.isfinite(boot_pA) or boot_pA == 0:
                for col in method_cols:
                    rows.append({
                        "method_col": col,
                        "bootstrap_unit": spec["unit"],
                        "block_size": spec["block_size"],
                        "chunk_count": spec["chunk_count"],
                        "replicate": replicate,
                        "slope_ps_inv": np.nan,
                        "fit_lag_pair_fraction": lag_pair_fraction,
                        "fit_lags_with_pairs": fit_lags_with_pairs,
                        "n_fit_lags": n_fit_lags,
                    })
                continue

            boot_corrs = calc_time_corr(
                method,
                lag_step,
                finish,
                save_freq,
                timestep,
                stride,
                boot_pA,
                boot_weights,
                boot_I_traj,
                boot_q_traj,
                blocks=local_blocks,
            )
            boot_fits = _fit_rate_window(boot_corrs, method_cols, fit_start_ps, fit_end_ps)
            for _, row in boot_fits.iterrows():
                rows.append({
                    "method_col": row["method_col"],
                    "bootstrap_unit": spec["unit"],
                    "block_size": spec["block_size"],
                    "chunk_count": spec["chunk_count"],
                    "replicate": replicate,
                    "slope_ps_inv": row["slope_ps_inv"],
                    "fit_lag_pair_fraction": lag_pair_fraction,
                    "fit_lags_with_pairs": fit_lags_with_pairs,
                    "n_fit_lags": n_fit_lags,
                })

    rates = pd.DataFrame(rows)
    summary = (
        rates.groupby(["method_col", "bootstrap_unit", "block_size", "chunk_count"], as_index=False)
        .agg(
            bootstrap_mean_slope_ps_inv=("slope_ps_inv", "mean"),
            bootstrap_std_slope_ps_inv=("slope_ps_inv", "std"),
            bootstrap_n_replicates=("slope_ps_inv", "count"),
            bootstrap_mean_fit_lag_pair_fraction=("fit_lag_pair_fraction", "mean"),
            bootstrap_min_fit_lag_pair_fraction=("fit_lag_pair_fraction", "min"),
            bootstrap_mean_fit_lags_with_pairs=("fit_lags_with_pairs", "mean"),
            bootstrap_n_fit_lags=("n_fit_lags", "max"),
        )
    )
    for _, row in summary.iterrows():
        pair_fraction = row["bootstrap_mean_fit_lag_pair_fraction"]
        if np.isfinite(pair_fraction) and pair_fraction < 0.5:
            bootstrap_label = (
                f"chunk_count={int(row['chunk_count'])}"
                if row["bootstrap_unit"] == "chunk_count"
                else f"block_size={int(row['block_size'])}"
            )
            print(
                "Warning: bootstrap "
                f"{bootstrap_label} keeps only {pair_fraction:.2f} "
                "of fit-window lag pairs within sampled blocks. Consider larger blocks."
            )
    return rates, summary

def calc_rate(config, traj=None):
    label = config.get("label", "default")
    method = config.get("method", "committor")
    model_fn = config.get("model_fn",None)
    out_dir = config.get("output_dir", config.get("out_dir", "./output"))
    stride = config.get("stride", 1)
    n_frames = config.get("n_frames", -1)
    cvs = config.get("cvs", None)
    font_path = config.get("font_path", None)
    traj_fn_pat = config.get("traj_fn_pattern", None)
    print_rate = config.get("print_rate", None)
    method = config.get("method", "indicator")
    lag_step = config.get("lag_step", 1)
    finish = config.get("finish")
    save_freq = config.get("save_freq")
    timestep = config.get("timestep")

    conv = config.get("conv", None)
    if conv is not None:
        warnings.warn(
            "'conv' is deprecated because second-derivative convergence is no longer used. "
            "Use trend_filter.n_std in plot-rate ranking configs.",
            DeprecationWarning,
            stacklevel=2,
        )
    conv = 1e-2 if conv is None else conv
    

    set_plot_style(config)

    if traj is None:
        traj = _load_trajectories(traj_fn_pat)

    cvs = _get_cvs(cvs, traj)
    # 2. Data Preparation
    positions_inputs, states, weights = load_data(cvs, traj, stride, n_frames)
    pA, _ = calc_populations(states, weights)
    
    # Standardize states: Convert intermediates (-1) to State A (0)
    I_traj = np.where(states == -1, 0, states)
    
    # 3. Committor Calculation (Conditional)
    q_traj = None
    if method in ["committor", "both"]:
        device = get_device(config)
        model = torch.jit.load(model_fn, map_location=device).to(device)
        q_traj = calc_committors(model, positions_inputs, states, device)

    elif method == "logit":
        device = get_device(config)
        model = torch.jit.load(model_fn, map_location=device).to(device)
        q_traj = calc_logit(model, positions_inputs, states, device)

    # 4. Core Correlation Calculation
    time_corrs = calc_time_corr(method, lag_step, finish, save_freq, timestep, stride, pA, weights, I_traj, q_traj)
    
    path_dir = os.path.join(out_dir)
    if not os.path.exists(path_dir):
        os.makedirs(path_dir)

    output_base = f"{label}_{method}"
    time_corrs.to_csv(os.path.join(out_dir, f"{output_base}_rate.csv"), index=False)

    # 5. Analysis & Plotting Dispatch
    # Map internal column names to plotting metadata
    analysis_tasks = []
    if "C_B" in time_corrs.columns:
        analysis_tasks.append({
            "col": "C_B", "label": "IB",
            "clabel": r"$C[I_B;\tau]/p_A$", "slabel": r"$S[I_B;\tau]$"
        })
    if "C_q" in time_corrs.columns:
        analysis_tasks.append({
            "col": "C_q", "label": "q", 
            "clabel": r"$C[q;\tau]/p_A$", "slabel": r"$S[q;\tau]$"
        })
    if "C_xi" in time_corrs.columns:
        analysis_tasks.append({
            "col": "C_xi", "label": "xi", 
            "clabel": r"$C[\xi;\tau]/p_A$", "slabel": r"$S[\xi;\tau]$"
        })

    method_cols = [c for c in ["C_B", "C_q", "C_xi"] if c in time_corrs.columns]
    fit_window = _get_fit_window(config)
    fit_results = None
    fit_results_for_plot = None
    if fit_window is not None:
        fit_start_ps, fit_end_ps = fit_window
        fit_results = _fit_rate_window(time_corrs, method_cols, fit_start_ps, fit_end_ps)
        fit_results_for_plot = fit_results.copy()

        bootstrap_config = _get_bootstrap_config(config)
        if bootstrap_config is not None:
            bootstrap_rates, bootstrap_summary = _bootstrap_rate_fits(
                method,
                lag_step,
                finish,
                save_freq,
                timestep,
                stride,
                method_cols,
                states,
                weights,
                I_traj,
                q_traj,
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
                selected_summary[[
                    "method_col",
                    "block_size",
                    "bootstrap_std_slope_ps_inv",
                    "bootstrap_n_replicates",
                ]],
                on="method_col",
                how="left",
            )
            fit_results = fit_results.merge(
                selected_summary,
                on="method_col",
                how="left",
            )

        fit_results.to_csv(os.path.join(out_dir, f"{output_base}_fit_results.csv"), index=False)

    slopes = {}
    t = time_corrs["tau(ps)"].values
    var_cols = {"C_B": "var_B", "C_q": "var_q", "C_xi": "var_xi"}
    if True:
        for col in method_cols:
            variance = time_corrs[var_cols[col]].values if var_cols[col] in time_corrs.columns else None
            slopes[col] = trend_filter_curve(
                t,
                time_corrs[col].values,
                variance=variance,
                config=config.get("trend_filter", config),
            ).point_derivative
        plot_slopes(conv, t, slopes, out_path=os.path.join(out_dir, output_base), layout_config=config)

        # Final Summary Plot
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

    #except:
    #    print("Couldn't calculate slopes.")
    #    plot_time_corr(conv, finish, time_corrs, out_path=os.path.#join(out_dir, output_base), print_rate=False)
    
    return

if __name__ == "__main__":
    pass
