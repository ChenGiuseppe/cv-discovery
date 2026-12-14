"""Equilibrium-weighted committor gradient magnitudes across q/logit intervals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from cvdiscovery.plotting import publication_subplots, save_figure, set_plot_style
from cvdiscovery.rate.conformational_spread import (
    _features, _intervals, _path, _records, align_frames, weighted_stats,
)
from cvdiscovery.rate.utils import get_device


def _scalar_output(output, n):
    if not isinstance(output, torch.Tensor) or output.numel() != n:
        raise ValueError("Models must return one scalar per input row.")
    output = output.reshape(n).to(torch.float64)
    if not torch.isfinite(output).all():
        raise ValueError("Model output contains nonfinite values.")
    return output


def _gradient(output, inputs):
    if not output.requires_grad:
        return torch.zeros_like(inputs)
    gradient = torch.autograd.grad(output.sum(), inputs, allow_unused=True)[0]
    return torch.zeros_like(inputs) if gradient is None else gradient


def evaluate_gradients(models, features, *, model_output="committor", logit_method="auto",
                       logit_min_probability=1e-12, verify_logits=True, device="cpu"):
    """Differentiate mean q for sample-independent models; return raw-input gradients.

    Stable logits differentiate logit(mean(sigmoid(member logits))), not the
    mean of member logits. Probability-only models mark unsafe logit gradients
    unavailable rather than clipping their predictions.
    """
    if not models:
        raise ValueError("At least one model is required.")
    if model_output not in {"committor", "logit"}:
        raise ValueError("model_output must be committor or logit.")
    epsilon = float(logit_min_probability)
    if not np.isfinite(epsilon) or not 0 < epsilon < .5:
        raise ValueError("logit_min_probability must be finite and in (0, 0.5).")
    x = torch.as_tensor(features, dtype=torch.float64, device=device).detach().requires_grad_(True)
    if x.ndim != 2 or not torch.isfinite(x).all():
        raise ValueError("Model input features must be a finite 2D array.")
    method = "forward_id" if logit_method == "auto" else logit_method
    stable = model_output == "logit" or (method not in {None, "none"} and all(hasattr(m, method) for m in models))
    if model_output == "committor" and logit_method not in {None, "none", "auto"} and not stable:
        raise ValueError(f"Not every model exposes the requested logit method {method!r}.")
    outputs = []
    with torch.enable_grad():
        for model in models:
            parameter = next(model.parameters(), None)
            if parameter is None:
                parameter = next(model.buffers(), None)
            dtype = parameter.dtype if parameter is not None and parameter.is_floating_point() else torch.float32
            model_x = x.to(dtype=dtype)
            if model_output == "logit":
                output = model(model_x)
            elif stable:
                output = getattr(model, method)(model_x)
            else:
                output = model(model_x)
            output = _scalar_output(output, len(x))
            if stable and model_output == "committor" and verify_logits:
                with torch.no_grad():
                    q_forward = _scalar_output(model(model_x), len(x))
                if not torch.allclose(q_forward, torch.sigmoid(output), rtol=1e-5, atol=1e-7):
                    raise ValueError("Exported logits do not reproduce model probabilities; use logit_method: none or the correct method.")
            if not stable and not torch.all((output >= 0) & (output <= 1)):
                raise ValueError("Committor models must return probabilities in [0, 1].")
            outputs.append(output)
        members = torch.stack(outputs)
        if stable:
            log_q = torch.logsumexp(F.logsigmoid(members), dim=0) - np.log(len(models))
            log_one_minus_q = torch.logsumexp(F.logsigmoid(-members), dim=0) - np.log(len(models))
            z = log_q - log_one_minus_q
            grad_z = _gradient(z, x)
            grad_q = grad_z * torch.exp(log_q + log_one_minus_q)[:, None]
            q = torch.sigmoid(members).mean(dim=0)
        else:
            q = members.mean(dim=0)
            grad_q = _gradient(q, x)
            interior = (q >= epsilon) & (q <= 1 - epsilon)
            z = torch.full_like(q, float("nan"))
            grad_z = torch.full_like(grad_q, float("nan"))
            z[interior] = torch.log(q[interior]) - torch.log1p(-q[interior])
            grad_z[interior] = grad_q[interior] / (q[interior] * (1 - q[interior]))[:, None]
    if not torch.isfinite(grad_q).all():
        raise ValueError("Committor gradients contain nonfinite values.")
    result = [item.detach().cpu().numpy() for item in (q, z, grad_q, grad_z)]
    return (*result, "stable_logits" if stable else "probability_chain_rule")


def _model_paths(system, base, device):
    single = system.get("model_fn")
    ensemble = system.get("model_ensemble") or {}
    if bool(single) == bool(ensemble):
        raise ValueError("Specify exactly one of model_fn or model_ensemble.")
    if single:
        paths = [_path(single, base)]
    elif bool(ensemble.get("manifest")) != bool(ensemble.get("model_fns")):
        if ensemble.get("manifest"):
            manifest_path = _path(ensemble["manifest"], base)
            manifest = pd.read_csv(manifest_path)
            column = ensemble.get("manifest_column", "cpu_model_fn" if device.type == "cpu" and "cpu_model_fn" in manifest else "model_fn")
            if column not in manifest or manifest.empty or manifest[column].isna().any():
                raise ValueError(f"Manifest needs a nonempty {column!r} column.")
            paths = [_path(value, manifest_path.parent) for value in manifest[column]]
        else:
            paths = [_path(value, base) for value in ensemble["model_fns"]]
    else:
        raise ValueError("model_ensemble needs exactly one of manifest or model_fns.")
    paths = [path.resolve() for path in paths]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Model paths must be nonempty and unique.")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    return paths


def _moments(values, weights):
    valid = np.isfinite(values)
    mean, variance, ess = weighted_stats(np.asarray(values)[valid, None], weights[valid])
    return {"mean": float(mean[0]), "std": float(np.sqrt(variance[0])),
            "rms": float(np.sqrt(variance[0] + mean[0]**2)),
            "n_valid": int(valid.sum()), "n_positive_weight": int((weights[valid] > 0).sum()),
            "weight_sum": float(weights[valid].sum()),
            "effective_sample_size": ess}


def _analyze_system(system, config, base, output):
    features = _features(system, base)
    if system.get("periodic"):
        raise ValueError("Gradient inputs must match the trained model; supply its existing sin/cos features, not a new periodic embedding.")
    if system.get("separatrix_config") or system.get("records"):
        records, columns = _records(system, base)
    else:
        records = [{"label": "full_model"}]
        columns = {"weight_column": system.get("weight_column", "weight")}
    key = system.get("trajectory_frame_column")
    weight_column = columns.get("weight_column")
    trajectory_columns = list(features) + ([key] if key and key not in features else [])
    if "path" not in records[0] and weight_column and weight_column not in trajectory_columns:
        trajectory_columns.append(weight_column)
    # Explicit lists preserve the concatenation order used by projected frame IDs.
    sources = system["trajectory"]
    if not isinstance(sources, list):
        sources = [sources]
    if not sources:
        raise ValueError("trajectory must contain at least one CSV path.")
    trajectory = pd.concat(
        [pd.read_csv(_path(source, base), usecols=trajectory_columns) for source in sources],
        ignore_index=True,
    )
    if key and (trajectory[key].isna().any() or trajectory[key].duplicated().any()):
        raise ValueError("Trajectory frame IDs must be non-null and unique.")
    x = trajectory[features].to_numpy(dtype=float)
    record_data = []
    for record in records:
        if "path" in record:
            usecols = [system.get("values_frame_column", "frame_index"), columns.get("q_full", "q_full")]
            if "q_projected" in config.get("selection", ["q_full"]):
                usecols.append(columns.get("q_projected", "q_projected"))
            if weight_column:
                usecols.append(weight_column)
            values = pd.read_csv(record["path"], usecols=list(dict.fromkeys(usecols)))
            positions = align_frames(trajectory, values, key, system.get("values_frame_column", "frame_index"))
        else:
            stride = int(system.get("stride", 1))
            if stride <= 0:
                raise ValueError("stride must be positive.")
            positions = np.arange(len(trajectory))[:system.get("n_frames"):stride]
            values = trajectory.iloc[positions]
        weights = values[weight_column].to_numpy(dtype=float) if weight_column else np.ones(len(values))
        if not np.all(np.isfinite(weights) & (weights >= 0)) or not np.isfinite(weights.sum()):
            raise ValueError("Equilibrium weights must be finite and nonnegative with a finite total.")
        record_data.append((record, values, positions, weights))
    _, _, reference_positions, reference_weights = record_data[0]
    finite_reference = np.isfinite(x[reference_positions]).all(axis=1)
    center, variance, ref_ess = weighted_stats(x[reference_positions][finite_reference], reference_weights[finite_reference])
    if ref_ess == 0:
        raise ValueError("Reference ensemble has no positive-weight finite structural rows.")
    if not np.isfinite(variance).all():
        raise ValueError("Reference feature variances must be finite.")
    epsilon = float(system.get("variance_epsilon", 1e-12))
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("variance_epsilon must be finite and nonnegative.")
    active = variance > epsilon
    if not active.any():
        raise ValueError("All reference features are constant.")
    scaling = system.get("scaling", "standardized")
    if scaling not in {"standardized", "raw"}:
        raise ValueError("scaling must be standardized or raw.")
    # y=(x-center)/scale implies dq/dy = scale * dq/dx.
    scale = np.where(active, np.sqrt(variance) if scaling == "standardized" else 1.0, 0.0)
    pd.DataFrame({"feature": features, "reference_mean": center, "reference_variance": variance,
                  "gradient_scale": scale, "active": active}).to_csv(output / "reference_scaling.csv", index=False)
    metric_masks = {"full": active}
    for record, _, _, _ in record_data:
        subset = record.get("features")
        if subset is None and record.get("cvs_path"):
            subset = pd.read_csv(_path(record["cvs_path"], base))[record.get("cvs_column", "selected_cv")].tolist()
        if subset:
            if set(subset) - set(features):
                raise ValueError(f"{record['label']}: CV subset contains features outside model inputs.")
            mask = np.isin(features, subset) & active
            if mask.any():
                metric_masks["cv_subset:" + record["label"]] = mask
    evaluation_positions = np.unique(np.concatenate([item[2] for item in record_data]))
    evaluation_positions = evaluation_positions[np.isfinite(x[evaluation_positions]).all(axis=1)]
    if not len(evaluation_positions):
        raise ValueError("No finite evaluation rows.")
    lookup = np.full(len(trajectory), -1, dtype=int)
    lookup[evaluation_positions] = np.arange(len(evaluation_positions))
    device = get_device({"device": system.get("device", config.get("device", "cpu"))})
    paths = _model_paths(system, base, device)
    models = [torch.jit.load(str(path), map_location=device).to(device).eval() for path in paths]
    for model in models:
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    batch_size = int(config.get("batch_size", 2048))
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    q, z = np.empty(len(evaluation_positions)), np.empty(len(evaluation_positions))
    magnitudes = {metric: (np.empty(len(q)), np.empty(len(q))) for metric in metric_masks}
    inference_path = None
    for start in range(0, len(q), batch_size):
        stop = min(start + batch_size, len(q))
        qb, zb, grad_q, grad_z, inference_path = evaluate_gradients(
            models, x[evaluation_positions[start:stop]], model_output=system.get("model_output", "committor"),
            logit_method=system.get("logit_method", "auto"),
            logit_min_probability=config.get("logit_min_probability", 1e-12),
            verify_logits=start == 0, device=device)
        q[start:stop], z[start:stop] = qb, zb
        for metric, mask in metric_masks.items():
            magnitudes[metric][0][start:stop] = np.linalg.norm(grad_q[:, mask] * scale[mask], axis=1)
            magnitudes[metric][1][start:stop] = np.linalg.norm(grad_z[:, mask] * scale[mask], axis=1)
        if start == 0 or stop == len(q) or (start // batch_size) % 50 == 0:
            print(f"{system['name']}: gradients {stop}/{len(q)} frames", flush=True)
    del models
    min_ess = float(config.get("min_effective_samples", 20))
    if not np.isfinite(min_ess) or min_ess <= 0:
        raise ValueError("min_effective_samples must be finite and positive.")
    rows, diagnostics = [], []
    selections = config.get("selection", ["q_full"])
    if not selections or any(s not in {"q_full", "q_projected"} for s in selections):
        raise ValueError("selection must contain q_full and/or q_projected.")
    if "q_projected" in selections and "path" not in records[0]:
        raise ValueError("q_projected selection requires saved projected-value records.")
    for record, values, positions, weights in record_data:
        print(f"{system['name']}: summarizing {record['label']}", flush=True)
        index = lookup[positions]
        valid = index >= 0
        index, weights = index[valid], weights[valid]
        if "path" in record:
            saved_q = values[columns["q_full"]].to_numpy(dtype=float)[valid]
            if not np.all(np.isfinite(saved_q) & (saved_q >= 0) & (saved_q <= 1)):
                raise ValueError("Saved full committors must be finite in [0, 1].")
            tolerance = float(config.get("q_match_atol", 1e-5))
            if not np.isfinite(tolerance) or tolerance < 0:
                raise ValueError("q_match_atol must be finite and nonnegative.")
            if not np.allclose(q[index], saved_q, rtol=0, atol=tolerance):
                raise ValueError(f"{record['label']}: predictions disagree with saved q_full; check model ensemble, feature order, and trajectory alignment.")
        for selection in selections:
            select_q = q[index] if selection == "q_full" else values[columns["q_projected"]].to_numpy(dtype=float)[valid]
            if not np.all(np.isfinite(select_q) & (select_q >= 0) & (select_q <= 1)):
                raise ValueError("Selection committors must be finite probabilities.")
            if selection == "q_full":
                select_z = z[index]
            else:
                select_z = np.full(len(select_q), np.nan)
                interior = (select_q > 0) & (select_q < 1)
                select_z[interior] = np.log(select_q[interior]) - np.log1p(-select_q[interior])
            zlo, zhi = config.get("logit_range", [-10, 10])
            outside = ~np.isfinite(select_z) | (select_z < zlo) | (select_z > zhi)
            diagnostics.append({"record": record["label"], "selection": selection,
                                "n_rows": len(positions), "n_nonfinite_features": int((~valid).sum()),
                                "n_logit_unavailable": int((~np.isfinite(z[index])).sum()),
                                "n_numerical_q_endpoints": int(((select_q == 0) | (select_q == 1)).sum()),
                                "weight_fraction_outside_logit_range": float(weights[outside].sum() / weights.sum()) if weights.sum() else np.nan})
            subset_key = "cv_subset:" + record["label"]
            for metric in ["full"] + ([subset_key] if subset_key in metric_masks else []):
                # Gather each record once, rather than copying millions of
                # magnitudes again for every probability/logit interval.
                record_magnitudes = [magnitude[index] for magnitude in magnitudes[metric]]
                for kind, coordinate, lo, hi, inclusive in _intervals(config):
                    coordinate_values = select_q if coordinate == "q" else select_z
                    mask = (coordinate_values >= lo) & ((coordinate_values <= hi) if inclusive else (coordinate_values < hi))
                    selected_weights = weights[mask]
                    row = {"system": system["name"], "record": record["label"], "selection": selection,
                           "metric": "full" if metric == "full" else "cv_subset", "n_dimensions": int(metric_masks[metric].sum()),
                           "interval_kind": kind, "coordinate": coordinate, "lower": lo, "upper": hi,
                           "n_selected": int(mask.sum()), "n_positive_weight": int((selected_weights > 0).sum())}
                    for quantity, magnitude in zip(["q_gradient", "logit_gradient"], record_magnitudes):
                        moments = _moments(magnitude[mask], selected_weights)
                        row.update({quantity + "_" + field: value for field, value in moments.items()})
                        row[quantity + "_supported"] = moments["effective_sample_size"] >= min_ess and moments["n_positive_weight"] >= 2
                    rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "gradient_summary.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(output / "diagnostics.csv", index=False)
    reference_index = lookup[reference_positions]
    reference_valid = reference_index >= 0
    reference_index = reference_index[reference_valid]
    main_summary, logit_radius = _main_summary(
        q[reference_index], z[reference_index],
        magnitudes["full"][0][reference_index], magnitudes["full"][1][reference_index],
        reference_weights[reference_valid], config)
    main_summary.to_csv(output / "main_gradient_summary.csv", index=False)
    if config.get("save_frame_values", False):
        values = pd.DataFrame({"frame_index": trajectory[key].iloc[evaluation_positions].to_numpy() if key else evaluation_positions,
                               "q_full": q, "logit_q_full": z})
        for quantity, magnitude in zip(["q_gradient", "logit_gradient"], magnitudes["full"]):
            values[quantity + "_norm"] = magnitude
        values.to_csv(output / "gradient_frame_values.csv", index=False)
    (output / "analysis_metadata.json").write_text(json.dumps({"system": system["name"], "features": features,
        "models": [str(path) for path in paths], "inference_path": inference_path, "scaling": scaling,
        "reference_record": records[0]["label"], "reference_effective_sample_size": ref_ess,
        "n_evaluated": len(q), "n_logit_unavailable": int((~np.isfinite(z)).sum()),
        "main_logit_xlim": [-logit_radius, logit_radius],
        "main_error": "weighted population standard deviation",
        "debug": bool(config.get("debug", False)),
        "ensemble": "arithmetic mean of member probabilities; gradients of that mean",
        "gradient_coordinates": "model input features, with constant reference dimensions excluded"}, indent=2))
    if config.get("plots", True):
        level = float(system.get("separatrix_level", config.get("separatrix_level", .5)))
        _plot_main(main_summary, logit_radius, level, config, output)
        if config.get("debug", False):
            _plot_debug(frame, config, output)
    return frame


def _main_summary(q, z, q_magnitude, logit_magnitude, weights, config):
    """Use the reference ensemble for the main figure, including its full logit range."""
    bins = int(config.get("bins", 20))
    if bins < 2:
        raise ValueError("bins must be at least 2.")
    finite_z = z[np.isfinite(z)]
    radius = float(np.max(np.abs(finite_z))) if len(finite_z) else 1.0
    # A zero-only or unavailable logit range has no nonzero extent to display.
    if radius == 0:
        radius = 1.0
    rows = []
    for coordinate, values, magnitude, edges in [
        ("q", q, q_magnitude, np.linspace(0, 1, bins + 1)),
        ("logit", z, logit_magnitude, np.linspace(-radius, radius, bins + 1)),
    ]:
        for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            mask = (values >= lo) & ((values <= hi) if i == bins - 1 else (values < hi))
            moments = _moments(magnitude[mask], weights[mask])
            rows.append({"coordinate": coordinate, "lower": lo, "upper": hi,
                         "center": (lo + hi) / 2, "n_selected": int(mask.sum()),
                         **moments, "supported": moments["effective_sample_size"] >= float(config.get("min_effective_samples", 20))
                         and moments["n_positive_weight"] >= 2})
    return pd.DataFrame(rows), radius


def _plot_config(config):
    plot_cfg = {"plot_style": {"mode": "flexible"}, "plot_layout": {"tight_layout": True}}
    plot_cfg.update(config.get("plot", {}))
    return plot_cfg


def _plot_main(summary, logit_radius, separatrix_level, config, output):
    if not np.isfinite(separatrix_level) or not 0 < separatrix_level < 1:
        raise ValueError("separatrix_level must be finite and strictly inside (0, 1).")
    plot_cfg = _plot_config(config)
    set_plot_style(plot_cfg)
    fig, axes = publication_subplots(plot_cfg, 1, 2, figsize=[9, 3.8])
    axes = np.ravel(axes)  # deterministic modes return a (1, 2) array
    separatrix_logit = np.log(separatrix_level) - np.log1p(-separatrix_level)
    for ax, coordinate, xlabel, ylabel, level, limits in zip(
        axes, ["q", "logit"],
        [r"$q_{\mathrm{full}}$", r"$\mathrm{logit}(q_{\mathrm{full}})$"],
        [r"$\langle\|\nabla q_{\mathrm{full}}\|\rangle$",
         r"$\langle\|\nabla\mathrm{logit}(q_{\mathrm{full}})\|\rangle$"],
        [separatrix_level, separatrix_logit], [(0, 1), (-logit_radius, logit_radius)],
    ):
        group = summary[summary.coordinate == coordinate]
        centers = group.center.to_numpy()
        mean = group["mean"].where(group.supported).to_numpy()
        std = group["std"].where(group.supported).to_numpy()
        line, = ax.plot(centers, mean, color="tab:blue", marker="o", markersize=3,
                        label="Weighted mean ± SD")
        ax.fill_between(centers, mean - std, mean + std,
                        color=line.get_color(), alpha=0.2)
        ax.axvline(level, color="0.4", linestyle="--", linewidth=1.2, label="Separatrix")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_xlim(*limits)
        ax.set_ylim(bottom=0)
    axes[1].legend(fontsize=8)
    save_figure(fig, output / "committor_gradient_magnitudes.pdf", plot_cfg)
    plt.close(fig)


def _plot_debug(frame, config, output):
    plot_cfg = _plot_config(config)
    set_plot_style(plot_cfg)
    for selection in frame.selection.unique():
        for coordinate in ["q", "logit"]:
            for metric in frame.metric.unique():
                fig, axes = publication_subplots(plot_cfg, 1, 2, figsize=[9, 3.8])
                axes = np.ravel(axes)
                data = frame[(frame.selection == selection) & (frame.metric == metric) &
                             (frame.interval_kind == "bin") & (frame.coordinate == coordinate)]
                previous_curves = []
                for label, group in data.groupby("record", sort=False):
                    centers = (group.lower.to_numpy() + group.upper.to_numpy()) / 2
                    curves = [group[quantity + "_mean"].where(group[quantity + "_supported"]).to_numpy()
                              for quantity in ["q_gradient", "logit_gradient"]]
                    if any(all(np.allclose(a, b, equal_nan=True) for a, b in zip(curves, previous)) for previous in previous_curves):
                        continue
                    previous_curves.append(curves)
                    for ax, mean in zip(axes, curves):
                        ax.plot(centers, mean, marker=".", label=label.replace("\n", " "))
                selection_label = r"q_{\mathrm{full}}" if selection == "q_full" else r"q_{\mathrm{proj}}"
                xlabel = "$" + (selection_label if coordinate == "q" else r"\mathrm{logit}(" + selection_label + ")") + "$"
                for ax, ylabel in zip(axes, [r"$\langle\|\nabla q\|\rangle_w$", r"$\langle\|\nabla\mathrm{logit}(q)\|\rangle_w$"]):
                    ax.set_xlabel(xlabel)
                    ax.set_ylabel(ylabel)
                    ax.set_ylim(bottom=0)
                if len(previous_curves) > 1:
                    axes[1].legend(fontsize=7, ncols=2)
                suffix = "" if metric == "full" else "_cv_subset"
                save_figure(fig, output / f"{selection}_{coordinate}_gradient_magnitudes{suffix}.pdf", plot_cfg)
                plt.close(fig)


def analyze(config, base=Path.cwd()):
    systems = config.get("systems", [])
    if not systems:
        raise ValueError("Configuration needs a nonempty systems list.")
    slugs = [re.sub(r"[^A-Za-z0-9_.-]+", "_", system["name"]).strip(".") for system in systems]
    if any(not slug for slug in slugs) or len(set(slugs)) != len(slugs):
        raise ValueError("System names must map to unique nonempty directory names.")
    output = _path(config.get("output_dir", "committor_gradients"), base)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for system, slug in zip(systems, slugs):
        destination = output / slug
        destination.mkdir(exist_ok=True)
        results.append(_analyze_system(system, config, base, destination))
        print(f"Saved gradient summaries -> {destination}", flush=True)
    combined = pd.concat(results, ignore_index=True)
    combined.to_csv(output / "all_systems_gradient_summary.csv", index=False)
    (output / "analysis_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return combined


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML config; input paths are relative to its directory.")
    parser.add_argument("--output-dir", help="Override the output directory.")
    parser.add_argument("--debug", action="store_true", help="Also generate conditioning and CV-subset diagnostic figures.")
    args = parser.parse_args(argv)
    path = Path(args.config).resolve()
    config = yaml.safe_load(path.read_text())
    if args.output_dir:
        config["output_dir"] = str(Path(args.output_dir).resolve())
    if args.debug:
        config["debug"] = True
    analyze(config, path.parent)
    return 0
