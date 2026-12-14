"""Weighted structural spread within committor intervals, across systems/CV sets.

These are descriptive feature-space statistics, not transition-state validation
or Cartesian RMSD. Reference scaling is fitted once per system.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
import yaml


def _path(value, base):
    path = Path(value).expanduser()
    return path if path.is_absolute() else base / path


def weighted_stats(x, weights):
    """Population moments with nonnegative weights; zero weights add no support."""
    x = np.asarray(x, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if x.ndim != 2 or weights.shape != (len(x),):
        raise ValueError("Features must be 2D and weights must match their rows.")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(weights) & (weights >= 0)):
        raise ValueError("Features and nonnegative weights must be finite.")
    total = float(weights.sum())
    if not np.isfinite(total):
        raise ValueError("Total weight must be finite; rescale weights before analysis.")
    if total <= 0:
        return np.full(x.shape[1], np.nan), np.full(x.shape[1], np.nan), 0.0
    normalized = weights / total
    mean = normalized @ x
    variance = normalized @ ((x - mean) ** 2)
    ess = float(1 / np.sum(normalized**2))
    return mean, variance, ess


def structural_features(frame, features, periods=None):
    """Embed raw periodic coordinates as sin/cos; leave other features linear."""
    periods = periods or {}
    unknown = set(periods) - set(features)
    if unknown:
        raise ValueError(f"Periodic features are missing from the feature list: {sorted(unknown)}")
    arrays, names, owners = [], [], []
    for name in features:
        values = frame[name].to_numpy(dtype=float)
        if name in periods:
            period = float(periods[name])
            if not np.isfinite(period) or period <= 0:
                raise ValueError(f"Period for {name} must be finite and positive.")
            angle = values * (2 * np.pi / period)
            arrays.extend([np.sin(angle), np.cos(angle)])
            names.extend([name + "::sin", name + "::cos"])
            owners.extend([name, name])
        else:
            arrays.append(values)
            names.append(name)
            owners.append(name)
    return np.column_stack(arrays), names, owners


def align_frames(trajectory, values, trajectory_key=None, values_key="frame_index"):
    """Match explicit frame IDs, or trajectory CSV zero-based row positions."""
    ids = trajectory[trajectory_key] if trajectory_key else np.arange(len(trajectory))
    if pd.isna(ids).any() or pd.Index(ids).has_duplicates:
        raise ValueError("Trajectory frame IDs must be non-null and unique.")
    if values_key not in values:
        raise ValueError(f"Projected values must include {values_key!r}; row-order matching is unsafe.")
    keys = values[values_key]
    if keys.isna().any() or keys.duplicated().any():
        raise ValueError("Projected frame IDs must be non-null and unique.")
    positions = pd.Index(ids).get_indexer(keys)
    if np.any(positions < 0):
        raise ValueError(f"{np.sum(positions < 0)} projected frames are absent from the trajectory.")
    return positions


def _features(cfg, base):
    if cfg.get("features"):
        names = list(cfg["features"])
    elif cfg.get("features_path"):
        names = pd.read_csv(_path(cfg["features_path"], base))[cfg.get("features_column", "selected_cv")].tolist()
    else:
        raise ValueError("Each system needs features or features_path defining a common structural metric.")
    if not names or len(set(names)) != len(names):
        raise ValueError("Structural feature names must be nonempty and unique.")
    return names


def _records(system, base):
    if system.get("separatrix_config"):
        config_path = _path(system["separatrix_config"], base)
        cfg = yaml.safe_load(config_path.read_text())
        # Existing plot configs resolve paths relative to the execution directory.
        input_base = _path(system.get("separatrix_path_base", str(Path.cwd())), base)
        clusters = cfg["clusters"]
        first, last = clusters["range"]
        records = []
        for i in range(first, last + 1):
            if i in clusters.get("skip", []):
                continue
            template = clusters.get("projected_values_path_template", clusters.get("data_path_template"))
            records.append({"label": f"cluster_{i}", "path": str(_path(template.format(i=i), input_base)),
                            "cvs_path": str(_path(clusters["cvs_path_template"].format(i=i), input_base)),
                            "cvs_column": clusters.get("cvs_col", "selected_cv")})
        for i, extra in enumerate(cfg.get("additional_sets") or []):
            item = {"label": extra.get("label", f"additional_{i + 1}"),
                    "path": str(_path(extra.get("path", extra.get("data_path")), input_base))}
            if extra.get("cvs_path"):
                item.update(cvs_path=str(_path(extra["cvs_path"], input_base)),
                            cvs_column=extra.get("cvs_col", clusters.get("cvs_col", "selected_cv")))
            records.append(item)
        hist = cfg.get("histogram", {})
        defaults = {"q_full": cfg.get("columns", {}).get("q_full", "q_full"),
                    "q_projected": cfg.get("columns", {}).get("q_projected", "q_projected"),
                    "weight_column": hist.get("weight_column", "weight") if hist.get("weighted", False) else None}
    else:
        records = [dict(item, path=str(_path(item["path"], base))) for item in system.get("records", [])]
        defaults = {"q_full": "q_full", "q_projected": "q_projected", "weight_column": None}
    defaults.update(system.get("columns", {}))
    if not records:
        raise ValueError("Each system needs records or a separatrix_config containing CV sets.")
    labels = [item["label"] for item in records]
    if len(set(labels)) != len(labels):
        raise ValueError("Record labels must be unique within a system.")
    return records, defaults


def _intervals(cfg):
    windows = cfg.get("windows", [[0.4, 0.6], [0.45, 0.55], [0.49, 0.51], [0.499, 0.501]])
    result = []
    for lo, hi in windows:
        if not 0 <= lo < hi <= 1:
            raise ValueError("windows must satisfy 0 <= lower < upper <= 1.")
        result.append(("window", "q", float(lo), float(hi), True))
    bins = int(cfg.get("bins", 20))
    if bins < 2:
        raise ValueError("bins must be at least 2.")
    zlo, zhi = cfg.get("logit_range", [-10, 10])
    if not np.isfinite([zlo, zhi]).all() or zlo >= zhi:
        raise ValueError("logit_range must contain two increasing finite values.")
    for coordinate, edges in [("q", np.linspace(0, 1, bins + 1)),
                              ("logit", np.linspace(zlo, zhi, bins + 1))]:
        for j, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            result.append(("bin", coordinate, float(lo), float(hi), j == bins - 1))
    return result


def _analyze_system(system, cfg, base, output):
    name = system["name"]
    records, columns = _records(system, base)
    features = _features(system, base)
    key = system.get("trajectory_frame_column")
    usecols = features + ([key] if key and key not in features else [])
    trajectory = pd.read_csv(_path(system["trajectory"], base), usecols=usecols)
    x, names, owners = structural_features(trajectory, features, system.get("periodic", {}))
    first_values = pd.read_csv(records[0]["path"])
    first_positions = align_frames(trajectory, first_values, key, system.get("values_frame_column", "frame_index"))
    weight_column = columns.get("weight_column")
    reference_weights = first_values[weight_column].to_numpy(dtype=float) if weight_column else np.ones(len(first_values))
    if not np.all(np.isfinite(reference_weights) & (reference_weights >= 0)):
        raise ValueError(f"{name}: reference weights must be finite and nonnegative.")
    valid_reference = np.isfinite(x[first_positions]).all(axis=1)
    ref_x = x[first_positions][valid_reference]
    ref_weights = reference_weights[valid_reference]
    mean, variance, reference_ess = weighted_stats(ref_x, ref_weights)
    if reference_ess == 0:
        raise ValueError(f"{name}: no positive-weight finite reference features.")
    scaling = system.get("scaling", "standardized")
    if scaling not in {"standardized", "raw"}:
        raise ValueError("scaling must be standardized or raw.")
    epsilon = float(system.get("variance_epsilon", 1e-12))
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("variance_epsilon must be finite and nonnegative.")
    active = variance > epsilon
    if not active.any():
        raise ValueError(f"{name}: all reference features are constant.")
    scale = np.sqrt(variance) if scaling == "standardized" else np.ones(len(names))
    pd.DataFrame({"feature": names, "original_feature": owners, "mean": mean,
                  "variance": variance, "scale": scale, "active": active}).to_csv(output / "reference_scaling.csv", index=False)
    x = (x[:, active] - mean[active]) / scale[active]
    active_names = np.array(names)[active]
    active_owners = np.array(owners)[active]
    _, full_ref_variance, _ = weighted_stats(x[first_positions][valid_reference], ref_weights)
    intervals = _intervals(cfg)
    summary, per_feature, diagnostics = [], [], []
    min_ess = float(cfg.get("min_effective_samples", 20))
    if not np.isfinite(min_ess) or min_ess <= 0:
        raise ValueError("min_effective_samples must be finite and positive.")
    selections = cfg.get("selection", ["q_full", "q_projected"])
    if not selections or any(s not in {"q_full", "q_projected"} for s in selections):
        raise ValueError("selection must contain q_full and/or q_projected.")
    for record in records:
        values = pd.read_csv(record["path"])
        positions = align_frames(trajectory, values, key, system.get("values_frame_column", "frame_index"))
        weights = values[weight_column].to_numpy(dtype=float) if weight_column else np.ones(len(values))
        if not np.all(np.isfinite(weights) & (weights >= 0)):
            raise ValueError(f"{name}/{record['label']}: invalid weights.")
        sample_x = x[positions]
        finite = np.isfinite(sample_x).all(axis=1)
        metric_sets = {"full": np.ones(x.shape[1], dtype=bool)}
        subset = record.get("features")
        if subset is None and record.get("cvs_path"):
            subset = pd.read_csv(_path(record["cvs_path"], base))[record.get("cvs_column", "selected_cv")].tolist()
        if subset:
            missing = set(subset) - set(features)
            if missing:
                raise ValueError(f"{record['label']}: CVs are absent from common features: {sorted(missing)}")
            subset_mask = np.isin(active_owners, subset)
            if subset_mask.any():
                metric_sets["cv_subset"] = subset_mask
        for selection in selections:
            q = values[columns[selection]].to_numpy(dtype=float)
            invalid_q = ~np.isfinite(q) | (q < 0) | (q > 1)
            if invalid_q.any():
                raise ValueError(f"{name}/{record['label']}: {selection} must be finite in [0, 1].")
            valid = finite
            logit = np.full(len(q), np.nan)
            interior = (q > 0) & (q < 1)
            logit[interior] = np.log(q[interior]) - np.log1p(-q[interior])
            total_weight = weights[valid].sum()
            zlo, zhi = cfg.get("logit_range", [-10, 10])
            outside_logit = ~np.isfinite(logit) | (logit < zlo) | (logit > zhi)
            diagnostics.append({"system": name, "record": record["label"], "selection": selection,
                                "n_rows": len(values), "n_nonfinite_features": int((~finite).sum()),
                                "n_endpoints": int(np.sum(valid & ((q == 0) | (q == 1)))),
                                "weight_fraction_outside_logit_range": float(weights[valid & outside_logit].sum() / total_weight) if total_weight else np.nan})
            for metric, feature_mask in metric_sets.items():
                previous = {}
                ref_variance = full_ref_variance[feature_mask]
                for kind, coordinate, lo, hi, inclusive in intervals:
                    qlo, qhi = (lo, hi) if coordinate == "q" else (float(expit(lo)), float(expit(hi)))
                    coordinate_values = q if coordinate == "q" else logit
                    mask = valid & (coordinate_values >= lo) & ((coordinate_values <= hi) if inclusive else (coordinate_values < hi))
                    selected_x, selected_weights = sample_x[mask][:, feature_mask], weights[mask]
                    center, var, ess = weighted_stats(selected_x, selected_weights)
                    trace = float(var.sum())
                    dim = int(feature_mask.sum())
                    reliable = ess >= min_ess and np.sum(selected_weights > 0) >= 2
                    center_step = np.nan
                    previous_entry = previous.get(coordinate)
                    if kind == "bin":
                        if previous_entry is not None and reliable and previous_entry[1]:
                            center_step = float(np.linalg.norm(center - previous_entry[0]) / np.sqrt(dim))
                        previous[coordinate] = (center, reliable)
                    row = {"system": name, "record": record["label"], "selection": selection,
                           "metric": metric, "interval_kind": kind, "coordinate": coordinate,
                           "lower": lo, "upper": hi, "q_lower": qlo, "q_upper": qhi,
                           "n_selected": int(mask.sum()), "n_positive_weight": int(np.sum(selected_weights > 0)),
                           "weight_sum": float(selected_weights.sum()), "effective_sample_size": ess,
                           "supported": bool(reliable), "n_dimensions": dim,
                           "variance_trace": trace, "rms_spread": float(np.sqrt(trace / dim)),
                           "relative_variance": trace / float(ref_variance.sum()),
                           "centroid_step_from_previous": center_step}
                    summary.append(row)
                    for feature, feature_variance in zip(active_names[feature_mask], var):
                        per_feature.append({**{k: row[k] for k in ["system", "record", "selection", "metric", "interval_kind", "coordinate", "lower", "upper"]},
                                            "feature": feature, "variance": feature_variance})
    frame = pd.DataFrame(summary)
    frame.to_csv(output / "interval_summary.csv", index=False)
    pd.DataFrame(per_feature).to_csv(output / "feature_variances.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(output / "diagnostics.csv", index=False)
    (output / "reference.json").write_text(json.dumps({"system": name, "scaling": scaling,
        "reference_record": records[0]["label"], "reference_n": int(valid_reference.sum()),
        "reference_effective_sample_size": reference_ess,
        "min_effective_samples": min_ess,
        "description": "Weighted population feature variance; effective sample size measures weight concentration, not time independence."}, indent=2))
    if cfg.get("plots", True):
        _plot(frame, output, name)
    return frame


def _plot(frame, output, system):
    for selection in frame.selection.unique():
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
        data = frame[(frame.selection == selection) & (frame.metric == "full") & (frame.interval_kind == "bin")]
        for j, coordinate in enumerate(["q", "logit"]):
            for label, group in data[data.coordinate == coordinate].groupby("record", sort=False):
                centers = (group.lower.to_numpy() + group.upper.to_numpy()) / 2
                spread = group.rms_spread.where(group.supported).to_numpy()
                axes[0, j].plot(centers, spread, marker=".", label=label.replace("\n", " "))
                axes[1, j].plot(centers, group.centroid_step_from_previous.to_numpy(), marker=".")
            axes[0, j].set_title(coordinate)
            axes[1, j].set_xlabel(f"{selection} ({coordinate} coordinates)")
        axes[0, 0].set_ylabel("RMS feature spread per dimension")
        axes[1, 0].set_ylabel("Adjacent-bin centroid distance per √dimension")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=min(4, len(labels)), fontsize=8)
        fig.suptitle(f"{system}: common full-feature metric; unsupported bins omitted")
        fig.savefig(output / f"{selection}_conformational_spread.pdf")
        plt.close(fig)


def analyze(config, base=Path.cwd()):
    output = _path(config.get("output_dir", "conformational_spread"), base)
    systems = config.get("systems", [])
    if not systems:
        raise ValueError("Configuration needs a nonempty systems list.")
    slugs = [re.sub(r"[^A-Za-z0-9_.-]+", "_", s["name"]).strip(".") for s in systems]
    if any(not s for s in slugs) or len(set(slugs)) != len(slugs):
        raise ValueError("System names must map to unique nonempty directory names.")
    output.mkdir(parents=True, exist_ok=True)
    all_results = []
    for system, slug in zip(systems, slugs):
        destination = output / slug
        destination.mkdir(exist_ok=True)
        result = _analyze_system(system, config, base, destination)
        all_results.append(result)
        print(f"Saved {len(result)} interval summaries -> {destination}", flush=True)
    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv(output / "all_systems_interval_summary.csv", index=False)
    (output / "analysis_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return combined


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML config; paths are relative to its directory.")
    args = parser.parse_args(argv)
    path = Path(args.config).resolve()
    analyze(yaml.safe_load(path.read_text()), path.parent)
    return 0
