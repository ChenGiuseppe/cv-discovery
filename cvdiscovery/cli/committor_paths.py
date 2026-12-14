#!/usr/bin/env python3
"""Find committor- or logit-consistent paths from clustered transition states."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from cvdiscovery.plotting import get_cv_label, plot_fontsize, plot_linewidth, publication_subplots, save_figure, set_plot_style
from cvdiscovery.pathways import periodic_dimensions_for_columns, split_periodic_path_for_plotting


@dataclass(frozen=True)
class TrigPair:
    base: str
    sin_index: int
    cos_index: int


@dataclass
class BranchResult:
    points: np.ndarray
    values: np.ndarray
    progress_values: np.ndarray
    status: str
    reached: bool
    final_progress: float


DEFAULTS = {
    "input": {
        "cluster_source": "transition",
        "cluster_positions": None,
        "seed": "representative",
        "include_noise": False,
        "csv_gz": None,
    },
    "output": {
        "dirname": "committor_paths",
        "outdir": None,
        "write_npz": True,
        "plot": True,
    },
    "model": {
        "fn": None,
        "cvs": None,
        "device": None,
    },
    "path": {
        "coordinate": "committor",
        "step": 0.02,
        "max_steps": 500,
        "stop_value": 0.05,
    },
    "reparametrize": {
        "enabled": True,
        "clust_images": None,
        "n_images": None,
        "iterations": 10,
        "resolution": 1000,
    },
    "endpoints": {
        "angle_unit": "degrees",
        "A": None,
        "B": None,
    },
    "extend": {
        "enabled": False,
        "n_images": 0,
        "reference_images": 5,
    },
    "consistency": {
        "monotonic_tolerance": 1.0e-4,
    },
}


def deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = value
    return result


def public_path_index(path_index: int) -> int:
    """Convert an internal zero-based path ordinal to its public ID."""
    path_index = int(path_index)
    if path_index < 0:
        raise ValueError("Path indices must be non-negative internally.")
    return path_index + 1


def public_path_label(path_index: int) -> str:
    return f"path {public_path_index(path_index)}"


def public_cluster_tag(cluster_id: Any) -> str:
    """Format an internal cluster label for path metadata."""
    cluster_id = int(cluster_id)
    if cluster_id == -1:
        return "noise"
    return f"cluster_{cluster_id + 1:03d}"


def normalize_cluster_tag(raw_label: Any, cluster_id: Any) -> str:
    """Normalize historical zero-based cluster tags at the output boundary."""
    text = str(raw_label)
    if text.lower() == "noise" or re.fullmatch(r"cluster_?-?\d+", text, flags=re.IGNORECASE):
        return public_cluster_tag(cluster_id)
    return text


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def read_selected_cv_file(path: str | Path) -> list[str]:
    cvs_df = pd.read_csv(path)
    if "selected_cv" in cvs_df.columns:
        return list(cvs_df["selected_cv"].dropna().astype(str))
    if len(cvs_df.columns) == 1:
        return list(cvs_df.iloc[:, 0].dropna().astype(str))
    raise ValueError(f"CV file '{path}' must contain a selected_cv column or a single column.")


def resolve_cv_selector(cvs_spec: Any, csv_gz: str | None = None) -> list[str]:
    if cvs_spec is None:
        if csv_gz is None:
            raise ValueError("Model CVs must be configured when no csv_gz is available.")
        from cvdiscovery.inputs.utils import EXCLUDED_COLS

        columns = list(pd.read_csv(csv_gz, nrows=0).columns)
        return [col for col in columns if col not in EXCLUDED_COLS]

    if isinstance(cvs_spec, (list, tuple)):
        return [str(cv).strip() for cv in cvs_spec if str(cv).strip()]

    cvs_text = str(cvs_spec).strip()
    path = Path(cvs_text)
    if path.exists():
        return read_selected_cv_file(path)
    if "," in cvs_text:
        return [col.strip() for col in cvs_text.split(",") if col.strip()]
    return [cvs_text]


def split_trig_suffix(cv: str) -> tuple[str, str] | None:
    lower = cv.lower()
    if lower.endswith("_sin"):
        return cv[:-4], "sin"
    if lower.endswith("_cos"):
        return cv[:-4], "cos"
    return None


def find_trig_pairs(cvs: list[str]) -> list[TrigPair]:
    by_base: dict[str, dict[str, int]] = {}
    for i, cv in enumerate(cvs):
        split = split_trig_suffix(cv)
        if split is None:
            continue
        base, kind = split
        by_base.setdefault(base, {})[kind] = i

    pairs = []
    for base, indices in by_base.items():
        if "sin" in indices and "cos" in indices:
            pairs.append(TrigPair(base=base, sin_index=indices["sin"], cos_index=indices["cos"]))
    return pairs


def project_trig_pairs(point: np.ndarray, pairs: list[TrigPair]) -> np.ndarray:
    projected = np.array(point, dtype=float, copy=True)
    for pair in pairs:
        s = projected[pair.sin_index]
        c = projected[pair.cos_index]
        norm = math.hypot(s, c)
        if norm == 0.0 or not np.isfinite(norm):
            projected[pair.sin_index] = 0.0
            projected[pair.cos_index] = 1.0
        else:
            projected[pair.sin_index] = s / norm
            projected[pair.cos_index] = c / norm
    return projected


def endpoint_vector(
    endpoint: dict[str, Any],
    cvs: list[str],
    pairs: list[TrigPair],
    *,
    angle_unit: str = "degrees",
) -> np.ndarray:
    if not isinstance(endpoint, dict):
        raise ValueError("Each endpoint must be a mapping from CV name to value.")

    values = []
    pair_bases = {pair.base for pair in pairs}
    for cv in cvs:
        if cv in endpoint:
            values.append(float(endpoint[cv]))
            continue

        split = split_trig_suffix(cv)
        if split is not None:
            base, kind = split
            if base in endpoint:
                angle = float(endpoint[base])
                angle_rad = math.radians(angle) if angle_unit == "degrees" else angle
                values.append(math.sin(angle_rad) if kind == "sin" else math.cos(angle_rad))
                continue

        if cv in pair_bases:
            raise ValueError(f"Endpoint provided base CV '{cv}' but model expects sin/cos pair columns.")
        raise ValueError(f"Endpoint is missing model CV '{cv}'.")

    return project_trig_pairs(np.asarray(values, dtype=float), pairs)


def seed_from_cluster_row(row: pd.Series, cvs: list[str], seed_mode: str) -> np.ndarray:
    values = []
    for cv in cvs:
        candidates = []
        if seed_mode == "representative":
            candidates = [f"representative_{cv}", f"{cv}_mean", cv]
        elif seed_mode == "mean":
            candidates = [f"{cv}_mean", f"representative_{cv}", cv]
        else:
            raise ValueError("input.seed must be 'representative' or 'mean'.")

        for col in candidates:
            if col in row.index and pd.notna(row[col]):
                values.append(float(row[col]))
                break
        else:
            raise ValueError(
                f"Could not find a {seed_mode} seed column for CV '{cv}' in cluster_positions.csv."
            )
    return np.asarray(values, dtype=float)


def write_individual_path_files(
    outdir: Path,
    paths: dict[str, np.ndarray],
    *,
    prefix: str = "path",
) -> list[Path]:
    """Write one headerless, whitespace-delimited CV matrix per path."""
    written = []
    for internal_path_index, points in enumerate(paths.values()):
        display_path_index = public_path_index(internal_path_index)
        output_path = outdir / f"{prefix}_{display_path_index}.txt"
        points = np.asarray(points, dtype=float)
        if points.ndim != 2:
            raise ValueError(
                f"Path {display_path_index} must be a two-dimensional image-by-CV array."
            )
        np.savetxt(output_path, points, fmt="%.10g")
        written.append(output_path)
    return written


def torch_device(requested: str):
    import torch

    if str(requested).startswith("cuda") and not torch.cuda.is_available():
        print(f"Requested device '{requested}' is unavailable; using CPU.")
        return torch.device("cpu")
    device = torch.device(requested)
    if str(requested).startswith("cuda"):
        try:
            probe = torch.ones(1, device=device)
            torch.nn.functional.elu(probe)
            torch.cuda.synchronize(device)
        except Exception as exc:
            print(f"Requested device '{requested}' cannot run this PyTorch build ({exc}); using CPU.")
            return torch.device("cpu")
    return device


def model_outputs(model, point: np.ndarray, device) -> tuple[float, float]:
    import torch

    x = torch.as_tensor(point[None, :], dtype=torch.float, device=device)
    with torch.no_grad():
        q = float(model(x).detach().cpu().reshape(-1)[0])
        try:
            logit = float(model.forward_id(x).detach().cpu().reshape(-1)[0])
        except RuntimeError:
            logit = float("nan")
    return q, logit


def value_and_gradient(model, point: np.ndarray, mode: str, device) -> tuple[float, np.ndarray]:
    import torch

    x = torch.as_tensor(point[None, :], dtype=torch.float, device=device)
    x.requires_grad_(True)
    if mode == "committor":
        y = model(x)
    elif mode == "logit":
        y = model.forward_id(x)
    else:
        raise ValueError("path.coordinate must be 'committor' or 'logit'.")

    scalar = y.reshape(-1).sum()
    grad = torch.autograd.grad(scalar, x)[0].detach().cpu().numpy()[0]
    value = float(y.detach().cpu().reshape(-1)[0])
    return value, grad


def progress_and_gradient(
    model,
    point: np.ndarray,
    *,
    mode: str,
    q_a: float,
    q_b: float,
    logit_a: float,
    logit_b: float,
    device,
) -> tuple[float, float, np.ndarray]:
    raw_value, raw_grad = value_and_gradient(model, point, mode, device)

    if mode == "committor":
        if q_b >= q_a:
            return raw_value, raw_value, raw_grad
        return raw_value, 1.0 - raw_value, -raw_grad

    denominator = logit_b - logit_a
    if denominator == 0.0 or not np.isfinite(denominator):
        raise ValueError("Logit mode requires distinct finite logit values at endpoints A and B.")
    progress = (raw_value - logit_a) / denominator
    return raw_value, float(progress), raw_grad / denominator


def follow_to_endpoint(
    model,
    start: np.ndarray,
    endpoint: np.ndarray,
    *,
    target: str,
    mode: str,
    step: float,
    max_steps: int,
    stop_value: float,
    pairs: list[TrigPair],
    q_a: float,
    q_b: float,
    logit_a: float,
    logit_b: float,
    device,
) -> BranchResult:
    point = project_trig_pairs(start, pairs)
    value, progress, grad = progress_and_gradient(
        model,
        point,
        mode=mode,
        q_a=q_a,
        q_b=q_b,
        logit_a=logit_a,
        logit_b=logit_b,
        device=device,
    )
    if target == "A":
        direction = -1.0
        reached_target = lambda p: p <= stop_value
    elif target == "B":
        direction = 1.0
        reached_target = lambda p: p >= 1.0 - stop_value
    else:
        raise ValueError("target must be 'A' or 'B'.")

    points = [point.copy()]
    values = [value]
    progress_values = [progress]
    if reached_target(progress):
        points.append(project_trig_pairs(endpoint, pairs))
        endpoint_value, endpoint_progress, _ = progress_and_gradient(
            model,
            points[-1],
            mode=mode,
            q_a=q_a,
            q_b=q_b,
            logit_a=logit_a,
            logit_b=logit_b,
            device=device,
        )
        values.append(endpoint_value)
        progress_values.append(endpoint_progress)
        return BranchResult(
            np.asarray(points),
            np.asarray(values),
            np.asarray(progress_values),
            "reached",
            True,
            float(progress),
        )

    status = "max_steps"
    reached = False
    final_progress = float(progress)
    for _ in range(max_steps):
        grad_norm = float(np.linalg.norm(grad))
        if grad_norm == 0.0 or not np.isfinite(grad_norm):
            status = "zero_gradient"
            break

        point = point + direction * step * grad / grad_norm
        point = project_trig_pairs(point, pairs)
        value, progress, grad = progress_and_gradient(
            model,
            point,
            mode=mode,
            q_a=q_a,
            q_b=q_b,
            logit_a=logit_a,
            logit_b=logit_b,
            device=device,
        )
        final_progress = float(progress)

        points.append(point.copy())
        values.append(value)
        progress_values.append(progress)

        if reached_target(progress):
            endpoint_point = project_trig_pairs(endpoint, pairs)
            endpoint_value, endpoint_progress, _ = progress_and_gradient(
                model,
                endpoint_point,
                mode=mode,
                q_a=q_a,
                q_b=q_b,
                logit_a=logit_a,
                logit_b=logit_b,
                device=device,
            )
            points.append(endpoint_point)
            values.append(endpoint_value)
            progress_values.append(endpoint_progress)
            status = "reached"
            reached = True
            break

    return BranchResult(
        np.asarray(points),
        np.asarray(values),
        np.asarray(progress_values),
        status,
        reached,
        final_progress,
    )


def monotonic_diagnostics(values: np.ndarray, increasing: bool, tolerance: float) -> tuple[bool, float]:
    if len(values) < 2:
        return True, 0.0
    diffs = np.diff(values)
    if increasing:
        violation = float(max(0.0, -np.min(diffs)))
    else:
        violation = float(max(0.0, np.max(diffs)))
    return violation <= tolerance, violation


def extend_path(
    path: np.ndarray,
    *,
    n_images: int,
    reference_images: int,
    pairs: list[TrigPair],
) -> tuple[np.ndarray, np.ndarray]:
    if n_images <= 0 or len(path) < 2:
        labels = np.array(["core"] * len(path), dtype=object)
        return path, labels

    ref = max(1, min(reference_images, len(path) - 1))
    start_diffs = np.diff(path[: ref + 1], axis=0)
    end_diffs = np.diff(path[-(ref + 1) :], axis=0)

    prepend = []
    current = path[0].copy()
    for i in range(n_images):
        diff = start_diffs[min(i, len(start_diffs) - 1)]
        current = project_trig_pairs(current - diff, pairs)
        prepend.append(current.copy())
    prepend.reverse()

    append = []
    current = path[-1].copy()
    for i in range(n_images):
        diff = end_diffs[-min(i + 1, len(end_diffs))]
        current = project_trig_pairs(current + diff, pairs)
        append.append(current.copy())

    extended = np.vstack([prepend, path, append])
    labels = np.array(
        ["extension_A"] * len(prepend) + ["core"] * len(path) + ["extension_B"] * len(append),
        dtype=object,
    )
    return extended, labels


def reparametrize_path(
    path: np.ndarray,
    *,
    n_images: int | None,
    iterations: int,
    resolution: int,
    pairs: list[TrigPair],
) -> np.ndarray:
    if len(path) < 3:
        return np.asarray([project_trig_pairs(point, pairs) for point in path])

    import torch
    from cvdiscovery.vcn.reparam_pytorch import reparametrize

    n_images = int(n_images) if n_images is not None else len(path)
    if n_images < 2:
        raise ValueError("reparametrize.n_images must be at least 2.")

    positions = torch.as_tensor(path, dtype=torch.float, device="cpu")
    for _ in range(int(iterations)):
        positions, _, _ = reparametrize(positions, num_images=n_images, resolution=int(resolution))

    result = positions.detach().cpu().numpy()
    return np.asarray([project_trig_pairs(point, pairs) for point in result])


def reconstructed_angle_columns(points: np.ndarray, cvs: list[str], pairs: list[TrigPair]) -> dict[str, np.ndarray]:
    columns = {}
    for pair in pairs:
        angles = np.degrees(np.arctan2(points[:, pair.sin_index], points[:, pair.cos_index]))
        columns[pair.base] = angles
    return columns


def path_dataframe(
    *,
    path_index: int,
    path_label: str,
    cluster: Any,
    cluster_label: str,
    points: np.ndarray,
    segment_labels: np.ndarray,
    cvs: list[str],
    pairs: list[TrigPair],
    mode: str,
    model,
    device,
    endpoint_a: np.ndarray,
    endpoint_b: np.ndarray,
    q_a: float,
    q_b: float,
    logit_a: float,
    logit_b: float,
) -> pd.DataFrame:
    rows = []
    angle_cols = reconstructed_angle_columns(points, cvs, pairs)
    for image, point in enumerate(points):
        q, logit = model_outputs(model, point, device)
        value = q if mode == "committor" else logit
        if mode == "committor":
            progress = q if q_b >= q_a else 1.0 - q
        else:
            progress = (logit - logit_a) / (logit_b - logit_a)
        row = {
            "path": path_index,
            "path_label": path_label,
            "cluster": cluster,
            "cluster_label": cluster_label,
            "image": image,
            "segment": segment_labels[image],
            "coordinate": mode,
            "value": value,
            "committor": q,
            "logit": logit,
            "normalized_progress": progress,
            "distance_to_A": float(np.linalg.norm(point - endpoint_a)),
            "distance_to_B": float(np.linalg.norm(point - endpoint_b)),
        }
        for cv, x in zip(cvs, point):
            row[cv] = x
        for name, values in angle_cols.items():
            row[name] = values[image]
        rows.append(row)
    return pd.DataFrame(rows)


def plot_paths(paths_df: pd.DataFrame, plot_cvs: list[str], out_path: Path, layout_config: dict[str, Any] | None = None) -> None:
    if not plot_cvs or len(plot_cvs) != 2:
        return
    missing = [cv for cv in plot_cvs if cv not in paths_df.columns]
    if missing:
        print(f"Skipping path plot; missing plot CV columns: {missing}")
        return

    import matplotlib.pyplot as plt

    set_plot_style(layout_config)
    fig, ax = publication_subplots(layout_config, figsize=(4.0, 3.5), axes_aspect=4.0 / 3.5)
    group_column = "path" if "path" in paths_df.columns else "cluster"
    label_column = "path_label" if "path_label" in paths_df.columns else None
    periodic_dimensions = periodic_dimensions_for_columns(paths_df, plot_cvs)
    for display_path_index, (_, group) in enumerate(
        paths_df.groupby(group_column, sort=True), start=1
    ):
        group = group.sort_values("image") if "image" in group.columns else group
        coordinates = group[plot_cvs].to_numpy(dtype=float)
        segments = split_periodic_path_for_plotting(coordinates, periodic_dimensions)
        if label_column is not None:
            raw_label = str(group[label_column].iloc[0])
            label = (
                public_path_label(display_path_index - 1)
                if re.fullmatch(r"path\s+-?\d+", raw_label, flags=re.IGNORECASE)
                else raw_label
            )
        else:
            label = public_path_label(display_path_index - 1)
        for segment_index, segment in enumerate(segments):
            ax.plot(
                segment[:, 0],
                segment[:, 1],
                marker="o",
                ms=2,
                lw=plot_linewidth(layout_config, default=1.0),
                label=label if segment_index == 0 else None,
            )
    ax.set_xlabel(get_cv_label(plot_cvs[0], layout_config))
    ax.set_ylabel(get_cv_label(plot_cvs[1], layout_config))
    ax.legend(fontsize=plot_fontsize(layout_config, "legend_fontsize"), frameon=False)
    save_figure(fig, out_path, layout_config)
    plt.close(fig)


def md_section(config: dict[str, Any], section: str) -> dict[str, Any]:
    return config.get("md_cluster", {}).get(section, {}) or {}


def run(config_path: str | Path) -> dict[str, Any]:
    config = load_config(config_path)
    cfg = deep_update(DEFAULTS, config.get("committor_paths", {}))

    md_input = md_section(config, "input")
    md_output = md_section(config, "output")
    md_transition = md_section(config, "transition")

    csv_gz = cfg["input"]["csv_gz"] or md_input.get("csv_gz")
    model_fn = cfg["model"]["fn"] or md_transition.get("model_fn")
    cvs_spec = cfg["model"]["cvs"] or md_transition.get("cvs")
    device_name = cfg["model"]["device"] or md_transition.get("device") or "cpu"
    if model_fn is None:
        raise ValueError("No model function configured. Set committor_paths.model.fn or md_cluster.transition.model_fn.")

    md_outdir = Path(md_output.get("outdir", "."))
    cluster_source = cfg["input"]["cluster_source"]
    cluster_positions = cfg["input"]["cluster_positions"]
    cluster_positions_path = Path(cluster_positions) if cluster_positions else md_outdir / cluster_source / "cluster_positions.csv"
    if not cluster_positions_path.exists():
        raise FileNotFoundError(f"Cluster positions file not found: {cluster_positions_path}")

    outdir = Path(cfg["output"]["outdir"]) if cfg["output"]["outdir"] else md_outdir / cfg["output"]["dirname"]
    outdir.mkdir(parents=True, exist_ok=True)

    cvs = resolve_cv_selector(cvs_spec, csv_gz)
    pairs = find_trig_pairs(cvs)
    endpoint_cfg = cfg["endpoints"]
    endpoint_a = endpoint_vector(endpoint_cfg.get("A"), cvs, pairs, angle_unit=endpoint_cfg.get("angle_unit", "degrees"))
    endpoint_b = endpoint_vector(endpoint_cfg.get("B"), cvs, pairs, angle_unit=endpoint_cfg.get("angle_unit", "degrees"))

    import torch

    device = torch_device(device_name)
    model = torch.jit.load(str(model_fn), map_location=device).to(torch.float)
    model.eval()

    mode = str(cfg["path"]["coordinate"]).lower()
    if mode not in {"committor", "logit"}:
        raise ValueError("committor_paths.path.coordinate must be 'committor' or 'logit'.")

    q_a, logit_a = model_outputs(model, endpoint_a, device)
    q_b, logit_b = model_outputs(model, endpoint_b, device)
    value_a = q_a if mode == "committor" else logit_a
    value_b = q_b if mode == "committor" else logit_b
    if mode == "logit" and (not np.isfinite(value_a) or not np.isfinite(value_b)):
        raise ValueError("Logit mode requires a TorchScript model with exported forward_id(x).")
    stop_value = float(cfg["path"]["stop_value"])
    if not 0.0 < stop_value < 0.5:
        raise ValueError("committor_paths.path.stop_value must be between 0 and 0.5.")

    clusters = pd.read_csv(cluster_positions_path)
    if not cfg["input"]["include_noise"] and "cluster" in clusters.columns:
        clusters = clusters[clusters["cluster"] != -1].copy()

    all_paths = []
    all_extended_paths = []
    summary_rows = []
    npz_payload = {}
    extended_npz_payload = {}
    for internal_path_index, (_, row) in enumerate(clusters.iterrows()):
        display_path_index = public_path_index(internal_path_index)
        path_label = public_path_label(internal_path_index)
        cluster = row["cluster"] if "cluster" in row.index else len(summary_rows)
        cluster_label = normalize_cluster_tag(
            row.get("cluster_label", public_cluster_tag(cluster)),
            cluster,
        )
        seed = project_trig_pairs(seed_from_cluster_row(row, cvs, cfg["input"]["seed"]), pairs)
        q_seed, logit_seed = model_outputs(model, seed, device)
        seed_value = q_seed if mode == "committor" else logit_seed

        branch_a = follow_to_endpoint(
            model,
            seed,
            endpoint_a,
            target="A",
            mode=mode,
            step=float(cfg["path"]["step"]),
            max_steps=int(cfg["path"]["max_steps"]),
            stop_value=stop_value,
            pairs=pairs,
            q_a=q_a,
            q_b=q_b,
            logit_a=logit_a,
            logit_b=logit_b,
            device=device,
        )
        branch_b = follow_to_endpoint(
            model,
            seed,
            endpoint_b,
            target="B",
            mode=mode,
            step=float(cfg["path"]["step"]),
            max_steps=int(cfg["path"]["max_steps"]),
            stop_value=stop_value,
            pairs=pairs,
            q_a=q_a,
            q_b=q_b,
            logit_a=logit_a,
            logit_b=logit_b,
            device=device,
        )

        core_path = np.vstack([branch_a.points[::-1], branch_b.points[1:]])
        core_progress = np.concatenate([branch_a.progress_values[::-1], branch_b.progress_values[1:]])
        monotonic, violation = monotonic_diagnostics(
            core_progress,
            increasing=True,
            tolerance=float(cfg["consistency"]["monotonic_tolerance"]),
        )

        reparam_cfg = cfg["reparametrize"]
        iterative_images = None
        final_images = None
        if reparam_cfg.get("enabled", True):
            clust_images = reparam_cfg.get("clust_images", reparam_cfg.get("n_images"))
            final_n_images = reparam_cfg.get("n_images")
            path = reparametrize_path(
                core_path,
                n_images=clust_images,
                iterations=int(reparam_cfg.get("iterations", 10)),
                resolution=int(reparam_cfg.get("resolution", 1000)),
                pairs=pairs,
            )
            iterative_images = len(path)
            if final_n_images is not None and int(final_n_images) != len(path):
                path = reparametrize_path(
                    path,
                    n_images=final_n_images,
                    iterations=1,
                    resolution=int(reparam_cfg.get("resolution", 1000)),
                    pairs=pairs,
                )
            final_images = len(path)
        else:
            path = core_path
            final_images = len(path)
        segment_labels = np.array(["core"] * len(path), dtype=object)

        accepted = bool(branch_a.reached and branch_b.reached and monotonic)
        all_paths.append(
            path_dataframe(
                path_index=display_path_index,
                path_label=path_label,
                cluster=cluster,
                cluster_label=cluster_label,
                points=path,
                segment_labels=segment_labels,
                cvs=cvs,
                pairs=pairs,
                mode=mode,
                model=model,
                device=device,
                endpoint_a=endpoint_a,
                endpoint_b=endpoint_b,
                q_a=q_a,
                q_b=q_b,
                logit_a=logit_a,
                logit_b=logit_b,
            )
        )
        npz_payload[path_label] = path

        extend_cfg = cfg["extend"]
        extended_n_images = 0
        if extend_cfg.get("enabled", False):
            extended_path, extended_segment_labels = extend_path(
                path,
                n_images=int(extend_cfg.get("n_images", 0)),
                reference_images=int(extend_cfg.get("reference_images", 5)),
                pairs=pairs,
            )
            extended_n_images = len(extended_path)
            all_extended_paths.append(
                path_dataframe(
                    path_index=display_path_index,
                    path_label=path_label,
                    cluster=cluster,
                    cluster_label=cluster_label,
                    points=extended_path,
                    segment_labels=extended_segment_labels,
                    cvs=cvs,
                    pairs=pairs,
                    mode=mode,
                    model=model,
                    device=device,
                    endpoint_a=endpoint_a,
                    endpoint_b=endpoint_b,
                    q_a=q_a,
                    q_b=q_b,
                    logit_a=logit_a,
                    logit_b=logit_b,
                )
            )
            extended_npz_payload[path_label] = extended_path

        summary_rows.append(
            {
                "path": display_path_index,
                "path_label": path_label,
                "cluster": cluster,
                "cluster_label": cluster_label,
                "accepted": accepted,
                "coordinate": mode,
                "seed_value": seed_value,
                "seed_committor": q_seed,
                "seed_logit": logit_seed,
                "A_value": value_a,
                "A_committor": q_a,
                "A_logit": logit_a,
                "B_value": value_b,
                "B_committor": q_b,
                "B_logit": logit_b,
                "A_status": branch_a.status,
                "A_reached": branch_a.reached,
                "A_final_progress": branch_a.final_progress,
                "B_status": branch_b.status,
                "B_reached": branch_b.reached,
                "B_final_progress": branch_b.final_progress,
                "monotonic": monotonic,
                "monotonic_violation": violation,
                "n_core_images": len(core_path),
                "n_iterative_reparam_images": iterative_images,
                "n_reparam_images": len(path),
                "n_final_reparam_images": final_images,
                "n_extended_images": extended_n_images,
            }
        )

    paths_df = pd.concat(all_paths, ignore_index=True) if all_paths else pd.DataFrame()
    extended_paths_df = pd.concat(all_extended_paths, ignore_index=True) if all_extended_paths else pd.DataFrame()
    summary_df = pd.DataFrame(summary_rows)

    paths_path = outdir / "paths.csv"
    extended_paths_path = outdir / "extended_paths.csv"
    summary_path = outdir / "path_summary.csv"
    paths_df.to_csv(paths_path, index=False)
    if not extended_paths_df.empty:
        extended_paths_df.to_csv(extended_paths_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    individual_path_files = write_individual_path_files(outdir, npz_payload)
    individual_extended_path_files = write_individual_path_files(
        outdir,
        extended_npz_payload,
        prefix="extended_path",
    )

    npz_path = None
    extended_npz_path = None
    if cfg["output"].get("write_npz", True):
        npz_path = outdir / "paths.npz"
        np.savez_compressed(npz_path, **npz_payload)
        if extended_npz_payload:
            extended_npz_path = outdir / "extended_paths.npz"
            np.savez_compressed(extended_npz_path, **extended_npz_payload)

    plot_path = None
    plot_cvs = md_input.get("plot_cvs")
    if cfg["output"].get("plot", True) and plot_cvs:
        plot_path = outdir / "committor_paths.pdf"
        plot_config = dict(cfg)
        for key in ("plot_style", "publication", "plot_layout", "font_path"):
            if key in config:
                plot_config[key] = config[key]
        plot_paths(paths_df, list(plot_cvs), plot_path, plot_config)

    summary = {
        "config": str(config_path),
        "cluster_positions": str(cluster_positions_path),
        "outdir": str(outdir),
        "model_fn": str(model_fn),
        "cvs": cvs,
        "trig_pairs": [pair.base for pair in pairs],
        "coordinate": mode,
        "stop_value": stop_value,
        "outputs": {
            "paths": str(paths_path),
            "individual_paths": [str(path) for path in individual_path_files],
            "extended_paths": str(extended_paths_path) if not extended_paths_df.empty else None,
            "individual_extended_paths": [
                str(path) for path in individual_extended_path_files
            ],
            "path_summary": str(summary_path),
            "paths_npz": str(npz_path) if npz_path else None,
            "extended_paths_npz": str(extended_npz_path) if extended_npz_path else None,
            "plot": str(plot_path) if plot_path else None,
        },
    }
    with open(outdir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved paths: {paths_path}")
    print(f"Saved individual paths: {len(individual_path_files)} path_i.txt file(s)")
    print(
        "Saved individual extended paths: "
        f"{len(individual_extended_path_files)} extended_path_i.txt file(s)"
    )
    print(f"Saved path summary: {summary_path}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML file with md_cluster and committor_paths blocks.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run(args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
