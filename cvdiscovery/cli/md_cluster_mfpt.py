#!/usr/bin/env python3
"""Cluster MD CVs, compute MFPTs, and join kinetically redundant states.

This script wraps ``md_cluster`` (the ``md-cluster`` command).  It first runs the existing full
and transition-state clustering workflow, then builds a discrete trajectory
from the saved labels:

* ``F###`` states come from the full/metastable clustering.
* ``T###`` states come from the transition-state clustering and override the
  full label on frames selected by the transition filter.

MFPTs are computed from the resulting count/transition matrix.  Conservative
threshold rules then group rapidly exchanging full states, group
non-independent transition states, and relabel long-lived transition clusters
as intermediates.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch

from cvdiscovery.cli import md_cluster
from cvdiscovery.plotting import get_cv_label, plot_fontsize, plot_linewidth, publication_subplots, save_figure, set_plot_style

NOISE_LABEL = -1


DEFAULTS = {
    "lag": 1,
    "pseudocount": 0.0,
    "merge_enabled": True,
    "stable_min_exit_mfpt": 100.0,
    "stable_merge_mfpt": 200.0,
    "intermediate_min_exit_mfpt": 500.0,
    "transition_exchange_ratio": 0.5,
    "min_population": 1,
    "graph_min_probability": 0.02,
    "graph_max_edges": 40,
    "time_reference_config": None,
    "time_unit": "ns",
    "time_per_frame": None,
    "output_dirname": "mfpt",
}


@dataclass
class KineticData:
    labels_by_frame: pd.DataFrame
    microstate_labels: np.ndarray
    states: list[str]
    state_index: dict[str, int]
    positions: pd.DataFrame


class UnionFind:
    def __init__(self, items):
        self.parent = {item: item for item in items}

    def find(self, item):
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, a, b):
        ra = self.find(a)
        rb = self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def groups(self):
        grouped = {}
        for item in self.parent:
            grouped.setdefault(self.find(item), []).append(item)
        return [sorted(values) for values in grouped.values()]


def load_external_config(path: Path) -> dict:
    raw = md_cluster.load_external_config(path)
    return raw or {}


def normalize_mfpt_config(raw_config: dict) -> dict:
    config = DEFAULTS.copy()
    section = raw_config.get("mfpt_analysis", raw_config.get("mfpt", {}))
    if section:
        config.update(section)
    resolve_time_config(config)
    return config


def resolve_time_config(config: dict) -> dict:
    if config.get("time_per_frame") is not None:
        return config

    reference_config = config.get("time_reference_config")
    if not reference_config:
        return config

    reference_path = Path(reference_config)
    if not reference_path.exists():
        raise FileNotFoundError(f"MFPT time reference config not found: {reference_path}")

    reference = load_external_config(reference_path)
    rate = reference.get("rate", {})
    save_freq = rate.get("save_freq")
    timestep = rate.get("timestep")
    if save_freq is None or timestep is None:
        raise ValueError(
            "MFPT time reference config must contain rate.save_freq and rate.timestep."
        )

    # The reference config stores timestep in fs. Convert saved-frame spacing to ns.
    config["time_per_frame"] = float(save_freq) * float(timestep) * 1e-6
    config["time_unit"] = "ns"
    return config


def validate_config(config: dict):
    if config["lag"] < 1:
        raise ValueError("--lag must be >= 1.")
    if config["pseudocount"] < 0:
        raise ValueError("--pseudocount must be >= 0.")
    if config["transition_exchange_ratio"] < 0:
        raise ValueError("--transition-exchange-ratio must be >= 0.")
    if config.get("time_per_frame") is not None and config["time_per_frame"] <= 0:
        raise ValueError("time_per_frame must be > 0.")


def md_cluster_outdir(raw_config: dict) -> Path:
    normalized = md_cluster.normalize_config(raw_config)
    outdir = normalized.get("outdir")
    if not outdir:
        raise ValueError("Could not resolve md_cluster output directory from config.")
    return Path(outdir)


def resolve_plot_cvs(md_cfg: dict, full_dir: Path) -> list[str]:
    trajectory_columns = pd.read_csv(full_dir / "labels_trajectory.csv", nrows=0)
    plot_spec = md_cfg.get("plot_cvs")
    if plot_spec is not None:
        plot_cvs = md_cluster.resolve_cv_selector(plot_spec, trajectory_columns, none_means_all=False)
    elif md_cfg.get("cv1") is not None and md_cfg.get("cv2") is not None:
        plot_cvs = [md_cfg["cv1"], md_cfg["cv2"]]
    else:
        cvs = md_cluster.resolve_cv_selector(md_cfg.get("cvs"), trajectory_columns)
        plot_cvs = cvs[:2]

    if len(plot_cvs) != 2:
        raise ValueError(f"plot_cvs must resolve to exactly two columns; got {len(plot_cvs)}: {plot_cvs}")

    missing = [cv for cv in plot_cvs if cv not in trajectory_columns.columns]
    if missing:
        raise ValueError(f"Plot CV column(s) missing from labels_trajectory.csv: {missing}")

    return plot_cvs


def validate_plot_cvs(plot_cvs: list[str], full_dir: Path) -> list[str]:
    if len(plot_cvs) != 2:
        raise ValueError(f"plot_cvs must contain exactly two columns; got {len(plot_cvs)}: {plot_cvs}")
    trajectory_columns = pd.read_csv(full_dir / "labels_trajectory.csv", nrows=0)
    missing = [cv for cv in plot_cvs if cv not in trajectory_columns.columns]
    if missing:
        raise ValueError(f"Plot CV column(s) missing from labels_trajectory.csv: {missing}")
    return plot_cvs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run md_cluster.py, compute MFPTs, and join kinetic states."
    )
    parser.add_argument("--config", required=True, help="YAML/JSON config accepted by md_cluster.py.")
    parser.add_argument(
        "--skip-clustering",
        action="store_true",
        help="Reuse existing md_cluster outputs instead of running md-cluster first.",
    )
    parser.add_argument("--lag", type=int, default=None, help="Lag in frames for transition counts.")
    parser.add_argument("--pseudocount", type=float, default=None, help="Optional count pseudocount.")
    parser.add_argument(
        "--disable-merging",
        action="store_true",
        help="Classify states but keep every original microstate as a separate final state.",
    )
    parser.add_argument(
        "--stable-min-exit-mfpt",
        type=float,
        default=None,
        help="Full clusters with exit MFPT at least this value are labeled stable.",
    )
    parser.add_argument(
        "--stable-merge-mfpt",
        type=float,
        default=None,
        help="Stable full clusters with bidirectional MFPT below this value are joined.",
    )
    parser.add_argument(
        "--intermediate-min-exit-mfpt",
        type=float,
        default=None,
        help="Transition clusters with exit MFPT at least this value are labeled intermediates.",
    )
    parser.add_argument(
        "--transition-exchange-ratio",
        type=float,
        default=None,
        help=(
            "Join transition clusters when their mutual MFPT is below this fraction "
            "of their best MFPT to a stable state."
        ),
    )
    parser.add_argument("--min-population", type=int, default=None, help="Minimum frames for stable labeling.")
    parser.add_argument("--output-dir", default=None, help="Override final MFPT output directory.")
    parser.add_argument("--graph-min-probability", type=float, default=None, help="Minimum edge probability to draw.")
    parser.add_argument("--graph-max-edges", type=int, default=None, help="Maximum graph edges to draw.")
    parser.add_argument("--time-per-frame", type=float, default=None, help="Physical time per saved frame.")
    parser.add_argument("--time-unit", default=None, help="Time unit for MFPT outputs and graph labels.")
    return parser


def merged_runtime_config(args: argparse.Namespace, raw_config: dict) -> dict:
    config = normalize_mfpt_config(raw_config)
    for key in DEFAULTS:
        value = getattr(args, key, None)
        if value is not None:
            config[key] = value
    if args.disable_merging:
        config["merge_enabled"] = False

    validate_config(config)
    return config


def run_md_cluster(config_path: Path):
    command = [sys.executable, "-m", "cvdiscovery.cli.md_cluster", "--config", str(config_path)]
    print("Running clustering:")
    print(" ".join(command))
    subprocess.run(command, check=True)


def resolve_job_dirs(outdir: Path) -> tuple[Path, Path | None]:
    full_dir = outdir / "full" if (outdir / "full" / "labels_by_frame.csv").exists() else outdir
    transition_dir = outdir / "transition" if (outdir / "transition" / "labels_by_frame.csv").exists() else None
    if not (full_dir / "labels_by_frame.csv").exists():
        raise FileNotFoundError(f"Missing full clustering labels: {full_dir / 'labels_by_frame.csv'}")
    return full_dir, transition_dir


def state_sort_key(label: str) -> tuple[int, int]:
    prefix = 0 if label.startswith("F") else 1
    try:
        number = int(label[1:])
    except ValueError:
        number = 10**9
    return prefix, number


def read_labels(full_dir: Path, transition_dir: Path | None, cv1: str, cv2: str) -> KineticData:
    full = pd.read_csv(full_dir / "labels_by_frame.csv")
    trajectory = pd.read_csv(full_dir / "labels_trajectory.csv")
    trajectory = trajectory[["frame", cv1, cv2]].drop_duplicates("frame")

    labels = np.full(len(full), None, dtype=object)
    full_cluster = full["cluster"].to_numpy(dtype=int)
    for idx, cluster in enumerate(full_cluster):
        if cluster != NOISE_LABEL:
            labels[idx] = f"F{md_cluster.public_cluster_index(cluster):03d}"

    transition_cluster = np.full(len(full), NOISE_LABEL, dtype=int)
    if transition_dir is not None:
        transition = pd.read_csv(transition_dir / "labels_by_frame.csv")
        transition_cluster = transition["cluster"].to_numpy(dtype=int)
        if len(transition_cluster) != len(labels):
            raise ValueError("Full and transition label trajectories have different lengths.")
        for idx, cluster in enumerate(transition_cluster):
            if cluster != NOISE_LABEL:
                labels[idx] = f"T{md_cluster.public_cluster_index(cluster):03d}"

    states = sorted({label for label in labels if label is not None}, key=state_sort_key)
    state_index = {state: idx for idx, state in enumerate(states)}
    labels_by_frame = pd.DataFrame({
        "frame": full["frame"].to_numpy(dtype=int),
        "full_cluster": full_cluster,
        "transition_cluster": transition_cluster,
        "microstate": labels,
    })
    labels_by_frame = labels_by_frame.merge(trajectory, on="frame", how="left")

    positions = (
        labels_by_frame.dropna(subset=["microstate"])
        .groupby("microstate")
        .agg(
            n_frames=("frame", "size"),
            frame_min=("frame", "min"),
            frame_max=("frame", "max"),
            **{
                f"{cv1}_mean": (cv1, "mean"),
                f"{cv2}_mean": (cv2, "mean"),
                f"{cv1}_std": (cv1, "std"),
                f"{cv2}_std": (cv2, "std"),
            },
        )
        .reset_index()
        .rename(columns={"microstate": "state"})
    )

    return KineticData(
        labels_by_frame=labels_by_frame,
        microstate_labels=labels,
        states=states,
        state_index=state_index,
        positions=positions,
    )


def count_transitions(labels: np.ndarray, states: list[str], state_index: dict[str, int], lag: int) -> np.ndarray:
    counts = np.zeros((len(states), len(states)), dtype=float)
    for i in range(0, len(labels) - lag):
        a = labels[i]
        b = labels[i + lag]
        if a is None or b is None or pd.isna(a) or pd.isna(b):
            continue
        counts[state_index[a], state_index[b]] += 1.0
    return counts


def transition_matrix(counts: np.ndarray, pseudocount: float) -> np.ndarray:
    adjusted = counts.copy()
    if pseudocount:
        adjusted += pseudocount

    matrix = np.zeros_like(adjusted, dtype=float)
    row_sums = adjusted.sum(axis=1)
    for i, row_sum in enumerate(row_sums):
        if row_sum > 0:
            matrix[i] = adjusted[i] / row_sum
        else:
            matrix[i, i] = 1.0
    return matrix


def compute_mfpt_matrix(P: np.ndarray, lag: int) -> np.ndarray:
    n_states = P.shape[0]
    mfpt = np.full((n_states, n_states), np.inf, dtype=float)
    adjacency = P > 0
    for target in range(n_states):
        mfpt[target, target] = 0.0
        reachable = {target}
        frontier = [target]
        while frontier:
            current = frontier.pop()
            predecessors = np.where(adjacency[:, current])[0]
            for predecessor in predecessors:
                if int(predecessor) not in reachable:
                    reachable.add(int(predecessor))
                    frontier.append(int(predecessor))

        others = [idx for idx in sorted(reachable) if idx != target]
        if not others:
            continue
        A = np.eye(len(others)) - P[np.ix_(others, others)]
        b = np.ones(len(others), dtype=float)
        try:
            solution = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            solution = np.linalg.lstsq(A, b, rcond=None)[0]
        for local_idx, state_idx in enumerate(others):
            value = solution[local_idx] * lag
            if value >= 0 and np.isfinite(value):
                mfpt[state_idx, target] = value
    return mfpt


def exit_mfpts(P: np.ndarray, lag: int) -> np.ndarray:
    exits = np.full(P.shape[0], np.inf, dtype=float)
    for idx in range(P.shape[0]):
        p_stay = P[idx, idx]
        if p_stay < 1.0:
            exits[idx] = lag / max(1.0 - p_stay, np.finfo(float).eps)
    return exits


def finite_min(values: list[float]) -> float:
    finite = [value for value in values if np.isfinite(value)]
    return float(min(finite)) if finite else math.inf


def classify_and_group(
    states: list[str],
    P: np.ndarray,
    mfpt: np.ndarray,
    exits: np.ndarray,
    positions: pd.DataFrame,
    config: dict,
) -> tuple[pd.DataFrame, dict[str, str], list[dict]]:
    n_frames = dict(zip(positions["state"], positions["n_frames"]))
    full_states = [state for state in states if state.startswith("F")]
    transition_states = [state for state in states if state.startswith("T")]
    stable_states = [
        state
        for state in full_states
        if exits[states.index(state)] >= config["stable_min_exit_mfpt"]
        and n_frames.get(state, 0) >= config["min_population"]
    ]

    stable_uf = UnionFind(full_states)
    grouping_events = []
    if config.get("merge_enabled", True):
        for i, a in enumerate(stable_states):
            for b in stable_states[i + 1 :]:
                ia = states.index(a)
                ib = states.index(b)
                mutual_mfpt = max(mfpt[ia, ib], mfpt[ib, ia])
                if mutual_mfpt <= config["stable_merge_mfpt"]:
                    stable_uf.union(a, b)
                    grouping_events.append({
                        "group_type": "stable",
                        "state_a": a,
                        "state_b": b,
                        "criterion": "bidirectional_mfpt",
                        "value": float(mutual_mfpt),
                        "threshold": float(config["stable_merge_mfpt"]),
                    })

    transition_uf = UnionFind(transition_states)
    stable_indices = [states.index(state) for state in stable_states]
    if config.get("merge_enabled", True):
        for i, a in enumerate(transition_states):
            for b in transition_states[i + 1 :]:
                ia = states.index(a)
                ib = states.index(b)
                mutual_ts_mfpt = max(mfpt[ia, ib], mfpt[ib, ia])
                stable_mfpts = []
                for sidx in stable_indices:
                    stable_mfpts.extend([mfpt[ia, sidx], mfpt[ib, sidx]])
                best_to_stable = finite_min(stable_mfpts)
                if not np.isfinite(best_to_stable):
                    best_to_stable = min(exits[ia], exits[ib])
                threshold = config["transition_exchange_ratio"] * best_to_stable
                if mutual_ts_mfpt <= threshold:
                    transition_uf.union(a, b)
                    grouping_events.append({
                        "group_type": "transition",
                        "state_a": a,
                        "state_b": b,
                        "criterion": "ts_exchange_vs_stable_exchange",
                        "value": float(mutual_ts_mfpt),
                        "threshold": float(threshold),
                    })

    state_to_final = {}
    final_records = []

    def add_group(prefix: str, state_type: str, group_states: list[str], ordinal: int):
        label = f"{prefix}_{ordinal:03d}"
        for state in group_states:
            state_to_final[state] = label
        final_records.append({
            "final_state": label,
            "state_type": state_type,
            "source_microstates": ",".join(group_states),
        })

    stable_groups = stable_uf.groups() if full_states else []
    stable_ordinal = 0
    metastable_ordinal = 0
    for group in stable_groups:
        if any(state in stable_states for state in group):
            add_group("stable", "stable", group, stable_ordinal)
            stable_ordinal += 1
        else:
            add_group("metastable_short", "metastable_short", group, metastable_ordinal)
            metastable_ordinal += 1

    intermediate_ordinal = 0
    transition_ordinal = 0
    for group in transition_uf.groups():
        group_exit = max(exits[states.index(state)] for state in group)
        if group_exit >= config["intermediate_min_exit_mfpt"]:
            add_group("intermediate", "intermediate", group, intermediate_ordinal)
            intermediate_ordinal += 1
        else:
            add_group("transition", "transition", group, transition_ordinal)
            transition_ordinal += 1

    micro_records = []
    for state in states:
        idx = states.index(state)
        micro_records.append({
            "microstate": state,
            "initial_class": "metastable" if state.startswith("F") else "transition",
            "final_state": state_to_final[state],
            "exit_mfpt_frames": float(exits[idx]) if np.isfinite(exits[idx]) else np.inf,
            "n_frames": int(n_frames.get(state, 0)),
            "is_stable_candidate": state in stable_states,
        })
    return pd.DataFrame(micro_records), state_to_final, grouping_events


def aggregate_final_labels(data: KineticData, state_to_final: dict[str, str]) -> pd.DataFrame:
    labels = data.labels_by_frame.copy()
    labels["final_state"] = labels["microstate"].map(state_to_final)
    return labels


def final_state_table(labels: pd.DataFrame, micro_table: pd.DataFrame, cv1: str, cv2: str) -> pd.DataFrame:
    valid = labels.dropna(subset=["final_state"])
    records = []
    for final_state, group in valid.groupby("final_state"):
        source = micro_table.loc[micro_table["final_state"] == final_state]
        if final_state.startswith("stable_"):
            state_type = "stable"
        elif final_state.startswith("intermediate_"):
            state_type = "intermediate"
        elif final_state.startswith("transition_"):
            state_type = "transition"
        else:
            state_type = "metastable_short"
        points = group[[cv1, cv2]].to_numpy(dtype=float)
        centroid = np.nanmean(points, axis=0)
        distances = np.linalg.norm(points - centroid, axis=1)
        rep_row = group.iloc[int(np.nanargmin(distances))]
        records.append({
            "final_state": final_state,
            "state_type": state_type,
            "source_microstates": ",".join(source["microstate"].tolist()),
            "n_frames": int(len(group)),
            "representative_frame": int(rep_row["frame"]),
            f"{cv1}_mean": float(np.nanmean(group[cv1])),
            f"{cv2}_mean": float(np.nanmean(group[cv2])),
            f"{cv1}_std": float(np.nanstd(group[cv1])),
            f"{cv2}_std": float(np.nanstd(group[cv2])),
            f"representative_{cv1}": float(rep_row[cv1]),
            f"representative_{cv2}": float(rep_row[cv2]),
        })
    return pd.DataFrame(records).sort_values("final_state")


def extract_final_representative_pdbs(final_table: pd.DataFrame, outdir: Path, md_cfg: dict) -> pd.DataFrame:
    psf = md_cfg.get("psf")
    dcd = md_cfg.get("dcd")
    if not psf or not dcd:
        return final_table

    try:
        import MDAnalysis as mda
    except ImportError:
        print("Warning: MDAnalysis not available; final representative PDBs were not extracted.")
        return final_table

    pdb_dir = outdir / "representatives"
    pdb_dir.mkdir(parents=True, exist_ok=True)
    universe = mda.Universe(psf, dcd)

    alignment = None
    if md_cfg.get("align_structures"):
        reference_path = md_cfg.get("align_reference")
        if reference_path:
            alignment = {
                "reference": mda.Universe(reference_path),
                "select": md_cfg.get("align_select", "all"),
            }

    pdb_paths = []
    for _, row in final_table.iterrows():
        frame = int(row["representative_frame"])
        universe.trajectory[frame]
        if alignment is not None:
            md_cluster.align_current_frame(universe, alignment)
        pdb_path = pdb_dir / f"{row['final_state']}_representative_frame_{frame:08d}.pdb"
        universe.atoms.write(str(pdb_path))
        pdb_paths.append(str(pdb_path))

    enriched = final_table.copy()
    enriched["representative_pdb"] = pdb_paths
    return enriched


def aggregate_matrix(labels: pd.DataFrame, final_states: list[str], lag: int, pseudocount: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = labels["final_state"].where(labels["final_state"].notna(), None).to_numpy(dtype=object)
    index = {state: idx for idx, state in enumerate(final_states)}
    counts = count_transitions(values, final_states, index, lag)
    P = transition_matrix(counts, pseudocount)
    mfpt = compute_mfpt_matrix(P, lag)
    return counts, P, mfpt


def matrix_to_csv(matrix: np.ndarray, labels: list[str], outpath: Path):
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(outpath)


def convert_time_matrix(matrix: np.ndarray, config: dict) -> np.ndarray | None:
    time_per_frame = config.get("time_per_frame")
    if time_per_frame is None:
        return None
    return matrix * float(time_per_frame)


def format_time(value: float, unit: str) -> str:
    if not np.isfinite(value):
        return "inf"
    if abs(value) >= 100:
        return f"{value:.0f} {unit}"
    if abs(value) >= 10:
        return f"{value:.1f} {unit}"
    return f"{value:.2f} {unit}"


def graph_display_labels(final_table: pd.DataFrame) -> dict[str, str]:
    labels = {}
    state_index = 1
    ts_index = 1
    for _, row in final_table.iterrows():
        state = row["final_state"]
        if row["state_type"] == "transition":
            labels[state] = f"ts {ts_index}"
            ts_index += 1
        else:
            labels[state] = f"state {state_index}"
            state_index += 1
    return labels


def plot_final_graph(
    final_table: pd.DataFrame,
    P: np.ndarray,
    mfpt: np.ndarray,
    states: list[str],
    cv1: str,
    cv2: str,
    outpath: Path,
    min_probability: float,
    max_edges: int,
    time_unit: str,
    layout_config: dict | None = None,
):
    set_plot_style(layout_config)
    fig, ax = publication_subplots(layout_config, figsize=(4.2, 3.6), axes_aspect=4.2 / 3.6)
    type_styles = {
        "stable": ("tab:blue", "o"),
        "transition": ("tab:red", "s"),
        "intermediate": ("tab:green", "D"),
        "metastable_short": ("tab:orange", "^"),
    }
    node_fontsize = plot_fontsize(layout_config, "node_fontsize")
    edge_fontsize = plot_fontsize(layout_config, "edge_fontsize", 6.5)
    node_edge_linewidth = plot_linewidth(layout_config, "node_edge_linewidth", 0.6)
    edge_linewidth = plot_linewidth(layout_config)
    coords = {}
    display_labels = graph_display_labels(final_table)
    for _, row in final_table.iterrows():
        state = row["final_state"]
        state_type = row["state_type"]
        color, marker = type_styles.get(state_type, ("0.4", "o"))
        x = row[f"{cv1}_mean"]
        y = row[f"{cv2}_mean"]
        coords[state] = (x, y)
        ax.scatter(x, y, s=120, marker=marker, color=color, edgecolor="black", linewidth=node_edge_linewidth, zorder=3)
        ax.text(x, y, f" {display_labels[state]}", va="center", fontsize=node_fontsize, zorder=4)

    edge_pairs = []
    for i, source in enumerate(states):
        for j in range(i + 1, len(states)):
            target = states[j]
            prob = max(P[i, j], P[j, i])
            if prob >= min_probability:
                edge_pairs.append((prob, source, target))
    edge_pairs = sorted(edge_pairs, reverse=True)[:max_edges]
    max_prob = max([edge[0] for edge in edge_pairs], default=1.0)
    for prob, source, target in edge_pairs:
        if source not in coords or target not in coords:
            continue
        source_idx = states.index(source)
        target_idx = states.index(target)
        start = coords[source]
        end = coords[target]
        width = edge_linewidth * (0.3 + 1.2 * prob / max_prob)
        arrow = FancyArrowPatch(
            start,
            end,
            arrowstyle="<|-|>",
            mutation_scale=9,
            linewidth=width,
            color="0.25",
            alpha=0.45,
            shrinkA=12,
            shrinkB=12,
            connectionstyle="arc3,rad=0.08",
            zorder=2,
        )
        ax.add_patch(arrow)
        midpoint = ((start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0)
        source_label = display_labels[source]
        target_label = display_labels[target]
        mfpt_forward = format_time(mfpt[source_idx, target_idx], time_unit)
        mfpt_reverse = format_time(mfpt[target_idx, source_idx], time_unit)
        ax.text(
            midpoint[0],
            midpoint[1],
            f"{source_label}->{target_label}: {mfpt_forward}\n{target_label}->{source_label}: {mfpt_reverse}",
            fontsize=edge_fontsize,
            color="0.15",
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.72},
            zorder=5,
        )

    ax.set_xlabel(get_cv_label(cv1, layout_config))
    ax.set_ylabel(get_cv_label(cv2, layout_config))
    save_figure(fig, outpath, layout_config, dpi=300)
    plt.close(fig)


def write_outputs(
    outdir: Path,
    data: KineticData,
    counts: np.ndarray,
    P: np.ndarray,
    mfpt: np.ndarray,
    exits: np.ndarray,
    micro_table: pd.DataFrame,
    state_to_final: dict[str, str],
    grouping_events: list[dict],
    config: dict,
    md_cfg: dict,
    cv1: str,
    cv2: str,
):
    outdir.mkdir(parents=True, exist_ok=True)

    matrix_to_csv(counts, data.states, outdir / "microstate_counts.csv")
    matrix_to_csv(P, data.states, outdir / "microstate_transition_matrix.csv")
    matrix_to_csv(mfpt, data.states, outdir / "microstate_mfpt_frames.csv")
    time_unit = config.get("time_unit", "frames")
    micro_mfpt_time = convert_time_matrix(mfpt, config)
    if micro_mfpt_time is not None:
        matrix_to_csv(micro_mfpt_time, data.states, outdir / f"microstate_mfpt_{time_unit}.csv")

    exit_df = pd.DataFrame({"state": data.states, "exit_mfpt_frames": exits})
    if config.get("time_per_frame") is not None:
        exit_df[f"exit_mfpt_{time_unit}"] = exits * float(config["time_per_frame"])
    exit_df.to_csv(outdir / "microstate_exit_mfpt.csv", index=False)
    if config.get("time_per_frame") is not None:
        micro_table = micro_table.copy()
        micro_table[f"exit_mfpt_{time_unit}"] = (
            micro_table["exit_mfpt_frames"] * float(config["time_per_frame"])
        )
    micro_table.to_csv(outdir / "microstate_classification.csv", index=False)
    grouping_columns = ["group_type", "state_a", "state_b", "criterion", "value", "threshold"]
    pd.DataFrame(grouping_events, columns=grouping_columns).to_csv(outdir / "grouping_events.csv", index=False)

    final_labels = aggregate_final_labels(data, state_to_final)
    final_labels.to_csv(outdir / "final_labels_by_frame.csv", index=False)

    final_table = final_state_table(final_labels, micro_table, cv1, cv2)
    final_table = extract_final_representative_pdbs(final_table, outdir, md_cfg)
    final_table.to_csv(outdir / "final_states.csv", index=False)
    final_states = final_table["final_state"].tolist()
    final_counts, final_P, final_mfpt = aggregate_matrix(final_labels, final_states, config["lag"], config["pseudocount"])
    matrix_to_csv(final_counts, final_states, outdir / "final_counts.csv")
    matrix_to_csv(final_P, final_states, outdir / "final_transition_matrix.csv")
    matrix_to_csv(final_mfpt, final_states, outdir / "final_mfpt_frames.csv")
    final_mfpt_for_plot = final_mfpt
    final_mfpt_time = convert_time_matrix(final_mfpt, config)
    if final_mfpt_time is not None:
        matrix_to_csv(final_mfpt_time, final_states, outdir / f"final_mfpt_{time_unit}.csv")
        final_mfpt_for_plot = final_mfpt_time

    plot_final_graph(
        final_table=final_table,
        P=final_P,
        mfpt=final_mfpt_for_plot,
        states=final_states,
        cv1=cv1,
        cv2=cv2,
        outpath=outdir / "final_state_graph.pdf",
        min_probability=config["graph_min_probability"],
        max_edges=config["graph_max_edges"],
        time_unit=time_unit if config.get("time_per_frame") is not None else "frames",
        layout_config=md_cfg,
    )

    summary = {
        "config": config,
        "plot_cvs": [cv1, cv2],
        "n_microstates": len(data.states),
        "n_final_states": len(final_states),
        "microstates": data.states,
        "final_states": final_states,
        "outputs": {
            "microstate_mfpt": str(outdir / "microstate_mfpt_frames.csv"),
            "microstate_mfpt_time": (
                str(outdir / f"microstate_mfpt_{time_unit}.csv")
                if micro_mfpt_time is not None
                else None
            ),
            "microstate_classification": str(outdir / "microstate_classification.csv"),
            "grouping_events": str(outdir / "grouping_events.csv"),
            "final_states": str(outdir / "final_states.csv"),
            "final_mfpt": str(outdir / "final_mfpt_frames.csv"),
            "final_mfpt_time": (
                str(outdir / f"final_mfpt_{time_unit}.csv")
                if final_mfpt_time is not None
                else None
            ),
            "final_labels_by_frame": str(outdir / "final_labels_by_frame.csv"),
            "graph": str(outdir / "final_state_graph.pdf"),
        },
    }
    with open(outdir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)


def run_mfpt_analysis(
    config_path: Path,
    output_dir: Path | None = None,
    overrides: dict | None = None,
    root_outdir: Path | None = None,
    plot_cvs: list[str] | None = None,
) -> Path:
    config_path = Path(config_path)
    raw_config = load_external_config(config_path)
    md_cfg = md_cluster.normalize_config(raw_config)
    config = normalize_mfpt_config(raw_config)
    if overrides:
        config.update({key: value for key, value in overrides.items() if value is not None})
    resolve_time_config(config)
    validate_config(config)

    root_outdir = Path(root_outdir) if root_outdir is not None else md_cluster_outdir(raw_config)
    output_dir = Path(output_dir) if output_dir else root_outdir / config["output_dirname"]
    full_dir, transition_dir = resolve_job_dirs(root_outdir)

    plot_cvs = validate_plot_cvs(plot_cvs, full_dir) if plot_cvs is not None else resolve_plot_cvs(md_cfg, full_dir)
    cv1, cv2 = plot_cvs
    data = read_labels(full_dir, transition_dir, cv1, cv2)
    counts = count_transitions(data.microstate_labels, data.states, data.state_index, config["lag"])
    P = transition_matrix(counts, config["pseudocount"])
    mfpt = compute_mfpt_matrix(P, config["lag"])
    exits = exit_mfpts(P, config["lag"])
    micro_table, state_to_final, grouping_events = classify_and_group(
        states=data.states,
        P=P,
        mfpt=mfpt,
        exits=exits,
        positions=data.positions,
        config=config,
    )

    write_outputs(
        outdir=output_dir,
        data=data,
        counts=counts,
        P=P,
        mfpt=mfpt,
        exits=exits,
        micro_table=micro_table,
        state_to_final=state_to_final,
        grouping_events=grouping_events,
        config=config,
        md_cfg=md_cfg,
        cv1=cv1,
        cv2=cv2,
    )

    print(f"MFPT/state joining outputs written to: {output_dir}")
    print(f"Microstates: {len(data.states)}")
    print(f"Final states: {len(set(state_to_final.values()))}")
    return output_dir


def main() -> int:
    args = build_parser().parse_args()
    config_path = Path(args.config)
    raw_config = load_external_config(config_path)
    config = merged_runtime_config(args, raw_config)

    if not args.skip_clustering:
        run_md_cluster(config_path)

    output_dir = Path(args.output_dir) if args.output_dir else None
    run_mfpt_analysis(config_path, output_dir=output_dir, overrides=config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
