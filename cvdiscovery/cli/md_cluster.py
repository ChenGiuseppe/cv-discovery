#!/usr/bin/env python3
"""Cluster MD collective variables and extract representative structures.

This is a modular successor to ``kmedoids_md_elbow.py``.  It keeps the same
core workflow, but separates method-specific clustering from shared loading,
plotting, labeling, and trajectory extraction.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, OPTICS
from sklearn.metrics import pairwise_distances, pairwise_distances_argmin_min
from sklearn.preprocessing import StandardScaler

from cvdiscovery.plotting import get_cv_label, plot_linewidth, publication_subplots, save_figure, set_plot_style

NOISE_LABEL = -1


def public_cluster_index(cluster_id: int) -> int:
    """Convert a non-noise internal cluster label to its public ID."""
    cluster_id = int(cluster_id)
    if cluster_id == NOISE_LABEL or cluster_id < 0:
        raise ValueError("Noise does not have a public cluster index.")
    return cluster_id + 1


def public_cluster_label(cluster_id: int) -> str:
    """Return the user-facing label for an internal cluster label."""
    cluster_id = int(cluster_id)
    if cluster_id == NOISE_LABEL:
        return "Noise"
    return f"Cluster {public_cluster_index(cluster_id)}"


def public_cluster_tag(cluster_id: int) -> str:
    """Return the zero-padded user-facing filename tag for a cluster."""
    cluster_id = int(cluster_id)
    if cluster_id == NOISE_LABEL:
        return "noise"
    return f"cluster_{public_cluster_index(cluster_id):03d}"


CONFIG = {
    "dcd": None,
    "psf": None,
    "csv_gz": None,
    "cvs": None,
    "plot_cvs": None,
    "cv1": None,
    "cv2": None,
    "outdir": None,
    "method": "kmedoids",
    "only_method": None,
    "seed": 12345,
    "n_random": 10,
    "font_path": None,
    "save_labels_trajectory": True,
    "frame_column": None,
    "no_scale": False,
    "stride": 1,
    "transition_stride": None,
    "include_noise": False,
    "analysis": "auto",
    "replot_existing": False,
    "align_structures": False,
    "align_reference": None,
    "align_select": "all",
    "plot_layout": {},
    "plot_style": {},
    "transition_clustering": {},
    "transition_model_fn": None,
    "transition_cvs": None,
    "transition_q_center": 0.5,
    "transition_deltaq": 0.05,
    "transition_device": "cpu",
    "transition_output": "transition_states.csv",
    "k_min": 2,
    "k_max": 10,
    "k_opt": None,
    "metric": "euclidean",
    "init": "k-medoids++",
    "max_iter": 300,
    "dbscan_eps": 0.25,
    "dbscan_min_samples": 25,
    "dbscan_metric": "euclidean",
    "dbscan_algorithm": "auto",
    "dbscan_leaf_size": 30,
    "dbscan_n_jobs": None,
    "optics_min_samples": 25,
    "optics_max_eps": np.inf,
    "optics_metric": "euclidean",
    "optics_p": 2,
    "optics_cluster_method": "xi",
    "optics_eps": None,
    "optics_xi": 0.05,
    "optics_min_cluster_size": None,
    "optics_algorithm": "auto",
    "optics_leaf_size": 30,
    "optics_n_jobs": None,
    "optics_assign_max_distance": None,
}


@dataclass
class ClusteringResult:
    method: str
    labels: np.ndarray
    representative_indices: np.ndarray
    representative_name: str
    distances_to_representative: np.ndarray | None = None
    diagnostics: dict = field(default_factory=dict)


def load_external_config(path):
    with open(path) as f:
        if str(path).endswith(".json"):
            return json.load(f)
        import yaml

        return yaml.safe_load(f)


def normalize_config(config):
    """Accept either flat YAML or a nested `md_cluster`/`cluster` config."""
    if not config:
        return {}

    cfg = config.get("md_cluster", config.get("cluster", config))
    normalized = {}

    section_maps = {
        "input": {
            "dcd": "dcd",
            "trajectory_file": "dcd",
            "psf": "psf",
            "structure_file": "psf",
            "csv_gz": "csv_gz",
            "traj_fn_pattern": "csv_gz",
            "cvs": "cvs",
            "plot_cvs": "plot_cvs",
            "cv1": "cv1",
            "cv2": "cv2",
            "frame_column": "frame_column",
        },
        "output": {
            "outdir": "outdir",
            "font_path": "font_path",
            "save_labels_trajectory": "save_labels_trajectory",
        },
        "clustering": {
            "analysis": "analysis",
            "method": "method",
            "only_method": "only_method",
            "seed": "seed",
            "n_random": "n_random",
            "stride": "stride",
            "transition_stride": "transition_stride",
            "no_scale": "no_scale",
            "include_noise": "include_noise",
            "replot_existing": "replot_existing",
        },
        "alignment": {
            "enabled": "align_structures",
            "reference": "align_reference",
            "reference_pdb": "align_reference",
            "select": "align_select",
        },
        "transition": {
            "model_fn": "transition_model_fn",
            "cvs": "transition_cvs",
            "q_center": "transition_q_center",
            "deltaq": "transition_deltaq",
            "device": "transition_device",
            "output": "transition_output",
            "stride": "transition_stride",
        },
        "kmedoids": {
            "k_min": "k_min",
            "k_max": "k_max",
            "k_opt": "k_opt",
            "metric": "metric",
            "init": "init",
            "max_iter": "max_iter",
        },
        "dbscan": {
            "eps": "dbscan_eps",
            "min_samples": "dbscan_min_samples",
            "metric": "dbscan_metric",
            "algorithm": "dbscan_algorithm",
            "leaf_size": "dbscan_leaf_size",
            "n_jobs": "dbscan_n_jobs",
        },
        "optics": {
            "min_samples": "optics_min_samples",
            "max_eps": "optics_max_eps",
            "metric": "optics_metric",
            "p": "optics_p",
            "cluster_method": "optics_cluster_method",
            "eps": "optics_eps",
            "xi": "optics_xi",
            "min_cluster_size": "optics_min_cluster_size",
            "algorithm": "optics_algorithm",
            "leaf_size": "optics_leaf_size",
            "n_jobs": "optics_n_jobs",
            "assign_max_distance": "optics_assign_max_distance",
        },
    }

    for key, value in cfg.items():
        if key in CONFIG:
            normalized[key] = value
        elif key in section_maps and isinstance(value, dict):
            for section_key, section_value in value.items():
                mapped_key = section_maps[key].get(section_key)
                if mapped_key is not None:
                    normalized[mapped_key] = section_value

    return normalized


def _flatten_transition_clustering(overrides):
    """Flatten transition-only clustering overrides to argparse attribute names."""
    if not overrides:
        return {}

    section_maps = {
        "clustering": {
            "method": "method",
            "only_method": "only_method",
            "seed": "seed",
            "n_random": "n_random",
            "stride": "stride",
            "no_scale": "no_scale",
            "include_noise": "include_noise",
        },
        "kmedoids": {
            "k_min": "k_min",
            "k_max": "k_max",
            "k_opt": "k_opt",
            "metric": "metric",
            "init": "init",
            "max_iter": "max_iter",
        },
        "dbscan": {
            "eps": "dbscan_eps",
            "min_samples": "dbscan_min_samples",
            "metric": "dbscan_metric",
            "algorithm": "dbscan_algorithm",
            "leaf_size": "dbscan_leaf_size",
            "n_jobs": "dbscan_n_jobs",
        },
        "optics": {
            "min_samples": "optics_min_samples",
            "max_eps": "optics_max_eps",
            "metric": "optics_metric",
            "p": "optics_p",
            "cluster_method": "optics_cluster_method",
            "eps": "optics_eps",
            "xi": "optics_xi",
            "min_cluster_size": "optics_min_cluster_size",
            "algorithm": "optics_algorithm",
            "leaf_size": "optics_leaf_size",
            "n_jobs": "optics_n_jobs",
            "assign_max_distance": "optics_assign_max_distance",
        },
    }

    flattened = {}
    for key, value in overrides.items():
        if key in CONFIG and key != "transition_clustering":
            flattened[key] = value
        elif key in section_maps and isinstance(value, dict):
            for section_key, section_value in value.items():
                mapped_key = section_maps[key].get(section_key)
                if mapped_key is not None:
                    flattened[mapped_key] = section_value

    return flattened


def build_parser(defaults):
    parser = argparse.ArgumentParser(
        description="Cluster MD CVs and extract representative/random structures."
    )

    parser.add_argument("--config", default=None, help="Path to YAML/JSON input config.")
    parser.add_argument("--dcd", default=defaults["dcd"], help="Input DCD trajectory file.")
    parser.add_argument("--psf", default=defaults["psf"], help="Input PSF topology file.")
    parser.add_argument("--csv-gz", default=defaults["csv_gz"], help="Input CSV.GZ file containing CV columns.")
    parser.add_argument(
        "--cvs",
        default=defaults["cvs"],
        help=(
            "CVs used for clustering. Use a selected_cv CSV path, a comma-separated "
            "list of column names/selectors, or omit to use all non-metadata columns. "
            "Legacy --cv1/--cv2 are used when --cvs is omitted and both are provided."
        ),
    )
    parser.add_argument(
        "--plot-cvs",
        default=defaults["plot_cvs"],
        help=(
            "Exactly two CV columns/selectors used for 2D plots and plotted summaries. "
            "Use a comma-separated pair or a selected_cv CSV with two rows."
        ),
    )
    parser.add_argument("--cv1", default=defaults["cv1"], help="Legacy first plotting/clustering CV column.")
    parser.add_argument("--cv2", default=defaults["cv2"], help="Legacy second plotting/clustering CV column.")
    parser.add_argument("--outdir", default=defaults["outdir"], help="Output directory.")

    parser.add_argument(
        "--method",
        default=defaults["method"],
        choices=["kmedoids", "dbscan", "optics"],
        help="Clustering method. Default: kmedoids.",
    )
    parser.add_argument(
        "--only-method",
        default=defaults["only_method"],
        choices=["kmedoids", "dbscan", "optics"],
        help=(
            "Force a single clustering method for all analysis jobs, ignoring "
            "transition_clustering method overrides. Useful when the config keeps "
            "parameters for several methods."
        ),
    )
    parser.add_argument("--seed", type=int, default=defaults["seed"], help="Fixed random seed.")
    parser.add_argument("--n-random", type=int, default=defaults["n_random"], help="Random structures per cluster.")
    parser.add_argument("--font-path", default=defaults["font_path"], help="Optional custom font path for plotting.")
    parser.add_argument(
        "--save-labels-trajectory",
        action=argparse.BooleanOptionalAction,
        default=defaults["save_labels_trajectory"],
        help=(
            "Write labels_trajectory.csv with every source row and clustering CV. "
            "Disable for very wide datasets; labels_by_frame.csv is still written."
        ),
    )
    parser.add_argument(
        "--replot-existing",
        action="store_true",
        default=defaults["replot_existing"],
        help=(
            "Reuse existing clustering outputs and regenerate plot-CV-dependent "
            "outputs in an automatically suffixed output directory."
        ),
    )
    parser.add_argument(
        "--analysis",
        default=defaults["analysis"],
        choices=["auto", "full", "transition", "both"],
        help=(
            "Which analysis to run. 'full' clusters all valid frames, "
            "'transition' clusters q≈0.5 frames, 'both' runs both. "
            "'auto' uses transition if --transition-model-fn is set, otherwise full."
        ),
    )
    parser.add_argument(
        "--frame-column",
        default=defaults["frame_column"],
        help=(
            "Optional CSV column containing 0-based DCD frame indices. "
            "If omitted, CSV row index is assumed to match DCD frame index."
        ),
    )
    parser.add_argument(
        "--no-scale",
        action="store_true",
        default=defaults["no_scale"],
        help="Do not standardize CVs before clustering.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=defaults["stride"],
        help=(
            "Use every Nth valid CV row for method fitting where supported. "
            "K-medoids assigns all frames to the fitted medoids; DBSCAN assigns "
            "all frames to the nearest fitted core sample within eps; OPTICS "
            "assigns skipped frames to the nearest fitted non-noise point. Default: 1."
        ),
    )
    parser.add_argument(
        "--transition-stride",
        type=int,
        default=defaults["transition_stride"],
        help=(
            "Stride for transition-state clustering. If omitted, --stride is used. "
            "Only affects the transition job when --analysis transition/both/auto with a model."
        ),
    )
    parser.add_argument(
        "--include-noise",
        action="store_true",
        default=defaults["include_noise"],
        help="Include density-clustering noise frames in random DCD extraction.",
    )
    parser.add_argument(
        "--align",
        dest="align_structures",
        action="store_true",
        default=defaults["align_structures"],
        help="Align extracted PDB/DCD structures to --align-reference before writing.",
    )
    parser.add_argument(
        "--no-align",
        dest="align_structures",
        action="store_false",
        help="Do not align extracted PDB/DCD structures before writing.",
    )
    parser.add_argument(
        "--align-reference",
        default=defaults["align_reference"],
        help="Reference structure used for optional extracted-structure alignment.",
    )
    parser.add_argument(
        "--align-select",
        default=defaults["align_select"],
        help="MDAnalysis atom selection used to fit structures to the alignment reference.",
    )

    transition = parser.add_argument_group("Transition-state filtering")
    transition.add_argument(
        "--transition-model-fn",
        default=defaults["transition_model_fn"],
        help="Optional pretrained TorchScript committor model used to preselect transition-state frames.",
    )
    transition.add_argument(
        "--transition-cvs",
        default=defaults["transition_cvs"],
        help=(
            "CVs to feed the transition-state model. Use a selected_cv CSV path, "
            "a comma-separated list of exact column names, or a substring selector. "
            "If omitted, all non-metadata columns are used."
        ),
    )
    transition.add_argument(
        "--transition-q-center",
        type=float,
        default=defaults["transition_q_center"],
        help="Committor value at the center of the transition-state window. Default: 0.5.",
    )
    transition.add_argument(
        "--transition-deltaq",
        type=float,
        default=defaults["transition_deltaq"],
        help="Select frames with abs(q - q_center) <= deltaq. Default: 0.05.",
    )
    transition.add_argument(
        "--transition-device",
        default=defaults["transition_device"],
        help="Torch device for transition-state committor inference. Default: cpu.",
    )
    transition.add_argument(
        "--transition-output",
        default=defaults["transition_output"],
        help="CSV filename for selected transition-state frames. Written inside --outdir.",
    )

    kmedoids = parser.add_argument_group("K-medoids options")
    kmedoids.add_argument("--k-min", type=int, default=defaults["k_min"], help="Minimum k for K-medoids elbow scan.")
    kmedoids.add_argument("--k-max", type=int, default=defaults["k_max"], help="Maximum k for K-medoids elbow scan.")
    kmedoids.add_argument("--k-opt", type=int, default=defaults["k_opt"], help="Manual K-medoids k override.")
    kmedoids.add_argument("--metric", default=defaults["metric"], help="Distance metric. Default: euclidean.")
    kmedoids.add_argument(
        "--init",
        default=defaults["init"],
        choices=["random", "heuristic", "k-medoids++", "build"],
        help="K-medoids initialization method.",
    )
    kmedoids.add_argument("--max-iter", type=int, default=defaults["max_iter"], help="Maximum K-medoids iterations.")

    dbscan = parser.add_argument_group("DBSCAN options")
    dbscan.add_argument("--dbscan-eps", type=float, default=defaults["dbscan_eps"], help="DBSCAN eps radius.")
    dbscan.add_argument("--dbscan-min-samples", type=int, default=defaults["dbscan_min_samples"], help="DBSCAN min_samples.")
    dbscan.add_argument(
        "--dbscan-metric",
        default=defaults["dbscan_metric"],
        help="DBSCAN distance metric. Default: euclidean.",
    )
    dbscan.add_argument(
        "--dbscan-algorithm",
        default=defaults["dbscan_algorithm"],
        choices=["auto", "ball_tree", "kd_tree", "brute"],
        help="Nearest-neighbor algorithm for DBSCAN.",
    )
    dbscan.add_argument("--dbscan-leaf-size", type=int, default=defaults["dbscan_leaf_size"], help="DBSCAN leaf_size.")
    dbscan.add_argument(
        "--dbscan-n-jobs",
        type=int,
        default=defaults["dbscan_n_jobs"],
        help="Parallel jobs for DBSCAN neighbor searches.",
    )

    optics = parser.add_argument_group("OPTICS options")
    optics.add_argument("--optics-min-samples", type=float, default=defaults["optics_min_samples"], help="OPTICS min_samples.")
    optics.add_argument("--optics-max-eps", type=float, default=defaults["optics_max_eps"], help="OPTICS max_eps.")
    optics.add_argument("--optics-metric", default=defaults["optics_metric"], help="OPTICS distance metric. Default: euclidean.")
    optics.add_argument("--optics-p", type=float, default=defaults["optics_p"], help="Minkowski p parameter for OPTICS.")
    optics.add_argument(
        "--optics-cluster-method",
        default=defaults["optics_cluster_method"],
        choices=["xi", "dbscan"],
        help="OPTICS cluster extraction method. Default: xi.",
    )
    optics.add_argument("--optics-eps", type=float, default=defaults["optics_eps"], help="OPTICS DBSCAN extraction eps.")
    optics.add_argument("--optics-xi", type=float, default=defaults["optics_xi"], help="OPTICS xi steepness threshold.")
    optics.add_argument(
        "--optics-min-cluster-size",
        type=float,
        default=defaults["optics_min_cluster_size"],
        help="OPTICS min_cluster_size as int or fraction. Default: None.",
    )
    optics.add_argument(
        "--optics-algorithm",
        default=defaults["optics_algorithm"],
        choices=["auto", "ball_tree", "kd_tree", "brute"],
        help="Nearest-neighbor algorithm for OPTICS.",
    )
    optics.add_argument("--optics-leaf-size", type=int, default=defaults["optics_leaf_size"], help="OPTICS leaf_size.")
    optics.add_argument(
        "--optics-n-jobs",
        type=int,
        default=defaults["optics_n_jobs"],
        help="Parallel jobs for OPTICS neighbor searches.",
    )
    optics.add_argument(
        "--optics-assign-max-distance",
        type=float,
        default=defaults["optics_assign_max_distance"],
        help=(
            "Maximum distance for assigning non-fitted stride frames to fitted OPTICS "
            "clusters. Defaults to --optics-eps for cluster_method=dbscan, otherwise --optics-max-eps."
        ),
    )

    return parser


def parse_args():
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default=None)
    pre_args, _ = pre_parser.parse_known_args()

    defaults = copy.deepcopy(CONFIG)
    if pre_args.config:
        defaults.update(normalize_config(load_external_config(pre_args.config)))

    parser = build_parser(defaults)
    parser.set_defaults(transition_clustering=defaults.get("transition_clustering", {}))
    parser.set_defaults(plot_layout=defaults.get("plot_layout", {}))
    parser.set_defaults(plot_style=defaults.get("plot_style", {}))
    args = parser.parse_args()
    required = ["dcd", "psf", "csv_gz", "outdir"]
    missing = [name for name in required if getattr(args, name) in (None, "")]
    if missing:
        parser.error(
            "Missing required config/CLI value(s): "
            + ", ".join(missing)
            + ". Provide them in --config or as command-line flags."
        )

    if args.only_method is not None:
        args.method = args.only_method

    return args


def _read_selected_cv_file(path):
    cvs_df = pd.read_csv(path)
    if "selected_cv" in cvs_df.columns:
        return list(cvs_df["selected_cv"].dropna().astype(str).values)
    if len(cvs_df.columns) == 1:
        return list(cvs_df.iloc[:, 0].dropna().astype(str).values)
    raise ValueError(f"CV file '{path}' must contain a selected_cv column or a single column.")


def resolve_cv_selector(cvs_spec, df, *, none_means_all=True):
    from cvdiscovery.inputs.utils import EXCLUDED_COLS

    if cvs_spec is None:
        return [col for col in df.columns if col not in EXCLUDED_COLS] if none_means_all else []

    if isinstance(cvs_spec, (list, tuple)):
        selectors = [str(cv).strip() for cv in cvs_spec if str(cv).strip()]
    else:
        cvs_text = str(cvs_spec).strip()
        path = Path(cvs_text)
        if path.exists():
            selectors = _read_selected_cv_file(path)
        elif "," in cvs_text:
            selectors = [col.strip() for col in cvs_text.split(",") if col.strip()]
        else:
            selectors = [cvs_text]

    if not selectors:
        return []

    if all(selector in df.columns for selector in selectors):
        return selectors

    resolved = []
    for selector in selectors:
        matches = [col for col in df.columns if selector in col]
        if matches:
            resolved.extend(matches)
        else:
            resolved.append(selector)

    return list(dict.fromkeys(resolved))


def resolve_analysis_cvs(args, df):
    if args.cvs is not None:
        cvs = resolve_cv_selector(args.cvs, df)
    elif args.cv1 is not None and args.cv2 is not None:
        cvs = [args.cv1, args.cv2]
    else:
        cvs = resolve_cv_selector(None, df)

    if not cvs:
        raise ValueError("--cvs resolved to zero clustering CV columns.")

    missing = [col for col in cvs if col not in df.columns]
    if missing:
        raise ValueError(f"Missing clustering CV column(s) in CSV: {missing}")

    plot_spec = args.plot_cvs
    if plot_spec is not None:
        plot_cvs = resolve_cv_selector(plot_spec, df, none_means_all=False)
    elif args.cv1 is not None and args.cv2 is not None:
        plot_cvs = [args.cv1, args.cv2]
    else:
        plot_cvs = cvs[:2]

    if len(plot_cvs) != 2:
        raise ValueError(f"plot_cvs must resolve to exactly two columns; got {len(plot_cvs)}: {plot_cvs}")

    missing = [col for col in plot_cvs if col not in df.columns]
    if missing:
        raise ValueError(f"Missing plot CV column(s) in CSV: {missing}")

    return cvs, plot_cvs


def resolve_plot_cvs(args, df):
    if args.plot_cvs is not None:
        plot_cvs = resolve_cv_selector(args.plot_cvs, df, none_means_all=False)
    elif args.cv1 is not None and args.cv2 is not None:
        plot_cvs = [args.cv1, args.cv2]
    else:
        _, plot_cvs = resolve_analysis_cvs(args, df)

    if len(plot_cvs) != 2:
        raise ValueError(f"plot_cvs must resolve to exactly two columns; got {len(plot_cvs)}: {plot_cvs}")

    missing = [col for col in plot_cvs if col not in df.columns]
    if missing:
        raise ValueError(f"Missing plot CV column(s) in CSV: {missing}")

    return plot_cvs


def load_cv_data(csv_gz, cvs, frame_column=None, df=None):
    if df is None:
        df = pd.read_csv(csv_gz)

    missing = [col for col in cvs if col not in df.columns]
    if missing:
        raise ValueError(f"Missing CV column(s) in CSV: {missing}")

    cv_values = df[cvs].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    if frame_column is not None:
        if frame_column not in df.columns:
            raise ValueError(f"Frame column '{frame_column}' not found in CSV.")
        frame_indices = pd.to_numeric(df[frame_column], errors="raise").astype(int).to_numpy()
    else:
        frame_indices = np.arange(len(df), dtype=int)

    finite_mask = np.isfinite(cv_values).all(axis=1)
    if not np.all(finite_mask):
        n_bad = np.size(finite_mask) - np.count_nonzero(finite_mask)
        print(f"Warning: dropping {n_bad} rows with NaN or non-finite CV values.")

    X_raw = cv_values[finite_mask]
    valid_frames = frame_indices[finite_mask]
    valid_csv_rows = np.where(finite_mask)[0]

    return df, cv_values, frame_indices, finite_mask, X_raw, valid_frames, valid_csv_rows


def resolve_model_cvs(cvs_spec, df):
    return resolve_cv_selector(cvs_spec, df)


def compute_committor_values(df, cvs, model_fn, device):
    missing = [col for col in cvs if col not in df.columns]
    if missing:
        raise ValueError(f"Transition-state model CV column(s) missing from CSV: {missing}")

    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "Missing dependency: torch is required for --transition-model-fn."
        ) from exc

    model_device = torch.device(device if torch.cuda.is_available() or not str(device).startswith("cuda") else "cpu")
    model = torch.jit.load(model_fn, map_location=model_device).to(torch.float)
    model.eval()

    model_inputs = df[cvs].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    finite_model_inputs = np.isfinite(model_inputs).all(axis=1)
    qvalues = np.full(len(df), np.nan, dtype=float)

    if np.any(finite_model_inputs):
        input_tensor = torch.as_tensor(model_inputs[finite_model_inputs], dtype=torch.float, device=model_device)
        with torch.no_grad():
            output_tensor = model(input_tensor)
        qvalues[finite_model_inputs] = output_tensor.cpu().detach().numpy().reshape(-1)

    return qvalues, finite_model_inputs


def apply_transition_state_filter(
    args,
    outdir,
    df,
    cv_values,
    clustering_cvs,
    frame_indices,
    finite_mask,
    X_raw,
    valid_frames,
    valid_csv_rows,
):
    if args.transition_model_fn is None:
        return X_raw, valid_frames, valid_csv_rows, finite_mask, None

    if args.transition_deltaq < 0:
        raise ValueError("--transition-deltaq must be >= 0.")

    model_cvs = resolve_model_cvs(args.transition_cvs, df)
    if not model_cvs:
        raise ValueError("--transition-cvs resolved to zero model input columns.")

    print(
        "Selecting transition-state frames "
        f"(q = {args.transition_q_center} +/- {args.transition_deltaq})"
    )
    qvalues, finite_model_inputs = compute_committor_values(
        df=df,
        cvs=model_cvs,
        model_fn=args.transition_model_fn,
        device=args.transition_device,
    )

    q_distance = np.abs(qvalues - args.transition_q_center)
    transition_mask = finite_mask & finite_model_inputs & (q_distance <= args.transition_deltaq)
    transition_csv_rows = np.where(transition_mask)[0]

    if len(transition_csv_rows) < 2:
        raise ValueError(
            f"Transition-state filter selected only {len(transition_csv_rows)} frame(s). "
            "Increase --transition-deltaq or check --transition-cvs/model inputs."
        )

    transition_lookup = pd.Series(np.arange(len(valid_csv_rows)), index=valid_csv_rows)
    selected_valid_indices = transition_lookup.loc[transition_csv_rows].to_numpy(dtype=int)

    transition_df = pd.DataFrame({
        "csv_row": transition_csv_rows,
        "frame": frame_indices[transition_csv_rows],
        "q": qvalues[transition_csv_rows],
        "abs_q_minus_center": q_distance[transition_csv_rows],
        **{
            cv: cv_values[transition_csv_rows, idx]
            for idx, cv in enumerate(clustering_cvs)
        },
    })
    transition_path = outdir / args.transition_output
    transition_df.to_csv(transition_path, index=False)

    print(f"Transition-state frames: {len(transition_csv_rows)} / {np.count_nonzero(finite_mask)} finite CV frames")
    print(f"Saved transition-state frame table: {transition_path}")

    metadata = {
        "model_fn": args.transition_model_fn,
        "cvs": model_cvs,
        "q_center": float(args.transition_q_center),
        "deltaq": float(args.transition_deltaq),
        "device": args.transition_device,
        "n_selected": int(len(transition_csv_rows)),
        "output": str(transition_path),
    }

    return (
        X_raw[selected_valid_indices],
        valid_frames[selected_valid_indices],
        valid_csv_rows[selected_valid_indices],
        transition_mask,
        metadata,
    )


def prepare_clustering_data(X_raw, no_scale=False):
    if no_scale:
        return X_raw, None

    scaler = StandardScaler()
    return scaler.fit_transform(X_raw), scaler


def get_stride_indices(n_samples, stride):
    if stride < 1:
        raise ValueError("--stride must be >= 1.")

    stride_indices = np.arange(0, n_samples, stride, dtype=int)
    if len(stride_indices) < 2:
        raise ValueError(
            f"Stride {stride} leaves only {len(stride_indices)} sample(s). "
            "Use a smaller stride."
        )
    return stride_indices


def choose_elbow_k(ks, inertias):
    ks = np.asarray(ks, dtype=float)
    inertias = np.asarray(inertias, dtype=float)

    if len(ks) == 1:
        return int(ks[0])

    x = (ks - ks.min()) / (ks.max() - ks.min())
    if np.isclose(inertias.max(), inertias.min()):
        return int(ks[0])
    y = (inertias - inertias.min()) / (inertias.max() - inertias.min())

    p0 = np.array([x[0], y[0]])
    p1 = np.array([x[-1], y[-1]])
    v = p1 - p0
    denom = np.linalg.norm(v)
    if np.isclose(denom, 0):
        return int(ks[0])

    distances = []
    for xi, yi in zip(x, y):
        p = np.array([xi, yi])
        distance = abs(v[0] * (p0[1] - p[1]) - v[1] * (p0[0] - p[0])) / denom
        distances.append(distance)

    return int(ks[int(np.argmax(distances))])


def import_kmedoids():
    try:
        from sklearn_extra.cluster import KMedoids
    except ImportError as exc:
        raise ImportError(
            "Missing dependency for --method kmedoids: scikit-learn-extra\n"
            "Install with:\n"
            "  pip install scikit-learn-extra"
        ) from exc
    return KMedoids


def fit_kmedoids(X, k, metric, init, seed, max_iter):
    KMedoids = import_kmedoids()
    model = KMedoids(
        n_clusters=k,
        metric=metric,
        init=init,
        random_state=seed,
        max_iter=max_iter,
    )
    model.fit(X)
    return model


def run_kmedoids(X_all, stride_indices, args, outdir):
    if args.k_min < 1:
        raise ValueError("--k-min must be >= 1.")
    if args.k_max < args.k_min:
        raise ValueError("--k-max must be >= --k-min.")

    X_fit = X_all[stride_indices]
    k_max = min(args.k_max, len(X_fit))
    if k_max < args.k_max:
        print(f"Warning: reducing k_max from {args.k_max} to {k_max} because only {len(X_fit)} fit samples exist.")

    ks = np.arange(args.k_min, k_max + 1, dtype=int)
    inertias = []
    models = {}
    for k in ks:
        print(f"Fitting K-medoids for k={k}")
        model = fit_kmedoids(
            X=X_fit,
            k=int(k),
            metric=args.metric,
            init=args.init,
            seed=args.seed,
            max_iter=args.max_iter,
        )
        inertias.append(float(model.inertia_))
        models[int(k)] = model

    inertias = np.asarray(inertias, dtype=float)
    elbow_k = choose_elbow_k(ks, inertias)
    selected_k = args.k_opt if args.k_opt is not None else elbow_k

    if selected_k in models:
        final_model = models[selected_k]
    else:
        print(f"Fitting final K-medoids model for manually selected k={selected_k}")
        final_model = fit_kmedoids(
            X=X_fit,
            k=selected_k,
            metric=args.metric,
            init=args.init,
            seed=args.seed,
            max_iter=args.max_iter,
        )

    representative_indices = stride_indices[final_model.medoid_indices_]
    labels, distances = assign_all_points_to_representatives(
        X_all=X_all,
        representative_indices=representative_indices,
        metric=args.metric,
    )

    elbow_df = pd.DataFrame({
        "k": ks,
        "inertia": inertias,
        "selected": ks == selected_k,
    })
    elbow_df.to_csv(outdir / "kmedoids_elbow_data.csv", index=False)
    plot_elbow(ks, inertias, selected_k, outdir / "kmedoids_elbow.pdf", vars(args))

    return ClusteringResult(
        method="kmedoids",
        labels=labels,
        representative_indices=representative_indices,
        representative_name="medoid",
        distances_to_representative=distances,
        diagnostics={
            "k_min": int(args.k_min),
            "k_max": int(k_max),
            "elbow_k": int(elbow_k),
            "selected_k": int(selected_k),
            "metric": args.metric,
            "init": args.init,
            "max_iter": int(args.max_iter),
            "n_fit_samples": int(len(X_fit)),
            "elbow_plot": str(outdir / "kmedoids_elbow.png"),
            "elbow_data": str(outdir / "kmedoids_elbow_data.csv"),
        },
    )


def fit_dbscan(X, args):
    model = DBSCAN(
        eps=args.dbscan_eps,
        min_samples=args.dbscan_min_samples,
        metric=args.dbscan_metric,
        algorithm=args.dbscan_algorithm,
        leaf_size=args.dbscan_leaf_size,
        n_jobs=args.dbscan_n_jobs,
    )
    return model.fit(X)


def assign_points_to_dbscan_core_samples(X_all, X_fit, fit_labels, model, eps, metric):
    core_fit_indices = model.core_sample_indices_
    if len(core_fit_indices) == 0:
        return np.full(len(X_all), NOISE_LABEL, dtype=int), np.full(len(X_all), np.nan)

    core_points = X_fit[core_fit_indices]
    core_labels = fit_labels[core_fit_indices]
    labels, distances = pairwise_distances_argmin_min(X_all, core_points, metric=metric)
    assigned_labels = core_labels[labels].astype(int)
    assigned_labels[distances > eps] = NOISE_LABEL
    return assigned_labels, distances


def find_representative_indices(X_all, labels):
    representative_indices = []
    for cluster_id in sorted(label for label in np.unique(labels) if label != NOISE_LABEL):
        cluster_indices = np.where(labels == cluster_id)[0]
        cluster_points = X_all[cluster_indices]
        centroid = cluster_points.mean(axis=0, keepdims=True)
        distances = pairwise_distances(cluster_points, centroid).ravel()
        representative_indices.append(cluster_indices[int(np.argmin(distances))])
    return np.asarray(representative_indices, dtype=int)


def run_dbscan(X_all, stride_indices, args):
    X_fit = X_all[stride_indices]
    print(
        "Fitting DBSCAN "
        f"(eps={args.dbscan_eps}, min_samples={args.dbscan_min_samples}, "
        f"samples={len(X_fit)} / {len(X_all)})"
    )
    model = fit_dbscan(X_fit, args)
    fit_labels = model.labels_.astype(int)

    if len(X_fit) == len(X_all):
        labels = fit_labels
        distances = np.zeros(len(X_all), dtype=float)
    else:
        labels, distances = assign_points_to_dbscan_core_samples(
            X_all=X_all,
            X_fit=X_fit,
            fit_labels=fit_labels,
            model=model,
            eps=args.dbscan_eps,
            metric=args.dbscan_metric,
        )

    representative_indices = find_representative_indices(X_all, labels)
    n_clusters = len([label for label in np.unique(labels) if label != NOISE_LABEL])
    n_noise = int(np.sum(labels == NOISE_LABEL))

    return ClusteringResult(
        method="dbscan",
        labels=labels,
        representative_indices=representative_indices,
        representative_name="representative",
        distances_to_representative=distances,
        diagnostics={
            "eps": float(args.dbscan_eps),
            "min_samples": int(args.dbscan_min_samples),
            "metric": args.dbscan_metric,
            "algorithm": args.dbscan_algorithm,
            "leaf_size": int(args.dbscan_leaf_size),
            "n_jobs": args.dbscan_n_jobs,
            "n_fit_samples": int(len(X_fit)),
            "n_clusters": int(n_clusters),
            "n_noise": n_noise,
        },
    )


def _coerce_optics_count(value, name):
    if value is None:
        return None
    value = float(value)
    if value <= 0:
        raise ValueError(f"--{name.replace('_', '-')} must be > 0.")
    if value < 1:
        return value
    if float(value).is_integer():
        return int(value)
    raise ValueError(f"--{name.replace('_', '-')} must be an integer or a fraction in (0, 1).")


def fit_optics(X, args):
    min_samples = _coerce_optics_count(args.optics_min_samples, "optics_min_samples")
    min_cluster_size = _coerce_optics_count(args.optics_min_cluster_size, "optics_min_cluster_size")
    if args.optics_cluster_method == "dbscan" and args.optics_eps is None:
        raise ValueError("--optics-eps is required when --optics-cluster-method dbscan is used.")

    model = OPTICS(
        min_samples=min_samples,
        max_eps=args.optics_max_eps,
        metric=args.optics_metric,
        p=args.optics_p,
        cluster_method=args.optics_cluster_method,
        eps=args.optics_eps,
        xi=args.optics_xi,
        min_cluster_size=min_cluster_size,
        algorithm=args.optics_algorithm,
        leaf_size=args.optics_leaf_size,
        n_jobs=args.optics_n_jobs,
    )
    return model.fit(X)


def _optics_assignment_threshold(args):
    if args.optics_assign_max_distance is not None:
        return args.optics_assign_max_distance
    if args.optics_cluster_method == "dbscan" and args.optics_eps is not None:
        return args.optics_eps
    return args.optics_max_eps


def assign_points_to_fit_labels(X_all, X_fit, fit_labels, metric, max_distance):
    non_noise = fit_labels != NOISE_LABEL
    if not np.any(non_noise):
        return np.full(len(X_all), NOISE_LABEL, dtype=int), np.full(len(X_all), np.nan)

    labeled_points = X_fit[non_noise]
    labeled_labels = fit_labels[non_noise]
    labels, distances = pairwise_distances_argmin_min(X_all, labeled_points, metric=metric)
    assigned_labels = labeled_labels[labels].astype(int)
    if max_distance is not None and np.isfinite(max_distance):
        assigned_labels[distances > max_distance] = NOISE_LABEL
    return assigned_labels, distances


def run_optics(X_all, stride_indices, args):
    X_fit = X_all[stride_indices]
    print(
        "Fitting OPTICS "
        f"(min_samples={args.optics_min_samples}, max_eps={args.optics_max_eps}, "
        f"cluster_method={args.optics_cluster_method}, samples={len(X_fit)} / {len(X_all)})"
    )
    model = fit_optics(X_fit, args)
    fit_labels = model.labels_.astype(int)

    if len(X_fit) == len(X_all):
        labels = fit_labels
        distances = np.zeros(len(X_all), dtype=float)
    else:
        labels, distances = assign_points_to_fit_labels(
            X_all=X_all,
            X_fit=X_fit,
            fit_labels=fit_labels,
            metric=args.optics_metric,
            max_distance=_optics_assignment_threshold(args),
        )

    representative_indices = find_representative_indices(X_all, labels)
    n_clusters = len([label for label in np.unique(labels) if label != NOISE_LABEL])
    n_noise = int(np.sum(labels == NOISE_LABEL))

    return ClusteringResult(
        method="optics",
        labels=labels,
        representative_indices=representative_indices,
        representative_name="representative",
        distances_to_representative=distances,
        diagnostics={
            "min_samples": args.optics_min_samples,
            "max_eps": float(args.optics_max_eps),
            "metric": args.optics_metric,
            "p": args.optics_p,
            "cluster_method": args.optics_cluster_method,
            "eps": args.optics_eps,
            "xi": float(args.optics_xi),
            "min_cluster_size": args.optics_min_cluster_size,
            "algorithm": args.optics_algorithm,
            "leaf_size": int(args.optics_leaf_size),
            "n_jobs": args.optics_n_jobs,
            "assign_max_distance": _optics_assignment_threshold(args),
            "n_fit_samples": int(len(X_fit)),
            "n_clusters": int(n_clusters),
            "n_noise": n_noise,
            "ordering": model.ordering_.astype(int).tolist(),
        },
    )


def assign_all_points_to_representatives(X_all, representative_indices, metric):
    representative_points = X_all[representative_indices]
    labels, distances = pairwise_distances_argmin_min(
        X_all,
        representative_points,
        metric=metric,
    )
    return labels.astype(int), distances


def run_clustering(X_cluster, args, outdir):
    stride_indices = get_stride_indices(len(X_cluster), args.stride)
    print(f"Using stride = {args.stride}")

    if args.method == "kmedoids":
        return run_kmedoids(X_cluster, stride_indices, args, outdir)
    if args.method == "dbscan":
        return run_dbscan(X_cluster, stride_indices, args)
    if args.method == "optics":
        return run_optics(X_cluster, stride_indices, args)

    raise ValueError(f"Unknown clustering method: {args.method}")


def plot_elbow(ks, inertias, selected_k, outpath, layout_config=None):
    fig, ax = publication_subplots(layout_config, figsize=(4.2, 3.2), axes_aspect=4.2 / 3.2)
    linewidth = plot_linewidth(layout_config, default=1.5)
    ax.plot(ks, inertias, marker="o", linewidth=linewidth)
    ax.axvline(selected_k, linestyle="--", linewidth=plot_linewidth(layout_config, "guide_linewidth", 1.0), label=f"selected k = {selected_k}")
    ax.set_xlabel("Number of clusters, k")
    ax.set_ylabel("K-medoids inertia")
    #ax.set_title("K-medoids elbow analysis")
    ax.legend(frameon=False, handlelength=plt.rcParams["legend.handlelength"] / 3.0)
    save_figure(fig, outpath, layout_config, dpi=300)
    plt.close(fig)


def _cluster_palette(n_colors):
    try:
        import seaborn as sns

        return sns.color_palette("colorblind", n_colors=n_colors)
    except ImportError:
        return plt.get_cmap("tab10", n_colors)(np.arange(n_colors))


def _padded_limits(values, pad_fraction=0.08):
    values = np.asarray(values, dtype=float)
    vmin = float(np.nanmin(values))
    vmax = float(np.nanmax(values))
    span = vmax - vmin
    if np.isclose(span, 0.0):
        span = max(abs(vmin), 1.0)
    pad = span * pad_fraction
    return vmin - pad, vmax + pad


def plot_clusters(
    plot_X_raw,
    labels,
    representative_indices,
    representative_name,
    plot_cvs,
    method,
    outpath,
    background_X_raw=None,
    layout_config=None,
):
    fig, ax = publication_subplots(layout_config, figsize=(4.2, 3.6), axes_aspect=4.2 / 3.6)

    has_distinct_background = (
        background_X_raw is not None
        and (
            len(background_X_raw) != len(plot_X_raw)
            or not np.array_equal(background_X_raw, plot_X_raw)
        )
    )
    if has_distinct_background:
        ax.scatter(
            background_X_raw[:, 0],
            background_X_raw[:, 1],
            c="0.86",
            s=5,
            alpha=0.45,
            label="Full trajectory",
            rasterized=True,
            zorder=0,
        )
        ax.scatter(
            plot_X_raw[:, 0],
            plot_X_raw[:, 1],
            c="0.45",
            s=7,
            alpha=0.55,
            label="Analysis frames",
            rasterized=True,
            zorder=1,
        )

    non_noise = labels != NOISE_LABEL
    cluster_labels = np.sort(np.unique(labels[non_noise])).astype(int)
    n_clusters = len(cluster_labels)
    colors = _cluster_palette(n_clusters) if n_clusters else []
    if np.any(labels == NOISE_LABEL):
        ax.scatter(
            plot_X_raw[~non_noise, 0],
            plot_X_raw[~non_noise, 1],
            c="lightgrey",
            s=6,
            alpha=0.5,
            label="Noise",
            rasterized=True,
            zorder=2,
        )

    if n_clusters:
        for color_index, cluster_label in enumerate(cluster_labels):
            cluster_mask = labels == cluster_label
            ax.scatter(
                plot_X_raw[cluster_mask, 0],
                plot_X_raw[cluster_mask, 1],
                color=colors[color_index],
                s=8,
                alpha=0.8,
                label=public_cluster_label(cluster_label),
                rasterized=True,
                zorder=3,
            )

    if len(representative_indices):
        ax.scatter(
            plot_X_raw[representative_indices, 0],
            plot_X_raw[representative_indices, 1],
            marker="^",
            s=45,
            linewidths=plot_linewidth(layout_config, "marker_edge_linewidth", 1.2),
            facecolors="none",
            edgecolors="black",
            label=representative_name.capitalize(),
            zorder=4,
        )

    if has_distinct_background:
        inset_ax = ax.inset_axes([0.56, 0.08, 0.4, 0.4])
        inset_ax.scatter(
            plot_X_raw[:, 0],
            plot_X_raw[:, 1],
            c="0.45",
            s=5,
            alpha=0.35,
            rasterized=True,
            zorder=1,
        )
        if np.any(labels == NOISE_LABEL):
            inset_ax.scatter(
                plot_X_raw[~non_noise, 0],
                plot_X_raw[~non_noise, 1],
                c="lightgrey",
                s=5,
                alpha=0.45,
                rasterized=True,
                zorder=2,
            )
        for color_index, cluster_label in enumerate(cluster_labels):
            cluster_mask = labels == cluster_label
            inset_ax.scatter(
                plot_X_raw[cluster_mask, 0],
                plot_X_raw[cluster_mask, 1],
                color=colors[color_index],
                s=7,
                alpha=0.85,
                rasterized=True,
                zorder=3,
            )
        if len(representative_indices):
            inset_ax.scatter(
                plot_X_raw[representative_indices, 0],
                plot_X_raw[representative_indices, 1],
                marker="^",
                s=35,
                linewidths=plot_linewidth(layout_config, "marker_edge_linewidth", 1.0),
                facecolors="none",
                edgecolors="black",
                zorder=4,
            )
        inset_ax.set_xlim(_padded_limits(plot_X_raw[:, 0]))
        inset_ax.set_ylim(_padded_limits(plot_X_raw[:, 1]))
        #inset_ax.set_xticks([])
        #inset_ax.set_yticks([])
        #inset_ax.set_title("Transition states", fontsize=8)
        try:
            ax.indicate_inset_zoom(inset_ax, edgecolor="0.35", linewidth=plot_linewidth(layout_config, "inset_linewidth", 0.8))
        except AttributeError:
            pass

    ax.set_xlabel(get_cv_label(plot_cvs[0], layout_config))
    ax.set_ylabel(get_cv_label(plot_cvs[1], layout_config))
    #ax.set_title(f"{method.upper()} clusters")
    ax.legend(fancybox=False, ncols=2)

    save_figure(fig, outpath, layout_config, dpi=300)
    plt.close(fig)


def save_labels(
    outdir,
    df,
    cvs,
    frame_indices,
    finite_mask,
    valid_csv_rows,
    valid_frames,
    result,
    n_dcd_frames,
    save_labels_trajectory=True,
):
    labels = result.labels
    labels_csv = None
    if save_labels_trajectory:
        row_labels = np.full(len(df), NOISE_LABEL, dtype=int)
        row_labels[valid_csv_rows] = labels

        is_representative = np.zeros(len(df), dtype=bool)
        representative_csv_rows = valid_csv_rows[result.representative_indices]
        is_representative[representative_csv_rows] = True

        labels_df = pd.DataFrame({
            "csv_row": np.arange(len(df), dtype=int),
            "frame": frame_indices,
            **{
                cv: pd.to_numeric(df[cv], errors="coerce").to_numpy(dtype=float)
                for cv in cvs
            },
            "cluster": row_labels,
            "cluster_label": [public_cluster_label(label) for label in row_labels],
            "used_for_clustering": finite_mask,
            f"is_{result.representative_name}": is_representative,
        })

        labels_csv = outdir / "labels_trajectory.csv"
        labels_df.to_csv(labels_csv, index=False)

    frame_labels = np.full(n_dcd_frames, NOISE_LABEL, dtype=int)
    frame_is_representative = np.zeros(n_dcd_frames, dtype=bool)

    for frame, label in zip(valid_frames, labels):
        frame_labels[int(frame)] = int(label)

    for rep_idx in result.representative_indices:
        rep_frame = int(valid_frames[rep_idx])
        frame_is_representative[rep_frame] = True

    np.savetxt(
        outdir / "labels_by_frame.dat",
        frame_labels,
        fmt="%d",
        header="Cluster label for each DCD frame; -1 means noise or no assigned label.",
    )

    frame_labels_df = pd.DataFrame({
        "frame": np.arange(n_dcd_frames, dtype=int),
        "cluster": frame_labels,
        "cluster_label": [public_cluster_label(label) for label in frame_labels],
        f"is_{result.representative_name}": frame_is_representative,
    })
    frame_labels_df.to_csv(outdir / "labels_by_frame.csv", index=False)

    return labels_csv


def save_cluster_positions(
    outdir,
    valid_frames,
    labels,
    representative_indices,
    representative_name,
    X_raw,
    cvs,
):
    records = []
    representative_by_cluster = {
        int(labels[rep_idx]): int(rep_idx)
        for rep_idx in representative_indices
    }

    for cluster_id in np.sort(np.unique(labels)):
        cluster_indices = np.where(labels == cluster_id)[0]
        cluster_points = X_raw[cluster_indices]
        record = {
            "cluster": int(cluster_id),
            "cluster_label": public_cluster_tag(cluster_id),
            "n_frames": int(len(cluster_indices)),
        }
        for idx, cv in enumerate(cvs):
            record[f"{cv}_mean"] = float(np.mean(cluster_points[:, idx]))
            record[f"{cv}_std"] = float(np.std(cluster_points[:, idx]))
            record[f"{cv}_min"] = float(np.min(cluster_points[:, idx]))
            record[f"{cv}_max"] = float(np.max(cluster_points[:, idx]))

        rep_idx = representative_by_cluster.get(int(cluster_id))
        if rep_idx is not None:
            record[f"{representative_name}_frame"] = int(valid_frames[rep_idx])
            for idx, cv in enumerate(cvs):
                record[f"{representative_name}_{cv}"] = float(X_raw[rep_idx, idx])
        else:
            record[f"{representative_name}_frame"] = np.nan
            for cv in cvs:
                record[f"{representative_name}_{cv}"] = np.nan

        records.append(record)

    cluster_positions = pd.DataFrame(records)
    outpath = outdir / "cluster_positions.csv"
    cluster_positions.to_csv(outpath, index=False)
    return outpath


def align_current_frame(universe, alignment):
    if alignment is None:
        return None

    from MDAnalysis.analysis import align

    old_rmsd, new_rmsd = align.alignto(
        universe,
        alignment["reference"],
        select=alignment["select"],
    )
    return old_rmsd, new_rmsd


def extract_representative_pdbs(
    universe,
    outdir,
    valid_frames,
    labels,
    representative_indices,
    representative_name,
    X_raw,
    cvs,
    alignment=None,
):
    records = []

    for rep_local_idx in representative_indices:
        cluster_id = int(labels[rep_local_idx])
        frame = int(valid_frames[rep_local_idx])
        cluster_size = int(np.sum(labels == cluster_id))

        universe.trajectory[frame]
        rmsd = align_current_frame(universe, alignment)
        pdb_path = outdir / f"{public_cluster_tag(cluster_id)}_{representative_name}_frame_{frame:08d}.pdb"
        universe.atoms.write(str(pdb_path))

        record = {
            "cluster": cluster_id,
            "cluster_label": public_cluster_tag(cluster_id),
            "frame": frame,
            "cluster_size": cluster_size,
            "pdb": str(pdb_path),
        }
        for idx, cv in enumerate(cvs):
            record[cv] = float(X_raw[rep_local_idx, idx])
        if rmsd is not None:
            record["alignment_rmsd_before"] = float(rmsd[0])
            record["alignment_rmsd_after"] = float(rmsd[1])
        records.append(record)

    representatives_df = pd.DataFrame(records)
    representatives_df.to_csv(outdir / f"{representative_name}s.csv", index=False)
    return representatives_df


def extract_random_cluster_dcds(
    universe,
    outdir,
    valid_frames,
    labels,
    n_random,
    seed,
    include_noise=False,
    alignment=None,
):
    import MDAnalysis as mda

    rng = np.random.default_rng(seed)
    sample_records = []

    cluster_ids = np.sort(np.unique(labels))
    if not include_noise:
        cluster_ids = cluster_ids[cluster_ids != NOISE_LABEL]

    for cluster_id in cluster_ids:
        cluster_local_indices = np.where(labels == cluster_id)[0]
        n_available = len(cluster_local_indices)
        n_select = min(n_random, n_available)

        chosen_local_indices = rng.choice(
            cluster_local_indices,
            size=n_select,
            replace=False,
        )
        chosen_frames = np.sort(valid_frames[chosen_local_indices].astype(int))

        cluster_tag = public_cluster_tag(cluster_id)
        dcd_path = outdir / f"{cluster_tag}_random_{n_select:02d}_structures.dcd"

        with mda.Writer(str(dcd_path), universe.atoms.n_atoms) as writer:
            for frame in chosen_frames:
                universe.trajectory[int(frame)]
                rmsd = align_current_frame(universe, alignment)
                writer.write(universe.atoms)
                record = {
                    "cluster": int(cluster_id),
                    "cluster_label": public_cluster_tag(cluster_id),
                    "frame": int(frame),
                    "dcd": str(dcd_path),
                }
                if rmsd is not None:
                    record["alignment_rmsd_before"] = float(rmsd[0])
                    record["alignment_rmsd_after"] = float(rmsd[1])
                sample_records.append(record)

        per_cluster_csv = outdir / f"{cluster_tag}_random_frames.csv"
        pd.DataFrame({
            "cluster": int(cluster_id),
            "cluster_label": public_cluster_tag(cluster_id),
            "frame": chosen_frames,
        }).to_csv(per_cluster_csv, index=False)

    samples_df = pd.DataFrame(sample_records)
    samples_df.to_csv(outdir / "random_samples.csv", index=False)
    return samples_df


def validate_frame_alignment(args, df, valid_frames, n_dcd_frames):
    if args.frame_column is None and len(df) != n_dcd_frames:
        raise ValueError(
            f"CSV has {len(df)} rows but DCD has {n_dcd_frames} frames. "
            "Provide --frame-column if the CSV does not directly align with the DCD."
        )

    if np.any(valid_frames < 0) or np.any(valid_frames >= n_dcd_frames):
        raise ValueError(
            "At least one frame index is outside the DCD frame range. "
            f"Valid range is 0 to {n_dcd_frames - 1}."
        )


def resolve_analysis_mode(args):
    if args.analysis != "auto":
        return args.analysis
    return "transition" if args.transition_model_fn else "full"


def next_suffixed_path(path: Path) -> Path:
    path = Path(path)
    for idx in range(1, 1000):
        candidate = path.with_name(f"{path.name}_{idx:03d}")
        if not candidate.exists():
            return candidate
    raise FileExistsError(f"Could not find an unused suffixed path for {path}")


def copy_config_snapshot(config_path, outdir):
    if not config_path:
        return None

    source = Path(config_path)
    if not source.exists():
        print(f"Warning: config file not found, cannot copy snapshot: {source}")
        return None

    destination = Path(outdir) / source.name
    if source.resolve() == destination.resolve():
        return destination

    shutil.copy2(source, destination)
    return destination


def maybe_run_mfpt_analysis(config_path, root_outdir=None, plot_cvs=None):
    if not config_path:
        return None

    raw_config = load_external_config(config_path)
    if not raw_config or not any(key in raw_config for key in ("mfpt_analysis", "mfpt")):
        return None

    print("Running MFPT post-analysis")
    from cvdiscovery.cli import md_cluster_mfpt

    return md_cluster_mfpt.run_mfpt_analysis(
        Path(config_path),
        root_outdir=root_outdir,
        plot_cvs=plot_cvs,
    )


def load_alignment(args, mda):
    if not args.align_structures:
        return None
    if not args.align_reference:
        raise ValueError("Alignment requested but no --align-reference was provided.")

    reference = mda.Universe(args.align_reference)
    print(
        "Aligning extracted structures to "
        f"{args.align_reference} using selection '{args.align_select}'"
    )
    return {
        "reference": reference,
        "reference_path": args.align_reference,
        "select": args.align_select,
    }


def representative_column(labels_df):
    columns = [col for col in labels_df.columns if col.startswith("is_")]
    if not columns:
        return None
    return columns[0]


def replot_existing_job(job_name, job_dir, source_df, plot_values, plot_cvs, full_plot_X_raw=None):
    labels_path = job_dir / "labels_trajectory.csv"
    summary_path = job_dir / "summary.json"
    if not labels_path.exists():
        raise FileNotFoundError(f"Missing existing labels trajectory: {labels_path}")

    labels_df = pd.read_csv(labels_path)
    for idx, cv in enumerate(plot_cvs):
        labels_df[cv] = plot_values[:, idx]
    labels_df.to_csv(labels_path, index=False)

    used_mask = labels_df["used_for_clustering"].to_numpy(dtype=bool)
    labels = labels_df.loc[used_mask, "cluster"].to_numpy(dtype=int)
    plot_X_raw = labels_df.loc[used_mask, plot_cvs].to_numpy(dtype=float)

    rep_col = representative_column(labels_df)
    representative_indices = np.array([], dtype=int)
    representative_name = "representative"
    if rep_col is not None:
        representative_name = rep_col.removeprefix("is_")
        rep_mask = labels_df.loc[used_mask, rep_col].to_numpy(dtype=bool)
        representative_indices = np.where(rep_mask)[0].astype(int)

    method = "clusters"
    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)
        method = summary.get("method", method)
    else:
        summary = {"analysis": job_name, "outputs": {}}

    plot_path = job_dir / f"clusters_{method}.pdf"
    plot_clusters(
        plot_X_raw=plot_X_raw,
        labels=labels,
        representative_indices=representative_indices,
        representative_name=representative_name,
        plot_cvs=plot_cvs,
        method=method,
        outpath=plot_path,
        background_X_raw=full_plot_X_raw,
        layout_config=vars(job_args),
    )

    summary["plot_cvs"] = plot_cvs
    summary["cv1"] = plot_cvs[0]
    summary["cv2"] = plot_cvs[1]
    summary.setdefault("outputs", {})["cluster_plot"] = str(plot_path)
    summary.setdefault("outputs", {})["labels_trajectory"] = str(labels_path)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    return plot_X_raw


def replot_existing_results(args, source_df, plot_cvs, plot_values):
    source_outdir = Path(args.outdir)
    if not source_outdir.exists():
        raise FileNotFoundError(f"Existing output directory does not exist: {source_outdir}")

    target_outdir = next_suffixed_path(source_outdir)
    print(f"Copying existing results to: {target_outdir}")
    shutil.copytree(source_outdir, target_outdir)

    has_full_transition = (target_outdir / "full" / "labels_trajectory.csv").exists()
    full_dir = target_outdir / "full" if has_full_transition else target_outdir
    transition_dir = target_outdir / "transition"

    full_plot_X_raw = replot_existing_job(
        job_name="full",
        job_dir=full_dir,
        source_df=source_df,
        plot_values=plot_values,
        plot_cvs=plot_cvs,
        full_plot_X_raw=None,
    )

    if transition_dir.exists() and (transition_dir / "labels_trajectory.csv").exists():
        replot_existing_job(
            job_name="transition",
            job_dir=transition_dir,
            source_df=source_df,
            plot_values=plot_values,
            plot_cvs=plot_cvs,
            full_plot_X_raw=full_plot_X_raw,
        )

    root_summary_path = target_outdir / "summary.json"
    if root_summary_path.exists():
        with open(root_summary_path) as f:
            root_summary = json.load(f)
    else:
        root_summary = {}
    root_summary["outdir"] = str(target_outdir)
    root_summary["source_outdir"] = str(source_outdir)
    root_summary["plot_cvs"] = plot_cvs
    root_summary["cv1"] = plot_cvs[0]
    root_summary["cv2"] = plot_cvs[1]
    if "jobs" in root_summary:
        for name, job_summary in root_summary["jobs"].items():
            job_summary["summary"] = str(target_outdir / name / "summary.json")
    with open(root_summary_path, "w") as f:
        json.dump(root_summary, f, indent=2)

    print(f"Replotted existing results with plot_cvs={plot_cvs}")
    print(f"Outputs written to: {target_outdir}")
    return target_outdir


def run_analysis_job(
    *,
    job_name,
    job_outdir,
    args,
    universe,
    df,
    cv_values,
    cvs,
    plot_cvs,
    plot_X_raw,
    full_plot_X_raw,
    frame_indices,
    clustering_mask,
    X_raw,
    full_X_raw,
    valid_frames,
    valid_csv_rows,
    n_dcd_frames,
    n_finite_cv_rows,
    transition_metadata=None,
    alignment=None,
    stride=None,
):
    job_outdir.mkdir(parents=True, exist_ok=True)
    config_snapshot = copy_config_snapshot(args.config, job_outdir)

    job_args = copy.copy(args)
    job_args.stride = args.stride if stride is None else stride
    transition_overrides = {}
    if job_name == "transition":
        transition_overrides = _flatten_transition_clustering(
            getattr(args, "transition_clustering", {})
        )
        if getattr(args, "only_method", None) is not None:
            transition_overrides.pop("method", None)
        for key, value in transition_overrides.items():
            setattr(job_args, key, value)
        if transition_overrides:
            formatted = ", ".join(
                f"{key}={value}" for key, value in sorted(transition_overrides.items())
            )
            print(f"Transition clustering overrides: {formatted}")

    if len(X_raw) < 2:
        raise ValueError(f"{job_name}: only {len(X_raw)} valid CV samples are available.")

    X_cluster, scaler = prepare_clustering_data(X_raw, no_scale=job_args.no_scale)

    print(f"Running {job_args.method} clustering for {job_name} analysis")
    result = run_clustering(X_cluster, job_args, job_outdir)

    plot_path = job_outdir / f"clusters_{result.method}.pdf"
    plot_clusters(
        plot_X_raw=plot_X_raw,
        labels=result.labels,
        representative_indices=result.representative_indices,
        representative_name=result.representative_name,
        plot_cvs=plot_cvs,
        method=result.method,
        outpath=plot_path,
        background_X_raw=full_plot_X_raw,
        layout_config=vars(job_args),
    )

    print(f"Saving label trajectory for {job_name} analysis")
    save_labels(
        outdir=job_outdir,
        df=df,
        cvs=list(dict.fromkeys([*cvs, *plot_cvs])),
        frame_indices=frame_indices,
        finite_mask=clustering_mask,
        valid_csv_rows=valid_csv_rows,
        valid_frames=valid_frames,
        result=result,
        n_dcd_frames=n_dcd_frames,
        save_labels_trajectory=job_args.save_labels_trajectory,
    )
    cluster_positions_path = save_cluster_positions(
        outdir=job_outdir,
        valid_frames=valid_frames,
        labels=result.labels,
        representative_indices=result.representative_indices,
        representative_name=result.representative_name,
        X_raw=X_raw,
        cvs=cvs,
    )

    print(f"Extracting {result.representative_name} PDB structures for {job_name} analysis")
    representatives_df = extract_representative_pdbs(
        universe=universe,
        outdir=job_outdir,
        valid_frames=valid_frames,
        labels=result.labels,
        representative_indices=result.representative_indices,
        representative_name=result.representative_name,
        X_raw=X_raw,
        cvs=cvs,
        alignment=alignment,
    )

    print(f"Extracting random cluster DCDs for {job_name} analysis")
    extract_random_cluster_dcds(
        universe=universe,
        outdir=job_outdir,
        valid_frames=valid_frames,
        labels=result.labels,
        n_random=job_args.n_random,
        seed=job_args.seed,
        include_noise=job_args.include_noise,
        alignment=alignment,
    )

    unique_labels = np.unique(result.labels)
    cluster_labels = unique_labels[unique_labels != NOISE_LABEL]
    summary = {
        "analysis": job_name,
        "method": result.method,
        "dcd": args.dcd,
        "psf": args.psf,
        "csv_gz": args.csv_gz,
        "cvs": cvs,
        "plot_cvs": plot_cvs,
        "cv1": plot_cvs[0],
        "cv2": plot_cvs[1],
        "n_dcd_frames": int(n_dcd_frames),
        "n_csv_rows": int(len(df)),
        "n_valid_cv_rows": int(n_finite_cv_rows),
        "n_clustered_rows": int(len(X_raw)),
        "transition_state_filter": transition_metadata,
        "n_clusters": int(len(cluster_labels)),
        "n_noise": int(np.sum(result.labels == NOISE_LABEL)),
        "seed": int(job_args.seed),
        "n_random_per_cluster": int(job_args.n_random),
        "scaled": scaler is not None,
        "alignment": (
            {
                "reference": alignment["reference_path"],
                "select": alignment["select"],
            }
            if alignment is not None
            else None
        ),
        "stride": int(job_args.stride),
        "transition_clustering_overrides": transition_overrides if job_name == "transition" else None,
        "diagnostics": result.diagnostics,
        "outputs": {
            "cluster_plot": str(plot_path),
            "config": str(config_snapshot) if config_snapshot else None,
            "labels_trajectory": (
                str(job_outdir / "labels_trajectory.csv")
                if job_args.save_labels_trajectory
                else None
            ),
            "labels_by_frame": str(job_outdir / "labels_by_frame.csv"),
            "cluster_positions": str(cluster_positions_path),
            "representatives": str(job_outdir / f"{result.representative_name}s.csv"),
            "random_samples": str(job_outdir / "random_samples.csv"),
        },
    }

    with open(job_outdir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"{job_name}: clusters = {len(cluster_labels)}")
    if np.any(result.labels == NOISE_LABEL):
        print(f"{job_name}: noise frames = {int(np.sum(result.labels == NOISE_LABEL))}")
    print(f"{job_name}: {result.representative_name} structures = {len(representatives_df)}")
    print(f"{job_name}: outputs written to {job_outdir}")

    return summary


def main():
    args = parse_args()
    outdir = Path(args.outdir)
    root_config_snapshot = None
    if not args.replot_existing:
        outdir.mkdir(parents=True, exist_ok=True)
        root_config_snapshot = copy_config_snapshot(args.config, outdir)

    set_plot_style(vars(args))

    if args.replot_existing:
        print("Loading CV data")
        source_df = pd.read_csv(args.csv_gz)
        plot_cvs = resolve_plot_cvs(args, source_df)
        plot_values = source_df[plot_cvs].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        target_outdir = replot_existing_results(args, source_df, plot_cvs, plot_values)
        maybe_run_mfpt_analysis(args.config, root_outdir=target_outdir, plot_cvs=plot_cvs)
        print("Done.")
        return

    print("Loading trajectory")
    try:
        import MDAnalysis as mda
    except ImportError as exc:
        raise ImportError(
            "Missing dependency: MDAnalysis\n"
            "Install MDAnalysis in the environment used to run trajectory extraction."
        ) from exc

    universe = mda.Universe(args.psf, args.dcd)
    n_dcd_frames = len(universe.trajectory)
    print(f"DCD frames: {n_dcd_frames}")
    alignment = load_alignment(args, mda)

    print("Loading CV data")
    source_df = pd.read_csv(args.csv_gz)
    cvs, plot_cvs = resolve_analysis_cvs(args, source_df)
    plot_values = source_df[plot_cvs].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    (
        df,
        cv_values,
        frame_indices,
        finite_mask,
        X_raw,
        valid_frames,
        valid_csv_rows,
    ) = load_cv_data(
        csv_gz=args.csv_gz,
        cvs=cvs,
        frame_column=args.frame_column,
        df=source_df,
    )
    plot_X_raw = plot_values[valid_csv_rows]

    validate_frame_alignment(args, df, valid_frames, n_dcd_frames)

    analysis_mode = resolve_analysis_mode(args)
    if analysis_mode in {"transition", "both"} and args.transition_model_fn is None:
        raise ValueError("--analysis transition/both requires --transition-model-fn.")

    n_finite_cv_rows = int(len(X_raw))

    summaries = {}
    multi_job = analysis_mode == "both"

    if analysis_mode in {"full", "both"}:
        full_outdir = outdir / "full" if multi_job else outdir
        summaries["full"] = run_analysis_job(
            job_name="full",
            job_outdir=full_outdir,
            args=args,
            universe=universe,
            df=df,
            cv_values=cv_values,
            cvs=cvs,
            plot_cvs=plot_cvs,
            plot_X_raw=plot_X_raw,
            full_plot_X_raw=plot_X_raw,
            frame_indices=frame_indices,
            clustering_mask=finite_mask,
            X_raw=X_raw,
            full_X_raw=X_raw,
            valid_frames=valid_frames,
            valid_csv_rows=valid_csv_rows,
            n_dcd_frames=n_dcd_frames,
            n_finite_cv_rows=n_finite_cv_rows,
            transition_metadata=None,
            alignment=alignment,
            stride=args.stride,
        )

    if analysis_mode in {"transition", "both"}:
        transition_outdir = outdir / "transition" if multi_job else outdir
        transition_outdir.mkdir(parents=True, exist_ok=True)
        transition_stride = args.transition_stride if args.transition_stride is not None else args.stride
        (
            transition_X_raw,
            transition_valid_frames,
            transition_valid_csv_rows,
            transition_mask,
            transition_metadata,
        ) = apply_transition_state_filter(
            args=args,
            outdir=transition_outdir,
            df=df,
            cv_values=cv_values,
            clustering_cvs=cvs,
            frame_indices=frame_indices,
            finite_mask=finite_mask,
            X_raw=X_raw,
            valid_frames=valid_frames,
            valid_csv_rows=valid_csv_rows,
        )
        summaries["transition"] = run_analysis_job(
            job_name="transition",
            job_outdir=transition_outdir,
            args=args,
            universe=universe,
            df=df,
            cv_values=cv_values,
            cvs=cvs,
            plot_cvs=plot_cvs,
            plot_X_raw=plot_values[transition_valid_csv_rows],
            full_plot_X_raw=plot_X_raw,
            frame_indices=frame_indices,
            clustering_mask=transition_mask,
            X_raw=transition_X_raw,
            full_X_raw=X_raw,
            valid_frames=transition_valid_frames,
            valid_csv_rows=transition_valid_csv_rows,
            n_dcd_frames=n_dcd_frames,
            n_finite_cv_rows=n_finite_cv_rows,
            transition_metadata=transition_metadata,
            alignment=alignment,
            stride=transition_stride,
        )

    if multi_job:
        combined_summary = {
            "analysis": analysis_mode,
            "method": args.method,
            "outdir": str(outdir),
            "config": str(root_config_snapshot) if root_config_snapshot else None,
            "cvs": cvs,
            "plot_cvs": plot_cvs,
            "stride": int(args.stride),
            "transition_stride": int(args.transition_stride if args.transition_stride is not None else args.stride),
            "jobs": {
                name: {
                    "summary": str((outdir / name / "summary.json")),
                    "n_clustered_rows": summary["n_clustered_rows"],
                    "n_clusters": summary["n_clusters"],
                    "n_noise": summary["n_noise"],
                }
                for name, summary in summaries.items()
            },
        }
        with open(outdir / "summary.json", "w") as f:
            json.dump(combined_summary, f, indent=2)

    print("Done.")
    print(f"Analysis: {analysis_mode}")
    print(f"Method: {args.method}")
    print(f"Outputs written to: {outdir}")
    maybe_run_mfpt_analysis(args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
