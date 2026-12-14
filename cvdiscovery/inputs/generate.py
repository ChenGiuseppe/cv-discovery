"""Generate per-cluster CV CSVs and YAML configs."""

from __future__ import annotations

import argparse
import re
from copy import deepcopy
from pathlib import Path

import pandas as pd
import yaml


def _load_features(csv_path: Path) -> list[str]:
    return pd.read_csv(csv_path)["selected_cv"].tolist()


def _load_clusters(clusters_path: Path | None, features: list[str]) -> list[list[str]]:
    """Load clusters from a file or group sin/cos feature pairs automatically."""
    if clusters_path is not None and clusters_path.exists():
        with open(clusters_path) as fh:
            return [
                [feat.strip() for feat in line.strip().split(",") if feat.strip()]
                for line in fh
                if line.strip()
            ]

    clusters_dict: dict[str, list[str]] = {}
    standalone: list[list[str]] = []

    for feature in features:
        match = re.match(r"(.+)_(sin|cos)$", feature)
        if match:
            clusters_dict.setdefault(match.group(1), []).append(feature)
        else:
            standalone.append([feature])

    return list(clusters_dict.values()) + standalone


def _write_csv(features: list[str], out_path: Path) -> None:
    pd.DataFrame({"selected_cv": features}).to_csv(out_path, index=False)


def _write_cluster_csvs(
    features: list[str],
    clusters: list[list[str]],
    csv_out_dir: Path,
    stem: str,
    *,
    subtract: bool,
    skip_empty: bool = False,
) -> list[Path]:
    out_paths: list[Path] = []
    for index, cluster in enumerate(clusters, start=1):
        cluster_set = set(cluster)
        if subtract:
            subset = [feature for feature in features if feature not in cluster_set]
            action = "features kept"
        else:
            subset = [feature for feature in features if feature in cluster_set]
            action = "features"

        if skip_empty and not subset:
            print(f"  cluster {index}: 0 {action} -> skipped")
            continue

        output_index = len(out_paths) + 1 if skip_empty else index
        if subtract:
            filename = f"{stem}_without_cluster{output_index}.csv"
        else:
            filename = f"{stem}_only_{output_index}.csv"

        out_path = csv_out_dir / filename
        _write_csv(subset, out_path)
        out_paths.append(out_path)
        print(f"  cluster {index}: {len(subset)} {action} -> {out_path}")

    return out_paths


def _extract_clusters(
    features: list[str],
    clusters: list[list[str]],
    csv_out_dir: Path,
    stem: str,
    skip_empty: bool = False,
) -> list[Path]:
    return _write_cluster_csvs(features, clusters, csv_out_dir, stem, subtract=False, skip_empty=skip_empty)


def _subtract_clusters(
    features: list[str],
    clusters: list[list[str]],
    csv_out_dir: Path,
    stem: str,
    skip_empty: bool = False,
) -> list[Path]:
    return _write_cluster_csvs(features, clusters, csv_out_dir, stem, subtract=True, skip_empty=skip_empty)


def _model_filename(label: str, patience: int) -> str:
    return f"{label}_patience{patience}_best_model.pt"


def _build_cluster_config(
    base_config: dict,
    cluster_index: int,
    csv_path: Path,
) -> dict:
    """Clone the base config and patch the cluster-specific fields."""
    cfg = deepcopy(base_config)
    label = f"cluster_{cluster_index}"

    train_vcn = cfg.setdefault("train_vcn", {})
    train_vcn["label"] = label
    train_vcn["cvs"] = str(csv_path)

    ensemble_training = train_vcn.get("seeds") is not None
    if ensemble_training and "rate" in cfg:
        raise ValueError(
            "Cannot generate an unambiguous rate.model_fn for train_vcn.seeds; "
            "use projected_rate.model_ensemble instead."
        )
    if not ensemble_training:
        rate = cfg.setdefault("rate", {})
        rate["label"] = label
        rate["cvs"] = str(csv_path)

        patience = train_vcn.get("patience", 20)
        out_dir = train_vcn.get("out_dir", "./models/")
        rate["model_fn"] = str(Path(out_dir) / _model_filename(label, patience))

    projected_rate = cfg.get("projected_rate")
    if projected_rate is not None:
        projected_rate["label"] = label
        projected_rate["cvs"] = str(csv_path)

    separatrix_normal = cfg.get("separatrix_normal")
    if separatrix_normal is not None:
        separatrix_normal["label"] = label
        separatrix_normal["cvs"] = str(csv_path)
        if not separatrix_normal.get("projected_values_dir") and projected_rate is not None:
            projected_values_dir = projected_rate.get("output_dir", projected_rate.get("out_dir"))
            if projected_values_dir is not None:
                separatrix_normal["projected_values_dir"] = projected_values_dir

    return cfg


def generate_configs(base_yaml: str | Path, mode: str = "extract") -> list[Path]:
    """Generate one CSV and one YAML config per cluster."""
    base_path = Path(base_yaml)
    with open(base_path) as fh:
        base_config: dict = yaml.safe_load(fh) or {}

    gen = base_config.get("generate", {})

    csv_path = Path(gen.get("csv_path", ""))
    clusters_path_raw = gen.get("clusters_path")
    clusters_path = Path(clusters_path_raw) if clusters_path_raw else None
    csv_out_dir = Path(gen.get("csv_out_dir", "./inputs/"))
    yaml_out_dir = Path(gen.get("yaml_out_dir", "./configs/"))
    stem = gen.get("stem", "cvs")
    skip_empty = bool(gen.get("skip_empty", False))

    csv_out_dir.mkdir(parents=True, exist_ok=True)
    yaml_out_dir.mkdir(parents=True, exist_ok=True)

    features = _load_features(csv_path)
    clusters = _load_clusters(clusters_path, features)

    print(f"Loaded {len(features)} features across {len(clusters)} clusters.")
    print(f"Mode: {mode}")

    if mode == "extract":
        csv_paths = _extract_clusters(features, clusters, csv_out_dir, stem, skip_empty=skip_empty)
    elif mode == "subtract":
        csv_paths = _subtract_clusters(features, clusters, csv_out_dir, stem, skip_empty=skip_empty)
    else:
        raise ValueError(f"Unknown mode '{mode}'. Use 'extract' or 'subtract'.")

    yaml_paths: list[Path] = []
    for index, csv_path in enumerate(csv_paths, start=1):
        cfg = _build_cluster_config(base_config, index, csv_path)
        cfg.pop("generate", None)

        yaml_path = yaml_out_dir / f"cluster_{index}_config.yaml"
        with open(yaml_path, "w") as fh:
            yaml.dump(cfg, fh, default_flow_style=False, sort_keys=False)
        print(f"  -> {yaml_path}")
        yaml_paths.append(yaml_path)

    print(f"\n{len(yaml_paths)} config(s) written to {yaml_out_dir}")
    return yaml_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate per-cluster YAML configs.")
    parser.add_argument("base_yaml", help="Path to the base YAML config file.")
    parser.add_argument(
        "--mode",
        choices=["extract", "subtract"],
        default="extract",
        help="'extract' keeps only each cluster; 'subtract' removes it (default: extract).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    generate_configs(args.base_yaml, mode=args.mode)
    return 0
