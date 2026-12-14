"""Iterative train/rate runner for generated cluster configs."""

from __future__ import annotations

import argparse
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

from cvdiscovery.inputs.generate import (
    _build_cluster_config,
    _load_clusters,
    _load_features,
    _write_csv,
)

STEP_LOADERS = {
    "train_vcn": ("cvdiscovery.vcn.run", "train_vcn"),
    "rate": ("cvdiscovery.rate.rate", "calc_rate"),
    "projected_rate": ("cvdiscovery.rate.projected", "calc_projected_rate"),
    "separatrix_analysis": ("cvdiscovery.rate.projected", "calc_separatrix_analysis"),
    "separatrix_normal": ("cvdiscovery.rate.separatrix_normal", "calc_separatrix_normal"),
}

TRAJECTORY_STEPS = {"train_vcn", "rate", "projected_rate"}


def _load_step_functions():
    from importlib import import_module

    return {
        step: getattr(import_module(module_name), attr_name)
        for step, (module_name, attr_name) in STEP_LOADERS.items()
    }


def collect_yaml_paths(inputs: list[str]) -> list[Path]:
    """Accept a mix of directories and explicit YAML paths."""
    paths: list[Path] = []
    for raw_input in inputs:
        path = Path(raw_input)
        if path.is_dir():
            paths.extend(sorted(path.glob("cluster_*_config.yaml")))
        elif path.suffix in (".yaml", ".yml") and path.exists():
            paths.append(path)
        else:
            print(f"Warning: skipping '{raw_input}' (not a directory or yaml file).")
    return paths


def load_params(yaml_path: Path, key: str) -> dict[str, Any] | None:
    with open(yaml_path) as fh:
        cfg = yaml.safe_load(fh) or {}
    return _params_for_step(cfg, key)


def _params_for_step(config: dict[str, Any], step: str) -> dict[str, Any] | None:
    if step == "separatrix_analysis":
        return config.get("separatrix_analysis", config.get("projected_rate"))
    return config.get(step)


def _load_yaml(yaml_path: Path) -> dict[str, Any]:
    with open(yaml_path) as fh:
        return yaml.safe_load(fh) or {}


def _unique_preserving_order(groups: list[list[str]]) -> list[str]:
    features: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for feature in group:
            if feature not in seen:
                features.append(feature)
                seen.add(feature)
    return features


def _build_cluster_subsets(
    features: list[str],
    clusters: list[list[str]],
    mode: str,
    *,
    skip_empty: bool,
) -> list[list[str]]:
    subsets: list[list[str]] = []
    for cluster in clusters:
        cluster_set = set(cluster)
        if mode == "extract":
            subset = [feature for feature in features if feature in cluster_set]
        elif mode == "subtract":
            subset = [feature for feature in features if feature not in cluster_set]
        else:
            raise ValueError(f"Unknown mode '{mode}'. Use 'extract' or 'subtract'.")

        if skip_empty and not subset:
            continue
        subsets.append(subset)
    return subsets


def _cluster_csv_path(csv_out_dir: Path, stem: str, mode: str, index: int) -> Path:
    if mode == "extract":
        return csv_out_dir / f"{stem}_only_{index}.csv"
    if mode == "subtract":
        return csv_out_dir / f"{stem}_without_cluster{index}.csv"
    raise ValueError(f"Unknown mode '{mode}'. Use 'extract' or 'subtract'.")


def _load_generation_inputs(base_config: dict[str, Any]) -> tuple[list[str], list[list[str]]]:
    gen = base_config.get("generate", {})
    clusters_path_raw = gen.get("clusters_path")
    clusters_path = Path(clusters_path_raw) if clusters_path_raw else None
    csv_path_raw = gen.get("csv_path")

    if csv_path_raw:
        features = _load_features(Path(csv_path_raw))
        clusters = _load_clusters(clusters_path, features)
        return features, clusters

    if clusters_path is None:
        raise ValueError("generate.csv_path or generate.clusters_path must be provided.")

    clusters = _load_clusters(clusters_path, [])
    features = _unique_preserving_order(clusters)
    return features, clusters


def _build_generated_cluster_configs(
    base_config: dict[str, Any],
    mode: str = "extract",
    *,
    write_csvs: bool = True,
) -> list[dict[str, Any]]:
    gen = base_config.get("generate", {})
    csv_out_dir = Path(gen.get("csv_out_dir", "./inputs/"))
    stem = gen.get("stem", "cvs")
    skip_empty = bool(gen.get("skip_empty", False))

    features, clusters = _load_generation_inputs(base_config)
    subsets = _build_cluster_subsets(features, clusters, mode, skip_empty=skip_empty)

    if write_csvs:
        csv_out_dir.mkdir(parents=True, exist_ok=True)

    configs: list[dict[str, Any]] = []
    for index, subset in enumerate(subsets, start=1):
        csv_path = _cluster_csv_path(csv_out_dir, stem, mode, index)
        if write_csvs:
            _write_csv(subset, csv_path)

        cfg = _build_cluster_config(deepcopy(base_config), index, csv_path)
        cfg.pop("generate", None)
        for step in STEP_LOADERS:
            if step in cfg:
                cfg[step]["cvs"] = str(csv_path) if step == "separatrix_normal" else list(subset)
        configs.append(cfg)

    return configs


def _traj_pattern_for_steps(base_config: dict[str, Any], steps: list[str]) -> str:
    for step in steps:
        step_config = base_config.get(step)
        if step_config and step_config.get("traj_fn_pattern"):
            return step_config["traj_fn_pattern"]
    for step_config in base_config.values():
        if isinstance(step_config, dict) and step_config.get("traj_fn_pattern"):
            return step_config["traj_fn_pattern"]
    raise ValueError("No traj_fn_pattern found in the selected step configs.")


def _load_shared_trajectory(base_config: dict[str, Any], steps: list[str]):
    from cvdiscovery.rate.rate import _load_trajectories

    return _load_trajectories(_traj_pattern_for_steps(base_config, steps))


def run_iterative(
    yaml_paths: list[Path],
    steps: list[str],
    dry_run: bool = False,
) -> None:
    if not yaml_paths:
        print("No config files found. Did you run generate_configs.py first?")
        return

    functions = {} if dry_run else _load_step_functions()
    tqdm.write(f"\n{'DRY RUN - ' if dry_run else ''}Running {steps} over {len(yaml_paths)} config(s).\n")

    total_start = time.time()

    cluster_bar = tqdm(yaml_paths, desc="clusters", unit="cluster")
    for index, yaml_path in enumerate(cluster_bar, start=1):
        cluster_bar.set_postfix_str(yaml_path.name)
        tqdm.write(f"--- [{index}/{len(yaml_paths)}] {yaml_path.name} ---")
        cluster_start = time.time()

        step_bar = tqdm(steps, desc=f"{yaml_path.stem} steps", unit="step", leave=False)
        for step in step_bar:
            step_bar.set_postfix_str(step)
            params = load_params(yaml_path, step)

            if params is None:
                tqdm.write(f"  [{step}] SKIPPED - no '{step}' key in {yaml_path.name}")
                continue

            label = params.get("label", "?")
            tqdm.write(f"  [{step}] label={label}  cvs={params.get('cvs', '?')}")

            if dry_run:
                continue

            step_start = time.time()
            try:
                functions[step](params)
            except Exception as exc:
                tqdm.write(f"  [{step}] ERROR: {exc}")
                raise
            tqdm.write(f"  [{step}] done in {time.time() - step_start:.1f}s")

        tqdm.write(f"  cluster done in {time.time() - cluster_start:.1f}s\n")

    tqdm.write(f"All done in {time.time() - total_start:.1f}s")


def run_generated_iterative(
    base_yaml: Path,
    steps: list[str],
    mode: str = "extract",
    dry_run: bool = False,
) -> None:
    base_config = _load_yaml(base_yaml)
    cluster_configs = _build_generated_cluster_configs(base_config, mode=mode, write_csvs=not dry_run)
    if not cluster_configs:
        print("No cluster configs could be built from the generate block.")
        return

    functions = {} if dry_run else _load_step_functions()
    shared_steps = [step for step in steps if step in TRAJECTORY_STEPS]
    traj = None if dry_run or not shared_steps else _load_shared_trajectory(base_config, shared_steps)
    tqdm.write(
        f"\n{'DRY RUN - ' if dry_run else ''}"
        f"Running {steps} over {len(cluster_configs)} in-memory cluster config(s).\n"
    )

    total_start = time.time()
    cluster_bar = tqdm(cluster_configs, desc="clusters", unit="cluster")
    for index, cfg in enumerate(cluster_bar, start=1):
        label = f"cluster_{index}"
        cluster_bar.set_postfix_str(label)
        tqdm.write(f"--- [{index}/{len(cluster_configs)}] {label} ---")
        cluster_start = time.time()

        step_bar = tqdm(steps, desc=f"{label} steps", unit="step", leave=False)
        for step in step_bar:
            step_bar.set_postfix_str(step)
            params = _params_for_step(cfg, step)
            if params is None:
                tqdm.write(f"  [{step}] SKIPPED - no '{step}' key in {base_yaml.name}")
                continue

            tqdm.write(f"  [{step}] label={params.get('label', '?')}  cvs={params.get('cvs', '?')}")
            if dry_run:
                continue

            step_start = time.time()
            try:
                functions[step](params, traj=traj)
            except Exception as exc:
                tqdm.write(f"  [{step}] ERROR: {exc}")
                raise
            tqdm.write(f"  [{step}] done in {time.time() - step_start:.1f}s")

        tqdm.write(f"  cluster done in {time.time() - cluster_start:.1f}s\n")

    tqdm.write(f"All done in {time.time() - total_start:.1f}s")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run train_vcn then rate iteratively over per-cluster YAML configs."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Config directory or explicit .yaml files.",
    )
    parser.add_argument(
        "--only",
        choices=["train_vcn", "rate", "projected_rate", "separatrix_analysis", "separatrix_normal"],
        default=None,
        help="Run only one step instead of both.",
    )
    parser.add_argument(
        "--approach",
        choices=["auto", "projected", "retrain"],
        default="auto",
        help=(
            "Default step selection when --only is not set. "
            "'auto' prefers projected_rate for base YAMLs that define it."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would run without calling any functions.",
    )
    parser.add_argument(
        "--mode",
        choices=["extract", "subtract"],
        default="extract",
        help="Generation mode when the input is a base YAML with a generate block.",
    )
    return parser


def _resolve_steps(args: argparse.Namespace, base_config: dict[str, Any] | None = None) -> list[str]:
    if args.only:
        return [args.only]
    if args.approach == "projected":
        return ["projected_rate", "separatrix_normal"] if base_config is not None and "separatrix_normal" in base_config else ["projected_rate"]
    if args.approach == "retrain":
        return ["train_vcn", "rate"]
    if base_config is not None and "projected_rate" in base_config:
        return ["projected_rate", "separatrix_normal"] if "separatrix_normal" in base_config else ["projected_rate"]
    return ["train_vcn", "rate"]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if len(args.inputs) == 1:
        base_path = Path(args.inputs[0])
        if base_path.suffix in (".yaml", ".yml") and base_path.exists():
            base_config = _load_yaml(base_path)
        else:
            base_config = None
        if base_config is not None and "generate" in base_config:
            steps = _resolve_steps(args, base_config)
            run_generated_iterative(base_path, steps=steps, mode=args.mode, dry_run=args.dry_run)
            return 0

    steps = _resolve_steps(args)
    yaml_paths = collect_yaml_paths(args.inputs)
    run_iterative(yaml_paths, steps=steps, dry_run=args.dry_run)
    return 0


_collect_yaml_paths = collect_yaml_paths
_load_params = load_params
_run_generated_iterative = run_generated_iterative
