"""Select converging CV clusters that distinguish labeled basins."""

from __future__ import annotations

import argparse
import shutil
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from cvdiscovery.plotting import get_cv_label, plot_fontsize, publication_subplots, save_figure, set_plot_style


CONFIG: dict[str, Any] = {
    "convergence": {
        "path": None,
        "cluster_column": "cluster_index",
        "rank_column": "rank",
        "source_type_filter": "cluster",
        "converged_only": True,
    },
    "cvs": {
        "path_template": None,
        "column": "selected_cv",
        "angle_pairs": True,
    },
    "data": {
        "path": None,
        "labels_path": None,
        "basin_column": "basin",
        "basin_map": None,
        "frame_column": "frame",
        "label_frame_column": "frame",
    },
    "distinction": {
        "required_basins": ["A", "B"],
        "criterion": "bbox_nonoverlap",
        "margin": 0.0,
        "min_count_per_basin": 1,
        "min_balanced_accuracy": 0.98,
        "cross_validation_folds": 5,
        "svm_c": 1.0,
        "random_state": 0,
    },
    "plot": {
        "enabled": True,
        "format": "pdf",
        "max_points_per_basin": 5000,
        "random_state": 0,
        "figsize": [3.2, 2.8],
        "font_path": None,
    },
    "output": {
        "dir": "./output/basin_selection",
        "prefix": "basin_selection",
        "fail_on_not_distinguished": False,
    },
}


def _deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_update(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path | None) -> dict[str, Any]:
    cfg = CONFIG
    if path is not None:
        with open(path) as fh:
            loaded = yaml.safe_load(fh) or {}
        cfg = _deep_update(cfg, loaded)
    return cfg


def _require_path(path: str | None, name: str) -> str:
    if not path:
        raise ValueError(f"{name} is required.")
    return path


def _as_bool_series(values: pd.Series) -> pd.Series:
    if values.dtype == bool:
        return values
    return values.astype(str).str.lower().isin({"1", "true", "yes", "y"})


def _cluster_token(value: Any) -> str:
    if pd.isna(value):
        raise ValueError("Missing cluster index in convergence ranking.")
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.notna(numeric) and float(numeric).is_integer():
        return str(int(numeric))
    return str(value)


def _load_ranked_clusters(cfg: dict[str, Any]) -> pd.DataFrame:
    conv_cfg = cfg["convergence"]
    path = _require_path(conv_cfg.get("path"), "convergence.path")
    ranking = pd.read_csv(path)

    source_type_filter = conv_cfg.get("source_type_filter")
    if source_type_filter and "source_type" in ranking.columns:
        ranking = ranking[ranking["source_type"] == source_type_filter]

    if conv_cfg.get("converged_only", True) and "converged" in ranking.columns:
        ranking = ranking[_as_bool_series(ranking["converged"])]

    cluster_col = conv_cfg.get("cluster_column", "cluster_index")
    rank_col = conv_cfg.get("rank_column", "rank")
    missing = [col for col in (cluster_col, rank_col) if col not in ranking.columns]
    if missing:
        raise ValueError(f"Convergence ranking is missing column(s): {', '.join(missing)}")

    ranking = ranking.copy()
    ranking["_cluster_token"] = ranking[cluster_col].map(_cluster_token)
    ranking["_rank_numeric"] = pd.to_numeric(ranking[rank_col], errors="coerce")
    ranking = ranking.dropna(subset=["_rank_numeric"])
    ranking = ranking.sort_values(["_rank_numeric"], kind="mergesort").reset_index(drop=True)

    if ranking.empty:
        raise ValueError("No ranked converged clusters were found.")
    return ranking


def _load_cluster_cvs(cluster_token: str, cfg: dict[str, Any]) -> list[str]:
    cvs_cfg = cfg["cvs"]
    template = _require_path(cvs_cfg.get("path_template"), "cvs.path_template")
    path = template.format(i=cluster_token, cluster_index=cluster_token)
    column = cvs_cfg.get("column", "selected_cv")
    cvs = pd.read_csv(path)
    if column not in cvs.columns:
        raise ValueError(f"{path} is missing CV column '{column}'.")
    return [str(cv) for cv in cvs[column].dropna().tolist()]


def _load_labeled_data(cfg: dict[str, Any]) -> pd.DataFrame:
    data_cfg = cfg["data"]
    path = _require_path(data_cfg.get("path"), "data.path")
    basin_col = data_cfg.get("basin_column", "basin")
    labels_path = data_cfg.get("labels_path")

    data = pd.read_csv(path)
    if labels_path:
        frame_col = data_cfg.get("frame_column", "frame")
        label_frame_col = data_cfg.get("label_frame_column", frame_col)
        labels = pd.read_csv(labels_path)
        if basin_col not in labels.columns:
            raise ValueError(f"{labels_path} is missing basin column '{basin_col}'.")
        if frame_col not in data.columns:
            data = data.copy()
            data[frame_col] = np.arange(len(data))
        if label_frame_col not in labels.columns:
            raise ValueError(f"{labels_path} is missing frame column '{label_frame_col}'.")
        labels = labels[[label_frame_col, basin_col]].dropna().drop_duplicates(label_frame_col)
        data = data.merge(labels, left_on=frame_col, right_on=label_frame_col, how="inner")
        if label_frame_col != frame_col and label_frame_col in data.columns:
            data = data.drop(columns=[label_frame_col])
    elif basin_col not in data.columns:
        raise ValueError(
            f"{path} is missing basin column '{basin_col}'. Provide data.labels_path "
            "to join basin labels from a separate CSV."
        )

    if data.empty:
        raise ValueError("No labeled rows were available after loading/merging basin labels.")
    return _apply_basin_map(data, cfg)


def _map_key(value: Any) -> str:
    if pd.isna(value):
        return ""
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.notna(numeric) and float(numeric).is_integer():
        return str(int(numeric))
    return str(value)


def _apply_basin_map(data: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    data_cfg = cfg["data"]
    basin_map = data_cfg.get("basin_map")
    if not basin_map:
        return data

    basin_col = data_cfg.get("basin_column", "basin")
    normalized = {_map_key(key): value for key, value in basin_map.items()}
    mapped = data.copy()
    mapped[basin_col] = mapped[basin_col].map(lambda value: normalized.get(_map_key(value), value))
    return mapped


def _angle_feature_name(base: str, existing: set[str]) -> str:
    name = f"{base}_angle"
    if name not in existing:
        existing.add(name)
        return name

    suffix = 2
    while f"{name}_{suffix}" in existing:
        suffix += 1
    unique = f"{name}_{suffix}"
    existing.add(unique)
    return unique


def _project_detection_cvs(
    data: pd.DataFrame,
    raw_cvs: list[str],
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, list[str]]:
    if not cfg.get("cvs", {}).get("angle_pairs", True):
        return data[raw_cvs].copy(), list(raw_cvs)

    raw_set = set(raw_cvs)
    consumed: set[str] = set()
    used_names: set[str] = set()
    features: dict[str, pd.Series] = {}
    detection_cvs: list[str] = []

    for cv in raw_cvs:
        if cv in consumed:
            continue

        if cv.endswith("_sin"):
            base = cv[: -len("_sin")]
            sin_col = cv
            cos_col = f"{base}_cos"
        elif cv.endswith("_cos"):
            base = cv[: -len("_cos")]
            sin_col = f"{base}_sin"
            cos_col = cv
        else:
            base = ""
            sin_col = ""
            cos_col = ""

        if sin_col and cos_col in raw_set:
            angle_name = _angle_feature_name(base, used_names)
            features[angle_name] = np.arctan2(
                data[sin_col].to_numpy(dtype=float),
                data[cos_col].to_numpy(dtype=float),
            )
            detection_cvs.append(angle_name)
            consumed.update({sin_col, cos_col})
            continue

        name = cv
        if name in used_names:
            name = _angle_feature_name(cv, used_names)
        else:
            used_names.add(name)
        features[name] = data[cv]
        detection_cvs.append(name)
        consumed.add(cv)

    return pd.DataFrame(features, index=data.index), detection_cvs


def _selected_projection(
    data: pd.DataFrame,
    raw_cvs: list[str],
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, list[str]]:
    basin_col = cfg["data"].get("basin_column", "basin")
    required = cfg["distinction"].get("required_basins", ["A", "B"])
    missing = [cv for cv in raw_cvs if cv not in data.columns]
    if missing:
        raise ValueError(f"Labeled dataset is missing selected CV column(s): {', '.join(missing)}")

    projected_cvs, detection_cvs = _project_detection_cvs(data, raw_cvs, cfg)
    projection = projected_cvs.copy()
    projection[basin_col] = data[basin_col]
    projection = projection[projection[basin_col].isin(required)]
    projection = projection.dropna(subset=detection_cvs + [basin_col])
    if projection.empty:
        raise ValueError("No rows remain after filtering to required basins and selected CVs.")
    return projection, detection_cvs


def _basin_counts(projection: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, int]:
    basin_col = cfg["data"].get("basin_column", "basin")
    counts = projection[basin_col].value_counts().to_dict()
    return {str(key): int(value) for key, value in counts.items()}


def _bbox_pair_metrics(
    projection: pd.DataFrame,
    cvs: list[str],
    basin_a: str,
    basin_b: str,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    basin_col = cfg["data"].get("basin_column", "basin")
    margin = float(cfg["distinction"].get("margin", 0.0))

    a = projection[projection[basin_col] == basin_a]
    b = projection[projection[basin_col] == basin_b]
    min_count = int(cfg["distinction"].get("min_count_per_basin", 1))
    enough = len(a) >= min_count and len(b) >= min_count

    separating: list[str] = []
    gaps: list[float] = []
    if enough:
        for cv in cvs:
            a_min, a_max = float(a[cv].min()), float(a[cv].max())
            b_min, b_max = float(b[cv].min()), float(b[cv].max())
            gap = max(b_min - a_max, a_min - b_max)
            if gap > margin:
                separating.append(cv)
                gaps.append(gap)

    distinguished = enough and bool(separating)
    return {
        "basin_a": basin_a,
        "basin_b": basin_b,
        "n_a": int(len(a)),
        "n_b": int(len(b)),
        "distinguished": distinguished,
        "overlap": not distinguished,
        "separating_features": ";".join(separating),
        "n_separating_features": len(separating),
        "max_separation_gap": max(gaps) if gaps else 0.0,
        "score": max(gaps) if gaps else 0.0,
    }


def _linear_svm_pair_metrics(
    projection: pd.DataFrame,
    cvs: list[str],
    basin_a: str,
    basin_b: str,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    basin_col = cfg["data"].get("basin_column", "basin")
    distinction_cfg = cfg["distinction"]
    min_count = int(distinction_cfg.get("min_count_per_basin", 1))
    min_balanced_accuracy = float(distinction_cfg.get("min_balanced_accuracy", 0.98))
    requested_folds = int(distinction_cfg.get("cross_validation_folds", 5))
    random_state = int(distinction_cfg.get("random_state", 0))
    svm_c = float(distinction_cfg.get("svm_c", 1.0))

    pair = projection[projection[basin_col].isin([basin_a, basin_b])].copy()
    a = pair[pair[basin_col] == basin_a]
    b = pair[pair[basin_col] == basin_b]
    enough = len(a) >= min_count and len(b) >= min_count

    result: dict[str, Any] = {
        "basin_a": basin_a,
        "basin_b": basin_b,
        "n_a": int(len(a)),
        "n_b": int(len(b)),
        "distinguished": False,
        "overlap": True,
        "min_balanced_accuracy": min_balanced_accuracy,
        "validation_score": 0.0,
        "training_score": 0.0,
        "cross_validation_folds": 0,
        "svm_coefficients": "",
        "svm_intercept": 0.0,
        "score": 0.0,
    }
    if not enough or not cvs:
        return result

    X = pair[cvs].to_numpy(dtype=float)
    y = (pair[basin_col].astype(str) == str(basin_b)).astype(int).to_numpy()
    class_counts = np.bincount(y, minlength=2)
    max_folds = int(class_counts.min())
    if requested_folds > 1 and max_folds < 2:
        return result

    model = make_pipeline(
        StandardScaler(),
        LinearSVC(C=svm_c, class_weight="balanced", dual="auto", max_iter=10000, random_state=random_state),
    )

    if requested_folds > 1:
        n_splits = min(requested_folds, max_folds)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        scores = cross_val_score(model, X, y, cv=cv, scoring="balanced_accuracy")
        validation_score = float(np.mean(scores))
        result["cross_validation_folds"] = int(n_splits)
    else:
        validation_score = 0.0

    model.fit(X, y)
    y_pred = model.predict(X)
    training_score = float(balanced_accuracy_score(y, y_pred))
    scaler = model.named_steps["standardscaler"]
    classifier = model.named_steps["linearsvc"]
    coefficients = classifier.coef_[0] / scaler.scale_
    intercept = float(classifier.intercept_[0] - np.dot(classifier.coef_[0], scaler.mean_ / scaler.scale_))

    if requested_folds <= 1:
        validation_score = training_score

    distinguished = validation_score >= min_balanced_accuracy
    result.update(
        {
            "distinguished": bool(distinguished),
            "overlap": not bool(distinguished),
            "validation_score": validation_score,
            "training_score": training_score,
            "cross_validation_folds": int(result["cross_validation_folds"]),
            "svm_coefficients": ";".join(f"{cv}:{coef:.8g}" for cv, coef in zip(cvs, coefficients)),
            "svm_intercept": intercept,
            "score": validation_score,
        }
    )
    return result


def evaluate_distinction(
    projection: pd.DataFrame,
    cvs: list[str],
    cfg: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    criterion = str(cfg["distinction"].get("criterion", "bbox_nonoverlap"))

    required = [str(basin) for basin in cfg["distinction"].get("required_basins", ["A", "B"])]
    if len(required) < 2:
        raise ValueError("distinction.required_basins must contain at least two basins.")

    if criterion == "bbox_nonoverlap":
        pair_rows = [
            _bbox_pair_metrics(projection, cvs, basin_a, basin_b, cfg)
            for basin_a, basin_b in combinations(required, 2)
        ]
    elif criterion == "linear_svm":
        pair_rows = [
            _linear_svm_pair_metrics(projection, cvs, basin_a, basin_b, cfg)
            for basin_a, basin_b in combinations(required, 2)
        ]
    else:
        raise ValueError(
            "Unsupported distinction.criterion. Expected 'bbox_nonoverlap' or 'linear_svm'."
        )

    counts = _basin_counts(projection, cfg)
    distinguished = all(row["distinguished"] for row in pair_rows)
    if criterion == "bbox_nonoverlap":
        score = max((row.get("max_separation_gap", 0.0) for row in pair_rows), default=0.0)
    else:
        score = min((row.get("validation_score", 0.0) for row in pair_rows), default=0.0)
    metrics = {
        "criterion": criterion,
        "distinguished": distinguished,
        "overlap": not distinguished,
        "separation_score": score,
        "basin_counts": counts,
    }
    return metrics, pair_rows


def _pca_2d(values: np.ndarray) -> tuple[np.ndarray, str, str]:
    centered = values - np.nanmean(values, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    projected = centered @ vt[:2].T
    return projected, "PC1", "PC2"


def _plot_projection(
    projection: pd.DataFrame,
    cvs: list[str],
    selected_clusters: list[str],
    step: int,
    metrics: dict[str, Any],
    cfg: dict[str, Any],
) -> str | None:
    plot_cfg = cfg.get("plot", {})
    if not plot_cfg.get("enabled", True):
        return None

    output_cfg = cfg["output"]
    out_dir = Path(output_cfg.get("dir", "./output/basin_selection"))
    out_dir.mkdir(parents=True, exist_ok=True)
    fmt = plot_cfg.get("format", "pdf")
    prefix = output_cfg.get("prefix", "basin_selection")
    path = out_dir / f"{prefix}_projection_step_{step:02d}.{fmt}"

    style_cfg = dict(cfg)
    style_cfg.update(plot_cfg)
    set_plot_style(style_cfg)
    basin_col = cfg["data"].get("basin_column", "basin")
    max_points = int(plot_cfg.get("max_points_per_basin", 5000))
    random_state = int(plot_cfg.get("random_state", 0))
    sampled = (
        projection.groupby(basin_col, group_keys=False)
        .apply(lambda group: group.sample(min(len(group), max_points), random_state=random_state))
        .reset_index(drop=True)
    )

    figsize = plot_cfg.get("figsize", [3.2, 2.8])
    fig, ax = publication_subplots(style_cfg, figsize=figsize, axes_aspect=float(figsize[0]) / float(figsize[1]))
    basins = [str(basin) for basin in cfg["distinction"].get("required_basins", ["A", "B"])]
    colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0", "C1", "C2"])

    if len(cvs) == 1:
        cv = cvs[0]
        for index, basin in enumerate(basins):
            group = sampled[sampled[basin_col] == basin]
            jitter = np.full(len(group), index, dtype=float)
            ax.scatter(group[cv], jitter, s=18, alpha=0.75, label=basin, color=colors[index % len(colors)])
        ax.set_xlabel(get_cv_label(cv, style_cfg))
        ax.set_yticks(range(len(basins)), basins)
        ax.set_ylabel("Basin")
    else:
        values = sampled[cvs].to_numpy(dtype=float)
        if len(cvs) == 2:
            xy = values
            xlabel, ylabel = get_cv_label(cvs[0], style_cfg), get_cv_label(cvs[1], style_cfg)
        else:
            xy, xlabel, ylabel = _pca_2d(values)

        for index, basin in enumerate(basins):
            mask = sampled[basin_col].astype(str) == basin
            ax.scatter(
                xy[mask, 0],
                xy[mask, 1],
                s=18,
                alpha=0.75,
                label=basin,
                color=colors[index % len(colors)],
            )
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

    status = "distinguished" if metrics["distinguished"] else "overlap"
    ax.set_title(f"Step {step}: {status}")
    ax.legend(framealpha=1.0, fancybox=False, edgecolor="w", title="Basin")
    ax.text(
        0.02,
        0.98,
        f"clusters: {', '.join(selected_clusters)}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=plot_fontsize(style_cfg, "cluster_label_fontsize", max(7, plt.rcParams["font.size"] - 3)),
    )
    save_figure(fig, path, cfg)
    plt.close(fig)
    return str(path)


def select_basin_clusters(cfg: dict[str, Any]) -> dict[str, Any]:
    ranking = _load_ranked_clusters(cfg)
    data = _load_labeled_data(cfg)

    selected_clusters: list[str] = []
    selected_cvs: list[str] = []
    summary_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []

    final_step: dict[str, Any] | None = None
    for step, (_, row) in enumerate(ranking.iterrows(), start=1):
        row_dict = row.to_dict()
        cluster = row_dict["_cluster_token"]
        selected_clusters.append(cluster)
        for cv in _load_cluster_cvs(cluster, cfg):
            if cv not in selected_cvs:
                selected_cvs.append(cv)

        projection, detection_cvs = _selected_projection(data, selected_cvs, cfg)
        metrics, current_pair_rows = evaluate_distinction(projection, detection_cvs, cfg)
        plot_path = _plot_projection(projection, detection_cvs, selected_clusters, step, metrics, cfg)

        counts = metrics["basin_counts"]
        step_summary = {
            "step": step,
            "added_cluster_index": cluster,
            "added_rank": row_dict.get("_rank_numeric"),
            "added_label": row_dict.get("label"),
            "selected_cluster_indices": ";".join(selected_clusters),
            "n_selected_clusters": len(selected_clusters),
            "selected_cvs": ";".join(selected_cvs),
            "n_selected_cvs": len(selected_cvs),
            "detection_cvs": ";".join(detection_cvs),
            "n_detection_cvs": len(detection_cvs),
            "criterion": metrics["criterion"],
            "distinguished": metrics["distinguished"],
            "overlap": metrics["overlap"],
            "separation_score": metrics["separation_score"],
            "basin_counts": yaml.safe_dump(counts, default_flow_style=True).strip(),
            "plot_path": plot_path,
        }
        summary_rows.append(step_summary)
        for pair_row in current_pair_rows:
            pair_rows.append({"step": step, **pair_row})

        if metrics["distinguished"]:
            final_step = step_summary
            break

    if final_step is None and summary_rows:
        final_step = summary_rows[-1]

    return {
        "summary": pd.DataFrame(summary_rows),
        "pairs": pd.DataFrame(pair_rows),
        "final": final_step,
    }


def save_outputs(result: dict[str, Any], cfg: dict[str, Any]) -> dict[str, str]:
    output_cfg = cfg["output"]
    out_dir = Path(output_cfg.get("dir", "./output/basin_selection"))
    prefix = output_cfg.get("prefix", "basin_selection")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / f"{prefix}_selection.csv"
    pairs_path = out_dir / f"{prefix}_pairs.csv"
    yaml_path = out_dir / f"{prefix}_selected.yaml"

    result["summary"].to_csv(summary_path, index=False)
    result["pairs"].to_csv(pairs_path, index=False)
    with open(yaml_path, "w") as fh:
        yaml.safe_dump(result["final"] or {}, fh, sort_keys=False)

    paths = {
        "summary": str(summary_path),
        "pairs": str(pairs_path),
        "selected": str(yaml_path),
    }
    final_plot = (result["final"] or {}).get("plot_path")
    if final_plot:
        suffix = Path(final_plot).suffix or f".{cfg.get('plot', {}).get('format', 'pdf')}"
        selected_plot_path = out_dir / f"{prefix}_projection_selected{suffix}"
        shutil.copyfile(final_plot, selected_plot_path)
        paths["selected_plot"] = str(selected_plot_path)

    return paths


def run(config_path: str | Path | None) -> dict[str, Any]:
    cfg = load_config(config_path)
    result = select_basin_clusters(cfg)
    paths = save_outputs(result, cfg)
    result["paths"] = paths
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Select the fastest converging CV clusters that separate basin labels."
    )
    parser.add_argument("--config", required=True, help="YAML config for basin selection.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    result = select_basin_clusters(cfg)
    paths = save_outputs(result, cfg)
    final = result["final"] or {}

    print(f"Saved -> {paths['summary']}")
    print(f"Saved -> {paths['pairs']}")
    print(f"Saved -> {paths['selected']}")
    if "selected_plot" in paths:
        print(f"Saved -> {paths['selected_plot']}")
    print(
        "Selected clusters: "
        f"{final.get('selected_cluster_indices', '')} "
        f"(distinguished={final.get('distinguished', False)})"
    )

    if cfg["output"].get("fail_on_not_distinguished", False) and not final.get("distinguished", False):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
