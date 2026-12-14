"""Optional transition-state-region analysis for separatrix normals.

The module contains the configuration-space part of the analysis.  The plane
objective remains in :mod:`separatrix_normal`; this module only supplies local
memberships and consumes the reusable plane fitter.
"""

from __future__ import annotations

import copy
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from cvdiscovery.plotting import add_publication_colorbar, get_cv_label, plot_fontsize, plot_linewidth, publication_subplots, save_figure, set_plot_style


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _feature_names(prepared, feature_config) -> list[str]:
    if feature_config is None:
        return list(prepared.cvs)
    if isinstance(feature_config, (str, Path)):
        path = Path(feature_config)
        selector = pd.read_csv(path)
        if "selected_cv" not in selector:
            raise ValueError(f"transition_state_clustering.features selector {path} must contain selected_cv.")
        return selector["selected_cv"].dropna().astype(str).tolist()
    return [str(value) for value in feature_config]


def _prepare_clustering_features(prepared, config: dict[str, Any]) -> dict[str, Any]:
    clustering = config["transition_state_clustering"]
    names = _feature_names(prepared, clustering.get("features"))
    missing = [name for name in names if name not in prepared.values_clean.columns]
    if missing:
        raise ValueError(f"transition_state_clustering.features columns are missing: {missing}")
    raw = prepared.values_clean[names].to_numpy(dtype=float)
    finite = np.all(np.isfinite(raw), axis=1)
    train_finite = finite & prepared.train_mask & (prepared.equilibrium_weight > 0)
    if not np.any(train_finite):
        raise ValueError("transition_state_clustering.features has no finite positive-weight training rows.")
    weights = prepared.equilibrium_weight[train_finite]
    center = np.sum(weights[:, None] * raw[train_finite], axis=0) / np.sum(weights)
    scale = np.sqrt(np.sum(weights[:, None] * (raw[train_finite] - center) ** 2, axis=0) / np.sum(weights))
    epsilon = float(config["standardization"]["scale_epsilon"])
    active = scale > epsilon
    inactive = [name for name, ok in zip(names, active) if not ok]
    if inactive:
        warnings.warn("Inactive clustering features: " + ", ".join(inactive), UserWarning)
    if not np.any(active):
        raise ValueError("All transition_state_clustering.features are inactive after standardization.")
    standardized = (raw - center) / np.where(active, scale, 1.0)
    return {"names": names, "active_names": [name for name, ok in zip(names, active) if ok], "raw": raw, "finite": finite, "center": center, "scale": scale, "active": active, "standardized": standardized[:, active]}


def _select_separatrix_seeds(prepared, feature_data, config: dict[str, Any]) -> dict[str, Any]:
    clustering = config["transition_state_clustering"]
    level = float(config["plane"]["level"])
    q = prepared.q
    kernel = np.exp(-0.5 * ((q - level) / float(clustering["q_sigma"])) ** 2)
    sep_weight = prepared.equilibrium_weight * kernel
    seed_mask = feature_data["finite"] & np.isfinite(q) & (np.abs(q - level) <= float(clustering["q_window"]))
    training = np.flatnonzero(seed_mask & prepared.train_mask)
    training = training[np.argsort(prepared.positions[training], kind="stable")]
    training_subsample = training[::int(clustering["seed_stride"])]
    return {"seed_mask": seed_mask, "training_seed_indices": training, "training_seed_indices_subsampled": training_subsample, "separatrix_kernel": kernel, "separatrix_weight": sep_weight}


def _weighted_ess(weights: np.ndarray) -> float:
    total = float(np.sum(weights))
    return total * total / float(np.sum(weights * weights)) if total > 0 else 0.0


def _fit_dbscan(seed_data: dict[str, Any], feature_data: dict[str, Any], prepared, config: dict[str, Any]) -> dict[str, Any]:
    dbscan_cfg = config["transition_state_clustering"]["dbscan"]
    indices = seed_data["training_seed_indices_subsampled"]
    if len(indices) < int(dbscan_cfg["min_samples"]):
        raise RuntimeError(f"Only {len(indices)} training separatrix seeds remain; DBSCAN requires {dbscan_cfg['min_samples']}.")
    model = DBSCAN(eps=float(dbscan_cfg["eps"]), min_samples=int(dbscan_cfg["min_samples"]), metric=dbscan_cfg["metric"])
    model.fit(feature_data["standardized"][indices])
    raw_labels = model.labels_.astype(int)
    nonnoise = sorted(int(label) for label in np.unique(raw_labels) if label >= 0)
    support_cfg = config["transition_state_clustering"]["support"]
    total_sep = float(np.sum(seed_data["separatrix_weight"][seed_data["seed_mask"] & prepared.train_mask]))
    support_rows = []
    for label in nonnoise:
        sub = indices[raw_labels == label]
        # Assign all unstrided training seeds to a cluster only for reporting;
        # hard assignment below uses core points and the DBSCAN radius.
        core_local = model.core_sample_indices_[raw_labels[model.core_sample_indices_] == label]
        core_indices = indices[core_local]
        if len(core_indices):
            nn = NearestNeighbors(n_neighbors=1, metric=dbscan_cfg["metric"]).fit(feature_data["standardized"][core_indices])
            all_training = seed_data["training_seed_indices"]
            distances = nn.kneighbors(feature_data["standardized"][all_training], return_distance=True)[0][:, 0]
            n_all = int(np.sum(distances <= float(dbscan_cfg["eps"])))
        else:
            n_all = 0
        block_count = int(len(np.unique(prepared.block_id[sub])))
        sep = float(np.sum(seed_data["separatrix_weight"][sub]))
        support_rows.append({"raw_dbscan_label": label, "subsampled_training_seed_count": int(len(sub)), "training_seed_count": n_all, "training_block_count": block_count, "separatrix_weight": sep, "separatrix_weight_fraction": sep / total_sep if total_sep > 0 else 0.0, "separatrix_effective_sample_size": _weighted_ess(seed_data["separatrix_weight"][sub]), "core_indices": core_indices})
    supported = [row for row in support_rows if row["subsampled_training_seed_count"] >= int(support_cfg["min_seed_samples"]) and row["separatrix_effective_sample_size"] >= float(support_cfg["min_seed_effective_samples"]) and row["separatrix_weight_fraction"] >= float(support_cfg["min_seed_weight_fraction"]) and row["training_block_count"] >= int(support_cfg["min_train_blocks"])]
    supported.sort(key=lambda row: (-row["separatrix_weight_fraction"], -row["subsampled_training_seed_count"], row["raw_dbscan_label"]))
    if support_cfg.get("max_clusters") is not None: supported = supported[:int(support_cfg["max_clusters"])]
    return {"model": model, "raw_labels": raw_labels, "support_rows": support_rows, "supported_rows": supported, "seed_indices": indices}


def _nearest_core_memberships(feature_data, prepared, dbscan_data, seed_data, config):
    membership_cfg = config["transition_state_clustering"]["membership"]
    eps = float(config["transition_state_clustering"]["dbscan"]["eps"])
    radius = float(membership_cfg["radius"]) if membership_cfg.get("radius") is not None else eps * float(membership_cfg["radius_multiplier"])
    cutoff = float(membership_cfg["cutoff_multiplier"]) * radius
    n = len(prepared.q); finite = feature_data["finite"]
    distances = np.full((n, len(dbscan_data["supported_rows"])), np.inf)
    unsupported_seed = np.zeros(n, dtype=bool)
    hard = np.full(n, -1, dtype=int)
    for column, row in enumerate(dbscan_data["supported_rows"]):
        core = row["core_indices"]
        if len(core) == 0: continue
        nn = NearestNeighbors(n_neighbors=1, metric=config["transition_state_clustering"]["dbscan"]["metric"]).fit(feature_data["standardized"][core])
        valid = np.flatnonzero(finite)
        distances[valid, column] = nn.kneighbors(feature_data["standardized"][valid], return_distance=True)[0][:, 0]
    for row in np.flatnonzero(seed_data["seed_mask"]):
        if distances.shape[1] and np.min(distances[row]) <= eps:
            hard[row] = int(np.argmin(distances[row]))
    supported_labels = {int(row["raw_dbscan_label"]) for row in dbscan_data["supported_rows"]}
    for row in dbscan_data["support_rows"]:
        if int(row["raw_dbscan_label"]) in supported_labels or len(row["core_indices"]) == 0:
            continue
        nn = NearestNeighbors(n_neighbors=1, metric=config["transition_state_clustering"]["dbscan"]["metric"]).fit(feature_data["standardized"][row["core_indices"]])
        seed_indices = np.flatnonzero(seed_data["seed_mask"])
        unsupported_seed[seed_indices] |= nn.kneighbors(feature_data["standardized"][seed_indices], return_distance=True)[0][:, 0] <= eps
    memberships = np.exp(-0.5 * (distances / radius) ** 2)
    memberships[~np.isfinite(distances) | (distances > cutoff) | (memberships < float(membership_cfg["minimum_membership"]))] = 0.0
    if membership_cfg.get("normalize_across_clusters", False) and memberships.shape[1]:
        total = memberships.sum(axis=1); positive = total > 0; memberships[positive] /= total[positive, None]
    return {"distances": distances, "hard": hard, "memberships": memberships, "radius": radius, "cutoff": cutoff, "unsupported_seed": unsupported_seed}


def _weighted_jaccard(first: np.ndarray, second: np.ndarray) -> float:
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    sa, sb = np.sum(a), np.sum(b)
    if sa <= 0 or sb <= 0: return 0.0
    a, b = a / sa, b / sb
    denominator = float(np.sum(np.maximum(a, b)))
    return float(np.sum(np.minimum(a, b)) / denominator) if denominator > 0 else 0.0


def _duplicate_similarity(first: dict[str, Any], second: dict[str, Any], thresholds: dict[str, Any]) -> dict[str, Any]:
    n1, n2 = np.asarray(first["direction"]), np.asarray(second["direction"])
    dot = float(np.dot(n1, n2)); cosine = abs(dot); sign = 1.0 if dot >= 0 else -1.0
    aligned_offset = sign * float(second["offset"]); h = 0.5 * (float(first["bandwidth_effective"]) + float(second["bandwidth_effective"]))
    normalized = abs(float(first["offset"]) - aligned_offset) / h if h > 0 and np.isfinite(h) else np.inf
    overlap = _weighted_jaccard(first["conditional_weight"], second["conditional_weight"])
    duplicate = cosine >= float(thresholds["normal_cosine_threshold"]) and overlap >= float(thresholds["conditional_overlap_threshold"]) and normalized <= float(thresholds["offset_bandwidth_threshold"])
    return {"normal_dot_product": dot, "absolute_normal_cosine": cosine, "aligned_offset_difference": abs(float(first["offset"]) - aligned_offset), "mean_bandwidth": h, "normalized_offset_distance": normalized, "conditional_weight_overlap": overlap, "duplicate_under_configured_thresholds": bool(duplicate)}


def _duplicate_components(fits: list[dict[str, Any]], merge_cfg: dict[str, Any]) -> tuple[list[list[int]], list[dict[str, Any]]]:
    pairs, parent = [], list(range(len(fits)))
    def find(value):
        while parent[value] != value: parent[value] = parent[parent[value]]; value = parent[value]
        return value
    def union(left, right):
        left, right = find(left), find(right)
        if left != right: parent[right] = left
    for left in range(len(fits)):
        for right in range(left + 1, len(fits)):
            similarity = _duplicate_similarity(fits[left], fits[right], merge_cfg)
            pairs.append({"transition_state_i": left + 1, "transition_state_j": right + 1, **similarity})
            if merge_cfg.get("enabled", True) and similarity["duplicate_under_configured_thresholds"]: union(left, right)
    groups = {}
    for index in range(len(fits)): groups.setdefault(find(index), []).append(index)
    return list(groups.values()), pairs


def _cluster_paths(global_paths: dict[str, Path], ts_id: int) -> dict[str, Path]:
    stem = global_paths["summary_path"].name.removesuffix("_summary.csv") + f"_ts_{ts_id:02d}"
    root = global_paths["summary_path"].parent
    return {key: root / f"{stem}_{tail}" for key, tail in {"summary_path": "summary.csv", "coefficients_path": "coefficients.csv", "values_path": "values.csv", "trace_path": "trace.csv", "q_distribution_path": "q_distribution.pdf", "coordinate_path": "coordinate.pdf", "coefficients_plot_path": "coefficients.pdf"}.items()}


def _aggregate_paths(global_paths):
    stem = global_paths["summary_path"].name.removesuffix("_summary.csv") + "_transition_states"
    root = global_paths["summary_path"].parent
    return {key: root / f"{stem}_{tail}" for key, tail in {"summary_path": "summary.csv", "assignments_path": "assignments.csv", "similarity_path": "similarity.csv", "q_distributions_path": "q_distributions.pdf", "map_path": "map.pdf", "coverage_plot_path": "coverage.pdf", "normal_similarity_plot_path": "normal_similarity.pdf", "weight_overlap_plot_path": "weight_overlap.pdf"}.items()}


def _public_paths(paths: dict[str, Path]) -> dict[str, Path]:
    return {
        "transition_state_summary_path": paths["summary_path"],
        "transition_state_assignments_path": paths["assignments_path"],
        "transition_state_similarity_path": paths["similarity_path"],
        "transition_state_q_distributions_path": paths["q_distributions_path"],
        "transition_state_map_path": paths["map_path"],
        "transition_state_coverage_plot_path": paths["coverage_plot_path"],
        "transition_state_normal_similarity_plot_path": paths["normal_similarity_plot_path"],
        "transition_state_weight_overlap_plot_path": paths["weight_overlap_plot_path"],
    }


SIMILARITY_COLUMNS = [
    "transition_state_i", "transition_state_j", "normal_dot_product",
    "absolute_normal_cosine", "aligned_offset_difference", "mean_bandwidth",
    "normalized_offset_distance", "conditional_weight_overlap",
    "duplicate_under_configured_thresholds",
]


def _write_region_plots(values, coefficients, paths, cfg, level, offset):
    from cvdiscovery.rate.separatrix_normal import _plot_coefficients, _plot_normal_coordinate, _plot_q_distribution
    plot_cfg = _deep_merge(cfg, {"plots": {**cfg["transition_state_clustering"]["plots"], "coordinate_bins": cfg["plots"].get("coordinate_bins", 50)}})
    _plot_q_distribution(values, plot_cfg, paths["q_distribution_path"], values["split"].to_numpy() == "train", values["split"].to_numpy() == "validation", level)
    _plot_normal_coordinate(values, plot_cfg, paths["coordinate_path"], values["split"].to_numpy() == "train", values["split"].to_numpy() == "validation", level, offset, weight_symbol=r"\phi")
    coefficients.to_csv(paths["coefficients_path"], index=False); _plot_coefficients(paths["coefficients_path"], plot_cfg, paths["coefficients_plot_path"])


def _write_aggregate_plots(prepared, feature_data, seed_data, assignment, final_fits, paths, cfg):
    plot_cfg = cfg["transition_state_clustering"]["plots"]; set_plot_style(cfg)
    palette = sns.color_palette("colorblind", 10); labels = [f"TS {i + 1}" for i in range(len(final_fits))]
    figsize = tuple(plot_cfg["figsize"])
    fig, ax = publication_subplots(cfg, figsize=figsize, axes_aspect=figsize[0] / figsize[1])
    try:
        edges = np.linspace(0.0, 1.0, int(plot_cfg["histogram_bins"]) + 1)
        for index, fit in enumerate(final_fits):
            if not fit["success"]:
                continue
            values = fit["values"]; use_validation = np.any(values["split"].to_numpy() == "validation") and np.sum(values.loc[values["split"] == "validation", "conditional_weight"]) > 0
            subset = values[values["split"] == ("validation" if use_validation else "train")]; q = subset["q_full"].to_numpy(float); weights = subset["conditional_weight"].to_numpy(float)
            counts, _ = np.histogram(q, bins=edges, weights=weights); probability = counts / counts.sum() if counts.sum() > 0 else counts
            ax.stairs(probability, edges, color=palette[index % 10], label=f"{labels[index]}, {'validation' if use_validation else 'train'}")
            ax.axvline(float(cfg["plane"]["level"]), color="k", ls=":", lw=plot_linewidth(cfg)); ax.set_xlabel(r"$q$"); ax.set_ylabel("Weighted cond. probability"); ax.legend(fontsize=plot_fontsize(cfg, "legend_fontsize"), frameon=False)
        save_figure(fig, paths["q_distributions_path"], cfg)
    finally: plt.close(fig)
    fig, ax = publication_subplots(cfg, figsize=figsize, axes_aspect=figsize[0] / figsize[1])
    try:
        seed = seed_data["seed_mask"]; hard = assignment["hard"]; assigned = seed & (hard >= 0); x = feature_data["standardized"]
        if x.shape[1] == 1:
            px, py = x[:, 0], prepared.q
            xlabel, ylabel = get_cv_label(feature_data["active_names"][0], cfg, mode="feature"), r"$q$"
        elif x.shape[1] == 2:
            px, py = x[:, 0], x[:, 1]
            xlabel = get_cv_label(feature_data["active_names"][0], cfg, mode="feature")
            ylabel = get_cv_label(feature_data["active_names"][1], cfg, mode="feature")
        else:
            train = seed & prepared.train_mask; pca = PCA(n_components=2).fit(x[train]); projected = pca.transform(x[seed]); px, py = np.full(len(prepared.q), np.nan), np.full(len(prepared.q), np.nan); px[seed], py[seed] = projected[:, 0], projected[:, 1]; xlabel, ylabel = f"PC1 ({100*pca.explained_variance_ratio_[0]:.1f}%)", f"PC2 ({100*pca.explained_variance_ratio_[1]:.1f}%)"
        for index in range(len(final_fits)):
            for split, marker in (("train", "o"), ("validation", "^")):
                keep = assigned & (hard == index) & (prepared.split == split); ax.scatter(px[keep], py[keep], s=plot_cfg["point_size"], alpha=plot_cfg["alpha"], color=palette[index % 10], marker=marker, label=f"TS {index + 1}" if split == "train" else None)
        ax.scatter(px[seed & (hard < 0)], py[seed & (hard < 0)], s=plot_cfg["point_size"], alpha=plot_cfg["alpha"], color="lightgray", marker="x", label="Unassigned"); ax.set(xlabel=xlabel, ylabel=ylabel); ax.legend(frameon=False, fontsize=plot_fontsize(cfg, "legend_fontsize")); save_figure(fig, paths["map_path"], cfg)
    finally: plt.close(fig)
    coverage = assignment["coverage"]
    fig, ax = publication_subplots(cfg, figsize=figsize, axes_aspect=figsize[0] / figsize[1])
    try:
        names = labels + ["Unassigned"]; bars = ax.bar(names, coverage, color=[palette[i % 10] for i in range(len(labels))] + ["lightgray"]); ax.set_ylim(0, 1); ax.set_xlabel("Transition-state region"); ax.set_ylabel("Separatrix weight fraction")
        for bar, value in zip(bars, coverage): ax.annotate(f"{value:.3f}", (bar.get_x() + bar.get_width() / 2, value), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=plot_cfg["annotation_fontsize"])
        save_figure(fig, paths["coverage_plot_path"], cfg)
    finally: plt.close(fig)
    matrices = [("normal_similarity_plot_path", np.array([[abs(np.dot(a["direction"], b["direction"])) for b in final_fits] for a in final_fits]), "|cosine similarity|"), ("weight_overlap_plot_path", np.array([[_weighted_jaccard(a["conditional_weight"], b["conditional_weight"]) for b in final_fits] for a in final_fits]), "Conditional-weight overlap")]
    for path_key, matrix, colorbar in matrices:
        fig, ax = publication_subplots(
            cfg, figsize=figsize, axes_aspect=figsize[0] / figsize[1],
            colorbar_mode="integrated", colorbar_orientation="vertical"
        )
        try:
            sns.heatmap(matrix, ax=ax, vmin=0, vmax=1, square=True, cmap=sns.light_palette(palette[0], as_cmap=True), annot=len(final_fits) <= 10, fmt=".2f", xticklabels=labels, yticklabels=labels, cbar=False)
            add_publication_colorbar(fig, ax.collections[0], ax=ax, config=cfg, label=colorbar)
            save_figure(fig, paths[path_key], cfg)
        finally: plt.close(fig)


def run_transition_state_clustering(prepared, cfg: dict[str, Any], original_config: dict[str, Any], global_paths: dict[str, Path], global_fit: dict[str, Any]) -> dict[str, Any]:
    """Run the optional clustered branch after the global fit has completed."""
    paths = _aggregate_paths(global_paths)
    feature_data = _prepare_clustering_features(prepared, cfg)
    seed_data = _select_separatrix_seeds(prepared, feature_data, cfg)
    assignments = pd.DataFrame({"original_row_position": prepared.positions, "frame_index": prepared.frame_index, "block_id": prepared.block_id, "split": prepared.split, "q_full": prepared.q, "equilibrium_weight": prepared.equilibrium_weight, "is_separatrix_seed": seed_data["seed_mask"], "separatrix_kernel": seed_data["separatrix_kernel"], "separatrix_weight": seed_data["separatrix_weight"]})
    try:
        dbscan_data = _fit_dbscan(seed_data, feature_data, prepared, cfg)
    except Exception as exc:
        warnings.warn(f"Transition-state clustering failed before local fitting: {exc}", UserWarning)
        assignments["hard_transition_state_id"] = -1; assignments["hard_transition_state_label"] = "unassigned"; assignments["nearest_transition_state_distance"] = np.nan; assignments["unassigned_reason"] = np.where(~feature_data["finite"], "nonfinite_clustering_feature", np.where(seed_data["seed_mask"], "dbscan_noise", "not_separatrix_seed"))
        pd.DataFrame([{"clustering_success": False, "failure_reason": str(exc), "n_dbscan_clusters_raw": 0, "n_dbscan_clusters_supported": 0, "n_final_transition_state_regions": 0, "total_coverage_fraction": 0.0, "unassigned_fraction": 1.0}]).to_csv(paths["summary_path"], index=False); assignments.to_csv(paths["assignments_path"], index=False); pd.DataFrame(columns=SIMILARITY_COLUMNS).to_csv(paths["similarity_path"], index=False)
        return {"transition_state_clustering_success": False, "transition_state_clustering_failure_reason": str(exc), "n_dbscan_clusters_raw": 0, "n_dbscan_clusters_supported": 0, "n_transition_state_regions": 0, "transition_state_coverage_fraction": 0.0, "transition_state_unassigned_fraction": 1.0, **_public_paths(paths), "transition_state_regions": []}
    assignment = _nearest_core_memberships(feature_data, prepared, dbscan_data, seed_data, cfg)
    provisional = []
    local_cfg = _deep_merge(cfg, {"plane": cfg["transition_state_clustering"]["local_fit"].get("plane", {}), "optimization": cfg["transition_state_clustering"]["local_fit"].get("optimization", {})})
    for index, row in enumerate(dbscan_data["supported_rows"]):
        try:
            fit = __import__("cvdiscovery.rate.separatrix_normal", fromlist=["_fit_plane"])._fit_plane(prepared, local_cfg, fit_label=f"TS {index + 1}", spatial_membership=assignment["memberships"][:, index])
            fit.update({"raw_dbscan_label": row["raw_dbscan_label"], "provisional_id": index + 1, "source_memberships": assignment["memberships"][:, index]}); provisional.append(fit)
        except Exception as exc:
            warnings.warn(f"Local transition-state region {index + 1} failed: {exc}", UserWarning)
    if not provisional:
        hard = assignment["hard"]; assignments["hard_transition_state_id"] = -1; assignments["hard_transition_state_label"] = "unassigned"; assignments["nearest_transition_state_distance"] = np.nan; assignments["unassigned_reason"] = np.where(seed_data["seed_mask"], "no_successful_local_plane", "not_separatrix_seed")
        assignments.to_csv(paths["assignments_path"], index=False); pd.DataFrame([{"clustering_success": False, "failure_reason": "Every supported local plane fit failed.", "n_dbscan_clusters_raw": len(dbscan_data["support_rows"]), "n_dbscan_clusters_supported": len(dbscan_data["supported_rows"]), "n_final_transition_state_regions": 0, "total_coverage_fraction": 0.0, "unassigned_fraction": 1.0}]).to_csv(paths["summary_path"], index=False); pd.DataFrame(columns=SIMILARITY_COLUMNS).to_csv(paths["similarity_path"], index=False)
        return {"transition_state_clustering_success": False, "transition_state_clustering_failure_reason": "Every supported local plane fit failed.", "n_dbscan_clusters_raw": len(dbscan_data["support_rows"]), "n_dbscan_clusters_supported": len(dbscan_data["supported_rows"]), "n_transition_state_regions": 0, "transition_state_coverage_fraction": 0.0, "transition_state_unassigned_fraction": 1.0, **_public_paths(paths), "transition_state_regions": []}
    groups, _ = _duplicate_components(provisional, cfg["transition_state_clustering"]["merge"])
    final_fits = []
    group_for_provisional = {}
    for final_index, group in enumerate(groups):
        merged = provisional[group[0]]
        if len(group) > 1:
            membership = np.max([provisional[index]["source_memberships"] for index in group], axis=0)
            merged = __import__("cvdiscovery.rate.separatrix_normal", fromlist=["_fit_plane"])._fit_plane(prepared, local_cfg, fit_label=f"TS {final_index + 1}", spatial_membership=membership)
            merged.update({"source_memberships": membership})
        merged["source_dbscan_labels"] = [provisional[index]["raw_dbscan_label"] for index in group]; merged["source_provisional_ids"] = [provisional[index]["provisional_id"] for index in group]; final_fits.append(merged)
        for index in group: group_for_provisional[index] = final_index
    # Order by complete hard separatrix support, then smallest DBSCAN label.
    hard_provisional = assignment["hard"]
    order = sorted(range(len(final_fits)), key=lambda index: (-float(np.sum(seed_data["separatrix_weight"][seed_data["seed_mask"] & (np.array([group_for_provisional.get(value, -1) for value in hard_provisional]) == index)])), min(final_fits[index]["source_dbscan_labels"])))
    final_fits = [final_fits[index] for index in order]
    remap = {old: new for new, old in enumerate(order)}; hard_final = np.array([remap.get(group_for_provisional.get(value, -1), -1) for value in hard_provisional])
    final_memberships = np.column_stack([np.max([provisional[index]["source_memberships"] for index in groups[old]], axis=0) for old in order])
    for index in range(final_memberships.shape[1]): assignments[f"ts_{index + 1:02d}_spatial_membership"] = final_memberships[:, index]
    total_seed_weight = float(np.sum(seed_data["separatrix_weight"][seed_data["seed_mask"]])); coverage = [float(np.sum(seed_data["separatrix_weight"][seed_data["seed_mask"] & (hard_final == index)]) / total_seed_weight) if total_seed_weight > 0 else 0.0 for index in range(len(final_fits))]; coverage.append(max(0.0, 1.0 - sum(coverage)))
    train_seed_weight = float(np.sum(seed_data["separatrix_weight"][seed_data["seed_mask"] & prepared.train_mask]))
    validation_seed_weight = float(np.sum(seed_data["separatrix_weight"][seed_data["seed_mask"] & prepared.validation_mask]))
    train_coverage = [float(np.sum(seed_data["separatrix_weight"][seed_data["seed_mask"] & prepared.train_mask & (hard_final == index)]) / train_seed_weight) if train_seed_weight > 0 else 0.0 for index in range(len(final_fits))]
    validation_coverage = [float(np.sum(seed_data["separatrix_weight"][seed_data["seed_mask"] & prepared.validation_mask & (hard_final == index)]) / validation_seed_weight) if validation_seed_weight > 0 else 0.0 for index in range(len(final_fits))]
    assignments["hard_transition_state_id"] = np.where(hard_final >= 0, hard_final + 1, -1); assignments["hard_transition_state_label"] = np.where(hard_final >= 0, np.array([f"TS {value + 1}" if value >= 0 else "unassigned" for value in hard_final]), "unassigned"); nearest = np.min(assignment["distances"], axis=1) if assignment["distances"].shape[1] else np.full(len(prepared.q), np.nan); assignments["nearest_transition_state_distance"] = nearest; assignments["unassigned_reason"] = np.where(~feature_data["finite"], "nonfinite_clustering_feature", np.where(~seed_data["seed_mask"], "not_separatrix_seed", np.where(hard_final >= 0, "assigned", np.where(assignment["unsupported_seed"], "unsupported_raw_cluster", "outside_assignment_radius")))); assignments.to_csv(paths["assignments_path"], index=False)
    regions = []
    for index, fit in enumerate(final_fits, 1):
        region_paths = _cluster_paths(global_paths, index); values = fit["values"].copy(); values["transition_state_id"] = index
        columns = ["original_row_position", "frame_index", "block_id", "split", "q_full", "q_projected", "equilibrium_weight", "spatial_membership", "local_fit_weight", "projected_coordinate", "plane_offset", "signed_plane_distance", "plane_kernel_value", "conditional_weight", "conditional_weight_normalized_within_split"] + prepared.cvs
        values[columns].to_csv(region_paths["values_path"], index=False); fit["coefficients"].to_csv(region_paths["coefficients_path"], index=False); fit["trace"].to_csv(region_paths["trace_path"], index=False)
        if cfg["transition_state_clustering"]["plots"].get("enabled", True): _write_region_plots(values, fit["coefficients"], region_paths, cfg, float(cfg["plane"]["level"]), fit["offset"])
        fit["values"] = values; fit.update({"paths": region_paths, "transition_state_id": index, "label": f"TS {index}"}); regions.append(fit)
    similarity_pairs = []
    for left in range(len(final_fits)):
        for right in range(left + 1, len(final_fits)):
            similarity_pairs.append({"transition_state_i": left + 1, "transition_state_j": right + 1, **_duplicate_similarity(final_fits[left], final_fits[right], cfg["transition_state_clustering"]["merge"])})
    pd.DataFrame(similarity_pairs, columns=SIMILARITY_COLUMNS).to_csv(paths["similarity_path"], index=False)
    if cfg["transition_state_clustering"]["plots"].get("enabled", True): _write_aggregate_plots(prepared, feature_data, seed_data, {"hard": hard_final, "coverage": coverage}, final_fits, paths, cfg)
    total_coverage = float(sum(coverage[:-1])); success = bool(any(fit["success"] for fit in final_fits) and total_coverage >= float(cfg["transition_state_clustering"]["support"]["min_total_coverage"]))
    failure_reason = "" if success else "No successful local plane met the configured total separatrix coverage threshold."
    aggregate_fields = {"clustering_success": success, "clustering_failure_reason": failure_reason, "n_dbscan_clusters_raw": len(dbscan_data["support_rows"]), "n_dbscan_clusters_supported": len(dbscan_data["supported_rows"]), "n_provisional_planes_successful": len(provisional), "n_final_transition_state_regions": len(final_fits), "total_coverage_fraction": total_coverage, "unassigned_fraction": coverage[-1]}
    summary_rows = []
    for index, fit in enumerate(regions, 1):
        summary = dict(fit["summary"]); summary.update({"transition_state_id": index, "transition_state_label": f"TS {index}", "source_dbscan_labels": ";".join(map(str, fit["source_dbscan_labels"])), "source_provisional_ids": ";".join(map(str, fit["source_provisional_ids"])), "training_coverage_fraction": train_coverage[index - 1], "validation_coverage_fraction": validation_coverage[index - 1], "coverage_fraction": coverage[index - 1], "membership_radius": assignment["radius"], "membership_cutoff": assignment["cutoff"], "summary_path": str(fit["paths"]["summary_path"]), "coefficients_path": str(fit["paths"]["coefficients_path"]), "values_path": str(fit["paths"]["values_path"]), "trace_path": str(fit["paths"]["trace_path"]), "q_distribution_path": str(fit["paths"]["q_distribution_path"]), "coordinate_path": str(fit["paths"]["coordinate_path"]), "coefficients_plot_path": str(fit["paths"]["coefficients_plot_path"]), **aggregate_fields})
        pd.DataFrame([summary]).to_csv(fit["paths"]["summary_path"], index=False); summary_rows.append(summary)
    pd.DataFrame(summary_rows).to_csv(paths["summary_path"], index=False)
    return {"transition_state_clustering_success": success, "transition_state_clustering_failure_reason": failure_reason, "n_dbscan_clusters_raw": len(dbscan_data["support_rows"]), "n_dbscan_clusters_supported": len(dbscan_data["supported_rows"]), "n_transition_state_regions": len(regions), "transition_state_coverage_fraction": total_coverage, "transition_state_unassigned_fraction": coverage[-1], **_public_paths(paths), "transition_state_regions": [{"transition_state_id": region["transition_state_id"], "label": region["label"], "success": bool(region["success"]), **region["paths"]} for region in regions]}


prepare_clustering_features = _prepare_clustering_features
select_separatrix_seeds = _select_separatrix_seeds
fit_dbscan = _fit_dbscan
calculate_memberships = _nearest_core_memberships
weighted_jaccard = _weighted_jaccard
duplicate_similarity = _duplicate_similarity
duplicate_components = _duplicate_components

__all__ = ["_prepare_clustering_features", "_select_separatrix_seeds", "_fit_dbscan", "_nearest_core_memberships", "_weighted_jaccard", "_duplicate_similarity", "_duplicate_components", "prepare_clustering_features", "select_separatrix_seeds", "fit_dbscan", "calculate_memberships", "weighted_jaccard", "duplicate_similarity", "duplicate_components", "run_transition_state_clustering"]
