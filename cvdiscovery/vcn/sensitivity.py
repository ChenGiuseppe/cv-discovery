import os
import glob
import math
import sys
from collections import defaultdict
from functools import partial
import warnings

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import adjusted_rand_score

from artemis.interactions_methods.model_agnostic import FriedmanHStatisticMethod, GreenwellMethod, SejongOhMethod
from artemis.importance_methods.model_agnostic import PartialDependenceBasedImportance
from cvdiscovery.vcn.run import calc_committors_id, calc_committors_sig
from cvdiscovery.plotting import get_cv_label, plot_linewidth, publication_subplots, save_figure, set_plot_style, validate_cv_label_overrides
from cvdiscovery.inputs.utils import _EXCLUDED_COLS, _get_cvs
from cvdiscovery.inputs.correlation import (
    _build_pair_partners,
    _enforce_pair_integrity,
    _rank_labels_from_scores,
    _save_louvain_graph,
)

try:
    import community as community_louvain   # python-louvain
    import networkx as nx
    _LOUVAIN_AVAILABLE = True
except ImportError:
    _LOUVAIN_AVAILABLE = False

def _enforce_pair_integrity_clusters(clusters: dict, pair_partner: dict) -> dict:
    """
    Ensure every sin/cos pair ends up in the same cluster.
    If a pair is split across two clusters, the partner is moved into
    the cluster that already contains the other member.
    The cluster that loses the partner is kept (possibly as a singleton).
    """
    # Build reverse lookup: feature -> cluster_id
    feature_to_cluster = {
        feat: cid
        for cid, members in clusters.items()
        for feat in members
    }

    merged = {cid: list(members) for cid, members in clusters.items()}

    for feat, partner in pair_partner.items():
        if partner not in feature_to_cluster:
            continue  # partner not in the feature set at all
        cid_feat    = feature_to_cluster.get(feat)
        cid_partner = feature_to_cluster.get(partner)
        if cid_feat is None or cid_partner is None:
            continue
        if cid_feat == cid_partner:
            continue  # already together

        # Move partner into feat's cluster
        merged[cid_feat].append(partner)
        merged[cid_partner].remove(partner)
        feature_to_cluster[partner] = cid_feat  # keep lookup consistent

    # Drop empty clusters that lost all their members
    return {cid: members for cid, members in merged.items() if members}


def _louvain_graph(cvs, corr_abs):
    G = nx.Graph()
    G.add_nodes_from(cvs)
    for i, ci in enumerate(cvs):
        for j in range(i + 1, len(cvs)):
            cj = cvs[j]
            w = float(corr_abs.loc[ci, cj])
            if np.isfinite(w) and w > 0.0:
                G.add_edge(ci, cj, weight=w)
    return G


def _clusters_from_partition(partition, pair_partner=None):
    clusters = defaultdict(list)
    for node, comm_id in partition.items():
        clusters[int(comm_id)].append(node)

    if pair_partner:
        clusters = _enforce_pair_integrity_clusters(dict(clusters), pair_partner)

    return dict(clusters)


def _partition_labels(cvs, clusters):
    labels = {}
    for idx, members in enumerate(clusters.values()):
        for member in members:
            labels[member] = idx
    return [labels[cv] for cv in cvs]


def _partition_from_clusters(clusters):
    partition = {}
    for idx, members in enumerate(clusters.values()):
        for member in members:
            partition[member] = idx
    return partition


def _cluster_size_metrics(clusters, n_nodes):
    if n_nodes <= 0 or not clusters:
        return 0, 0.0, 0.0, ""

    sizes = sorted((len(members) for members in clusters.values()), reverse=True)
    singletons = sum(size == 1 for size in sizes)
    return (
        len(sizes),
        singletons / n_nodes,
        sizes[0] / n_nodes,
        ";".join(str(size) for size in sizes),
    )


def _louvain_modularity(partition, graph):
    if graph.number_of_edges() == 0:
        return np.nan
    return float(community_louvain.modularity(partition, graph, weight="weight"))


def _louvain_select(cvs, corr_abs, pair_partner, resolution,
                    graph_path=None, clusters_path=None, random_state=None,
                    importance_scores=None):
    """
    Build an undirected weighted graph with edge weight = interaction strength.
    Run Louvain community detection and return a dict mapping community_id -> [members].
    Isolated nodes form singleton communities.
    Sin/cos pairs are guaranteed to end up in the same cluster.
    Clusters are optionally saved to a text file (one cluster per line,
    comma-separated members).
    """
    if not _LOUVAIN_AVAILABLE:
        raise ImportError(
            "Louvain strategy requires 'python-louvain' and 'networkx'.\n"
            "Install with:  pip install python-louvain networkx"
        )

    G = _louvain_graph(cvs, corr_abs)
    partition = community_louvain.best_partition(
        G,
        weight="weight",
        random_state=random_state,
        resolution=float(resolution),
    )
    clusters = _clusters_from_partition(partition, pair_partner)

    if graph_path is not None:
        node_labels = None
        if importance_scores is not None:
            node_labels = _rank_labels_from_scores(G.nodes(), importance_scores)
        _save_louvain_graph(G, _partition_from_clusters(clusters), graph_path, node_labels=node_labels)

    if clusters_path is not None:
        _save_clusters(clusters, clusters_path)

    return dict(clusters)


def _resolution_filename_token(resolution) -> str:
    return f"resolution_{float(resolution):g}"


def _resolution_scan_values(config: dict) -> list[float]:
    values = config.get("resolution_scan", config.get("resolution_scan_values", None))
    if values is not None:
        scan = [float(value) for value in values]
    else:
        scan_min = float(config.get("resolution_scan_min", 0.2))
        scan_max = float(config.get("resolution_scan_max", 2.0))
        scan_steps = int(config.get("resolution_scan_steps", 10))
        if scan_steps < 1:
            raise ValueError("resolution_scan_steps must be at least 1.")
        scan = np.linspace(scan_min, scan_max, scan_steps).tolist()

    scan = sorted(dict.fromkeys(scan))
    if any(value <= 0.0 for value in scan):
        raise ValueError("Louvain resolution scan values must be positive.")
    return scan


def _finite_mean(values):
    finite = [float(value) for value in values if np.isfinite(value)]
    if not finite:
        return np.nan
    return float(np.mean(finite))


def _annotate_resolution_plateaus(scan: pd.DataFrame, stability_min: float) -> pd.DataFrame:
    annotated = scan.copy()
    plateau_ids = []
    plateau_id = 0

    for idx, (_, row) in enumerate(annotated.iterrows()):
        if idx > 0:
            previous_next_ari = annotated.iloc[idx - 1]["next_ari"]
            if not np.isfinite(previous_next_ari) or previous_next_ari < stability_min:
                plateau_id += 1
        plateau_ids.append(plateau_id)

    annotated["plateau_id"] = plateau_ids
    plateau_sizes = annotated.groupby("plateau_id")["resolution"].transform("size")
    annotated["plateau_size"] = plateau_sizes.astype(int)
    annotated["plateau_mean_stability"] = np.nan
    annotated["plateau_mean_modularity"] = np.nan

    for pid, group in annotated.groupby("plateau_id", sort=False):
        group_positions = list(group.index)
        stability_edges = []
        for pos in group_positions[:-1]:
            next_ari = annotated.loc[pos, "next_ari"]
            if np.isfinite(next_ari):
                stability_edges.append(next_ari)
        annotated.loc[group_positions, "plateau_mean_stability"] = _finite_mean(stability_edges)
        annotated.loc[group_positions, "plateau_mean_modularity"] = _finite_mean(group["modularity"])

    return annotated


def _choose_resolution_scan_row(scan: pd.DataFrame, stability_min: float = 0.95) -> tuple[int, pd.DataFrame, str]:
    annotated = _annotate_resolution_plateaus(scan, stability_min)
    stable_rows = annotated[annotated["plateau_size"] > 1].copy()

    if not stable_rows.empty:
        plateaus = (
            stable_rows.groupby("plateau_id", as_index=False)
            .agg(
                plateau_mean_stability=("plateau_mean_stability", "first"),
                plateau_mean_modularity=("plateau_mean_modularity", "first"),
                min_resolution=("resolution", "min"),
            )
            .sort_values(
                ["plateau_mean_stability", "plateau_mean_modularity", "min_resolution"],
                ascending=[False, False, True],
            )
        )
        selected_plateau = plateaus.iloc[0]["plateau_id"]
        selected = annotated[annotated["plateau_id"] == selected_plateau].sort_values("resolution").index[0]
        return int(selected), annotated, "stable_plateau_lowest_resolution"

    fallback = annotated.copy()
    fallback["_modularity_sort"] = fallback["modularity"].fillna(-np.inf)
    fallback["_neighbor_ari_sort"] = fallback["neighbor_ari"].fillna(-np.inf)
    fallback["_distance_from_one"] = (fallback["resolution"] - 1.0).abs()
    selected = fallback.sort_values(
        ["_modularity_sort", "_neighbor_ari_sort", "_distance_from_one", "resolution"],
        ascending=[False, False, True, True],
    ).index[0]
    return int(selected), annotated, "fallback_highest_modularity"


def _plot_resolution_scan_metrics(scan: pd.DataFrame, selected_resolution: float, path: str, font_path=None, layout_config=None):
    if scan.empty:
        return

    set_plot_style(layout_config if layout_config is not None else font_path)
    fig, axes = publication_subplots(
        layout_config, 2, 2, figsize=(9.0, 6.2), axes_aspect=9.0 / 6.2,
        sharex=True
    )
    axes = axes.ravel()
    x = scan["resolution"].to_numpy(dtype=float)
    linewidth = plot_linewidth(layout_config, default=1.5)
    guide_linewidth = plot_linewidth(layout_config, "guide_linewidth", 1.0)

    axes[0].plot(x, scan["n_clusters"], marker="o", lw=linewidth)
    axes[0].set_ylabel("Clusters")

    axes[1].plot(x, scan["modularity"], marker="o", lw=linewidth, color="#0072B2")
    axes[1].set_ylabel("Modularity")

    axes[2].plot(x, scan["neighbor_ari"], marker="o", lw=linewidth, color="#009E73")
    axes[2].set_ylabel("Neighbor ARI")
    axes[2].set_xlabel("Resolution")

    axes[3].plot(x, scan["singleton_fraction"], marker="o", lw=linewidth, label="Singletons")
    axes[3].plot(x, scan["largest_cluster_fraction"], marker="s", lw=linewidth, label="Largest cluster")
    axes[3].set_ylabel("Fraction")
    axes[3].set_xlabel("Resolution")
    axes[3].legend(frameon=False)

    for ax in axes:
        ax.axvline(selected_resolution, color="0.35", lw=guide_linewidth, linestyle="--")
        ax.grid(alpha=0.25)

    fig.suptitle("Louvain resolution scan")
    save_figure(fig, path, layout_config, dpi=150)
    plt.close(fig)
    print(f"Saved resolution scan metrics plot: {path}")


def _louvain_resolution_scan(
    cvs,
    corr_abs,
    pair_partner,
    resolutions,
    *,
    out_dir,
    label,
    random_state=None,
    importance_scores=None,
    stability_min=0.95,
    font_path=None,
    layout_config=None,
):
    if not _LOUVAIN_AVAILABLE:
        raise ImportError(
            "Louvain strategy requires 'python-louvain' and 'networkx'.\n"
            "Install with:  pip install python-louvain networkx"
        )
    stability_min = float(stability_min)
    if not -1.0 <= stability_min <= 1.0:
        raise ValueError("resolution_scan_stability_min must be between -1 and 1.")

    G = _louvain_graph(cvs, corr_abs)
    records = []
    labels_by_resolution = []
    clusters_by_resolution = []

    for resolution in resolutions:
        partition = community_louvain.best_partition(
            G,
            weight="weight",
            random_state=random_state,
            resolution=float(resolution),
        )
        clusters = _clusters_from_partition(partition, pair_partner)
        clusters_path = os.path.join(
            out_dir,
            f"{label}_{_resolution_filename_token(resolution)}_clusters.txt",
        )
        _save_clusters(clusters, clusters_path)

        n_clusters, singleton_fraction, largest_cluster_fraction, sizes = _cluster_size_metrics(
            clusters,
            len(cvs),
        )
        records.append(
            {
                "resolution": float(resolution),
                "n_clusters": int(n_clusters),
                "modularity": _louvain_modularity(partition, G),
                "singleton_fraction": float(singleton_fraction),
                "largest_cluster_fraction": float(largest_cluster_fraction),
                "cluster_sizes": sizes,
                "clusters_path": clusters_path,
            }
        )
        labels_by_resolution.append(_partition_labels(cvs, clusters))
        clusters_by_resolution.append(clusters)

    for idx, labels in enumerate(labels_by_resolution):
        previous_ari = np.nan
        next_ari = np.nan
        if idx > 0:
            previous_ari = adjusted_rand_score(labels_by_resolution[idx - 1], labels)
        if idx + 1 < len(labels_by_resolution):
            next_ari = adjusted_rand_score(labels, labels_by_resolution[idx + 1])
        neighbor_scores = [score for score in (previous_ari, next_ari) if np.isfinite(score)]
        records[idx]["previous_ari"] = float(previous_ari) if np.isfinite(previous_ari) else np.nan
        records[idx]["next_ari"] = float(next_ari) if np.isfinite(next_ari) else np.nan
        records[idx]["neighbor_ari"] = float(np.mean(neighbor_scores)) if neighbor_scores else 1.0

    scan = pd.DataFrame(records)
    selected_idx, scan, selection_reason = _choose_resolution_scan_row(scan, stability_min=stability_min)
    selected_resolution = float(scan.loc[selected_idx, "resolution"])
    selected_clusters = clusters_by_resolution[selected_idx]
    scan["selected"] = False
    scan.loc[selected_idx, "selected"] = True
    scan["selection_reason"] = ""
    scan.loc[selected_idx, "selection_reason"] = selection_reason

    scan_path = os.path.join(out_dir, f"{label}_resolution_scan.csv")
    scan.to_csv(scan_path, index=False)
    print(f"Saved resolution scan summary: {scan_path}")

    metrics_path = os.path.join(out_dir, f"{label}_resolution_scan_metrics.png")
    _plot_resolution_scan_metrics(scan, selected_resolution, metrics_path, font_path=font_path, layout_config=layout_config)

    graph_path = os.path.join(out_dir, f"{label}_louvain_graph.pdf")
    node_labels = None
    if importance_scores is not None:
        node_labels = _rank_labels_from_scores(G.nodes(), importance_scores)
    _save_louvain_graph(G, _partition_from_clusters(selected_clusters), graph_path, node_labels=node_labels)

    clusters_path = os.path.join(out_dir, f"{label}_clusters.txt")
    _save_clusters(selected_clusters, clusters_path)

    print(
        "Selected Louvain resolution "
        f"{selected_resolution:g} from scan "
        f"({selection_reason}, neighbor_ari={scan.loc[selected_idx, 'neighbor_ari']:.3g}, "
        f"modularity={scan.loc[selected_idx, 'modularity']:.3g})."
    )
    return selected_clusters


# ──────────────────────────────────────────────────────────────────────────────
# Shared helper – persist cluster membership to a text file
# ──────────────────────────────────────────────────────────────────────────────
def _save_clusters(clusters, path):
    """
    Write cluster membership to *path*.
    Format: one cluster per line, members comma-separated, sorted by cluster id.

    Example:
        feat_A,feat_C,feat_E
        feat_B
        feat_D,feat_F
    """
    with open(path, "w") as fh:
        for cid in sorted(clusters):
            fh.write(",".join(clusters[cid]) + "\n")
    print(f"Saved clusters: {path}")

def _build_corr_abs(ovo: pd.DataFrame) -> pd.DataFrame:
    """
    Convert a long-format OVO interaction table into a symmetric square
    correlation matrix suitable for clustering.

    Parameters
    ----------
    ovo : pd.DataFrame
        Must contain columns "Feature 1", "Feature 2", and a third column
        holding the interaction score (any name, taken as the third column).

    Returns
    -------
    pd.DataFrame
        Symmetric matrix indexed and columned by feature names, with 1.0
        on the diagonal.
    """
    ovo = ovo.loc[:, ~ovo.columns.astype(str).str.startswith("Unnamed:")].copy()
    required = {"Feature 1", "Feature 2"}
    missing = required.difference(ovo.columns)
    if missing:
        raise ValueError(f"OVO interaction table is missing required columns: {sorted(missing)}")

    score_cols = [col for col in ovo.columns if col not in required]
    if not score_cols:
        raise ValueError("OVO interaction table must include an interaction-score column.")
    score_col = score_cols[0]  # e.g. "Greenwell Variable Interaction Measure"

    # Collect all unique feature names in appearance order
    features = list(
        dict.fromkeys(ovo["Feature 1"].tolist() + ovo["Feature 2"].tolist())
    )

    matrix = pd.DataFrame(0.0, index=features, columns=features)

    for _, row in ovo.iterrows():
        f1, f2, val = row["Feature 1"], row["Feature 2"], row[score_col]
        val = float(val)
        matrix.loc[f1, f2] = val
        matrix.loc[f2, f1] = val  # symmetry

    np.fill_diagonal(matrix.values, 1.0)  # self-interaction = 1
    return matrix


def _first_existing_interaction_path(config):
    for key in ("interaction_ovo_path", "greenwell_ovo_path", "existing_interactions_path"):
        path = config.get(key)
        if path:
            return path
    return None


def _load_existing_interactions(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Existing interaction OVO file not found: {path}")

    print(f"Loading existing interaction OVO table: {path}")
    return _build_corr_abs(pd.read_csv(path))


def _importance_scores_from_frame(importance: pd.DataFrame) -> pd.Series:
    """
    Convert a feature-importance table into a feature-indexed score Series.

    The Artemis PD output uses "Feature" / "Importance"; q-gradient output
    uses "CV" / "qgrad".  This helper accepts either shape and also tolerates
    CSV index columns created by pandas.
    """
    importance = importance.loc[:, ~importance.columns.astype(str).str.startswith("Unnamed:")].copy()

    feature_col = next(
        (col for col in ("Feature", "CV", "feature", "cv") if col in importance.columns),
        None,
    )
    if feature_col is None:
        raise ValueError(
            "Importance table must include a feature-name column such as 'Feature' or 'CV'."
        )

    score_cols = [
        col
        for col in importance.columns
        if col != feature_col and pd.api.types.is_numeric_dtype(importance[col])
    ]
    if not score_cols:
        raise ValueError("Importance table must include at least one numeric score column.")

    scores = (
        importance[[feature_col, score_cols[0]]]
        .dropna()
        .drop_duplicates(subset=feature_col, keep="first")
        .set_index(feature_col)[score_cols[0]]
        .astype(float)
    )
    return scores


def _split_angle_component(feature: str):
    lower = str(feature).lower()
    if lower.endswith("_sin"):
        return str(feature)[:-4], "sin"
    if lower.endswith("_cos"):
        return str(feature)[:-4], "cos"
    return str(feature), None


def _angle_component_groups(feature_names):
    groups = defaultdict(dict)
    for idx, feature in enumerate(feature_names):
        base, component = _split_angle_component(feature)
        if component is not None:
            groups[base][component] = (feature, idx)
    return {
        base: members
        for base, members in groups.items()
        if "sin" in members and "cos" in members
    }


def _importance_score_for_feature(importance_scores: pd.Series, feature: str):
    if feature in importance_scores.index:
        return importance_scores.loc[feature]

    base, component = _split_angle_component(feature)
    if component is not None and base in importance_scores.index:
        return importance_scores.loc[base]

    return None


def _angle_tangential_qgrad_importance(
    grads_np: np.ndarray,
    traj: pd.DataFrame,
    feature_names,
    *,
    aggregate_angles=True,
) -> pd.DataFrame:
    """
    Compute gradient sensitivity, grouping sin/cos angle encodings when possible.

    For a valid angular perturbation on the unit circle,
    d(sin theta)/dtheta = cos theta and d(cos theta)/dtheta = -sin theta.
    The physically meaningful angular derivative is therefore:
        dq/dtheta = dq/dsin * cos(theta) - dq/dcos * sin(theta)
    """
    feature_names = list(feature_names)
    used_indices = set()
    records = []

    if aggregate_angles:
        for base, members in _angle_component_groups(feature_names).items():
            sin_col, sin_idx = members["sin"]
            cos_col, cos_idx = members["cos"]
            dq_dtheta = (
                grads_np[:, sin_idx] * traj[cos_col].to_numpy()
                - grads_np[:, cos_idx] * traj[sin_col].to_numpy()
            )
            records.append(
                {
                    "CV": base,
                    "qgrad": float(np.mean(np.abs(dq_dtheta))),
                    "sensitivity_type": "tangential_angle",
                    "sin_feature": sin_col,
                    "cos_feature": cos_col,
                }
            )
            used_indices.update({sin_idx, cos_idx})

    for idx, feature in enumerate(feature_names):
        if idx in used_indices:
            continue
        records.append(
            {
                "CV": feature,
                "qgrad": float(np.mean(np.abs(grads_np[:, idx]))),
                "sensitivity_type": "feature_gradient",
                "sin_feature": "",
                "cos_feature": "",
            }
        )

    return pd.DataFrame(records).sort_values("qgrad", ascending=False).reset_index(drop=True)


def _paired_top_importance_rows(
    importance: pd.DataFrame,
    feature_col: str,
    top_k: int,
    pair_partner: dict,
    available_features=None,
) -> tuple[list[str], pd.DataFrame]:
    available_features = list(available_features) if available_features is not None else None
    available_set = set(available_features) if available_features is not None else None
    feature_order = {feature: idx for idx, feature in enumerate(available_features or [])}
    selected_set = set()
    selected_importance_names = set()

    for raw_feature in importance[feature_col]:
        feature = str(raw_feature)
        group = []
        if available_set is None or feature in available_set:
            group.append(feature)
            partner = pair_partner.get(feature)
            if partner and (available_set is None or partner in available_set):
                group.append(partner)
        elif f"{feature}_sin" in pair_partner and f"{feature}_cos" in pair_partner:
            group.extend([f"{feature}_sin", f"{feature}_cos"])

        group = [f for f in dict.fromkeys(group) if f not in selected_set]
        if not group:
            continue
        if selected_set and len(selected_set) + len(group) > top_k:
            continue

        selected_set.update(group)
        selected_importance_names.add(feature)
        selected_importance_names.update(group)
        if len(selected_set) >= top_k:
            break

    if available_features is not None:
        selected_features = sorted(selected_set, key=lambda f: feature_order.get(f, math.inf))
    else:
        selected_features = sorted(selected_set)
    selected_set = set(selected_features)
    plot_rows = importance[
        importance[feature_col].astype(str).isin(selected_set | selected_importance_names)
    ].copy()
    return selected_features, plot_rows


def _importance_feature_column(importance: pd.DataFrame) -> str:
    for col in ("Feature", "CV"):
        if col in importance.columns:
            return col
    raise ValueError("Importance table must include a Feature or CV column.")


def _normalize_figsize(figsize) -> tuple[float, float]:
    if len(figsize) != 2:
        raise ValueError("figsize must contain exactly two values: [width, height].")
    width, height = (float(value) for value in figsize)
    if width <= 0 or height <= 0:
        raise ValueError("figsize values must be positive.")
    return width, height


def _greenwell_heatmap_plot_settings(config: dict):
    plot_cfg = config.get("greenwell_plot", {}) or {}
    style = str(config.get("greenwell_plot_style", plot_cfg.get("style", "artemis"))).lower()

    if style == "compact":
        figsize = _normalize_figsize(plot_cfg.get("figsize", (3.25, 3.0)))
        fontsize = float(plot_cfg.get("fontsize", plot_cfg.get("font_size", 11)))
        kwargs = {
            "interaction_color_map": plot_cfg.get("interaction_cmap", "Blues"),
            "importance_color_map": plot_cfg.get("importance_cmap", "YlOrBr"),
        }
    elif style == "artemis":
        figsize = _normalize_figsize(plot_cfg.get("figsize", (12, 10)))
        fontsize = plot_cfg.get("fontsize", plot_cfg.get("font_size", None))
        kwargs = {}
        if "interaction_cmap" in plot_cfg:
            kwargs["interaction_color_map"] = plot_cfg["interaction_cmap"]
        if "importance_cmap" in plot_cfg:
            kwargs["importance_color_map"] = plot_cfg["importance_cmap"]
    else:
        raise ValueError("greenwell_plot_style must be 'artemis' or 'compact'.")

    if fontsize is not None:
        fontsize = float(fontsize)
        if fontsize <= 0:
            raise ValueError("greenwell plot fontsize must be positive.")

    return figsize, fontsize, kwargs


_GREENWELL_INTERACTION_LABEL = "Greenwell interaction"
_GREENWELL_IMPORTANCE_LABEL = "CV importance"
_GREENWELL_DEFAULT_STRIP_PREFIXES = ["Dihedral_", "Bond_", "Angle_", "Agle_"]


def _clean_greenwell_cv_label(cv, strip_prefixes=None, config=None) -> str:
    label = str(cv)
    formatted = get_cv_label(label, config, mode="feature")
    if label in validate_cv_label_overrides(config) or formatted != label:
        return formatted
    for prefix in strip_prefixes or _GREENWELL_DEFAULT_STRIP_PREFIXES:
        if label.startswith(prefix):
            label = label[len(prefix):]
    return label


def _greenwell_display_tables(ovo: pd.DataFrame, feature_importance: pd.DataFrame, config: dict):
    plot_cfg = config.get("greenwell_plot", {}) or {}
    strip_prefixes = plot_cfg.get("strip_prefixes", _GREENWELL_DEFAULT_STRIP_PREFIXES)

    ovo_plot = ovo.loc[:, ~ovo.columns.astype(str).str.startswith("Unnamed:")].copy()
    score_cols = [col for col in ovo_plot.columns if col not in {"Feature 1", "Feature 2"}]
    if not score_cols:
        raise ValueError("Greenwell OVO table must include an interaction-score column.")
    score_col = score_cols[0]

    ovo_plot["CV1"] = ovo_plot["Feature 1"].map(lambda cv: _clean_greenwell_cv_label(cv, strip_prefixes, config))
    ovo_plot["CV2"] = ovo_plot["Feature 2"].map(lambda cv: _clean_greenwell_cv_label(cv, strip_prefixes, config))
    ovo_plot[_GREENWELL_INTERACTION_LABEL] = ovo_plot[score_col]
    ovo_plot = ovo_plot[["CV1", "CV2", _GREENWELL_INTERACTION_LABEL]]

    importance_plot = feature_importance.copy()
    importance_plot["Feature"] = importance_plot["Feature"].map(
        lambda cv: _clean_greenwell_cv_label(cv, strip_prefixes, config)
    )

    return ovo_plot, importance_plot


def _remove_first_row_heatmap_annotations(ax):
    for text in ax.texts:
        _, y = text.get_position()
        if 0.0 <= y <= 1.0:
            text.set_text("")


def _relabel_greenwell_colorbars(fig):
    for ax in fig.axes[1:]:
        ylabel = ax.get_ylabel()
        if ylabel == "Feature importance":
            ax.set_ylabel(_GREENWELL_IMPORTANCE_LABEL)
        elif ylabel == "Greenwell Variable Interaction Measure":
            ax.set_ylabel(_GREENWELL_INTERACTION_LABEL)


def _space_greenwell_colorbars(fig, min_gap: float):
    cbar_axes = sorted(fig.axes[1:], key=lambda axis: axis.get_position().x0)
    if len(cbar_axes) < 2:
        return

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_fig_coords = fig.transFigure.inverted()
    previous_label = cbar_axes[0].yaxis.label
    previous_label_bbox = to_fig_coords.transform_bbox(
        previous_label.get_window_extent(renderer)
    )
    for cbar_ax in cbar_axes[1:]:
        bbox = cbar_ax.get_position()
        overlap = previous_label_bbox.x1 + min_gap - bbox.x0
        if overlap > 0:
            cbar_ax.set_position([bbox.x0 + overlap, bbox.y0, bbox.width, bbox.height])
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()

        previous_label_bbox = to_fig_coords.transform_bbox(
            cbar_ax.yaxis.label.get_window_extent(renderer)
        )


def _greenwell_ordered_heatmap_labels(ovo_plot: pd.DataFrame, importance_plot: pd.DataFrame, asc_order: bool):
    ovo_reverse = ovo_plot.copy()
    ovo_reverse["CV1"], ovo_reverse["CV2"] = ovo_reverse["CV2"], ovo_reverse["CV1"]
    all_features = list(dict.fromkeys(ovo_plot["CV1"].tolist() + ovo_plot["CV2"].tolist()))
    importance_by_feature = importance_plot.set_index("Feature")["Importance"]
    diagonal = pd.DataFrame(
        {
            "CV1": all_features,
            "CV2": all_features,
            _GREENWELL_INTERACTION_LABEL: [importance_by_feature.loc[feature] for feature in all_features],
        }
    )
    matrix = pd.concat([ovo_plot, ovo_reverse, diagonal]).pivot_table(
        _GREENWELL_INTERACTION_LABEL,
        "CV1",
        "CV2",
        aggfunc="first",
    )
    feature_importance = pd.Series(np.diag(matrix), index=matrix.index)
    lambda_1 = feature_importance.max()
    lambda_2 = matrix.max().max()
    features = list(matrix.index)
    scores = {}
    for feature in features:
        other_features = features.copy()
        other_features.remove(feature)
        scores[feature.lower()] = (
            feature_importance[feature] / lambda_1
            + max(matrix[feature][other_features]) / lambda_2
        )
    return list(
        matrix.sort_index(
            key=lambda index: [scores[feature.lower()] for feature in index],
            ascending=asc_order,
        ).index
    )


def _finish_greenwell_compact_heatmap(fig, ax, labels, config: dict):
    plot_cfg = config.get("greenwell_plot", {}) or {}
    labelpad = float(plot_cfg.get("colorbar_labelpad", 1.0))
    colorbar_min_gap = float(plot_cfg.get("colorbar_min_gap", 0.03))
    positions = np.arange(len(labels)) + 0.5
    ax.set_title("")
    ax.set_xlabel("CV2")
    ax.set_ylabel("CV1")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_yticks(positions)
    ax.set_yticklabels([])
    _remove_first_row_heatmap_annotations(ax)
    _relabel_greenwell_colorbars(fig)
    for cbar_ax in fig.axes[1:]:
        cbar_ax.yaxis.labelpad = labelpad
    _space_greenwell_colorbars(fig, colorbar_min_gap)


def _plot_greenwell_heatmap(greenwell_method, config: dict, figsize, kwargs):
    style = str(config.get("greenwell_plot_style", config.get("greenwell_plot", {}).get("style", "artemis"))).lower()
    if style != "compact":
        greenwell_method.plot(vis_type="heatmap", figsize=figsize, **kwargs)
        return

    ovo_plot, importance_plot = _greenwell_display_tables(
        greenwell_method.ovo,
        greenwell_method.feature_importance,
        config,
    )
    interactions_ascending_order = getattr(greenwell_method, "_interactions_ascending_order", False)
    ordered_labels = _greenwell_ordered_heatmap_labels(
        ovo_plot,
        importance_plot,
        interactions_ascending_order,
    )
    old_visualizer_method = greenwell_method.visualizer.method
    greenwell_method.visualizer.method = _GREENWELL_INTERACTION_LABEL
    try:
        greenwell_method.visualizer.plot(
            ovo_plot,
            "heatmap",
            feature_importance=importance_plot,
            title="default",
            figsize=figsize,
            interactions_ascending_order=interactions_ascending_order,
            importance_ascending_order=getattr(
                getattr(greenwell_method, "_feature_importance_obj", None),
                "importance_ascending_order",
                False,
            ),
            _feature_column_name_1="CV1",
            _feature_column_name_2="CV2",
            **kwargs,
        )
    finally:
        greenwell_method.visualizer.method = old_visualizer_method

    fig = plt.gcf()
    if fig.axes:
        ax = fig.axes[0]
        _finish_greenwell_compact_heatmap(fig, ax, ordered_labels, config)


def _load_importance_scores(path) -> pd.Series:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Importance file not found: {path}")

    print(f"Loading feature-importance table for clustering: {path}")
    return _importance_scores_from_frame(pd.read_csv(path))


def _elbow_importance_curve(scores: pd.Series):
    scores = scores.dropna().astype(float)
    scores = scores[np.isfinite(scores)]
    if scores.empty:
        return None

    sorted_scores = scores.sort_values(ascending=False)
    values = sorted_scores.to_numpy()
    if len(values) <= 2 or values[0] == values[-1]:
        elbow_idx = len(values) - 1
        return sorted_scores, elbow_idx, float(values[elbow_idx])

    y = (values - values[-1]) / (values[0] - values[-1])
    x = np.linspace(0.0, 1.0, len(values))
    points = np.column_stack([x, y])
    start = points[0]
    end = points[-1]
    line = end - start
    line_norm = np.linalg.norm(line)
    distances = np.abs(
        line[0] * (start[1] - points[:, 1])
        - (start[0] - points[:, 0]) * line[1]
    ) / line_norm
    distances[0] = 0.0
    distances[-1] = 0.0

    elbow_idx = int(np.argmax(distances))
    if distances[elbow_idx] <= np.finfo(float).eps:
        elbow_idx = len(values) - 1
    return sorted_scores, elbow_idx, float(values[elbow_idx])


def _elbow_importance_cutoff(scores: pd.Series):
    curve = _elbow_importance_curve(scores)
    if curve is None:
        return None
    _, _, cutoff = curve
    return cutoff


def _plot_importance_elbow(scores: pd.Series, cutoff: float, path: str, font_path=None, layout_config=None):
    curve = _elbow_importance_curve(scores)
    if curve is None:
        return

    sorted_scores, elbow_idx, elbow_cutoff = curve
    values = sorted_scores.to_numpy()
    ranks = np.arange(1, len(values) + 1)
    keep_count = int(np.sum(values >= cutoff))

    set_plot_style(layout_config if layout_config is not None else font_path)
    fig, ax = publication_subplots(
        layout_config, figsize=(6.5, 4.0), axes_aspect=6.5 / 4.0
    )
    linewidth = plot_linewidth(layout_config, default=1.5)
    guide_linewidth = plot_linewidth(layout_config, "guide_linewidth", 1.0)
    ax.plot(ranks, values, marker="o", markersize=4, lw=linewidth, color="#0072B2")
    ax.scatter(
        ranks[elbow_idx],
        elbow_cutoff,
        s=42,
        color="#D55E00",
        zorder=3,
        label=f"elbow = {elbow_cutoff:g}",
    )
    ax.axhline(
        cutoff,
        color="0.35",
        lw=plot_linewidth(layout_config, "cutoff_linewidth", 1.2),
        linestyle="--",
        label=f"cutoff = {cutoff:g}",
    )
    if keep_count > 0:
        ax.axvline(keep_count, color="0.65", lw=guide_linewidth, linestyle=":")
    ax.set_xlabel("Feature rank by importance")
    ax.set_ylabel("Importance")
    ax.set_title("Cluster importance elbow")
    ax.legend(frameon=False)
    save_figure(fig, path, layout_config, dpi=150)
    plt.close(fig)
    print(f"Saved importance elbow plot: {path}")


def _importance_cutoff(
    scores: pd.Series,
    *,
    min_importance=None,
    relative_min=None,
    quantile=None,
    use_elbow=False,
):
    cutoffs = []
    if min_importance is not None:
        cutoffs.append(float(min_importance))
    if relative_min is not None:
        max_score = float(scores.max()) if len(scores) else 0.0
        cutoffs.append(float(relative_min) * max_score)
    if quantile is not None:
        cutoffs.append(float(scores.quantile(float(quantile))))
    if use_elbow:
        elbow_cutoff = _elbow_importance_cutoff(scores)
        if elbow_cutoff is not None:
            cutoffs.append(elbow_cutoff)
    return max(cutoffs) if cutoffs else None


def _filter_interactions_by_importance(
    corr_abs: pd.DataFrame,
    importance_scores: pd.Series,
    *,
    min_importance=None,
    relative_min=None,
    quantile=None,
    use_elbow=False,
    pair_partner=None,
    elbow_plot_path=None,
    font_path=None,
    layout_config=None,
):
    cutoff = _importance_cutoff(
        importance_scores,
        min_importance=min_importance,
        relative_min=relative_min,
        quantile=quantile,
        use_elbow=use_elbow,
    )
    if cutoff is None:
        return corr_abs

    if use_elbow and elbow_plot_path is not None:
        _plot_importance_elbow(importance_scores, cutoff, elbow_plot_path, font_path=font_path, layout_config=layout_config)

    cvs = list(corr_abs.columns)
    score_by_cv = {
        cv: _importance_score_for_feature(importance_scores, cv)
        for cv in cvs
    }
    missing = [cv for cv, score in score_by_cv.items() if score is None]
    if missing:
        warnings.warn(
            "No importance score was found for some interaction features; "
            f"keeping them during clustering: {missing}",
            UserWarning,
            stacklevel=2,
        )

    keep = [
        cv
        for cv in cvs
        if score_by_cv[cv] is None or score_by_cv[cv] >= cutoff
    ]
    if pair_partner:
        keep_set = set(keep)
        for cv in list(keep_set):
            partner = pair_partner.get(cv)
            if partner in cvs:
                keep_set.add(partner)
        keep = [cv for cv in cvs if cv in keep_set]

    dropped = [cv for cv in cvs if cv not in keep]
    if not keep:
        raise ValueError(
            "Cluster importance filter removed every feature. "
            "Lower cluster_importance_min, cluster_importance_relative_min, "
            "or cluster_importance_quantile."
        )

    print(
        "Cluster importance filter kept "
        f"{len(keep)}/{len(cvs)} features (cutoff={cutoff:g}); "
        f"dropped {len(dropped)}."
    )
    return corr_abs.loc[keep, keep]


def _cluster_importance_scores_or_raise(enabled, importance_scores):
    if enabled and importance_scores is None:
        raise ValueError(
            "cluster_importance_filter requires importance scores. "
            "Set importance_method (for example 'pd') or cluster_importance_path."
        )
    return importance_scores if enabled else None


def _cluster_interactions(
    corr_abs,
    *,
    clustering_method,
    resolution,
    resolution_scan_config=None,
    random_seed,
    out_dir,
    label,
    pair_partner=None,
    importance_scores=None,
    graph_importance_scores=None,
    cluster_importance_min=None,
    cluster_importance_relative_min=None,
    cluster_importance_quantile=None,
    cluster_importance_elbow=False,
    cluster_importance_elbow_plot_path=None,
    font_path=None,
    layout_config=None,
):
    cvs = list(corr_abs.columns)
    if pair_partner is None:
        pair_partner = _build_pair_partners(cvs)
    if (
        importance_scores is not None
        and cluster_importance_elbow
        and cluster_importance_elbow_plot_path is None
    ):
        cluster_importance_elbow_plot_path = os.path.join(
            out_dir,
            f"{label}_importance_elbow.png",
        )

    if importance_scores is not None:
        corr_abs = _filter_interactions_by_importance(
            corr_abs,
            importance_scores,
            min_importance=cluster_importance_min,
            relative_min=cluster_importance_relative_min,
            quantile=cluster_importance_quantile,
            use_elbow=cluster_importance_elbow,
            pair_partner=pair_partner,
            elbow_plot_path=cluster_importance_elbow_plot_path,
            font_path=font_path,
            layout_config=layout_config,
        )

    clusters_path = os.path.join(out_dir, f"{label}_clusters.txt")
    cvs = list(corr_abs.columns)

    if clustering_method == "louvain":
        label_scores = graph_importance_scores
        if label_scores is None:
            label_scores = importance_scores
        if resolution is None:
            clusters = _louvain_resolution_scan(
                cvs,
                corr_abs,
                pair_partner,
                _resolution_scan_values(resolution_scan_config or {}),
                out_dir=out_dir,
                label=label,
                random_state=random_seed,
                importance_scores=label_scores,
                stability_min=float((resolution_scan_config or {}).get("resolution_scan_stability_min", 0.95)),
                font_path=font_path,
                layout_config=layout_config,
            )
        else:
            clusters = _louvain_select(
                cvs=cvs,
                corr_abs=corr_abs,
                pair_partner=pair_partner,
                resolution=resolution,
                graph_path=os.path.join(out_dir, f"{label}_louvain_graph.pdf"),
                clusters_path=clusters_path,
                random_state=random_seed,
                importance_scores=label_scores,
            )
    else:
        raise ValueError(
            f"Unknown clustering_method '{clustering_method}'. "
            "Only 'louvain' is supported."
        )

    print(f"Found {len(clusters)} clusters via '{clustering_method}'.")
    return clusters

def _calc_committors_id(model, positions, device="cpu"):
    # convert the input to pytorch tensor
    input_tensor = torch.tensor(positions.values, dtype=torch.float, device=device)
    # predict the output using the model

    output_tensor = model.forward_id(input_tensor)

    nn_results = output_tensor.cpu().detach().numpy().flatten()
    return nn_results
 
def _calc_committors_sig(model, positions, device="cpu"):
    # convert the input to pytorch tensor
    input_tensor = torch.tensor(positions.values, dtype=torch.float, device=device)
    # predict the output using the model
    output_tensor = model(input_tensor)

    nn_results = output_tensor.cpu().detach().numpy().flatten()
    return nn_results

# ─────────────────────────────────────────────
# 1. Gradient Computation
# ─────────────────────────────────────────────

def compute_gradients(model: torch.nn.Module, traj: pd.DataFrame, device: str = "cpu"):
    """
    Forward pass + autograd to get ∂output/∂input for every sample.

    Returns
    -------
    outputs_np : np.ndarray, shape (N,)
    grads_np   : np.ndarray, shape (N, F)
    """
    inputs = torch.tensor(traj.values, dtype=torch.float32, device=device, requires_grad=True)

    outputs = model.forward_id(inputs)                   # (N,) or (N,1)
    outputs.backward(torch.ones_like(outputs))

    outputs_np = outputs.detach().cpu().numpy().flatten()
    grads_np   = inputs.grad.detach().cpu().numpy()      # (N, F)
    return outputs_np, grads_np

# ─────────────────────────────────────────────
# 2. Binning
# ─────────────────────────────────────────────

def bin_samples(outputs_np: np.ndarray, n_bins: int):
    """
    Divide samples into equal-width bins by model output value.

    Returns
    -------
    bin_indices : np.ndarray, shape (N,)   integer bin id per sample
    bin_edges   : np.ndarray, shape (n_bins+1,)
    bin_labels  : list[str]
    """
    bin_edges   = np.linspace(outputs_np.min(), outputs_np.max(), n_bins + 1)
    bin_indices = np.clip(np.digitize(outputs_np, bin_edges[:-1]) - 1, 0, n_bins - 1)
    bin_labels  = [f"[{bin_edges[i]:.3f}, {bin_edges[i+1]:.3f})" for i in range(n_bins)]
    return bin_indices, bin_edges, bin_labels

# ─────────────────────────────────────────────
# 4. Gradient Correlation
# ─────────────────────────────────────────────

def compute_gradient_correlations(
    grads_np:     np.ndarray,
    bin_indices:  np.ndarray,
    feature_names: list[str],
    bin_labels:   list[str],
    n_bins:       int,
) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """
    Pearson correlation between feature gradients, globally and per bin.

    Returns
    -------
    global_corr : pd.DataFrame  (F, F)
    bin_corrs   : list of pd.DataFrame, one per bin (None if empty)
    """
    global_corr = pd.DataFrame(grads_np, columns=feature_names).corr()

    bin_corrs = []
    for b in range(n_bins):
        mask = bin_indices == b
        if mask.any():
            bin_corrs.append(
                pd.DataFrame(grads_np[mask], columns=feature_names).corr()
            )
        else:
            bin_corrs.append(None)

    return global_corr, bin_corrs



# ─────────────────────────────────────────────
# 6. Feature Selection & Grouping
# ─────────────────────────────────────────────

def select_and_group_features(
    global_importance: pd.Series,
    global_corr:       pd.DataFrame,
    importance_quantile: float = 0.5,
    corr_threshold:      float = 0.7,
) -> tuple[list[str], dict[int, list[str]], list[str]]:
    """
    Step A – Relevance filter
        Keep features whose global importance is above `importance_quantile`.

    Step B – Redundancy grouping
        Within the relevant set, cluster by gradient-correlation distance.
        Features with |corr| > corr_threshold are considered redundant.

    Step C – Representative selection
        From each cluster keep the most important feature.

    Returns
    -------
    relevant_features   : list[str]   features passing the importance threshold
    feature_groups      : dict        {cluster_id: [feature_names]}
    representative_features : list[str]  one per cluster (highest importance)
    """
    # A – relevance
    cutoff           = global_importance.quantile(importance_quantile)
    relevant_features = global_importance[global_importance >= cutoff].index.tolist()

    if len(relevant_features) < 2:
        return relevant_features, {0: relevant_features}, relevant_features

    # B – cluster by correlation distance among relevant features
    sub_corr   = global_corr.loc[relevant_features, relevant_features].abs()
    dist_matrix = 1.0 - sub_corr.values
    np.fill_diagonal(dist_matrix, 0.0)

    # Ensure symmetry and non-negativity (numerical safety)
    dist_matrix = np.clip((dist_matrix + dist_matrix.T) / 2, 0, None)

    condensed   = squareform(dist_matrix, checks=False)
    Z           = linkage(condensed, method="average")

    max_dist     = 1.0 - corr_threshold
    cluster_ids  = fcluster(Z, t=max_dist, criterion="distance")

    feature_groups: dict[int, list[str]] = {}
    for feat, cid in zip(relevant_features, cluster_ids):
        feature_groups.setdefault(int(cid), []).append(feat)

    # C – pick representative (highest global importance per cluster)
    representative_features = [
        max(members, key=lambda f: global_importance[f])
        for members in feature_groups.values()
    ]

    return relevant_features, feature_groups, representative_features

def _run_pd(config, model, traj, out_dir, label, top_k=10):
    device = config.get("device", "cpu")
    random_seed = config.get("random_seed", None)
    #X = torch.tensor(traj.sample(100).values, dtype=torch.float, device=device)
    paired_cvs = _build_pair_partners(traj.columns)
    importance_method = PartialDependenceBasedImportance()
    predict_committors = partial(_calc_committors_id, device=device)
    importance = importance_method.importance(model.to(device), X = traj.sample(config.get("n_samples", 10000), random_state=random_seed), predict_function=predict_committors, show_progress=True, batchsize=config.get("batchsize", 2000))
    #importance_method.plot(vis_type='heatmap', figsize=(12, 10))
    importance.to_csv(os.path.join(out_dir, f"{label}_pd.csv"))
    #selected_cvs = set([feature.replace('_sin', '').replace('_cos', '') for feature in importance["Feature"].iloc[:top_k]])
    selected_cvs, plot_importance = _paired_top_importance_rows(
        importance,
        "Feature",
        top_k,
        paired_cvs,
        available_features=traj.columns,
    )
    pd.DataFrame({"selected_cv": selected_cvs}).to_csv(os.path.join(out_dir,f"{label}_pd_selected_cvs.csv"), index=False)
    sns.barplot(plot_importance, x="Feature", y="Importance")
    plt.xticks(rotation=70)
    save_figure(plt.gcf(), os.path.join(out_dir, f"{label}_pd.pdf"), config)
    plt.clf()
    return importance, importance_method

def _run_qgrad(config, model, traj, out_dir, label, top_k=10):
    device = config.get("device", "cpu")
    aggregate_angles = config.get("qgrad_group_angle_pairs", True)
    #X = torch.tensor(traj.sample(100).values, dtype=torch.float, device=device)
    qs, qgrads = compute_gradients(model, traj, device)

    feature_names = traj.columns
    plot_style = config.get("plot_style", {}) if isinstance(config.get("plot_style"), dict) else {}
    sns.set_theme(font_scale=config.get("qgrad_font_scale", plot_style.get("font_scale", 0.5)))
    importance = _angle_tangential_qgrad_importance(
        qgrads,
        traj,
        feature_names,
        aggregate_angles=aggregate_angles,
    )
    print(importance)
    importance.to_csv(os.path.join(out_dir, f"{label}_qgrad.csv"))
    sns.barplot(importance.iloc[:top_k], x="CV", y="qgrad")
    plt.xticks(rotation=70)
    #plt.tight_layout()
    save_figure(plt.gcf(), os.path.join(out_dir, f"{label}_qgrad.pdf"), config)
    plt.clf()
    return importance, None

def compute_importance(config, model, traj, out_dir, label,
    method="pd", top_k=10
) -> pd.DataFrame:
    """
    """
    methods = {
        'pd': _run_pd,
        'qgrad': _run_qgrad,
    }
    
    if method not in methods:
        raise ValueError(f"Unknown method '{method}'. Available: {list(methods.keys())}")
    
    # Dispatch to the specific function
    print(f"--- Computing Internals using Method: {method.upper()} ---")

    set_plot_style(config)
    return methods[method](config, model, traj, out_dir=out_dir, label=label, top_k=top_k)

def _run_nid(config, model, traj, out_dir, label, top_k=10, pd_calculator=None, features=None):
    # Neural Interaction Detection is not on PyPI: point nid_path at a local checkout.
    nid_path = config.get("nid_path")
    if nid_path and os.path.isdir(nid_path) and nid_path not in sys.path:
        sys.path.append(nid_path)

    try:
        from neural_interaction_detection import get_interactions
    except ImportError as exc:
        raise ImportError(
            "The 'nid' method needs the Neural Interaction Detection code; set "
            "nid_path to a local checkout of it."
        ) from exc
    from multilayer_perceptron import get_weights
    from utils import plot_anyorder_interactions, plot_pairwise_interactions
    model_weights = get_weights(model)
    anyorder_interactions = get_interactions(model_weights, one_indexed=True)
    pairwise_interactions = get_interactions(model_weights, pairwise=True, one_indexed=True)
    #print_rankings(pairwise_interactions, anyorder_interactions, top_k=10, spacing=14)
    #print_rankings_labelled(pairwise_interactions, anyorder_interactions, traj.columns, top_k=10, spacing=14)
    plot_anyorder_interactions(anyorder_interactions, traj.columns, top_k=top_k, out_path=os.path.join(out_dir, f"{label}_anyorder_interactions.png"))
    plot_pairwise_interactions(pairwise_interactions, traj.columns, top_k=top_k, out_path=os.path.join(out_dir, f"{label}_pairwise_interactions.png"))
    return


def _run_greenwell(config, model, traj, out_dir, label, pd_calculator=None, features=None):
    device = config.get("device", "cpu")
    random_seed = config.get("random_seed", None)
    n_samples = config.get("interaction_n_samples", config.get("n_samples", 10000))
    #X = torch.tensor(traj.sample(100).values, dtype=torch.float, device=device)
    grenwell_method = GreenwellMethod()
    predict_committors = partial(_calc_committors_id, device=device)
    if features is not None:
        print(f"Greenwell feature screen: {len(features)} features -> {len(features) * (len(features) - 1) // 2} pairs.")
    X = traj if n_samples is None else traj.sample(min(n_samples, len(traj)), random_state=random_seed)
    grenwell_method.fit(model.to(device), X=X, features=features, predict_function=predict_committors, show_progress=True,
                         #pd_calculator=pd_calculator,
                           batchsize=config.get("batchsize", 2000))
    grenwell_method.ovo.to_csv(os.path.join(out_dir, f"{label}_greenwell_ovo.csv"))
    grenwell_method.feature_importance.to_csv(os.path.join(out_dir, f"{label}_greenwell_importance.csv"))
    heatmap_figsize, heatmap_fontsize, heatmap_kwargs = _greenwell_heatmap_plot_settings(config)
    with plt.rc_context({"font.size": heatmap_fontsize} if heatmap_fontsize is not None else {}):
        _plot_greenwell_heatmap(grenwell_method, config, heatmap_figsize, heatmap_kwargs)
    #plt.tight_layout()
    save_figure(plt.gcf(), os.path.join(out_dir, f"{label}_greenwell.pdf"), config)
    plt.clf()

    try:
        grenwell_method.plot_zenplot()
        save_figure(plt.gcf(), os.path.join(out_dir, f"{label}_greenwell_zenplot.pdf"), config)
    except:
        pass
    plt.clf()

    try:
        grenwell_method.plot("graph", threshold_relevant_interaction=0.2)
        save_figure(plt.gcf(), os.path.join(out_dir, f"{label}_greenwell_graph.pdf"), config)
        plt.clf()
    except:
        pass
    return _build_corr_abs(grenwell_method.ovo)

def _run_hstat(config, model, traj, out_dir, label, pd_calculator=None, features=None):
    device = config.get("device", "cpu")
    random_seed = config.get("random_seed", None)
    #X = torch.tensor(traj.sample(100).values, dtype=torch.float, device=device)
    hstat_method = FriedmanHStatisticMethod()
    predict_committors = partial(_calc_committors_id, device=device)
    hstat_method.fit(model.to(device), X = traj.sample(config.get("n_samples", 10000), random_state=random_seed), predict_function=predict_committors, show_progress=True, pd_calculator=pd_calculator, batchsize=config.get("batchsize", 2000))
    hstat_method.plot(vis_type='heatmap', figsize=(12, 10))
    #plt.tight_layout()
    save_figure(plt.gcf(), os.path.join(out_dir, f"{label}_hstat.pdf"), config)
    plt.clf()
    return


def compute_interactions(config, model, traj, out_dir, label,
    method="nid", pd_calculator=None, features=None
) -> pd.DataFrame:
    """
    """
    methods = {
        'nid': _run_nid,
        'greenwell': _run_greenwell, 
        #'shap_inter': _run_shap_inter,  
        'hstat': _run_hstat,
    }
    
    if method not in methods:
        raise ValueError(f"Unknown method '{method}'. Available: {list(methods.keys())}")
    
    # Dispatch to the specific function
    print(f"--- Computing Internals using Method: {method.upper()} ---")
    return methods[method](config, model, traj, out_dir=out_dir, label=label, pd_calculator=pd_calculator, features=features)

# ─────────────────────────────────────────────
# 8. Public Entry Point
# ─────────────────────────────────────────────

def sensitivity_analysis(config: dict) -> dict:
    """
    Full sensitivity-analysis pipeline.

    Config keys
    -----------
    label               : str
    model_fn            : str   path to TorchScript model
    traj_fn_pattern     : str   glob pattern for CSV trajectory files
    cvs                 : list[str] | None   feature columns (auto-detected if None)
    out_dir             : str
    interaction_ovo_path: str | None  existing Greenwell OVO CSV to cluster without recomputing interactions
    n_bins              : int   (default 20)
    importance_quantile : float (default 0.5)  threshold for feature relevance
    corr_threshold      : float (default 0.7)  |corr| above which features are redundant
    dep_threshold       : float (default 0.3)  threshold for dependency score
    device              : str   (default "cpu")
    qgrad_group_angle_pairs : bool (default True)  for importance_method="qgrad",
        compute sin/cos angle-pair sensitivity as mean(abs(dq/dtheta)) using
        dq/dtheta = dq/dsin * cos(theta) - dq/dcos * sin(theta)
    interaction_top_k : int | None  restrict fresh interaction computation to
        the top pair-complete importance features; for sin/cos-only dihedrals,
        20 means 10 dihedrals
    interaction_n_samples : int | None  sample size for fresh interaction
        computation; defaults to n_samples
    clustering_method   : str | None  "louvain" (default None, skip)
    resolution          : float | None  Louvain resolution; null/missing runs a scan
    resolution_scan     : list[float] | None  optional explicit Louvain scan grid
    resolution_scan_min : float (default 0.2)  scan lower bound when resolution_scan is unset
    resolution_scan_max : float (default 2.0)  scan upper bound when resolution_scan is unset
    resolution_scan_steps : int (default 10)  scan grid size when resolution_scan is unset
    resolution_scan_stability_min : float (default 0.95)  adjacent adjusted
        Rand index needed to treat neighboring resolutions as a stable plateau
    cluster_importance_filter : bool (default False) exclude low-importance features before clustering
    cluster_importance_path : str | None  CSV with Feature/Importance or CV/qgrad columns
    cluster_importance_min : float | None  absolute minimum score to keep
    cluster_importance_relative_min : float | None  fraction of max importance to keep
    cluster_importance_quantile : float | None  quantile cutoff to keep
    cluster_importance_elbow : bool | None  use an elbow cutoff; defaults to true
        when cluster_importance_filter is true and no explicit cutoff is set
    cluster_importance_elbow_plot_path : str | None  override elbow plot output path
    random_seed         : int | None  seed for subsampling and Louvain clustering

    Returns
    -------
    dict with keys:
        global_importance, bin_importance,
        global_corr, bin_corrs,
        dependencies,
        relevant_features, feature_groups, representative_features,
        clusters
    """
    label               = config.get("label",               "sensitivity")
    cvs                 = config.get("cvs",                 None)
    out_dir             = config.get("out_dir",             "./output/")
    device              = config.get("device",              "cpu")
    font_path           = config.get("font_path",           None)
    importance_method   = config.get("importance_method",   None)
    interaction_method  = config.get("interaction_method",  None)
    top_k               = config.get("top_k",               10)
    interaction_top_k   = config.get("interaction_top_k",   None)
    clustering_method   = config.get("clustering_method",   None)
    resolution          = config.get("resolution",          None)
    random_seed         = config.get("random_seed",          None)
    cluster_importance_filter = config.get("cluster_importance_filter", False)
    cluster_importance_path = config.get("cluster_importance_path", None)
    cluster_importance_min = config.get("cluster_importance_min", None)
    cluster_importance_relative_min = config.get("cluster_importance_relative_min", None)
    cluster_importance_quantile = config.get("cluster_importance_quantile", None)
    cluster_importance_elbow = config.get("cluster_importance_elbow", None)
    cluster_importance_elbow_plot_path = config.get("cluster_importance_elbow_plot_path", None)
    interaction_ovo_path = _first_existing_interaction_path(config)
    explicit_importance_cutoff = any(
        value is not None
        for value in (
            cluster_importance_min,
            cluster_importance_relative_min,
            cluster_importance_quantile,
        )
    )
    if cluster_importance_elbow is None:
        cluster_importance_elbow = cluster_importance_filter and not explicit_importance_cutoff
    if "cluster_threshold" in config and clustering_method is not None:
        warnings.warn(
            "cluster_threshold is ignored for sensitivity clustering. "
            "Use resolution, or set resolution: null to run a resolution scan.",
            UserWarning,
            stacklevel=2,
        )

    os.makedirs(out_dir, exist_ok=True)

    results = {}
    interactions = None
    importance_scores = None
    interaction_features = None
    if interaction_ovo_path:
        interactions = _load_existing_interactions(interaction_ovo_path)
        results["interactions"] = interactions
    if cluster_importance_path:
        importance_scores = _load_importance_scores(cluster_importance_path)

    needs_model_or_traj = importance_method is not None or (
        interaction_method is not None and interactions is None
    )
    if not needs_model_or_traj:
        pair_partner = _build_pair_partners(list(interactions.columns)) if interactions is not None else {}
        if clustering_method is not None:
            if interactions is None:
                warnings.warn(
                    "clustering_method is set but no interactions were computed or loaded. "
                    "Set interaction_method or interaction_ovo_path.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                clusters = _cluster_interactions(
                    interactions,
                    clustering_method=clustering_method,
                    resolution=resolution,
                    resolution_scan_config=config,
                    random_seed=random_seed,
                    out_dir=out_dir,
                    label=label,
                    pair_partner=pair_partner,
                    importance_scores=_cluster_importance_scores_or_raise(
                        cluster_importance_filter,
                        importance_scores,
                    ),
                    graph_importance_scores=importance_scores,
                    cluster_importance_min=cluster_importance_min,
                    cluster_importance_relative_min=cluster_importance_relative_min,
                    cluster_importance_quantile=cluster_importance_quantile,
                    cluster_importance_elbow=cluster_importance_elbow,
                    cluster_importance_elbow_plot_path=cluster_importance_elbow_plot_path,
                    font_path=font_path,
                    layout_config=config,
                )
                results["clusters"] = clusters
        return results

    model_fn            = config["model_fn"]
    traj_fn_pattern     = config["traj_fn_pattern"]

    # ── Load model ──────────────────────────────────────────────────────────
    model = torch.jit.load(model_fn, map_location=device).to(torch.float)
    model.eval()

    # ── Load trajectory ─────────────────────────────────────────────────────
    traj_fns = sorted(glob.glob(traj_fn_pattern))
    if not traj_fns:
        raise FileNotFoundError(f"No files matched: {traj_fn_pattern}")

    traj = (
        pd.read_csv(traj_fns[0])
        if len(traj_fns) == 1
        else pd.concat([pd.read_csv(f) for f in traj_fns], ignore_index=True)
    )

    cvs = _get_cvs(cvs, traj)

    pair_partner = _build_pair_partners(cvs)

    traj = traj[cvs].reset_index(drop=True)
    feature_names = cvs

    print(f"Loaded {len(traj):,} samples × {len(feature_names)} features.")

    # ── Importance ──────────────────────────────────────────────────────────
    if importance_method is not None:
        importance, importance_model = compute_importance(
            config, model, traj,
            out_dir=out_dir, label=label,
            method=importance_method, top_k=top_k,
        )
        results["importance"] = importance
        if importance_scores is None:
            importance_scores = _importance_scores_from_frame(importance)
        if interaction_top_k is not None:
            feature_col = _importance_feature_column(importance)
            interaction_features, _ = _paired_top_importance_rows(
                importance,
                feature_col,
                int(interaction_top_k),
                pair_partner,
                available_features=feature_names,
            )
            if not interaction_features:
                raise ValueError("interaction_top_k selected no features for interaction computation.")
            results["interaction_features"] = interaction_features

    # ── Interactions ────────────────────────────────────────────────────────
    if interaction_method is not None and interactions is None:
        print("Computing feature interactions…")
        interactions = compute_interactions(
            config, model, traj,
            out_dir=out_dir, label=label,
            method=interaction_method, pd_calculator=None,
            features=interaction_features,
        )
        results["interactions"] = interactions

    # ── Clustering ──────────────────────────────────────────────────────────
    clusters = None
    if clustering_method is not None:
        if interactions is None:
            warnings.warn(
                "clustering_method is set but no interactions were computed or loaded "
                "(interaction_method and interaction_ovo_path are both unset). Skipping clustering.",
                UserWarning,
                stacklevel=2,
            )
        else:
            clusters = _cluster_interactions(
                interactions,
                clustering_method=clustering_method,
                resolution=resolution,
                resolution_scan_config=config,
                random_seed=random_seed,
                out_dir=out_dir,
                label=label,
                pair_partner=pair_partner,
                importance_scores=_cluster_importance_scores_or_raise(
                    cluster_importance_filter,
                    importance_scores,
                ),
                graph_importance_scores=importance_scores,
                cluster_importance_min=cluster_importance_min,
                cluster_importance_relative_min=cluster_importance_relative_min,
                cluster_importance_quantile=cluster_importance_quantile,
                cluster_importance_elbow=cluster_importance_elbow,
                cluster_importance_elbow_plot_path=cluster_importance_elbow_plot_path,
                font_path=font_path,
                layout_config=config,
            )
            results["clusters"] = clusters

    return results
