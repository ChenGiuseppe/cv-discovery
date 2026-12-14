"""
correlation.py
==============
Computes one of two types of correlation matrices, then selects representative
features using one of three pruning strategies.

Correlation modes (config["mode"]):
  "feature"   – Pearson correlation between feature columns in the trajectory.
  "gradient"  – Pearson correlation between ∂q/∂xᵢ computed via autograd.

Pruning strategies (config["strategy"]):
  "clustering" – Agglomerative clustering on (1 − |r|) distance; keeps the
                 highest-variance representative of each cluster.
                 Order-independent and globally consistent.
  "greedy"     – Scan features in descending-variance order; drop any feature
                 with |r| ≥ threshold relative to a higher-variance survivor.
                 Fast and deterministic.
  "louvain"    – Build a weighted graph (edge weight = |r| when |r| ≥ threshold),
                 run Louvain community detection, keep the highest-variance
                 node per community.

In all strategies, sin/cos pairs are always kept together.

Config keys
-----------
mode                 : "feature" | "gradient"               (default: "feature")
strategy             : "clustering" | "greedy" | "louvain"  (default: "clustering")
model_fn             : path to saved torch model            (required for gradient)
cvs                  : list of CV substrings or None        (None = all)
label                : string label for output filenames
traj_fn_pattern      : glob pattern for trajectory CSV(s)
out_dir              : output directory                     (default: "./correlation/")
threshold            : |r| threshold for greedy / louvain   (default: 0.90)
cluster_threshold    : dendrogram cut = 1 − |r|             (default: 0.50,
                       only used by "clustering")
n_clusters           : fix number of clusters               (default: None = auto,
                       only used by "clustering")
save_traj            : save pruned trajectory               (default: False)
batch_size           : batch size for Jacobian              (default: 512)
device               : "cpu" | "cuda"                       (default: "cpu")
font_path            : optional font path for plots         (default: None)
random_seed          : integer seed for Louvain clustering  (default: None)
figsize              : optional [width, height] in inches for correlation
                       heatmaps; default is automatic sizing based on the
                       matrix dimension
table_fontsize       : font size for companion CV-label SVG tables
                       (default: 10)
"""

import os
import re
import glob
from collections import defaultdict

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
import seaborn as sns

from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform

import torch

try:
    import community as community_louvain   # python-louvain
    import networkx as nx
    _LOUVAIN_AVAILABLE = True
except ImportError:
    _LOUVAIN_AVAILABLE = False

try:
    from cvdiscovery.inputs.utils import _EXCLUDED_COLS, _get_cvs
except ImportError:
    _EXCLUDED_COLS: list = []

    def _get_cvs(cvs, traj):
        if cvs is None:
            return [c for c in traj.columns if c not in _EXCLUDED_COLS]
        return [col for col in traj.columns if any(cv in col for cv in cvs)]

from cvdiscovery.plotting import (
    add_publication_colorbar,
    format_cv_label,
    plot_fontsize,
    publication_subplots,
    save_figure,
    set_plot_style,
)


# ──────────────────────────────────────────────────────────────────────────────
# Sin / cos pair utilities
# ──────────────────────────────────────────────────────────────────────────────
_PAIR_PATTERN = re.compile(r"^(.*)_(sin|cos)$", re.IGNORECASE)


def _build_pair_partners(columns):
    """Map each sin column to its cos counterpart and vice-versa."""
    groups = defaultdict(dict)
    for col in columns:
        m = _PAIR_PATTERN.match(col)
        if m:
            base, suffix = m.group(1), m.group(2).lower()
            groups[base][suffix] = col
    pair_map = {}
    for base, members in groups.items():
        if "sin" in members and "cos" in members:
            s, c = members["sin"], members["cos"]
            pair_map[s] = c
            pair_map[c] = s
    return pair_map


def _enforce_pair_integrity(columns, pair_partner):
    """If one member of a sin/cos pair survives, bring its partner along."""
    result_set = set(columns)
    for col in list(columns):
        partner = pair_partner.get(col)
        if partner and partner not in result_set:
            result_set.add(partner)
    return sorted(result_set)


def _pick_representative(members, variances):
    """Return the member with the highest variance."""
    return max(members, key=lambda c: variances.get(c, 0.0))


# ──────────────────────────────────────────────────────────────────────────────
# Strategy 1 – Greedy (variance-sorted)
# ──────────────────────────────────────────────────────────────────────────────
def _greedy_prune(cvs, corr_abs, variances, pair_partner, threshold):
    """
    Process features in descending-variance order.  When a feature survives,
    mark all others with |r| ≥ threshold (and their sin/cos partner) as dropped.
    """
    ordered  = sorted(cvs, key=lambda c: variances.get(c, 0.0), reverse=True)
    to_drop  = set()

    for ci in ordered:
        if ci in to_drop:
            continue
        for cj in ordered:
            if cj == ci or cj in to_drop:
                continue
            if corr_abs.loc[ci, cj] >= threshold:
                to_drop.add(cj)
                partner = pair_partner.get(cj)
                if partner:
                    to_drop.add(partner)

    survivors = [c for c in cvs if c not in to_drop]
    return _enforce_pair_integrity(survivors, pair_partner)


# ──────────────────────────────────────────────────────────────────────────────
# Strategy 2 – Agglomerative clustering
# ──────────────────────────────────────────────────────────────────────────────
def _cluster_and_select(cvs, corr_abs, variances, pair_partner,
                         cluster_threshold=0.50, n_clusters=None,
                         dendrogram_path=None, plot_config=None):
    """
    Build a (1 − |r|) distance matrix, run average-linkage hierarchical
    clustering, cut the dendrogram at *cluster_threshold* (or fix
    *n_clusters*), and keep the highest-variance feature per cluster.
    """
    if len(cvs) <= 1:
        return cvs

    dist = np.clip(1.0 - corr_abs.loc[cvs, cvs].values, 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    Z = linkage(squareform(dist, checks=False), method="average")

    if n_clusters is None:
        labels = fcluster(Z, t=cluster_threshold, criterion="distance")
    else:
        labels = fcluster(Z, t=n_clusters, criterion="maxclust")

    # Dendrogram
    if dendrogram_path is not None:
        figsize = (max(8, len(cvs) * 0.3), 5)
        fig, ax = publication_subplots(
            plot_config, figsize=figsize, axes_aspect=figsize[0] / figsize[1]
        )
        dendrogram(
            Z,
            labels=cvs,
            ax=ax,
            leaf_rotation=90,
            leaf_font_size=plot_fontsize(plot_config, "dendrogram_labelsize", 9),
                   color_threshold=cluster_threshold)
        ax.axhline(y=cluster_threshold, color="grey", lw=1.5,
                   linestyle="--", label=f"cut = {cluster_threshold}")
        ax.legend(fontsize=plot_fontsize(plot_config))
        try:
            save_figure(fig, dendrogram_path, plot_config, dpi=150)
        finally:
            plt.close(fig)
        print(f"Saved dendrogram: {dendrogram_path}")

    representatives = [
        _pick_representative(
            [c for c, lbl in zip(cvs, labels) if lbl == cid], variances
        )
        for cid in np.unique(labels)
    ]
    return _enforce_pair_integrity(representatives, pair_partner)


# ──────────────────────────────────────────────────────────────────────────────
# Strategy 3 – Louvain community detection
# ──────────────────────────────────────────────────────────────────────────────
def _louvain_select(cvs, corr_abs, variances, pair_partner, threshold,
                    graph_path=None, random_state=None, config=None):
    """
    Build an undirected weighted graph where an edge (i, j) exists iff
    |r(i,j)| ≥ threshold, with weight = |r|.  Run Louvain community
    detection and keep the highest-variance node per community.
    Isolated nodes (no edges above threshold) form singleton communities
    and are kept as-is.
    """
    if not _LOUVAIN_AVAILABLE:
        raise ImportError(
            "Louvain strategy requires 'python-louvain' and 'networkx'.\n"
            "Install with:  pip install python-louvain networkx"
        )

    G = nx.Graph()
    G.add_nodes_from(cvs)
    for i, ci in enumerate(cvs):
        for j in range(i + 1, len(cvs)):
            cj = cvs[j]
            w  = corr_abs.loc[ci, cj]
            if w >= threshold:
                G.add_edge(ci, cj, weight=float(w))

    partition = community_louvain.best_partition(
        G,
        weight="weight",
        random_state=random_state,
    )
    communities = defaultdict(list)
    for node, comm_id in partition.items():
        communities[comm_id].append(node)

    representatives = [
        _pick_representative(members, variances)
        for members in communities.values()
    ]
    result = _enforce_pair_integrity(representatives, pair_partner)

    if graph_path is not None:
        _save_louvain_graph(
            G,
            partition,
            graph_path,
            node_labels=_rank_labels_from_scores(G.nodes(), variances),
            config=config,
        )

    return result


def _rank_labels_from_scores(nodes, scores):
    """Return 1-indexed descending score-rank labels for graph nodes."""
    score_map = scores.to_dict() if hasattr(scores, "to_dict") else dict(scores or {})

    finite_scores = {}
    for key, score in score_map.items():
        try:
            score = float(score)
        except (TypeError, ValueError):
            continue
        if np.isfinite(score):
            finite_scores[key] = score

    ranked_keys = sorted(finite_scores, key=lambda key: (-finite_scores[key], str(key)))
    ranks = {key: str(idx) for idx, key in enumerate(ranked_keys, start=1)}

    def rank_key_for_node(node):
        if node in ranks:
            return node

        match = _PAIR_PATTERN.match(str(node))
        if match and match.group(1) in ranks:
            return match.group(1)

        return None

    missing = []
    labels = {}
    for node in nodes:
        rank_key = rank_key_for_node(node)
        if rank_key is None:
            missing.append(node)
        else:
            labels[node] = ranks[rank_key]

    next_rank = len(ranks) + 1
    for idx, node in enumerate(sorted(missing, key=str), start=next_rank):
        labels[node] = str(idx)

    return labels


def _save_louvain_graph(G, partition, path, node_labels=None, config=None):
    """Spring-layout graph colored by Louvain community."""
    communities = sorted(set(partition.values()))
    community_colors = dict(
        zip(communities, sns.color_palette("colorblind", n_colors=max(len(communities), 1)))
    )
    colors = [community_colors[partition[n]] for n in G.nodes()]
    weights = [G[u][v]["weight"] for u, v in G.edges()] or [1.0]
    labels = node_labels or {
        n: format_cv_label(n, mode="feature") for n in G.nodes()
    }

    fig, ax = publication_subplots(config, figsize=(3.25, 3.25), axes_aspect=1.0)
    pos = nx.spring_layout(G, weight="weight", seed=42)
    nx.draw_networkx_nodes(G, pos, node_color=colors, node_size=120, ax=ax)
    nx.draw_networkx_edges(G, pos, width=[w * 4 for w in weights],
                           alpha=0.4, ax=ax)
    label_artists = nx.draw_networkx_labels(
        G,
        pos,
        labels=labels,
        font_size=plot_fontsize(config, "graph_labelsize", 9),
        ax=ax,
        clip_on=False,
    )
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.98)
    _separate_overlapping_labels(ax, label_artists, pos)
    _expand_axes_to_fit_labels(ax, label_artists.values())
    _separate_overlapping_labels(ax, label_artists, pos)
    _expand_axes_to_fit_labels(ax, label_artists.values())
    ax.axis("off")
    try:
        save_figure(
            fig,
            path,
            config,
            dpi=150,
            bbox_extra_artists=list(label_artists.values()),
        )
    finally:
        plt.close(fig)
    print(f"Saved community graph: {path}")


def _separate_overlapping_labels(
    ax,
    label_artists,
    anchor_pos,
    iterations=250,
    pad_pixels=3.0,
    pull_strength=0.01,
    max_step_pixels=8.0,
):
    """Move labels apart in display space while weakly tethering them to nodes."""
    items = list(label_artists.items())
    if len(items) < 2:
        return

    fig = ax.figure
    for _ in range(iterations):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        trans = ax.transData
        inv = trans.inverted()
        anchor_pixels = {
            node: trans.transform(anchor_pos[node])
            for node, _ in items
            if node in anchor_pos
        }
        bboxes = {
            node: artist.get_window_extent(renderer=renderer).expanded(1.02, 1.08)
            for node, artist in items
        }
        shifts = {node: np.zeros(2, dtype=float) for node, _ in items}
        overlap_count = 0

        for i, (node_i, _) in enumerate(items):
            bbox_i = bboxes[node_i]
            for node_j, _ in items[i + 1:]:
                bbox_j = bboxes[node_j]
                overlap_x = min(bbox_i.x1, bbox_j.x1) - max(bbox_i.x0, bbox_j.x0)
                overlap_y = min(bbox_i.y1, bbox_j.y1) - max(bbox_i.y0, bbox_j.y0)
                if overlap_x <= 0 or overlap_y <= 0:
                    continue

                overlap_count += 1
                center_i = np.array(
                    [(bbox_i.x0 + bbox_i.x1) / 2.0, (bbox_i.y0 + bbox_i.y1) / 2.0]
                )
                center_j = np.array(
                    [(bbox_j.x0 + bbox_j.x1) / 2.0, (bbox_j.y0 + bbox_j.y1) / 2.0]
                )

                if overlap_x < overlap_y:
                    direction = 1.0 if center_i[0] >= center_j[0] else -1.0
                    delta = np.array([direction * (overlap_x + pad_pixels) / 2.0, 0.0])
                else:
                    direction = 1.0 if center_i[1] >= center_j[1] else -1.0
                    delta = np.array([0.0, direction * (overlap_y + pad_pixels) / 2.0])

                shifts[node_i] += delta
                shifts[node_j] -= delta

        max_shift = 0.0
        for node, artist in items:
            current_pixel = trans.transform(artist.get_position())
            if node in anchor_pixels:
                shifts[node] += (anchor_pixels[node] - current_pixel) * pull_strength

            norm = float(np.linalg.norm(shifts[node]))
            if norm > max_step_pixels:
                shifts[node] *= max_step_pixels / norm
                norm = max_step_pixels
            max_shift = max(max_shift, norm)

            if norm > 0:
                artist.set_position(inv.transform(current_pixel + shifts[node]))

        if overlap_count == 0 and max_shift < 0.25:
            break


def _expand_axes_to_fit_labels(ax, label_artists, pad_fraction=0.08):
    """Expand data limits so fixed-size text labels are inside the axes."""
    label_artists = list(label_artists)
    if not label_artists:
        return

    fig = ax.figure
    for _ in range(3):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        inv = ax.transData.inverted()
        xs = list(ax.get_xlim())
        ys = list(ax.get_ylim())

        for artist in label_artists:
            bbox = artist.get_window_extent(renderer=renderer)
            corners = inv.transform(bbox.corners())
            xs.extend(corners[:, 0])
            ys.extend(corners[:, 1])

        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        xpad = max((xmax - xmin) * pad_fraction, 1e-6)
        ypad = max((ymax - ymin) * pad_fraction, 1e-6)
        ax.set_xlim(xmin - xpad, xmax + xpad)
        ax.set_ylim(ymin - ypad, ymax + ypad)


# ──────────────────────────────────────────────────────────────────────────────
# Heatmap
# ──────────────────────────────────────────────────────────────────────────────
def _resolve_heatmap_figsize(config, n):
    """Return a validated configured heatmap size or the legacy dynamic size."""
    configured = config.get("figsize") if isinstance(config, dict) else None
    if configured is None:
        return (max(7, n * 0.6), max(5, n * 0.55))

    if isinstance(configured, (str, bytes)):
        raise ValueError("correlation figsize must contain exactly two positive finite numbers.")
    try:
        values = list(configured)
    except TypeError as exc:
        raise ValueError(
            "correlation figsize must contain exactly two positive finite numbers."
        ) from exc
    if len(values) != 2:
        raise ValueError("correlation figsize must contain exactly two values: [width, height].")

    dimensions = []
    for value in values:
        if isinstance(value, (str, bytes, bool)):
            raise ValueError("correlation figsize values must be positive finite numbers.")
        try:
            dimension = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "correlation figsize values must be positive finite numbers."
            ) from exc
        if not np.isfinite(dimension) or dimension <= 0:
            raise ValueError("correlation figsize values must be positive finite numbers.")
        dimensions.append(dimension)
    return tuple(dimensions)


_CV_LABEL_PREFIX_RE = re.compile(
    r"^(?:Dihedral|Dihed|Angle|Dist|Bond)(?=_|\b)_?",
    re.IGNORECASE,
)


def _clean_cv_label(label):
    """Remove only an allowed leading CV-type prefix for table display."""
    cleaned = _CV_LABEL_PREFIX_RE.sub("", str(label))
    # Keep the compact table text readable while retaining the raw feature
    # suffix (including an optional sin/cos component).
    return re.sub(r"(?<=\d)-(?=\d)", ",", cleaned)


def _build_cv_label_rows(columns):
    """Build globally indexed, presentation-cleaned rows in matrix order."""
    return [(index, _clean_cv_label(label)) for index, label in enumerate(columns, start=1)]


def _chunk_cv_label_rows(rows, max_rows=10):
    """Split table rows without restarting their global indices."""
    if not isinstance(max_rows, int) or max_rows <= 0:
        raise ValueError("max_rows must be a positive integer.")
    return [rows[start:start + max_rows] for start in range(0, len(rows), max_rows)]


def _resolve_table_fontsize(config):
    configured = config.get("table_fontsize", 10) if isinstance(config, dict) else 10
    if configured is None or isinstance(configured, bool):
        if configured is None:
            return 10.0
        raise ValueError("correlation table_fontsize must be a positive finite number.")
    try:
        fontsize = float(configured)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "correlation table_fontsize must be a positive finite number."
        ) from exc
    if not np.isfinite(fontsize) or fontsize <= 0:
        raise ValueError("correlation table_fontsize must be a positive finite number.")
    return fontsize


def _table_column_widths(rows, table_fontsize):
    """Estimate compact table columns from rendered text widths in inches."""
    font_properties = FontProperties(size=table_fontsize)

    def text_width(text):
        extent = TextPath((0, 0), str(text), prop=font_properties).get_extents()
        return max(float(extent.width) / 72.0, 0.05)

    index_width = max(
        text_width("index"),
        *(text_width(index) for index, _ in rows),
    )
    label_width = max(
        text_width("CV label"),
        *(text_width(label) for _, label in rows),
    )
    # Keep the columns only slightly wider than their widest rendered value.
    cell_padding = 0.055
    return [index_width + 2 * cell_padding, label_width + 2 * cell_padding]


def _save_cv_label_table(columns, path, config=None):
    """Save the matrix's ordered CV-index mapping as one or more SVG tables."""
    rows = _build_cv_label_rows(columns)
    chunks = _chunk_cv_label_rows(rows)
    n_subtables = max(len(chunks), 1)
    n_table_columns = min(3, n_subtables)
    n_table_rows = (n_subtables + n_table_columns - 1) // n_table_columns
    table_fontsize = _resolve_table_fontsize(config)
    column_widths = _table_column_widths(rows, table_fontsize)
    panel_width = sum(column_widths) + 0.10
    fig, axes = publication_subplots(
        config,
        n_table_rows,
        n_table_columns,
        squeeze=False,
        figsize=(panel_width * n_table_columns, 1.9 * n_table_rows),
    )
    fig.subplots_adjust(
        left=0.01,
        right=0.99,
        bottom=0.02,
        top=0.98,
        wspace=0.05,
        hspace=0.30,
    )
    axes_flat = axes.ravel()
    try:
        for table_index, chunk in enumerate(chunks):
            ax = axes_flat[table_index]
            ax.axis("off")
            table = ax.table(
                cellText=[[index, label] for index, label in chunk],
                colLabels=["index", "CV label"],
                cellLoc="left",
                colLoc="left",
                colWidths=[width / sum(column_widths) for width in column_widths],
                bbox=[0, 0, 1, 1],
            )
            table.auto_set_font_size(False)
            table.set_fontsize(table_fontsize)
            for (row, column), cell in table.get_celld().items():
                cell.PAD = 0.14
                cell.set_edgecolor("none")
                cell.set_linewidth(0)
                cell.visible_edges = ""
                if row == 0:
                    cell.visible_edges = "TB"
                    cell.set_edgecolor("black")
                    cell.set_linewidth(0.8)
        for ax in axes_flat[len(chunks):]:
            ax.axis("off")
        save_figure(fig, path, config)
    finally:
        plt.close(fig)
    print(f"Saved CV-label table: {path}")


def _save_heatmap(corr_matrix, title, path, config=None):
    n = len(corr_matrix)
    annotate = n <= 40
    figsize = _resolve_heatmap_figsize(config, n)
    fig, ax = publication_subplots(
        config,
        figsize=figsize,
        axes_aspect=1.0,
        colorbar_mode="integrated",
        colorbar_orientation="vertical",
    )
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    cmap = sns.diverging_palette(250, 30, l=65, center="dark", as_cmap=True)
    try:
        sns.heatmap(
            corr_matrix,
            mask=mask,
            cmap=cmap,
            vmin=-1,
            vmax=1,
            annot=annotate,
            fmt=".2f",
            linewidths=0,
            square=True,
            ax=ax,
            cbar=False,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("CV1")
        ax.set_ylabel("CV2")
        add_publication_colorbar(fig, ax.collections[0], ax=ax, config=config, label="Pearson r")
        save_figure(fig, path, config, dpi=150)
    finally:
        plt.close(fig)
    print(f"Saved heatmap: {path}")


# ──────────────────────────────────────────────────────────────────────────────
# Gradient computation
# ──────────────────────────────────────────────────────────────────────────────
def _compute_jacobian(model, traj_values, device="cpu", dtype=torch.double,
                      batch_size=512):
    """
    Batched autograd Jacobian.
    Returns an (n_frames × n_features) array where [i, j] = ∂q/∂xⱼ at frame i.
    """
    model = model.to(device=device, dtype=dtype)
    model.eval()
    n_frames, n_features = traj_values.shape
    jacobian = np.empty((n_frames, n_features), dtype=np.float64)
    for start in range(0, n_frames, batch_size):
        end   = min(start + batch_size, n_frames)
        batch = torch.tensor(traj_values[start:end], device=device,
                              dtype=dtype).requires_grad_(True)
        model(batch).sum().backward()
        jacobian[start:end] = batch.grad.detach().cpu().numpy()
        batch.grad = None
    return jacobian


def calc_grad_q(model, point, device="cpu", dtype=torch.double):
    """Return (unit_gradient, raw_gradient) of model(point)."""
    point = torch.tensor(point, device=device, dtype=dtype).requires_grad_(True)
    q     = model(point)
    (dq_dx,) = torch.autograd.grad(q.sum(), point)
    return dq_dx / torch.norm(dq_dx), dq_dx


# ──────────────────────────────────────────────────────────────────────────────
# Core pipeline
# ──────────────────────────────────────────────────────────────────────────────
def compute_and_filter_correlations(
    config, traj, label,
    threshold=0.90, out_dir=".",
    mode="feature", strategy="clustering", model=None,
    n_clusters=None, cluster_threshold=0.50,
    batch_size=512, device="cpu", random_seed=None,
):
    """
    Build the correlation matrix, apply the chosen pruning strategy,
    save all outputs, and return (corr_full, selected_cols).
    """
    cvs_cfg = config.get("cvs", None)
    cvs = _get_cvs(cvs_cfg, traj)

    pair_partner = _build_pair_partners(cvs)
    variances    = traj[cvs].var().to_dict()

    # ── Correlation matrix ───────────────────────────────────────────────────
    if mode == "feature":
        stand     = (traj[cvs] - traj[cvs].mean()) / traj[cvs].std()
        corr_full = stand.corr(method="pearson")
        mode_label = "Feature"

    elif mode == "gradient":
        if model is None:
            raise ValueError("A trained model is required for gradient mode.")
        print(f"Computing Jacobian: {len(traj)} frames × {len(cvs)} features …")
        jacobian  = _compute_jacobian(
            model, traj[cvs].values.astype(np.float64),
            device=device, batch_size=batch_size,
        )
        corr_full = pd.DataFrame(jacobian, columns=cvs).corr(method="pearson")
        mode_label = "Gradient"

    else:
        raise ValueError(f"Unknown mode '{mode}'. Choose 'feature' or 'gradient'.")

    # ── Save full matrix + heatmap ───────────────────────────────────────────
    corr_full.to_csv(f"{out_dir}/{label}_{mode}_corr_full.csv")
    _save_heatmap(
        corr_full,
        title=f"{mode_label} correlation – {label} (all {len(cvs)} features)",
        path=f"{out_dir}/{label}_{mode}_corr_full.pdf",
        config=config,
    )
    _save_cv_label_table(
        list(corr_full.columns),
        f"{out_dir}/{label}_{mode}_corr_full_cv_labels.svg",
        config=config,
    )

    corr_abs = corr_full.abs()

    # ── Pruning ──────────────────────────────────────────────────────────────
    print(f"Strategy: '{strategy}'  |  threshold = {threshold}")

    if strategy == "greedy":
        selected_cols = _greedy_prune(
            cvs, corr_abs, variances, pair_partner, threshold
        )

    elif strategy == "clustering":
        selected_cols = _cluster_and_select(
            cvs, corr_abs, variances, pair_partner,
            cluster_threshold=cluster_threshold,
            n_clusters=n_clusters,
            dendrogram_path=f"{out_dir}/{label}_{mode}_n_clust{n_clusters}_dendrogram.pdf",
            plot_config=config,
        )

    elif strategy == "louvain":
        selected_cols = _louvain_select(
            cvs, corr_abs, variances, pair_partner,
            threshold=threshold,
            graph_path=f"{out_dir}/{label}_{mode}_thres{threshold}_louvain_graph.pdf",
            random_state=random_seed,
            config=config,
        )

    else:
        raise ValueError(
            f"Unknown strategy '{strategy}'. "
            "Choose 'greedy', 'clustering', or 'louvain'."
        )

    print(f"Selected {len(selected_cols)} / {len(cvs)} features.")

    # ── Save results ─────────────────────────────────────────────────────────
    sel_path = f"{out_dir}/{label}_{mode}_{strategy}_thres{threshold}_selected_cvs.csv"
    pd.DataFrame({"selected_cv": selected_cols}).to_csv(sel_path, index=False)
    print(f"Saved selected CVs: {sel_path}")

    if len(selected_cols) > 1:
        _save_heatmap(
            corr_full.loc[selected_cols, selected_cols],
            title=f"{mode_label} correlation – {label} (selected, {strategy})",
            path=f"{out_dir}/{label}_{mode}_{strategy}_thres{threshold}_corr_selected.pdf",
            config=config,
        )
        _save_cv_label_table(
            list(corr_full.loc[selected_cols, selected_cols].columns),
            f"{out_dir}/{label}_{mode}_{strategy}_thres{threshold}_corr_selected_cv_labels.svg",
            config=config,
        )

    return corr_full, selected_cols


# ──────────────────────────────────────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────────────────────────────────────
def correlation(config):
    """
    Load trajectory (and optionally a model), run correlation analysis with
    the chosen mode + strategy, and optionally save the pruned trajectory.
    See module docstring for full config-key reference.
    """
    mode              = config.get("mode",              "feature")
    strategy          = config.get("strategy",          "clustering")
    label             = config.get("label",             "default")
    traj_fn_pat       = config.get("traj_fn_pattern")
    out_dir           = config.get("out_dir",           "./correlation/")
    threshold         = config.get("threshold",         0.90)
    cluster_threshold = config.get("cluster_threshold", 0.50)
    n_clusters        = config.get("n_clusters",        None)
    save_traj         = config.get("save_traj",         False)
    batch_size        = config.get("batch_size",        512)
    device            = config.get("device",            "cpu")
    font_path         = config.get("font_path",         None)
    random_seed       = config.get("random_seed",       None)

    os.makedirs(out_dir, exist_ok=True)
    set_plot_style(config)

    traj_fns = sorted(glob.glob(traj_fn_pat))
    if not traj_fns:
        raise FileNotFoundError(f"No files matched: {traj_fn_pat}")
    traj = (
        pd.read_csv(traj_fns[0]) if len(traj_fns) == 1
        else pd.concat([pd.read_csv(f) for f in traj_fns], ignore_index=True)
    )

    all_cvs = _get_cvs(config.get("cvs", None), traj)

    model = None
    if mode == "gradient":
        model_fn = config.get("model_fn")
        if not model_fn:
            raise ValueError("'model_fn' must be set in config for gradient mode.")
        model = torch.load(model_fn, map_location=device)
        model.eval()

    _, selected_cvs = compute_and_filter_correlations(
        config=config, traj=traj, label=label,
        threshold=threshold, out_dir=out_dir,
        mode=mode, strategy=strategy, model=model,
        n_clusters=n_clusters, cluster_threshold=cluster_threshold,
        batch_size=batch_size, device=device, random_seed=random_seed,
    )

    if save_traj:
        non_cv_cols = [c for c in traj.columns if c not in all_cvs]
        out_file    = os.path.join(
            out_dir, f"{label}_{mode}_{strategy}_thresh{threshold}.csv.gz"
        )
        print(f"Saving pruned trajectory → {out_file} …")
        traj[selected_cvs + non_cv_cols].to_csv(
            out_file, index=False, compression="gzip"
        )
        print("Done.")

    return selected_cvs


# ──────────────────────────────────────────────────────────────────────────────
# Example configs
# ──────────────────────────────────────────────────────────────────────────────
# config = {
#     "mode":              "feature",      # or "gradient"
#     "strategy":          "louvain",      # "greedy" | "clustering" | "louvain"
#     "label":             "run1",
#     "traj_fn_pattern":   "./data/traj_*.csv",
#     "out_dir":           "./results/",
#
#     # greedy / louvain edge threshold
#     "threshold":         0.90,
#
#     # clustering-only settings
#     "cluster_threshold": 0.50,           # dendrogram cut distance
#     "n_clusters":        None,           # or an int to fix cluster count
#
#     "save_traj":         True,
#
#     # gradient-mode extras
#     "model_fn":          "./model.pt",
#     "batch_size":        256,
#     "device":            "cuda",
#     "random_seed":       1,
# }
# selected = correlation(config)
