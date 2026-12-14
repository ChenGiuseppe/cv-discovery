"""Plot committor values from a trained VCN model with optional free energy contours."""

from __future__ import annotations

import argparse
import ast
import copy
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.font_manager as font_manager
import matplotlib.patheffects as path_effects
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from cvdiscovery.plotting import (
    add_publication_colorbar,
    configure_committor_colorbar,
    get_cv_label,
    plot_fontsize,
    plot_linewidth,
    plot_mode,
    plot_style_params,
    publication_subplots,
    resolve_publication_axes_aspect,
    save_detached_colorbar,
    save_figure,
    set_plot_style,
)
from cvdiscovery.pathways import periodic_dimensions_for_columns, split_periodic_path_for_plotting
from cvdiscovery.vcn.run import calc_committors_sig, _extract_cvs, _load_trajectories
from cvdiscovery.inputs.utils import _get_cvs


PRESENTATION_COMMITTOR_COLORBAR_WIDTH_SCALE = 3.75
PRESENTATION_COMMITTOR_PATHWAY_LINEWIDTH_SCALE = 2.25
PRESENTATION_COMMITTOR_CONTOUR_LABEL_RATIO = 0.9


CONFIG = {
    "model_fn": "model_best_model.pt",
    "traj_fn_pattern": "trajectory.csv",
    # Optional existing result table.  When set, plotting reads this column
    # instead of evaluating the model again.
    "q_values_fn": None,
    "q_values_col": "q_full",
    "q_values_index_col": "frame_index",
    "q_values_row_slice": None,
    "q_values_index_offset": 0,
    "stride": 1,
    "cvs": None,
    "plot_cvs": None,
    "output_path": "Figures/committor.pdf",
    "font_path": None,
    "publication": {
        "publisher": "acs",
        "target": "single",
        "fraction": "full",
        "colorbar": {
            "mode": "integrated",
            "integrated_orientation": "horizontal",
            "integrated_height": 0.05,
            "integrated_gap": 0.02,
        },
    },
    "device": "cpu",
    "axes": {
        "x_label": None,
        "y_label": None,
        "xlim": None,
        "ylim": None,
    },
    "plot": {
        "figsize": [4.0, 3.5],
        "cmap": "RdBu_r",
        "nbins": [50, 50],
        "range": None,
        "vmin": 0.0,
        "vmax": 1.0,
    },
    "plot_3d": {
        "scatter": False,
        "scatter_size": 3.0,
        "scatter_opacity": 0.7,
        "scatter_colorbar": True,
        "scatter_colorbar_title": "q",
        "committor_levels": [0.1, 0.5, 0.9],
        "committor_opacity": 0.55,
        "committor_alphahull_source": "grid",
        "committor_alphahull": "auto",
        "committor_alphahull_scale": 2.5,
        "committor_level_tolerance": 0.025,
        "committor_min_level_points": 20,
        "separatrix": False,
        "separatrix_level": 0.5,
        "separatrix_opacity": 0.55,
        "separatrix_color": "gray",
        "separatrix_mesh": True,
        "separatrix_mesh_color": "black",
        "separatrix_mesh_width": 1.0,
        "separatrix_mesh_stride": 1,
        "smooth_sigma": 1.0,
        "min_density_fraction": 1e-4,
        "free_energy": True,
        "free_energy_opacity": 0.16,
        "surface_count": None,
        "width": 1600,
        "height": 1200,
        "scale": 2,
        "html_output": None,
        "free_energy_colorbar_output": None,
        "free_energy_colorbar_figsize": [1.1, 3.2],
        "free_energy_colorbar_orientation": "vertical",
        "margin": {"l": 0, "r": 0, "t": 0, "b": 0},
    },
    "free_energy": {
        "overlay": False,
        "file": None,
        "file_columns": [0, 1, 2],
        "file_scale": 1.0,
        "file_shift_min": True,
        "levels": 10,
        "n_levels": None,
        "vmin": None,
        "vmax": None,
        "cmap": None,
        "show_colorbar": True,
        "colors": "lightgray",
        "linewidths": 0.8,
        "outline": True,
        "outline_color": "white",
        "outline_linewidths": 1.8,
        "label_outline": True,
        "label_outline_linewidth": 2.5,
        "alpha": 0.8,
        "annotate": True,
        "fmt": "%0.1f",
        "kB": 1.0,
        "temperature": 1.0,
        "unit": "a.u.",
        "smooth_sigma": 0.0,
    },
    "annotations": None,
    "pathways": {
        "directory": None,
        "files": None,
        "columns": None,
        "trim_start": 0,
        "trim_end": 0,
        "file": "paths.csv",
        "extended_file": "extended_paths.csv",
        "include_extended": False,
        "palette": "colorblind",
        "linewidth": 1.8,
        "extended_linewidth": 1.8,
        "outline": True,
        "outline_color": "black",
        "outline_linewidth": 1.2,
        "alpha": 0.95,
        "extended_alpha": 0.6,
        "zorder": 8,
        "label": "path",
        "label_clusters": False,
        "legend": True,
        "legend_loc": "best",
        "handlelength_fraction": 1.0 / 3.0,
        "style": "line",
        "streamtube_sizeref": 0.25,
        "streamtube_maxdisplayed": 1000,
    },
}


def load_external_config(path):
    with open(path) as f:
        if path.endswith(".json"):
            return json.load(f)
        import yaml

        return yaml.safe_load(f)


def resolve_cmap(cmap_spec):
    """Resolve Matplotlib cmap names or safe Seaborn palette expressions."""
    if not isinstance(cmap_spec, str):
        return cmap_spec

    expr = cmap_spec.strip()
    if not expr.startswith("sns."):
        return expr

    allowed_functions = {
        "blend_palette",
        "color_palette",
        "cubehelix_palette",
        "dark_palette",
        "diverging_palette",
        "light_palette",
    }

    try:
        import seaborn as sns
    except ImportError as exc:
        raise ImportError(
            "The configured colormap uses a Seaborn palette expression, "
            "but seaborn is not installed in this environment."
        ) from exc

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid Seaborn colormap expression: {expr}") from exc

    call = tree.body
    if not isinstance(call, ast.Call):
        raise ValueError(f"Seaborn colormap expression must be a function call: {expr}")

    if (
        not isinstance(call.func, ast.Attribute)
        or not isinstance(call.func.value, ast.Name)
        or call.func.value.id != "sns"
    ):
        raise ValueError(f"Only sns.<palette_function>(...) expressions are supported: {expr}")

    func_name = call.func.attr
    if func_name not in allowed_functions:
        supported = ", ".join(f"sns.{name}" for name in sorted(allowed_functions))
        raise ValueError(f"Unsupported Seaborn palette function 'sns.{func_name}'. Supported: {supported}")

    if any(kw.arg is None for kw in call.keywords):
        raise ValueError(f"Expanded keyword arguments are not supported in Seaborn colormap expressions: {expr}")

    try:
        args = [ast.literal_eval(arg) for arg in call.args]
        kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Only literal arguments are supported in Seaborn colormap expressions: {expr}") from exc

    return getattr(sns, func_name)(*args, **kwargs)


def compute_free_energy(traj_xy, cfg):
    fe_file = cfg["free_energy"].get("file")
    if fe_file:
        return load_free_energy_landscape(fe_file, cfg)

    hist_cfg = cfg["plot"]
    nbins = hist_cfg.get("nbins", [50, 50])
    if isinstance(nbins, int):
        nbins = [nbins, nbins]

    H, xedges, yedges = np.histogram2d(
        traj_xy[:, 0],
        traj_xy[:, 1],
        bins=nbins,
        range=hist_cfg.get("range", None),
        density=True,
    )

    if cfg["free_energy"].get("smooth_sigma", 0.0):
        from scipy.ndimage import gaussian_filter

        H = gaussian_filter(H, sigma=cfg["free_energy"]["smooth_sigma"])

    H[H <= 0] = np.nan
    F = -cfg["free_energy"].get("kB", 1.0) * cfg["free_energy"].get("temperature", 1.0) * np.log(H)
    F -= np.nanmin(F)
    return F, xedges, yedges


def _grid_centers_to_edges(centers):
    centers = np.asarray(centers, dtype=float)
    if centers.ndim != 1 or centers.size < 2:
        raise ValueError("Free-energy grids must contain at least two unique x and y values.")

    mids = 0.5 * (centers[:-1] + centers[1:])
    first = centers[0] - 0.5 * (centers[1] - centers[0])
    last = centers[-1] + 0.5 * (centers[-1] - centers[-2])
    return np.concatenate([[first], mids, [last]])


def load_free_energy_landscape(path, cfg):
    """Load a regular 2D free-energy grid from a gnuplot-style x y F file."""
    fe_cfg = cfg["free_energy"]
    columns = fe_cfg.get("file_columns", [0, 1, 2])
    if len(columns) != 3:
        raise ValueError("free_energy.file_columns must contain three column indices: [x, y, F].")

    data = np.loadtxt(path, comments="#", usecols=columns)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[1] != 3:
        raise ValueError(f"Expected three numeric columns in free-energy file: {path}")

    x = data[:, 0]
    y = data[:, 1]
    values = data[:, 2] * float(fe_cfg.get("file_scale", 1.0))

    xcenters = np.unique(x)
    ycenters = np.unique(y)
    F = np.full((len(xcenters), len(ycenters)), np.nan)
    x_index = {value: index for index, value in enumerate(xcenters)}
    y_index = {value: index for index, value in enumerate(ycenters)}

    for x_value, y_value, f_value in zip(x, y, values):
        F[x_index[x_value], y_index[y_value]] = f_value

    if fe_cfg.get("file_shift_min", True):
        F -= np.nanmin(F)

    return F, _grid_centers_to_edges(xcenters), _grid_centers_to_edges(ycenters)


def _normalize_bins(nbins, ndim):
    if isinstance(nbins, int):
        return [nbins] * ndim
    if len(nbins) == ndim:
        return list(nbins)
    if ndim == 3 and len(nbins) == 2:
        return [nbins[0], nbins[1], nbins[1]]
    raise ValueError(f"plot.nbins must be an int or a list of {ndim} values.")


def _normalize_range(plot_range, ndim):
    if plot_range is None:
        return None
    if len(plot_range) != ndim:
        raise ValueError(f"plot.range must be null or a list of {ndim} [min, max] ranges.")
    return plot_range


def _histogramdd(traj_xyz, cfg, *, weights=None, density=False):
    nbins = _normalize_bins(cfg["plot"].get("nbins", [50] * traj_xyz.shape[1]), traj_xyz.shape[1])
    plot_range = _normalize_range(cfg["plot"].get("range", None), traj_xyz.shape[1])
    return np.histogramdd(traj_xyz, bins=nbins, range=plot_range, weights=weights, density=density)


def compute_free_energy_3d(traj_xyz, cfg):
    H, edges = _histogramdd(traj_xyz, cfg, density=True)

    if cfg["free_energy"].get("smooth_sigma", 0.0):
        from scipy.ndimage import gaussian_filter

        H = gaussian_filter(H, sigma=cfg["free_energy"]["smooth_sigma"])

    H[H <= 0] = np.nan
    F = -cfg["free_energy"].get("kB", 1.0) * cfg["free_energy"].get("temperature", 1.0) * np.log(H)
    F -= np.nanmin(F)
    return F, edges


def get_free_energy_levels(F, cfg):
    fe_cfg = cfg["free_energy"]
    levels = fe_cfg.get("n_levels") or fe_cfg.get("levels", 10)
    vmin = fe_cfg.get("vmin")
    vmax = fe_cfg.get("vmax")

    if (vmin is not None or vmax is not None) and isinstance(levels, int):
        if vmin is None:
            vmin = np.nanmin(F)
        if vmax is None:
            vmax = np.nanmax(F)
        return np.linspace(vmin, vmax, levels)

    return levels


def _grid_centers(edges):
    centers = [0.5 * (edge[:-1] + edge[1:]) for edge in edges]
    return np.meshgrid(*centers, indexing="ij")


def _single_color_scale(color):
    return [[0.0, color], [1.0, color]]


def _plotly_colorscale_from_cmap(cmap_spec, n_colors=256):
    cmap = _matplotlib_cmap(cmap_spec)
    if n_colors < 2:
        n_colors = 2
    return [
        [index / (n_colors - 1), _rgba_to_plotly_color(cmap(index / (n_colors - 1)))]
        for index in range(n_colors)
    ]


def _rgba_to_plotly_color(rgba):
    r, g, b = [int(round(255 * channel)) for channel in rgba[:3]]
    alpha = rgba[3] if len(rgba) > 3 else 1.0
    return f"rgba({r}, {g}, {b}, {alpha:.3f})"


def _cmap_color(value, cmap_spec, vmin, vmax):
    if vmax == vmin:
        normalized = 0.5
    else:
        normalized = (value - vmin) / (vmax - vmin)
    normalized = float(np.clip(normalized, 0.0, 1.0))
    cmap = _matplotlib_cmap(cmap_spec)
    return _rgba_to_plotly_color(cmap(normalized))


def _matplotlib_cmap(cmap_spec):
    resolved = resolve_cmap(cmap_spec)
    if isinstance(resolved, str):
        return plt.get_cmap(resolved)
    return resolved


def _surface_values(values):
    clean = np.asarray(values, dtype=float).copy()
    clean[~np.isfinite(clean)] = np.nan
    return clean


def _filled_surface_values(values, fill_value):
    clean = np.asarray(values, dtype=float).copy()
    clean[~np.isfinite(clean)] = fill_value
    return clean


def _nearest_filled_surface_values(values):
    clean = np.asarray(values, dtype=float).copy()
    missing = ~np.isfinite(clean)
    if not np.any(missing):
        return clean
    if np.all(missing):
        raise ValueError("Cannot plot committor isosurfaces because no finite grid values were computed.")

    from scipy.ndimage import distance_transform_edt

    nearest = distance_transform_edt(missing, return_distances=False, return_indices=True)
    clean[missing] = clean[tuple(index[missing] for index in nearest)]
    return clean


def _interpolate_isosurface_point(p0, p1, v0, v1, level):
    if np.isclose(v0, v1):
        return 0.5 * (p0 + p1)
    t = (level - v0) / (v1 - v0)
    return p0 + np.clip(t, 0.0, 1.0) * (p1 - p0)


def _triangulate_tetrahedron(points, values, level):
    inside = values < level
    n_inside = int(np.count_nonzero(inside))
    if n_inside == 0 or n_inside == 4:
        return []

    inside_idx = np.flatnonzero(inside)
    outside_idx = np.flatnonzero(~inside)

    if n_inside == 1:
        i0 = inside_idx[0]
        return [[
            _interpolate_isosurface_point(points[i0], points[j], values[i0], values[j], level)
            for j in outside_idx
        ]]

    if n_inside == 3:
        o0 = outside_idx[0]
        return [[
            _interpolate_isosurface_point(points[o0], points[j], values[o0], values[j], level)
            for j in inside_idx[::-1]
        ]]

    i0, i1 = inside_idx
    o0, o1 = outside_idx
    p_i0_o0 = _interpolate_isosurface_point(points[i0], points[o0], values[i0], values[o0], level)
    p_i0_o1 = _interpolate_isosurface_point(points[i0], points[o1], values[i0], values[o1], level)
    p_i1_o0 = _interpolate_isosurface_point(points[i1], points[o0], values[i1], values[o0], level)
    p_i1_o1 = _interpolate_isosurface_point(points[i1], points[o1], values[i1], values[o1], level)
    return [
        [p_i0_o0, p_i1_o0, p_i0_o1],
        [p_i0_o1, p_i1_o0, p_i1_o1],
    ]


def _isosurface_mesh(values, edges, level):
    values = np.asarray(values, dtype=float)
    if values.ndim != 3:
        raise ValueError("Mesh isosurface extraction requires a 3D value grid.")

    finite = np.isfinite(values)
    if not np.any(finite):
        raise ValueError("Cannot plot separatrix mesh because no finite grid values were computed.")
    vmin = np.nanmin(values)
    vmax = np.nanmax(values)
    if not (vmin <= level <= vmax):
        raise ValueError(
            f"Cannot plot separatrix mesh at q = {level:g}; available committor range is "
            f"[{vmin:g}, {vmax:g}]."
        )

    centers = [0.5 * (edge[:-1] + edge[1:]) for edge in edges]
    tetrahedra = (
        (0, 5, 1, 6),
        (0, 1, 2, 6),
        (0, 2, 3, 6),
        (0, 3, 7, 6),
        (0, 7, 4, 6),
        (0, 4, 5, 6),
    )

    vertices = []
    faces = []
    cube_corners = (
        values[:-1, :-1, :-1],
        values[1:, :-1, :-1],
        values[1:, 1:, :-1],
        values[:-1, 1:, :-1],
        values[:-1, :-1, 1:],
        values[1:, :-1, 1:],
        values[1:, 1:, 1:],
        values[:-1, 1:, 1:],
    )
    cube_min = np.minimum.reduce(cube_corners)
    cube_max = np.maximum.reduce(cube_corners)

    for i, j, k in np.argwhere((cube_min <= level) & (cube_max >= level)):
        x0, x1 = centers[0][i], centers[0][i + 1]
        y0, y1 = centers[1][j], centers[1][j + 1]
        z0, z1 = centers[2][k], centers[2][k + 1]
        cube_values = np.array(
            [
                values[i, j, k],
                values[i + 1, j, k],
                values[i + 1, j + 1, k],
                values[i, j + 1, k],
                values[i, j, k + 1],
                values[i + 1, j, k + 1],
                values[i + 1, j + 1, k + 1],
                values[i, j + 1, k + 1],
            ],
            dtype=float,
        )
        cube_points = np.array(
            [
                [x0, y0, z0],
                [x1, y0, z0],
                [x1, y1, z0],
                [x0, y1, z0],
                [x0, y0, z1],
                [x1, y0, z1],
                [x1, y1, z1],
                [x0, y1, z1],
            ],
            dtype=float,
        )

        for tetra in tetrahedra:
            triangles = _triangulate_tetrahedron(cube_points[list(tetra)], cube_values[list(tetra)], level)
            for triangle in triangles:
                start = len(vertices)
                vertices.extend(triangle)
                faces.append((start, start + 1, start + 2))

    if not faces:
        raise ValueError(f"Cannot plot separatrix mesh; no triangles found at q = {level:g}.")

    return np.asarray(vertices, dtype=float), np.asarray(faces, dtype=np.int64)


def _mesh_edge_lines(vertices, faces, stride=1):
    stride = max(int(stride), 1)
    edge_x = []
    edge_y = []
    edge_z = []
    for face in faces[::stride]:
        for start, end in ((0, 1), (1, 2), (2, 0)):
            p0 = vertices[face[start]]
            p1 = vertices[face[end]]
            edge_x.extend([p0[0], p1[0], None])
            edge_y.extend([p0[1], p1[1], None])
            edge_z.extend([p0[2], p1[2], None])
    return edge_x, edge_y, edge_z


def _auto_alphahull(edges, scale=2.5):
    spacings = []
    for edge in edges:
        edge = np.asarray(edge, dtype=float)
        if edge.size > 1:
            spacing = np.diff(edge)
            spacing = spacing[np.isfinite(spacing) & (spacing > 0)]
            if spacing.size:
                spacings.append(np.median(spacing))
    if not spacings:
        return 0
    return float(scale) * float(np.median(spacings))


def _resolve_alphahull(value, edges, scale=2.5):
    if isinstance(value, str):
        if value.lower() == "auto":
            return _auto_alphahull(edges, scale=scale)
        return float(value)
    if value is None:
        return _auto_alphahull(edges, scale=scale)
    return value


def _resolve_level_tolerance(value, cfg):
    if isinstance(value, str):
        if value.lower() == "auto":
            q_vmin = cfg["plot"].get("vmin", 0.0)
            q_vmax = cfg["plot"].get("vmax", 1.0)
            return 0.025 * float(q_vmax - q_vmin)
        return float(value)
    return float(value)


def _committor_mesh_trace(go, vertices, edges, level, cfg, *, showlegend=True, source_label=None):
    plot3d_cfg = cfg.get("plot_3d", {})
    vertices = np.unique(np.round(vertices, decimals=12), axis=0)
    if vertices.shape[0] < 4:
        label = f" from {source_label}" if source_label else ""
        raise ValueError(f"Cannot plot q = {level:g} alpha hull{label}; fewer than four vertices were found.")

    alphahull = _resolve_alphahull(
        plot3d_cfg.get("committor_alphahull", "auto"),
        edges,
        scale=plot3d_cfg.get("committor_alphahull_scale", 2.5),
    )
    color = _cmap_color(
        level,
        cfg["plot"].get("cmap", "RdBu_r"),
        cfg["plot"].get("vmin", 0.0),
        cfg["plot"].get("vmax", 1.0),
    )
    return go.Mesh3d(
        x=vertices[:, 0],
        y=vertices[:, 1],
        z=vertices[:, 2],
        alphahull=alphahull,
        opacity=plot3d_cfg.get("committor_opacity", 0.55),
        color=color,
        showscale=False,
        name=f"q = {level:g}",
        showlegend=showlegend,
        hovertemplate=f"q = {level:g}<extra></extra>",
    )


def _indexed_isosurface_mesh_trace(
    go,
    vertices,
    faces,
    *,
    opacity,
    color,
    name,
    showlegend=True,
    hovertemplate=None,
):
    """Build a Plotly trace from an explicitly indexed isosurface mesh."""
    trace_kwargs = {}
    if hovertemplate is not None:
        trace_kwargs["hovertemplate"] = hovertemplate
    return go.Mesh3d(
        x=vertices[:, 0],
        y=vertices[:, 1],
        z=vertices[:, 2],
        i=faces[:, 0],
        j=faces[:, 1],
        k=faces[:, 2],
        opacity=opacity,
        color=color,
        showscale=False,
        name=name,
        showlegend=showlegend,
        **trace_kwargs,
    )


def _grid_isosurface_mesh_trace(
    go,
    values,
    edges,
    level,
    **trace_kwargs,
):
    """Extract and render a level set from a regular 3D grid."""
    vertices, faces = _isosurface_mesh(values, edges, level)
    return _indexed_isosurface_mesh_trace(go, vertices, faces, **trace_kwargs)


def _committor_grid_level_mesh_trace(go, q_values, edges, level, cfg, *, showlegend=True):
    plot3d_cfg = cfg.get("plot_3d", {})
    color = _cmap_color(
        level,
        cfg["plot"].get("cmap", "RdBu_r"),
        cfg["plot"].get("vmin", 0.0),
        cfg["plot"].get("vmax", 1.0),
    )
    return _grid_isosurface_mesh_trace(
        go,
        q_values,
        edges,
        level,
        opacity=plot3d_cfg.get("committor_opacity", 0.55),
        color=color,
        name=f"q = {level:g}",
        showlegend=showlegend,
        hovertemplate=f"q = {level:g}<extra></extra>",
    )


def _committor_sample_level_mesh_trace(go, plot_data, qvalues, edges, level, cfg, *, showlegend=True):
    plot3d_cfg = cfg.get("plot_3d", {})
    tolerance = _resolve_level_tolerance(plot3d_cfg.get("committor_level_tolerance", 0.025), cfg)
    min_points = int(plot3d_cfg.get("committor_min_level_points", 20))

    points = np.asarray(plot_data, dtype=float)
    values = np.asarray(qvalues, dtype=float).reshape(-1)
    finite = np.isfinite(values) & np.all(np.isfinite(points), axis=1)
    level_mask = finite & (np.abs(values - level) <= tolerance)
    vertices = points[level_mask]
    if vertices.shape[0] < min_points:
        raise ValueError(
            f"Cannot plot q = {level:g} sample alpha hull; found {vertices.shape[0]} points "
            f"within +/- {tolerance:g}, need at least {min_points}."
        )

    return _committor_mesh_trace(
        go,
        vertices,
        edges,
        level,
        cfg,
        showlegend=showlegend,
        source_label="sampled points",
    )


def _committor_scatter_trace(go, plot_data, qvalues, cfg):
    """Build a 3D sample scatter colored by each sample's committor value."""
    points = np.asarray(plot_data, dtype=float)
    values = np.asarray(qvalues, dtype=float).reshape(-1)
    if len(points) != len(values):
        raise ValueError("3D scatter coordinates and committor values must have the same length.")

    finite = np.isfinite(values) & np.all(np.isfinite(points), axis=1)
    if not np.any(finite):
        raise ValueError("Cannot plot 3D committor scatter because no finite samples were found.")

    points = points[finite]
    values = values[finite]
    plot3d_cfg = cfg.get("plot_3d", {})
    show_colorbar = bool(plot3d_cfg.get("scatter_colorbar", True))
    marker = {
        "size": plot3d_cfg.get("scatter_size", 3.0),
        "opacity": plot3d_cfg.get("scatter_opacity", 0.7),
        "color": values,
        "colorscale": _plotly_colorscale_from_cmap(cfg["plot"].get("cmap", "RdBu_r")),
        "cmin": cfg["plot"].get("vmin", 0.0),
        "cmax": cfg["plot"].get("vmax", 1.0),
        "showscale": show_colorbar,
    }
    if show_colorbar:
        marker["colorbar"] = {"title": plot3d_cfg.get("scatter_colorbar_title", "q")}

    return go.Scatter3d(
        x=points[:, 0],
        y=points[:, 1],
        z=points[:, 2],
        mode="markers",
        marker=marker,
        name="committor samples",
        customdata=values,
        hovertemplate="x=%{x:.4g}<br>y=%{y:.4g}<br>z=%{z:.4g}<br>q=%{customdata:.4g}<extra></extra>",
    )


def _save_plotly_figure(fig, output_path, cfg):
    plot3d_cfg = cfg.get("plot_3d", {})
    html_output = plot3d_cfg.get("html_output")
    if html_output:
        fig.write_html(html_output)

    try:
        fig.write_image(
            output_path,
            width=plot3d_cfg.get("width", 1600),
            height=plot3d_cfg.get("height", 1200),
            scale=plot3d_cfg.get("scale", 2),
        )
    except ValueError as exc:
        raise RuntimeError(
            "Saving Plotly static images requires the 'kaleido' package. "
            "Install it in this environment, or set plot_3d.html_output to save an interactive HTML file."
        ) from exc

    print(f"Saved → {output_path}")


def _plotly_font(cfg):
    style_params, font_path = plot_style_params(cfg)
    plot_style = cfg.get("plot_style", {}) if isinstance(cfg.get("plot_style"), dict) else {}
    font = {"size": plot_style.get("plotly_font_size", style_params.get("font.size", 16))}
    if font_path and os.path.exists(font_path):
        font_manager.fontManager.addfont(font_path)
        font["family"] = font_manager.FontProperties(fname=font_path).get_name()
    return font


def _free_energy_colorbar_path(cfg):
    configured = cfg.get("plot_3d", {}).get("free_energy_colorbar_output")
    if configured:
        return Path(configured)
    output_path = Path(cfg["output_path"])
    return output_path.with_name(f"{output_path.stem}_free_energy_colorbar.pdf")


def save_free_energy_colorbar(cfg, *, vmin, vmax, cmap_spec):
    if cmap_spec is None:
        return None

    plot3d_cfg = cfg.get("plot_3d", {})
    fe_cfg = cfg["free_energy"]
    orientation = plot3d_cfg.get("free_energy_colorbar_orientation", "vertical")
    figsize = plot3d_cfg.get("free_energy_colorbar_figsize", [1.1, 3.2])
    if orientation == "horizontal" and figsize == [1.1, 3.2]:
        figsize = [3.2, 1.1]

    outpath = _free_energy_colorbar_path(cfg)
    outpath.parent.mkdir(parents=True, exist_ok=True)

    norm = plt.Normalize(vmin=float(vmin), vmax=float(vmax))
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=_matplotlib_cmap(cmap_spec))
    mappable.set_array([])
    label = fe_cfg.get("unit", "F")
    detached_cfg = copy.deepcopy(cfg)
    mode_key = "presentation" if plot_mode(cfg) == "presentation" else "publication"
    detached_cfg.setdefault(mode_key, {}).setdefault("colorbar", {})[
        f"detached_{orientation}_figsize"
    ] = figsize
    save_detached_colorbar(mappable, outpath, detached_cfg, orientation=orientation, label=label)
    print(f"Saved free-energy colorbar → {outpath}")
    return outpath


def plot_3d(cfg, plot_cvs, plot_data, qvalues, *, pathway_linewidth_scale=1.0):
    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise ImportError("3D committor plots require plotly. Install 'plotly' in this environment.") from exc

    plot3d_cfg = cfg.get("plot_3d", {})
    committor_levels = plot3d_cfg.get("committor_levels", [0.1, 0.5, 0.9])
    if isinstance(committor_levels, int):
        q_vmin = cfg["plot"].get("vmin", 0.0)
        q_vmax = cfg["plot"].get("vmax", 1.0)
        committor_levels = np.linspace(q_vmin, q_vmax, committor_levels + 2)[1:-1].tolist()
    else:
        committor_levels = list(committor_levels or [])
    separatrix = plot3d_cfg.get("separatrix", False)
    needs_committor_grid = bool(committor_levels) or separatrix

    edges = None
    q_values = None
    if needs_committor_grid:
        denom, edges = _histogramdd(plot_data, cfg)
        num, _ = _histogramdd(plot_data, cfg, weights=qvalues)

        if plot3d_cfg.get("smooth_sigma", 0.0):
            from scipy.ndimage import gaussian_filter

            sigma = plot3d_cfg["smooth_sigma"]
            denom = gaussian_filter(denom.astype(float), sigma=sigma)
            num = gaussian_filter(num.astype(float), sigma=sigma)

        density_cutoff = plot3d_cfg.get("min_density_fraction", 1e-4) * np.nanmax(denom)
        mask = denom <= density_cutoff
        average_q = np.divide(num, denom, out=np.full_like(num, np.nan, dtype=float), where=denom > 0)
        average_q[mask] = np.nan
        q_values = _nearest_filled_surface_values(average_q)

    fig = go.Figure()

    if plot3d_cfg.get("free_energy", True):
        F, fe_edges = compute_free_energy_3d(plot_data, cfg)
        fe_X, fe_Y, fe_Z = _grid_centers(fe_edges)
        fe_levels = get_free_energy_levels(F, cfg)
        if isinstance(fe_levels, int):
            fe_vmin = cfg["free_energy"].get("vmin")
            fe_vmax = cfg["free_energy"].get("vmax")
            if fe_vmin is None:
                fe_vmin = np.nanmin(F)
            if fe_vmax is None:
                fe_vmax = np.nanmax(F)
        else:
            fe_vmin = np.nanmin(fe_levels)
            fe_vmax = np.nanmax(fe_levels)

        fe_values = _filled_surface_values(F, fill_value=fe_vmax + 1.0)
        fe_cmap = cfg["free_energy"].get("cmap")
        save_free_energy_colorbar(cfg, vmin=fe_vmin, vmax=fe_vmax, cmap_spec=fe_cmap)
        if isinstance(fe_levels, int):
            fe_color_kwargs = (
                {
                    "colorscale": _plotly_colorscale_from_cmap(fe_cmap),
                    "cmin": fe_vmin,
                    "cmax": fe_vmax,
                    "showscale": cfg["free_energy"].get("show_colorbar", True),
                    "colorbar": {"title": cfg["free_energy"].get("unit", "F")},
                }
                if fe_cmap
                else {"colorscale": _single_color_scale("lightgray"), "showscale": False}
            )
            fig.add_trace(
                go.Isosurface(
                    x=fe_X.ravel(),
                    y=fe_Y.ravel(),
                    z=fe_Z.ravel(),
                    value=fe_values.ravel(),
                    isomin=fe_vmin,
                    isomax=fe_vmax,
                    surface_count=plot3d_cfg.get("surface_count") or fe_levels,
                    opacity=plot3d_cfg.get("free_energy_opacity", 0.16),
                    **fe_color_kwargs,
                    caps={"x": {"show": False}, "y": {"show": False}, "z": {"show": False}},
                    #name="free energy",
                )
            )
        else:
            for level_index, level in enumerate(fe_levels):
                fig.add_trace(
                    go.Isosurface(
                        x=fe_X.ravel(),
                        y=fe_Y.ravel(),
                        z=fe_Z.ravel(),
                        value=fe_values.ravel(),
                        isomin=level,
                        isomax=level,
                        surface_count=1,
                        opacity=plot3d_cfg.get("free_energy_opacity", 0.16),
                        colorscale=_single_color_scale(
                            _cmap_color(level, fe_cmap, fe_vmin, fe_vmax) if fe_cmap else "lightgray"
                        ),
                        showscale=False,
                        showlegend=level_index == 0,
                        caps={"x": {"show": False}, "y": {"show": False}, "z": {"show": False}},
                        name="free energy",
                    )
                )

    committor_alphahull_source = str(plot3d_cfg.get("committor_alphahull_source", "grid")).lower()
    if committor_alphahull_source == "sampled":
        committor_alphahull_source = "samples"
    if committor_alphahull_source not in {"grid", "samples"}:
        raise ValueError("plot_3d.committor_alphahull_source must be 'grid', 'samples', or 'sampled'.")
    for level_index, level in enumerate(committor_levels):
        if separatrix and np.isclose(level, 0.5):
            continue
        try:
            trace_kwargs = {
                "showlegend": level_index == 0 or not isinstance(plot3d_cfg.get("committor_levels"), int)
            }
            if committor_alphahull_source == "samples":
                trace = _committor_sample_level_mesh_trace(
                    go,
                    plot_data,
                    qvalues,
                    edges,
                    float(level),
                    cfg,
                    **trace_kwargs,
                )
            else:
                trace = _committor_grid_level_mesh_trace(
                    go,
                    q_values,
                    edges,
                    float(level),
                    cfg,
                    **trace_kwargs,
                )
        except ValueError as exc:
            print(f"Warning: {exc}")
            continue
        fig.add_trace(trace)

    if separatrix:
        separatrix_level = plot3d_cfg.get("separatrix_level", 0.5)
        mesh_vertices, mesh_faces = _isosurface_mesh(q_values, edges, separatrix_level)
        fig.add_trace(
            _indexed_isosurface_mesh_trace(
                go,
                mesh_vertices,
                mesh_faces,
                opacity=plot3d_cfg.get("separatrix_opacity", plot3d_cfg.get("committor_opacity", 0.55)),
                color=plot3d_cfg.get("separatrix_color", "gray"),
                name=f"separatrix q = {separatrix_level:g}",
            )
        )
        if plot3d_cfg.get("separatrix_mesh", True):
            edge_x, edge_y, edge_z = _mesh_edge_lines(
                mesh_vertices,
                mesh_faces,
                stride=plot3d_cfg.get("separatrix_mesh_stride", 1),
            )
            fig.add_trace(
                go.Scatter3d(
                    x=edge_x,
                    y=edge_y,
                    z=edge_z,
                    mode="lines",
                    line={
                        "color": plot3d_cfg.get("separatrix_mesh_color", "black"),
                        "width": plot3d_cfg.get("separatrix_mesh_width", 1.0),
                    },
                    name="separatrix mesh",
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

    if plot3d_cfg.get("scatter", False):
        fig.add_trace(_committor_scatter_trace(go, plot_data, qvalues, cfg))

    plot_pathways_3d(
        fig,
        cfg.get("pathways"),
        plot_cvs,
        go,
        linewidth_scale=pathway_linewidth_scale,
    )

    axis_labels = [
        cfg["axes"].get("x_label") or get_cv_label(plot_cvs[0], cfg, mode="feature"),
        cfg["axes"].get("y_label") or get_cv_label(plot_cvs[1], cfg, mode="feature"),
        cfg["axes"].get("z_label") or get_cv_label(plot_cvs[2], cfg, mode="feature"),
    ]
    scene = {
        "xaxis": {"title": axis_labels[0], "backgroundcolor": "white", "gridcolor": "lightgray"},
        "yaxis": {"title": axis_labels[1], "backgroundcolor": "white", "gridcolor": "lightgray"},
        "zaxis": {"title": axis_labels[2], "backgroundcolor": "white", "gridcolor": "lightgray"},
    }
    xlim = cfg["axes"].get("xlim", cfg.get("xlim"))
    ylim = cfg["axes"].get("ylim", cfg.get("ylim"))
    zlim = cfg["axes"].get("zlim", cfg.get("zlim"))
    if xlim is not None:
        scene["xaxis"]["range"] = xlim
    if ylim is not None:
        scene["yaxis"]["range"] = ylim
    if zlim is not None:
        scene["zaxis"]["range"] = zlim

    margin = plot3d_cfg.get("margin", {"l": 0, "r": 0, "t": 0, "b": 0})
    fig.update_layout(
        template="plotly_white",
        width=plot3d_cfg.get("width", 1600),
        height=plot3d_cfg.get("height", 1200),
        scene=scene,
        font=_plotly_font(cfg),
        legend={
            "bgcolor": "white",
            "bordercolor": "white",
            "borderwidth": 1,
        },
        margin=margin,
    )

    _save_plotly_figure(fig, cfg["output_path"], cfg)


def _normalize_annotations_config(annotations_cfg):
    if not annotations_cfg:
        return None
    if isinstance(annotations_cfg, (str, os.PathLike)):
        return {"paths": [str(annotations_cfg)]}
    if isinstance(annotations_cfg, list):
        return {"paths": annotations_cfg}
    return annotations_cfg


def _resolve_annotation_labels(n_points, cfg):
    labels = cfg.get("labels")
    if labels is None:
        start = int(cfg.get("start", 0))
        return [str(index) for index in range(start, start + n_points)]
    if len(labels) != n_points:
        raise ValueError(
            f"annotations.labels has {len(labels)} entries, but {n_points} annotation points were loaded."
        )
    return [str(label) for label in labels]


def load_annotations(annotations_cfg, plot_cvs):
    cfg = _normalize_annotations_config(annotations_cfg)
    if not cfg:
        return None, None

    paths = cfg.get("paths") or cfg.get("csvs") or cfg.get("files")
    if isinstance(paths, (str, os.PathLike)):
        paths = [str(paths)]
    if not paths:
        raise ValueError("annotations must define at least one CSV path.")

    rows = []
    for path in paths:
        table = pd.read_csv(path)
        missing = [cv for cv in plot_cvs if cv not in table.columns]
        if missing:
            raise ValueError(f"Annotation CSV '{path}' is missing plot_cvs columns: {missing}")
        annotation_rows = table.loc[:, plot_cvs].copy()
        annotation_rows["annotation_source"] = str(path)
        rows.append(annotation_rows)

    annotations = pd.concat(rows, ignore_index=True)
    labels = _resolve_annotation_labels(len(annotations), cfg)
    return annotations, labels


def plot_annotations(ax, annotations_cfg, plot_cvs, parent_cfg=None):
    annotations, labels = load_annotations(annotations_cfg, plot_cvs)
    if annotations is None:
        return

    cfg = _normalize_annotations_config(annotations_cfg)
    fontsize = cfg.get("fontsize", plot_fontsize(parent_cfg, "annotation_fontsize"))
    color = cfg.get("color", "black")
    box_alpha = cfg.get("box_alpha", 0.65)
    box_color = cfg.get("box_color", "white")
    edge_color = cfg.get("edge_color", "none")
    zorder = cfg.get("zorder", 10)

    for (_, row), label in zip(annotations.iterrows(), labels):
        ax.text(
            row[plot_cvs[0]],
            row[plot_cvs[1]],
            label,
            ha="center",
            va="center",
            fontsize=fontsize,
            color=color,
            zorder=zorder,
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": box_color,
                "edgecolor": edge_color,
                "alpha": box_alpha,
            },
        )


def _normalize_pathways_config(pathways_cfg, *, linewidth_scale=1.0):
    if not pathways_cfg:
        return None
    if isinstance(pathways_cfg, (str, os.PathLike)):
        cfg = copy.deepcopy(CONFIG["pathways"])
        cfg["directory"] = str(pathways_cfg)
        for key in ("linewidth", "extended_linewidth", "outline_linewidth"):
            cfg[key] = float(cfg[key]) * float(linewidth_scale)
        return cfg
    cfg = copy.deepcopy(CONFIG["pathways"])
    cfg.update(pathways_cfg)
    if cfg.get("directory") is None and not cfg.get("files"):
        return None
    for key in ("linewidth", "extended_linewidth", "outline_linewidth"):
        cfg[key] = float(cfg[key]) * float(linewidth_scale)
    return cfg


def _apply_presentation_committor_style(cfg):
    """Apply committor-only visual scaling without affecting other modes."""
    if plot_mode(cfg) != "presentation":
        return 1.0

    presentation = cfg.setdefault("presentation", {})
    colorbar = presentation.setdefault("colorbar", {})
    orientation = str(colorbar.get("integrated_orientation", "horizontal")).lower()
    if orientation == "horizontal":
        baseline = float(colorbar.get("integrated_height", colorbar.get("height", 0.16)))
        colorbar["integrated_height"] = (
            baseline * PRESENTATION_COMMITTOR_COLORBAR_WIDTH_SCALE
        )
    else:
        baseline = float(colorbar.get("width", 0.22))
        colorbar["width"] = baseline * PRESENTATION_COMMITTOR_COLORBAR_WIDTH_SCALE

    free_energy = cfg.setdefault("free_energy", {})
    free_energy["label_fontsize"] = (
        float(plot_fontsize(cfg, "xtick_labelsize"))
        * PRESENTATION_COMMITTOR_CONTOUR_LABEL_RATIO
    )
    annotation_fontsize = float(plot_fontsize(cfg, "xtick_labelsize"))
    annotations = cfg.get("annotations")
    if isinstance(annotations, dict):
        annotations["fontsize"] = annotation_fontsize
    elif isinstance(annotations, list):
        cfg["annotations"] = {
            "paths": annotations,
            "fontsize": annotation_fontsize,
        }
    return PRESENTATION_COMMITTOR_PATHWAY_LINEWIDTH_SCALE


def _load_pathway_table(pathways_dir, filename, *, required):
    if filename is None:
        return None
    path = Path(pathways_dir) / filename
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Pathway file not found: {path}")
        return None
    return pd.read_csv(path)


def _load_pathway_text_files(cfg, plot_cvs):
    files = cfg.get("files")
    if isinstance(files, (str, os.PathLike)):
        files = [str(files)]
    if not files:
        return None, None

    columns = cfg.get("columns") or plot_cvs
    if len(columns) != len(plot_cvs):
        raise ValueError(
            "pathways.columns must contain one name for each entry in plot_cvs."
        )

    trim_start = int(cfg.get("trim_start", 0))
    trim_end = int(cfg.get("trim_end", 0))
    if trim_start < 0 or trim_end < 0:
        raise ValueError("pathways.trim_start and pathways.trim_end must be non-negative.")

    tables = []
    for path_index, filename in enumerate(files):
        path = Path(filename)
        if not path.exists():
            raise FileNotFoundError(f"Pathway file not found: {path}")
        values = np.loadtxt(path, ndmin=2)
        if values.shape[1] != len(columns):
            raise ValueError(
                f"Pathway file '{path}' has {values.shape[1]} columns; "
                f"expected {len(columns)}."
            )
        stop = len(values) - trim_end if trim_end else len(values)
        values = values[trim_start:stop]
        if len(values) < 2:
            raise ValueError(
                f"Pathway file '{path}' has fewer than two images after trimming."
            )
        table = pd.DataFrame(values, columns=columns)
        table["cluster"] = path_index
        table["image"] = np.arange(len(table))
        table["path_label"] = f"path {path_index + 1}"
        tables.append(table)

    return pd.concat(tables, ignore_index=True), ", ".join(map(str, files))


def _load_configured_pathways(cfg, plot_cvs):
    text_table, source_name = _load_pathway_text_files(cfg, plot_cvs)
    if text_table is not None:
        return text_table, source_name

    pathways_dir = cfg["directory"]
    filename = cfg.get("file", "paths.csv")
    return (
        _load_pathway_table(pathways_dir, filename, required=True),
        str(Path(pathways_dir) / filename),
    )


def _pathway_xy(table, plot_cvs, source_name):
    columns = []
    for cv in plot_cvs:
        if cv in table.columns:
            columns.append(pd.to_numeric(table[cv], errors="coerce").to_numpy(dtype=float))
            continue
        sin_col = f"{cv}_sin"
        cos_col = f"{cv}_cos"
        if sin_col in table.columns and cos_col in table.columns:
            sines = pd.to_numeric(table[sin_col], errors="coerce").to_numpy(dtype=float)
            cosines = pd.to_numeric(table[cos_col], errors="coerce").to_numpy(dtype=float)
            columns.append(np.degrees(np.arctan2(sines, cosines)))
            continue
        raise ValueError(f"Pathway table '{source_name}' is missing plot CV '{cv}' or its sin/cos pair.")
    return np.column_stack(columns)


def _public_cluster_suffix(cluster) -> str:
    try:
        cluster_id = int(cluster)
    except (TypeError, ValueError):
        return str(cluster)
    if cluster_id == -1:
        return "Noise"
    return str(cluster_id + 1)


def _pathway_label(label_prefix, group_index, raw_label=None):
    """Normalize historical path 0 labels while retaining custom labels."""
    if raw_label is not None:
        text = str(raw_label)
        if not text.lower().startswith("path "):
            return text
    return f"{label_prefix} {group_index}"


def _plot_pathway_table(ax, table, plot_cvs, cfg, *, source_name, extended=False):
    if table is None or table.empty:
        return 0

    xy = _pathway_xy(table, plot_cvs, source_name)
    periodic_dimensions = periodic_dimensions_for_columns(
        table,
        plot_cvs,
        explicit_periodic_columns=cfg.get("periodic_cvs"),
    )
    table = table.copy()
    table["_plot_x"] = xy[:, 0]
    table["_plot_y"] = xy[:, 1]

    linewidth = cfg.get("extended_linewidth", 1.8) if extended else cfg.get("linewidth", 1.8)
    alpha = cfg.get("extended_alpha", 0.6) if extended else cfg.get("alpha", 0.95)
    label_prefix = f"extended {cfg.get('label', 'path')}" if extended else cfg.get("label", "path")
    zorder = cfg.get("zorder", 8)

    grouped = table.groupby("cluster", sort=True) if "cluster" in table.columns else [(None, table)]
    grouped = list(grouped)
    palette = sns.color_palette(cfg.get("palette", "colorblind"), n_colors=max(len(grouped), 1))

    for group_index, (cluster, group) in enumerate(grouped, start=1):
        group = group.sort_values("image") if "image" in group.columns else group
        label = None
        if cfg.get("label_clusters", False):
            label = (
                f"{label_prefix} {_public_cluster_suffix(cluster)}"
                if cluster is not None
                else label_prefix
            )
        else:
            raw_label = group["path_label"].iloc[0] if "path_label" in group.columns else None
            label = _pathway_label(label_prefix, group_index, raw_label)

        coordinates = group[["_plot_x", "_plot_y"]].to_numpy(dtype=float)
        segments = split_periodic_path_for_plotting(coordinates, periodic_dimensions)
        for segment_index, segment in enumerate(segments):
            line = ax.plot(
                segment[:, 0],
                segment[:, 1],
                color=palette[(group_index - 1) % len(palette)],
                linewidth=linewidth,
                alpha=alpha,
                zorder=zorder,
                label=label if segment_index == 0 else None,
            )[0]
            if cfg.get("outline", True):
                line.set_path_effects([
                    path_effects.Stroke(
                        linewidth=linewidth + cfg.get("outline_linewidth", 1.2),
                        foreground=cfg.get("outline_color", "black"),
                        alpha=alpha,
                    ),
                    path_effects.Normal(),
                ])

    return len(grouped)


def _pathway_groups(table, plot_cvs, source_name):
    xy = _pathway_xy(table, plot_cvs, source_name)
    table = table.copy()
    for dim, column in enumerate(("_plot_x", "_plot_y", "_plot_z")):
        table[column] = xy[:, dim]

    grouped = table.groupby("cluster", sort=True) if "cluster" in table.columns else [(None, table)]
    groups = []
    for cluster, group in grouped:
        group = group.sort_values("image") if "image" in group.columns else group
        groups.append((cluster, group))
    return groups


def _plot_pathway_table_3d(fig, table, plot_cvs, cfg, go, *, source_name, extended=False):
    if table is None or table.empty:
        return 0

    if len(plot_cvs) != 3:
        raise ValueError("3D pathway plotting requires exactly three plot_cvs.")

    groups = _pathway_groups(table, plot_cvs, source_name)
    periodic_dimensions = periodic_dimensions_for_columns(
        table,
        plot_cvs,
        explicit_periodic_columns=cfg.get("periodic_cvs"),
    )
    palette = sns.color_palette(cfg.get("palette", "colorblind"), n_colors=max(len(groups), 1)).as_hex()
    linewidth = cfg.get("extended_linewidth", 1.8) if extended else cfg.get("linewidth", 1.8)
    alpha = cfg.get("extended_alpha", 0.6) if extended else cfg.get("alpha", 0.95)
    label_prefix = f"extended {cfg.get('label', 'path')}" if extended else cfg.get("label", "path")
    style = str(cfg.get("style", "line")).lower()
    if style == "steamtube":
        style = "streamtube"

    n_plotted = 0
    for group_index, (cluster, group) in enumerate(groups, start=1):
        if len(group) < 2:
            continue

        label = None
        if cfg.get("label_clusters", False):
            label = (
                f"{label_prefix} {_public_cluster_suffix(cluster)}"
                if cluster is not None
                else label_prefix
            )
        else:
            raw_label = group["path_label"].iloc[0] if "path_label" in group.columns else None
            label = _pathway_label(label_prefix, group_index, raw_label)

        color = palette[(group_index - 1) % len(palette)]
        coordinates = group[["_plot_x", "_plot_y", "_plot_z"]].to_numpy(dtype=float)
        segments = split_periodic_path_for_plotting(coordinates, periodic_dimensions)
        if style == "streamtube":
            for segment_index, coords in enumerate(segments):
                if len(coords) < 2:
                    continue
                starts = coords[:-1]
                vectors = coords[1:] - coords[:-1]
                fig.add_trace(
                    go.Streamtube(
                        x=starts[:, 0],
                        y=starts[:, 1],
                        z=starts[:, 2],
                        u=vectors[:, 0],
                        v=vectors[:, 1],
                        w=vectors[:, 2],
                        starts={"x": [coords[0, 0]], "y": [coords[0, 1]], "z": [coords[0, 2]]},
                        colorscale=_single_color_scale(color),
                        showscale=False,
                        sizeref=cfg.get("streamtube_sizeref", 0.25),
                        maxdisplayed=cfg.get("streamtube_maxdisplayed", 1000),
                        opacity=alpha,
                        name=label,
                        showlegend=segment_index == 0,
                    )
                )
        else:
            for segment_index, segment in enumerate(segments):
                if cfg.get("outline", True):
                    fig.add_trace(
                        go.Scatter3d(
                            x=segment[:, 0],
                            y=segment[:, 1],
                            z=segment[:, 2],
                            mode="lines",
                            line={
                                "color": cfg.get("outline_color", "black"),
                                "width": linewidth + cfg.get("outline_linewidth", 1.2),
                            },
                            opacity=alpha,
                            name=label,
                            showlegend=False,
                            hoverinfo="skip",
                        )
                    )
                fig.add_trace(
                    go.Scatter3d(
                        x=segment[:, 0],
                        y=segment[:, 1],
                        z=segment[:, 2],
                        mode="lines",
                        line={"color": color, "width": linewidth},
                        opacity=alpha,
                        name=label,
                        showlegend=segment_index == 0,
                    )
                )
        n_plotted += 1

    return n_plotted


def plot_pathways(ax, pathways_cfg, plot_cvs, *, linewidth_scale=1.0):
    cfg = _normalize_pathways_config(pathways_cfg, linewidth_scale=linewidth_scale)
    if not cfg:
        return False

    pathways_dir = cfg.get("directory")
    paths, source_name = _load_configured_pathways(cfg, plot_cvs)
    n_plotted = _plot_pathway_table(
        ax,
        paths,
        plot_cvs,
        cfg,
        source_name=source_name,
    )

    if cfg.get("include_extended", False):
        extended = _load_pathway_table(pathways_dir, cfg.get("extended_file", "extended_paths.csv"), required=False)
        n_plotted += _plot_pathway_table(
            ax,
            extended,
            plot_cvs,
            cfg,
            source_name=str(Path(pathways_dir) / cfg.get("extended_file", "extended_paths.csv")),
            extended=True,
        )

    if n_plotted and cfg.get("legend", True):
        fraction = cfg.get("handlelength_fraction", 1.0 / 3.0)
        legend_kwargs = {
            "loc": cfg.get("legend_loc", "best"),
            "fancybox": False,
        }
        if fraction is not None:
            legend_kwargs["handlelength"] = plt.rcParams["legend.handlelength"] * float(fraction)
        ax.legend(
            **legend_kwargs,
        )

    return bool(n_plotted)


def plot_pathways_3d(fig, pathways_cfg, plot_cvs, go, *, linewidth_scale=1.0):
    cfg = _normalize_pathways_config(pathways_cfg, linewidth_scale=linewidth_scale)
    if not cfg:
        return False

    pathways_dir = cfg.get("directory")
    paths, source_name = _load_configured_pathways(cfg, plot_cvs)
    n_plotted = _plot_pathway_table_3d(
        fig,
        paths,
        plot_cvs,
        cfg,
        go,
        source_name=source_name,
    )

    if cfg.get("include_extended", False):
        extended = _load_pathway_table(pathways_dir, cfg.get("extended_file", "extended_paths.csv"), required=False)
        n_plotted += _plot_pathway_table_3d(
            fig,
            extended,
            plot_cvs,
            cfg,
            go,
            source_name=str(Path(pathways_dir) / cfg.get("extended_file", "extended_paths.csv")),
            extended=True,
        )

    return bool(n_plotted)


def _apply_trajectory_stride(traj, stride=1):
    """Subsample rows used for both committor inference and plotting."""
    if isinstance(stride, bool):
        raise ValueError("'stride' must be a positive integer.")
    try:
        parsed = int(stride)
        numeric = float(stride)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("'stride' must be a positive integer.") from exc
    if parsed < 1 or numeric != parsed:
        raise ValueError("'stride' must be a positive integer.")
    if parsed == 1:
        return traj
    return traj.iloc[::parsed].reset_index(drop=True)


def plot(cfg):
    cfg = copy.deepcopy(cfg)
    pathway_linewidth_scale = _apply_presentation_committor_style(cfg)
    set_plot_style(cfg)

    model_fn = cfg.get("model_fn")
    q_values_fn = cfg.get("q_values_fn")
    if model_fn is None and q_values_fn is None:
        raise ValueError("'model_fn' must be provided in config.")

    traj_fn_pattern = cfg.get("traj_fn_pattern")
    if traj_fn_pattern is None:
        raise ValueError("'traj_fn_pattern' must be provided in config.")

    plot_cvs = cfg.get("plot_cvs")
    if not plot_cvs or len(plot_cvs) not in (2, 3):
        raise ValueError("'plot_cvs' must be a list of two CV names for 2D plots or three CV names for 3D plots.")

    out_dir = os.path.dirname(cfg["output_path"]) or "."
    os.makedirs(out_dir, exist_ok=True)

    traj = _load_trajectories(traj_fn_pattern)
    stride = cfg.get("stride", 1)
    original_rows = len(traj)
    if q_values_fn is not None:
        q_values_col = cfg.get("q_values_col", "q_full")
        q_values_index_col = cfg.get("q_values_index_col", "frame_index")
        usecols = [q_values_col]
        if q_values_index_col is not None:
            usecols.append(q_values_index_col)
        q_table = pd.read_csv(q_values_fn, usecols=usecols)
        q_values_row_slice = cfg.get("q_values_row_slice")
        if q_values_row_slice is not None:
            if not isinstance(q_values_row_slice, (list, tuple)) or len(q_values_row_slice) != 2:
                raise ValueError("'q_values_row_slice' must be [start, stop].")
            start, stop = (int(value) for value in q_values_row_slice)
            if start < 0 or stop <= start:
                raise ValueError("'q_values_row_slice' must satisfy 0 <= start < stop.")
            q_table = q_table.iloc[start:stop].reset_index(drop=True)
        if q_values_index_col is None:
            if len(q_table) != original_rows:
                raise ValueError(
                    f"Precomputed committor table has {len(q_table)} rows, but the "
                    f"trajectory has {original_rows}; configure q_values_index_col "
                    "to align a partial result table."
                )
            frame_indices = np.arange(original_rows, dtype=int)
        else:
            raw_indices = pd.to_numeric(q_table[q_values_index_col], errors="raise").to_numpy()
            raw_indices = raw_indices - int(cfg.get("q_values_index_offset", 0))
            frame_indices = raw_indices.astype(int)
            if not np.array_equal(raw_indices, frame_indices):
                raise ValueError("Precomputed committor frame indices must be integers.")
            if len(np.unique(frame_indices)) != len(frame_indices):
                raise ValueError("Precomputed committor frame indices must be unique.")
            if np.any(frame_indices < 0) or np.any(frame_indices >= original_rows):
                raise ValueError(
                    "Precomputed committor frame indices fall outside the trajectory."
                )
        traj = traj.iloc[frame_indices].reset_index(drop=True)
        qvalues = q_table[q_values_col].to_numpy(dtype=float)
        aligned_rows = len(traj)
        traj = _apply_trajectory_stride(traj, stride)
        qvalues = qvalues[:: int(stride)]
        if len(traj) != aligned_rows:
            print(
                f"Applied committor stride {int(stride)}: "
                f"{aligned_rows} -> {len(traj)} rows"
            )
        if len(qvalues) != len(traj):
            raise ValueError(
                "Precomputed committor values do not align with the plotted trajectory."
            )
    else:
        traj = _apply_trajectory_stride(traj, stride)
        if len(traj) != original_rows:
            print(f"Applied committor stride {int(stride)}: {original_rows} -> {len(traj)} rows")
        device = torch.device(cfg.get("device", "cpu") if torch.cuda.is_available() else "cpu")
        model = torch.jit.load(model_fn, map_location=device).to(torch.float)
        model.eval()
        cvs = _get_cvs(cfg.get("cvs"), traj)
        qvalues = calc_committors_sig(model, traj[cvs].to_numpy(), device)
    plot_data = _extract_cvs(traj, plot_cvs)

    if len(plot_cvs) == 3:
        plot_3d(cfg, plot_cvs, plot_data, qvalues, pathway_linewidth_scale=pathway_linewidth_scale)
        return

    denom, xedges, yedges = np.histogram2d(
        plot_data[:, 0],
        plot_data[:, 1],
        bins=cfg["plot"].get("nbins", [50, 50]),
        range=cfg["plot"].get("range", None),
    )
    num, _, _ = np.histogram2d(
        plot_data[:, 0],
        plot_data[:, 1],
        bins=[xedges, yedges],
        weights=qvalues,
    )

    mask = denom == 0
    average_q = num / denom.clip(1)
    average_q[mask] = np.nan

    figsize = tuple(cfg["plot"].get("figsize", [4.0, 3.5]))
    mode = plot_mode(cfg)
    deterministic = mode != "flexible"
    publication = mode == "publication"
    mode_cfg = cfg.get(mode, {}) if isinstance(cfg.get(mode), dict) else {}
    colorbar_cfg = mode_cfg.get("colorbar", {}) if deterministic else {}
    colorbar_orientation = colorbar_cfg.get("integrated_orientation", "horizontal")
    if deterministic:
        axes_aspect = resolve_publication_axes_aspect(cfg, figsize=figsize) if publication else None
        fig, ax = publication_subplots(
            cfg,
            axes_aspect=axes_aspect,
            colorbar_mode=colorbar_cfg.get("mode", "integrated"),
            colorbar_orientation=colorbar_orientation,
        )
        # Committor coordinates are physical inputs, so display their values
        # without a multiplicative scientific offset in either deterministic mode.
        fig._publication_scientific = {"x": False, "y": False}
    else:
        fig, ax = publication_subplots(cfg, figsize=figsize, axes_aspect=figsize[0] / figsize[1])
    cmap = resolve_cmap(cfg["plot"].get("cmap", "RdBu_r"))
    cf = ax.pcolormesh(xedges, yedges, average_q.T, cmap=cmap, vmin=cfg["plot"].get("vmin", 0.0), vmax=cfg["plot"].get("vmax", 1.0))
    colorbar = add_publication_colorbar(fig, cf, ax=ax, config=cfg)
    if deterministic:
        configure_committor_colorbar(colorbar, cfg)
    colorbar.ax.set_title(
        cfg["plot"].get("colorbar_label", r"$q$"),
        fontsize=plot_fontsize(cfg, "colorbar_labelsize", plot_fontsize(cfg)),
        pad=cfg["plot"].get("colorbar_label_pad", 1.5),
    )

    if cfg["free_energy"].get("overlay", False):
        F, fxedges, fyedges = compute_free_energy(plot_data, cfg)
        X, Y = np.meshgrid(
            0.5 * (fxedges[:-1] + fxedges[1:]),
            0.5 * (fyedges[:-1] + fyedges[1:]),
        )
        fe_levels = get_free_energy_levels(F, cfg)
        contour_linewidth = cfg["free_energy"].get("linewidths", plot_linewidth(cfg, "contour_linewidth", 0.8))
        outline_linewidth = cfg["free_energy"].get(
            "outline_linewidths",
            plot_linewidth(cfg, "contour_outline_linewidth", contour_linewidth + 1.0),
        )
        if cfg["free_energy"].get("outline", True):
            ax.contour(
                X,
                Y,
                F.T,
                levels=fe_levels,
                colors=cfg["free_energy"].get("outline_color", "white"),
                linewidths=outline_linewidth,
                alpha=cfg["free_energy"].get("alpha", 0.8),
            )
        contour = ax.contour(
            X,
            Y,
            F.T,
            levels=fe_levels,
            colors=cfg["free_energy"].get("colors", "lightgray"),
            linewidths=contour_linewidth,
            alpha=cfg["free_energy"].get("alpha", 0.8),
        )
        if cfg["free_energy"].get("annotate", True):
            fmt = cfg["free_energy"].get("fmt", "%0.1f")
            contour_labelsize = cfg["free_energy"].get(
                "label_fontsize",
                plot_fontsize(cfg, "contour_labelsize"),
            )
            labels = ax.clabel(
                contour,
                fmt=fmt,
                inline=True,
                fontsize=contour_labelsize,
                colors=cfg["free_energy"].get("colors", "lightgray"),
            )
            if cfg["free_energy"].get("label_outline", True):
                label_effects = [
                    path_effects.withStroke(
                        linewidth=cfg["free_energy"].get("label_outline_linewidth", 2.5),
                        foreground=cfg["free_energy"].get("outline_color", "white"),
                    )
                ]
                for label in labels:
                    label.set_path_effects(label_effects)

    plot_pathways(
        ax,
        cfg.get("pathways"),
        plot_cvs,
        linewidth_scale=pathway_linewidth_scale,
    )
    plot_annotations(ax, cfg.get("annotations"), plot_cvs, cfg)

    ax.set_xlabel(cfg["axes"].get("x_label") or get_cv_label(plot_cvs[0], cfg, mode="feature"))
    ax.set_ylabel(cfg["axes"].get("y_label") or get_cv_label(plot_cvs[1], cfg, mode="feature"))
    xlim = cfg["axes"].get("xlim", cfg.get("xlim"))
    ylim = cfg["axes"].get("ylim", cfg.get("ylim"))
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    #ax.set_aspect("equal", adjustable="box")

    save_figure(fig, cfg["output_path"], cfg)
    print(f"Saved → {cfg['output_path']}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Plot committor from trained VCN model.")
    parser.add_argument("--config", default=None, help="Path to YAML/JSON config file.")
    parser.add_argument("--pathways-dir", default=None, help="Optional directory containing paths.csv to overlay.")
    parser.add_argument(
        "--include-extended-pathways",
        action="store_true",
        help="Also overlay extended_paths.csv from --pathways-dir or config pathways.directory.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = copy.deepcopy(CONFIG)
    if args.config:
        overrides = load_external_config(args.config)
        cfg.update(overrides)
    if args.pathways_dir:
        cfg["pathways"] = _normalize_pathways_config(cfg.get("pathways")) or copy.deepcopy(CONFIG["pathways"])
        cfg["pathways"]["directory"] = args.pathways_dir
    if args.include_extended_pathways:
        cfg["pathways"] = _normalize_pathways_config(cfg.get("pathways")) or copy.deepcopy(CONFIG["pathways"])
        cfg["pathways"]["include_extended"] = True

    plot(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
