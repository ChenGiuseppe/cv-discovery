"""Shared plotting configuration and deterministic figure geometry.

The module deliberately keeps the old ``plot_layout`` and ``figsize``
configuration semantics.  New plotting code can use :func:`figure_subplots`
to obtain a deterministic physical layout; selecting ``mode: flexible`` keeps
the legacy Matplotlib behaviour.  ``publication_subplots`` remains a public
compatibility wrapper.
"""

from __future__ import annotations

import math
import logging
import os
import re
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.font_manager as font_manager
from matplotlib import ticker
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import seaborn as sns


LOGGER = logging.getLogger(__name__)


# These are intentionally retained for flexible-mode compatibility.
DEFAULT_PLOT_LAYOUT = {
    "tight_layout": False,
    "bbox_inches": "tight",
    "pad_inches": 0.1,
    "tight_layout_pad": 0.1,
}

DEFAULT_PLOT_STYLE = {
    "mathtext.fontset": "stix",
    "axes.labelsize": 12,
    "axes.labelpad": 2.0,
    "axes.linewidth": 0.8,
    "font.size": 12,
    "legend.fontsize": 9,
    "lines.linewidth": 2.0,
    "xtick.major.pad": 1.0,
    "ytick.major.pad": 1.0,
    "xtick.minor.pad": 1.0,
    "ytick.minor.pad": 1.0,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.width": 0.8,
    "ytick.minor.width": 0.8,
}

# Contour annotations are secondary to axes and tick labels, so keep their
# repository-wide default slightly smaller than the publication body text.
DEFAULT_CONTOUR_LABELSIZE = 8

PUBLICATION_STYLE = {
    # The actual mathtext/font family is selected after installed-font
    # resolution in ``plot_style_params``.
    "mathtext.fontset": "dejavuserif",
    "axes.labelsize": 9,
    "axes.labelpad": 2.0,
    "axes.linewidth": 0.8,
    "font.size": 9,
    "legend.fontsize": 9,
    "lines.linewidth": 1.2,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.major.pad": 1.5,
    "ytick.major.pad": 1.5,
    "xtick.minor.pad": 1.5,
    "ytick.minor.pad": 1.5,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.width": 0.7,
    "ytick.minor.width": 0.7,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.minor.size": 7.0 / 3.0,
    "ytick.minor.size": 7.0 / 3.0,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
}

PRESENTATION_STYLE = {
    # Presentation figures are intended to remain legible when projected.
    "mathtext.fontset": "dejavuserif",
    "axes.labelsize": 22,
    "axes.labelpad": 4.0,
    "axes.linewidth": 1.35,
    "axes.titlesize": 24,
    "font.size": 20,
    "legend.fontsize": 18,
    "lines.linewidth": 2.0,
    "lines.markersize": 7.0,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "xtick.major.pad": 4.0,
    "ytick.major.pad": 4.0,
    "xtick.minor.pad": 3.0,
    "ytick.minor.pad": 3.0,
    "xtick.major.width": 1.35,
    "ytick.major.width": 1.35,
    "xtick.minor.width": 1.2,
    "ytick.minor.width": 1.2,
    "xtick.major.size": 6.0,
    "ytick.major.size": 6.0,
    "xtick.minor.size": 4.0,
    "ytick.minor.size": 4.0,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
}

PRESENTATION_FORMATS = {
    "widescreen": {
        "canvas": (13.333, 7.5),
        "safe_content": (12.0, 6.0),
    },
}

PRESENTATION_PRESETS = {
    "full": (9.6, 4.8),
    "wide": (9.6, 3.84),
    "two_thirds": (6.24, 4.0),
    "half": (4.64, 4.0),
    "half_wide": (4.64, 3.04),
    "third": (3.04, 3.2),
    "square": (4.4, 4.4),
}

STYLE_ALIASES = {
    "font_size": "font.size", "fontsize": "font.size",
    "axes_labelsize": "axes.labelsize", "axis_labelsize": "axes.labelsize",
    "labelsize": "axes.labelsize", "axes_labelpad": "axes.labelpad",
    "axis_labelpad": "axes.labelpad", "labelpad": "axes.labelpad",
    "legend_fontsize": "legend.fontsize", "legend_size": "legend.fontsize",
    "tick_labelsize": ("xtick.labelsize", "ytick.labelsize"),
    "xtick_labelsize": "xtick.labelsize", "ytick_labelsize": "ytick.labelsize",
    "tick_labelpad": ("xtick.major.pad", "ytick.major.pad", "xtick.minor.pad", "ytick.minor.pad"),
    "xtick_labelpad": ("xtick.major.pad", "xtick.minor.pad"),
    "ytick_labelpad": ("ytick.major.pad", "ytick.minor.pad"),
    "tick_pad": ("xtick.major.pad", "ytick.major.pad", "xtick.minor.pad", "ytick.minor.pad"),
    "xtick_pad": ("xtick.major.pad", "xtick.minor.pad"),
    "ytick_pad": ("ytick.major.pad", "ytick.minor.pad"),
    "linewidth": "lines.linewidth", "line_width": "lines.linewidth",
    "lines_linewidth": "lines.linewidth", "axes_linewidth": "axes.linewidth",
    "axis_linewidth": "axes.linewidth",
    "marker_size": "lines.markersize", "markersize": "lines.markersize",
    "tick_linewidth": ("xtick.major.width", "ytick.major.width", "xtick.minor.width", "ytick.minor.width"),
    "tick_width": ("xtick.major.width", "ytick.major.width", "xtick.minor.width", "ytick.minor.width"),
    "xtick_linewidth": ("xtick.major.width", "xtick.minor.width"),
    "ytick_linewidth": ("ytick.major.width", "ytick.minor.width"),
    "xtick_width": ("xtick.major.width", "xtick.minor.width"),
    "ytick_width": ("ytick.major.width", "ytick.minor.width"),
    "mathtext_fontset": "mathtext.fontset",
}


_PUBLICATION_FONT_LOGGED: set[str] = set()
_PHYSICAL_CV_RE = re.compile(
    r"^\s*(?P<kind>distance|dist|bond|pair|angle|dihedral|dihed|dih|torsion)"
    r"(?:[_\-\s]+)(?P<indices>\d+(?:[-_,\s]+\d+){1,3})"
    r"(?:[_\-\s]+(?P<component>sin|cos))?\s*$",
    re.IGNORECASE,
)


def _font_family_name(path: str) -> str:
    return font_manager.FontProperties(fname=path).get_name()


def _find_installed_font(family: str, *, fallback_to_default: bool = False):
    """Return ``(actual family name, path)`` for an installed font family."""
    try:
        path = font_manager.findfont(
            font_manager.FontProperties(family=[str(family)]),
            fallback_to_default=fallback_to_default,
        )
    except (OSError, ValueError):
        return None
    if not path or not os.path.exists(path):
        return None
    return _font_family_name(path), path


def _explicit_font_candidates(style: dict[str, Any]) -> list[str]:
    family = style.get("font.family")
    if family is None:
        return []
    families = [family] if isinstance(family, str) else list(family)
    candidates: list[str] = []
    generic_map = {
        "sans-serif": "font.sans-serif",
        "serif": "font.serif",
        "monospace": "font.monospace",
        "cursive": "font.cursive",
        "fantasy": "font.fantasy",
    }
    for value in families:
        key = generic_map.get(str(value).lower())
        if key and key in style:
            configured = style[key]
            candidates.extend([configured] if isinstance(configured, str) else list(configured))
        elif str(value).lower() not in {"sans-serif", "serif", "monospace", "cursive", "fantasy"}:
            candidates.append(str(value))
    return [str(candidate) for candidate in candidates if candidate]


def resolve_publication_font(config=None, font_path=None):
    """Resolve the actual publication font without silently accepting aliases.

    The default order is Arial, FreeSans, and DejaVu Sans. Explicit font paths
    and family settings remain authoritative when they are available.
    """
    style = _style_config(config)
    configured_path = font_path if font_path is not None else style.get("font_path")
    if configured_path is None and isinstance(config, dict):
        configured_path = config.get("font_path")
    if configured_path:
        if os.path.exists(str(configured_path)):
            font_manager.fontManager.addfont(str(configured_path))
            name = _font_family_name(str(configured_path))
            return name, str(configured_path), f"Publication font: {name}"
        LOGGER.warning("Configured publication font path not found: %s", configured_path)

    explicit = _explicit_font_candidates(style)
    if explicit:
        for family in explicit:
            resolved = _find_installed_font(family)
            if resolved is not None:
                name, path = resolved
                return name, path, f"Publication font: {name} (explicit override)"
        fallback = _find_installed_font(explicit[0], fallback_to_default=True)
        if fallback is not None:
            name, path = fallback
            return name, path, f"Publication font: {name} (fallback for explicit override)"

    defaults = ("Arial", "FreeSans", "DejaVu Sans")
    for index, family in enumerate(defaults):
        resolved = _find_installed_font(family)
        if resolved is not None:
            name, path = resolved
            if index == 0:
                message = f"Publication font: {name}"
            else:
                unavailable = " and ".join(defaults[:index])
                message = f"{unavailable} unavailable; publication font: {name}"
            return name, path, message
    raise RuntimeError("Unable to resolve a publication font from Arial, FreeSans, or DejaVu Sans.")


def _log_publication_font(message: str) -> None:
    if message not in _PUBLICATION_FONT_LOGGED:
        LOGGER.info(message)
        _PUBLICATION_FONT_LOGGED.add(message)


def _validated_cv_label_overrides(config=None, overrides=None) -> dict[str, str]:
    """Return validated exact-match CV display-label overrides.

    ``config`` is the full plotting configuration (or a ``plot_style``
    mapping).  ``overrides`` is provided for callers that already extracted
    the mapping.  Neither path changes the identifiers used for data access.
    """
    if overrides is None:
        style = _style_config(config)
        overrides = style.get("cv_label_overrides")
    if overrides is None:
        return {}
    if not isinstance(overrides, Mapping):
        raise ValueError("plot_style.cv_label_overrides must be a mapping of original CV names to display labels.")
    invalid = [
        key
        for key, value in overrides.items()
        if not isinstance(key, str) or not isinstance(value, str)
    ]
    if invalid:
        raise ValueError("plot_style.cv_label_overrides keys and values must be strings.")
    return dict(overrides)


def validate_cv_label_overrides(config=None) -> dict[str, str]:
    """Validate and return the configured CV display-label overrides."""
    return _validated_cv_label_overrides(config)


def _validated_cluster_label_overrides(config=None, overrides=None) -> dict[int, str]:
    """Return validated 1-based cluster-number display-label overrides."""
    if overrides is None:
        style = _style_config(config)
        overrides = style.get("cluster_label_overrides")
    if overrides is None:
        return {}
    if not isinstance(overrides, Mapping):
        raise ValueError(
            "plot_style.cluster_label_overrides must be a mapping of cluster numbers to labels."
        )

    normalized: dict[int, str] = {}
    for raw_key, value in overrides.items():
        if isinstance(raw_key, bool):
            raise ValueError(
                "plot_style.cluster_label_overrides keys must be positive 1-based integers."
            )
        try:
            key = int(raw_key)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "plot_style.cluster_label_overrides keys must be positive 1-based integers."
            ) from exc
        if str(raw_key).strip() != str(key) or key < 1:
            raise ValueError(
                "plot_style.cluster_label_overrides keys must be positive 1-based integers."
            )
        if not isinstance(value, str):
            raise ValueError("plot_style.cluster_label_overrides values must be strings.")
        normalized[key] = value
    return normalized


def validate_cluster_label_overrides(config=None) -> dict[int, str]:
    """Validate and return configured cluster display-label overrides."""
    return _validated_cluster_label_overrides(config)


def get_cluster_label_override(cluster_index, config=None):
    """Return a configured display label for a 1-based cluster, if present."""
    try:
        index = int(cluster_index)
    except (TypeError, ValueError) as exc:
        raise ValueError("cluster_index must be a positive integer.") from exc
    if index < 1:
        raise ValueError("cluster_index must be a positive 1-based integer.")
    return validate_cluster_label_overrides(config).get(index)


def format_cv_label(value, *, mode="physical_cv", overrides=None) -> str:
    """Format a confidently recognized physical CV name for display.

    ``physical_cv`` collapses sine/cosine components to the underlying
    physical coordinate. ``feature`` preserves the individual ML feature.
    Unknown names are returned unchanged so scientific labels are never
    guessed from arbitrary text.
    """
    mode = str(mode).lower()
    if mode not in {"physical_cv", "feature"}:
        raise ValueError("CV label mode must be 'physical_cv' or 'feature'.")
    override_map = _validated_cv_label_overrides(overrides=overrides)
    text = str(value)
    if text in override_map:
        return override_map[text]
    match = _PHYSICAL_CV_RE.fullmatch(text)
    if match is None:
        return text
    kind = match.group("kind").lower()
    indices = ",".join(re.findall(r"\d+", match.group("indices")))
    component = (match.group("component") or "").lower()
    n_indices = len(indices.split(","))
    if kind in {"distance", "dist", "bond", "pair"} and n_indices == 2:
        symbol = "d"
    elif kind == "angle" and n_indices == 3:
        symbol = r"\alpha"
    elif kind in {"dihedral", "dihed", "dih", "torsion"} and n_indices == 4:
        symbol = r"\phi"
    else:
        return text
    body = rf"{symbol}_{{{indices}}}"
    if mode == "feature" and component:
        body = rf"\{component}{body}"
    return rf"${body}$"


def get_cv_label(value, config=None, *, mode="physical_cv") -> str:
    """Return a CV display label using configured exact-match overrides."""
    return format_cv_label(
        value,
        mode=mode,
        overrides=_validated_cv_label_overrides(config),
    )


def format_cv_labels(values, *, mode="physical_cv", overrides=None) -> str:
    """Format a collection of CV names as a compact multiline label."""
    formatted = [format_cv_label(value, mode=mode, overrides=overrides) for value in values]
    return "\n".join(dict.fromkeys(formatted))


def get_cv_labels(values, config=None, *, mode="physical_cv") -> str:
    """Format several CV names with the same configured override mapping."""
    overrides = _validated_cv_label_overrides(config)
    return format_cv_labels(values, mode=mode, overrides=overrides)


@dataclass(frozen=True)
class PublisherProfile:
    name: str
    preferred_single_width: float
    double_width: float
    max_height: float
    max_single_width: float | None = None
    gutter: float = 0.10
    # Reserves are physical inches, not canvas fractions. They start compact
    # and are enlarged by rendered-layout fitting when needed.
    axes_left: float = 0.42
    axes_right: float = 0.04
    axes_bottom: float = 0.24
    axes_top: float = 0.04
    colorbar_gap: float = 0.05
    colorbar_width: float = 0.12
    colorbar_height: float = 0.14
    # Horizontal integrated bars are a compact decoration above the plot.
    # Keep their length tied to the main axes, while reserving only a thin
    # physical strip and a deliberate visual gap.
    horizontal_colorbar_gap: float = 0.02
    horizontal_colorbar_height: float = 0.05

    @property
    def single_width(self) -> float:
        """Backward-compatible alias for the preferred single-column width."""
        return self.preferred_single_width


PUBLISHER_PROFILES = {
    # ACS permits up to 3.33 in for a single column, while CVdiscovery uses a
    # slightly more conservative 3.25 in preferred manuscript width.
    "acs": PublisherProfile("acs", 3.25, 7.00, 9.167, max_single_width=3.33),
}


@dataclass(frozen=True)
class PublicationSpec:
    publisher: str
    target: str
    fraction: str
    parent_width: float
    figure_width: float
    panel_width: float
    gutter: float
    max_height: float
    axes_aspect: float = 1.35


@dataclass(frozen=True)
class PresentationSpec:
    """A semantic presentation canvas and its deterministic physical reserves."""

    format: str
    size: str
    figure_width: float
    figure_height: float
    gutter: float
    axes_left: float
    axes_right: float
    axes_bottom: float
    axes_top: float
    axes_aspect: float | None = None

    @property
    def figure_size(self) -> tuple[float, float]:
        return self.figure_width, self.figure_height

    @property
    def width(self) -> float:
        return self.figure_width

    @property
    def height(self) -> float:
        return self.figure_height


@dataclass(frozen=True)
class PublicationGeometry:
    spec: PublicationSpec
    figure_width: float
    figure_height: float
    axes_rects: tuple[tuple[float, float, float, float], ...]
    colorbar_rect: tuple[float, float, float, float] | None
    nrows: int
    ncols: int
    colorbar_mode: str
    colorbar_orientation: str | None


# The deterministic geometry record is shared by publication and presentation
# modes. These aliases make the generalized concept discoverable without
# changing the historical publication metadata/API.
FigureGeometry = PublicationGeometry
PresentationGeometry = PublicationGeometry


meta = {
    "C_B": {"lbl": r"$I_B$", "txt": "I_B", "var": "var_B"},
    "C_q": {"lbl": r"$q$", "txt": "q", "var": "var_q"},
}


def _layout_config(config=None):
    if not isinstance(config, dict):
        return {}
    for key in ("plot_layout", "figure_layout", "savefig"):
        value = config.get(key)
        if isinstance(value, dict):
            return value
    return config


def _style_config(config=None):
    if not isinstance(config, dict):
        return {}
    for key in ("plot_style", "figure_style", "font", "fonts"):
        value = config.get(key)
        if isinstance(value, dict):
            return value
    return config


def plot_mode(config=None) -> str:
    """Return one of the supported plotting modes, retaining publication default."""
    if isinstance(config, str) or not isinstance(config, dict):
        return "publication"
    style = config.get("plot_style")
    mode = style.get("mode") if isinstance(style, dict) else config.get("mode")
    mode = str(mode or "publication").lower()
    if mode not in {"publication", "presentation", "flexible"}:
        raise ValueError("plot_style.mode must be 'publication', 'presentation', or 'flexible'.")
    return mode


def publisher_profile(config=None, publisher=None) -> PublisherProfile:
    publication = config.get("publication", {}) if isinstance(config, dict) else {}
    name = str(publisher or publication.get("publisher", "acs")).lower()
    try:
        return PUBLISHER_PROFILES[name]
    except KeyError as exc:
        supported = ", ".join(sorted(PUBLISHER_PROFILES))
        raise ValueError(f"Unknown publisher {name!r}; supported publishers: {supported}.") from exc


def panel_width(parent_width: float, gutter: float, fraction: str) -> float:
    """Return one gutter-aware panel slot from a parent physical width."""
    counts = {"full": 1, "half": 2, "third": 3, "quarter": 4}
    try:
        slots = counts[str(fraction).lower()]
    except KeyError as exc:
        raise ValueError("fraction must be one of full, half, third, quarter, or default") from exc
    width = (float(parent_width) - (slots - 1) * float(gutter)) / slots
    if width <= 0:
        raise ValueError("Publication geometry leaves no positive panel width.")
    return width


def resolve_publication_spec(config=None, *, publisher=None, target=None,
                             fraction=None, axes_aspect=None) -> PublicationSpec:
    """Resolve semantic publisher geometry without requiring inch values."""
    publication = config.get("publication", {}) if isinstance(config, dict) else {}
    profile = publisher_profile(config, publisher)
    target = str(target or publication.get("target", "single")).lower()
    if target not in {"single", "double", "si"}:
        raise ValueError("publication.target must be single, double, or si.")
    default_fraction = "default" if target == "si" else "full"
    fraction = str(fraction or publication.get("fraction", default_fraction)).lower()
    if target == "si" and fraction == "full":
        fraction = "default"
    if target == "si" and fraction == "default":
        parent_width = 0.75 * profile.double_width
        figure_width = parent_width
        panel = figure_width
    else:
        parent_width = profile.preferred_single_width if target == "single" else profile.double_width
        figure_width = panel_width(parent_width, profile.gutter, fraction)
        panel = figure_width
    explicit_width = publication.get("figure_width")
    if explicit_width is not None:
        figure_width = float(explicit_width)
        if figure_width <= 0 or not math.isfinite(figure_width):
            raise ValueError("publication.figure_width must be a positive finite value.")
        panel = figure_width
    aspect = resolve_publication_axes_aspect(config, axes_aspect=axes_aspect)
    aspect = float(aspect)
    if aspect <= 0 or not math.isfinite(aspect):
        raise ValueError("axes_aspect must be a positive finite value.")
    return PublicationSpec(
        profile.name, target, fraction, parent_width, figure_width, panel,
        float(publication.get("gutter", profile.gutter)), profile.max_height, aspect,
    )


def resolve_publication_axes_aspect(config=None, *, figsize=None, axes_aspect=None):
    """Resolve the intended physical main-axes aspect consistently.

    An explicit call-site aspect is authoritative, followed by an explicit
    publication setting, a configured legacy figure proportion, and finally
    the common publication default.  The result describes the main axes only;
    appended decorations never participate in this calculation.
    """
    if axes_aspect is not None:
        aspect = axes_aspect
    else:
        publication = config.get("publication", {}) if isinstance(config, dict) else {}
        if isinstance(publication, dict) and publication.get("axes_aspect") is not None:
            aspect = publication["axes_aspect"]
        elif figsize is not None:
            try:
                aspect = float(figsize[0]) / float(figsize[1])
            except (TypeError, ValueError, ZeroDivisionError) as exc:
                raise ValueError("figsize must contain two non-zero numeric values.") from exc
        else:
            aspect = 1.35
    aspect = float(aspect)
    if aspect <= 0 or not math.isfinite(aspect):
        raise ValueError("axes_aspect must be a positive finite value.")
    return aspect


def _positive_dimensions(value, name):
    try:
        dimensions = tuple(float(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain two numeric values.") from exc
    if len(dimensions) != 2 or any(not math.isfinite(item) or item <= 0 for item in dimensions):
        raise ValueError(f"{name} must contain two positive finite values.")
    return dimensions


def resolve_presentation_spec(config=None, *, size=None, figure_size=None,
                              axes_aspect=None) -> PresentationSpec:
    """Resolve a semantic presentation canvas without using legacy ``figsize`` as its size.

    ``presentation.figure_size`` is the intentional manual canvas override.
    A legacy ``figsize`` passed to the constructor can still be used by the
    caller as an aspect hint, but it never replaces the semantic canvas.
    """
    presentation = config.get("presentation", {}) if isinstance(config, dict) else {}
    if not isinstance(presentation, dict):
        raise ValueError("presentation must be a mapping.")
    format_name = str(presentation.get("format", "widescreen")).lower()
    if format_name not in PRESENTATION_FORMATS:
        supported = ", ".join(sorted(PRESENTATION_FORMATS))
        raise ValueError(f"Unknown presentation format {format_name!r}; supported formats: {supported}.")
    size_name = str(size or presentation.get("size", "full")).lower()
    if size_name not in PRESENTATION_PRESETS:
        supported = ", ".join(sorted(PRESENTATION_PRESETS))
        raise ValueError(f"Unknown presentation size {size_name!r}; supported sizes: {supported}.")
    override = figure_size if figure_size is not None else presentation.get("figure_size")
    width, height = _positive_dimensions(
        override if override is not None else PRESENTATION_PRESETS[size_name],
        "presentation.figure_size",
    )
    defaults = {"axes_left": 0.85, "axes_right": 0.25, "axes_bottom": 0.70,
                "axes_top": 0.35, "gutter": 0.35}
    reserves = {key: float(presentation.get(key, value)) for key, value in defaults.items()}
    if any(not math.isfinite(value) or value < 0 for value in reserves.values()):
        raise ValueError("Presentation axes reserves and gutter must be finite and non-negative.")
    if width - reserves["axes_left"] - reserves["axes_right"] <= 0:
        raise ValueError("Presentation geometry leaves no positive plotting width.")
    if height - reserves["axes_bottom"] - reserves["axes_top"] <= 0:
        raise ValueError("Presentation geometry leaves no positive plotting height.")
    aspect = axes_aspect
    if aspect is None:
        aspect = presentation.get("axes_aspect")
    if aspect is not None:
        aspect = float(aspect)
        if aspect <= 0 or not math.isfinite(aspect):
            raise ValueError("presentation.axes_aspect must be a positive finite value.")
    return PresentationSpec(
        format_name, size_name, width, height, reserves["gutter"],
        reserves["axes_left"], reserves["axes_right"],
        reserves["axes_bottom"], reserves["axes_top"], aspect,
    )


def resolve_presentation_axes_aspect(config=None, *, figsize=None, axes_aspect=None):
    """Resolve an optional presentation aspect; absent means natural fill.

    Legacy ``figsize`` is intentionally not consulted here.  Presentation
    canvases are semantic sizes, and callers that want an aspect hint should
    pass ``axes_aspect`` explicitly.
    """
    if axes_aspect is not None:
        aspect = axes_aspect
    else:
        presentation = config.get("presentation", {}) if isinstance(config, dict) else {}
        aspect = presentation.get("axes_aspect") if isinstance(presentation, dict) else None
    if aspect is None:
        return None
    aspect = float(aspect)
    if aspect <= 0 or not math.isfinite(aspect):
        raise ValueError("presentation.axes_aspect must be a positive finite value.")
    return aspect


def _publication_colorbar_config(config):
    publication = config.get("publication", {}) if isinstance(config, dict) else {}
    colorbar = publication.get("colorbar", {})
    return colorbar if isinstance(colorbar, dict) else {}


def _figure_colorbar_config(config, mode=None):
    mode = mode or plot_mode(config)
    if mode == "presentation":
        presentation = config.get("presentation", {}) if isinstance(config, dict) else {}
        colorbar = presentation.get("colorbar", {}) if isinstance(presentation, dict) else {}
        return colorbar if isinstance(colorbar, dict) else {}
    return _publication_colorbar_config(config)


def _legacy_figsize(figsize, subplot_size, nrows, ncols):
    if figsize is not None:
        return tuple(float(v) for v in figsize)
    if subplot_size is not None:
        return (float(subplot_size[0]) * ncols, float(subplot_size[1]) * nrows)
    return None


def _publication_geometry(config, *, nrows, ncols, axes_aspect, target, fraction,
                          colorbar_mode, colorbar_orientation):
    spec = resolve_publication_spec(config, target=target, fraction=fraction, axes_aspect=axes_aspect)
    profile = publisher_profile(config, spec.publisher)
    # ``body_width`` is the publisher-controlled plot body. Decorations such
    # as integrated colorbars are appended outside this body so they never
    # silently shrink the physical plotting axes.
    body_width = spec.figure_width if nrows == 1 and ncols == 1 else (
        profile.double_width if spec.target == "si" else spec.parent_width
    )
    mode = str(colorbar_mode or "none").lower()
    orientation = (colorbar_orientation or "vertical").lower() if mode in {"integrated", "both"} else None
    if mode not in {"none", "integrated", "separate", "both"}:
        raise ValueError("publication colorbar mode must be integrated, separate, both, or none.")
    if orientation not in {None, "vertical", "horizontal"}:
        raise ValueError("Colorbar orientation must be vertical or horizontal.")
    publication = config.get("publication", {}) if isinstance(config, dict) else {}
    left = float(publication.get("axes_left", profile.axes_left))
    right = float(publication.get("axes_right", profile.axes_right))
    bottom = float(publication.get("axes_bottom", profile.axes_bottom))
    top = float(publication.get("axes_top", profile.axes_top))
    if min(left, right, bottom, top) < 0:
        raise ValueError("Publication axes reserves must be non-negative.")
    cb_rect = None
    # Compact fractions are allowed to be genuinely compact.  Preserve a
    # small positive axes region by compressing decoration reserves only when
    # the requested panel is too narrow for the standard reserves.
    minimum_axes_width = 0.05
    if body_width - left - right < minimum_axes_width:
        available_reserve = max(0.08, body_width - minimum_axes_width)
        left = min(left, max(0.04, available_reserve * 0.66))
        right = min(right, max(0.04, available_reserve - left))
    axes_total_width = body_width - left - right
    if axes_total_width <= 0:
        raise ValueError("Publication geometry leaves no positive axes width.")
    panel_w = (axes_total_width - (ncols - 1) * spec.gutter) / ncols
    if panel_w <= 0:
        raise ValueError("Publication geometry leaves no positive panel plotting region.")
    panel_h = panel_w / spec.axes_aspect
    cb_h = profile.colorbar_height
    cb_gap = profile.colorbar_gap
    cb_cfg = _publication_colorbar_config(config)
    if mode in {"integrated", "both"} and orientation == "horizontal":
        cb_h = float(cb_cfg.get("integrated_height", profile.horizontal_colorbar_height))
        cb_gap = float(cb_cfg.get("integrated_gap", profile.horizontal_colorbar_gap))
        if cb_h <= 0 or cb_gap < 0:
            raise ValueError("Horizontal integrated colorbar height must be positive and gap non-negative.")
    main_height = nrows * panel_h + (nrows - 1) * spec.gutter
    if mode in {"integrated", "both"} and orientation == "horizontal":
        figure_width = body_width
        figure_h = top + main_height + cb_gap + cb_h + bottom
        axes_bottom = bottom
    elif mode in {"integrated", "both"} and orientation == "vertical":
        # The colorbar is an appended right-hand decoration. Keep the normal
        # body width intact and reserve a separate label/tick margin outside
        # the body. This preserves the main axes while keeping vertical bars
        # such as a rotated ``Pearson r`` label on the canvas.
        colorbar_right = max(right, 0.35)
        figure_width = body_width + cb_gap + profile.colorbar_width + colorbar_right
        figure_h = top + main_height + bottom
        axes_bottom = bottom
    else:
        figure_width = body_width
        figure_h = top + main_height + bottom
        axes_bottom = bottom
    if figure_h > profile.max_height:
        raise ValueError(
            f"Publication figure height {figure_h:.3f} in exceeds the {profile.name} "
            f"maximum of {profile.max_height:.3f} in; reduce rows or axes_aspect."
        )
    rects = []
    for row in range(nrows):
        y = (axes_bottom + (nrows - 1 - row) * (panel_h + spec.gutter)) / figure_h
        for col in range(ncols):
            x = (left + col * (panel_w + spec.gutter)) / figure_width
            rects.append((x, y, panel_w / figure_width, panel_h / figure_h))
    if mode in {"integrated", "both"} and orientation == "vertical":
        x = (body_width + profile.colorbar_gap) / figure_width
        cb_rect = (x, bottom / figure_h, profile.colorbar_width / figure_width,
                   (figure_h - bottom - top) / figure_h)
    elif mode in {"integrated", "both"} and orientation == "horizontal":
        cb_y = (bottom + main_height + cb_gap) / figure_h
        cb_rect = (left / figure_width, cb_y, axes_total_width / figure_width, cb_h / figure_h)
    return PublicationGeometry(spec, figure_width, figure_h, tuple(rects), cb_rect,
                                nrows, ncols, mode, orientation)


def _presentation_geometry(config, *, nrows, ncols, axes_aspect, size,
                           figure_size, colorbar_mode, colorbar_orientation):
    spec = resolve_presentation_spec(
        config, size=size, figure_size=figure_size, axes_aspect=axes_aspect
    )
    mode = str(colorbar_mode or "none").lower()
    orientation = (colorbar_orientation or "vertical").lower() if mode in {"integrated", "both"} else None
    if mode not in {"none", "integrated", "separate", "both"}:
        raise ValueError("presentation colorbar mode must be integrated, separate, both, or none.")
    if orientation not in {None, "vertical", "horizontal"}:
        raise ValueError("Colorbar orientation must be vertical or horizontal.")
    if nrows < 1 or ncols < 1:
        raise ValueError("nrows and ncols must be positive integers.")

    cb_cfg = _figure_colorbar_config(config, "presentation")
    cb_width = float(cb_cfg.get("width", 0.22))
    cb_gap = float(cb_cfg.get("gap", 0.16))
    cb_height = float(cb_cfg.get("height", 0.16))
    if cb_width <= 0 or cb_height <= 0 or cb_gap < 0 or not all(
        math.isfinite(value) for value in (cb_width, cb_height, cb_gap)
    ):
        raise ValueError("Presentation colorbar width and height must be positive; gap must be non-negative.")
    if mode in {"integrated", "both"} and orientation == "horizontal":
        cb_height = float(cb_cfg.get("integrated_height", cb_height))
        cb_gap = float(cb_cfg.get("integrated_gap", cb_gap))
        if cb_height <= 0 or cb_gap < 0 or not math.isfinite(cb_height + cb_gap):
            raise ValueError("Horizontal integrated colorbar height must be positive and gap non-negative.")

    available_width = spec.figure_width - spec.axes_left - spec.axes_right
    available_height = spec.figure_height - spec.axes_bottom - spec.axes_top
    slot_width = (available_width - (ncols - 1) * spec.gutter) / ncols
    slot_height = (available_height - (nrows - 1) * spec.gutter) / nrows
    if slot_width <= 0 or slot_height <= 0:
        raise ValueError("Presentation geometry leaves no positive subplot region; reduce rows, columns, or gutter.")
    if spec.axes_aspect is None:
        panel_width, panel_height = slot_width, slot_height
    else:
        panel_width = min(slot_width, slot_height * spec.axes_aspect)
        panel_height = panel_width / spec.axes_aspect

    figure_width = spec.figure_width
    figure_height = spec.figure_height
    main_height = nrows * panel_height + (nrows - 1) * spec.gutter
    if mode in {"integrated", "both"} and orientation == "vertical":
        figure_width += cb_gap + cb_width + max(spec.axes_right, 0.35)
    elif mode in {"integrated", "both"} and orientation == "horizontal":
        figure_height += cb_gap + cb_height

    rects = []
    for row in range(nrows):
        slot_y = spec.axes_bottom + (nrows - 1 - row) * (slot_height + spec.gutter)
        y = slot_y + (slot_height - panel_height) / 2.0
        for col in range(ncols):
            slot_x = spec.axes_left + col * (slot_width + spec.gutter)
            x = slot_x + (slot_width - panel_width) / 2.0
            rects.append((x / figure_width, y / figure_height,
                          panel_width / figure_width, panel_height / figure_height))
    cb_rect = None
    if mode in {"integrated", "both"} and orientation == "vertical":
        x = (spec.figure_width + cb_gap) / figure_width
        cb_rect = (x, spec.axes_bottom / figure_height, cb_width / figure_width,
                   (spec.figure_height - spec.axes_bottom - spec.axes_top) / figure_height)
    elif mode in {"integrated", "both"} and orientation == "horizontal":
        cb_y = (spec.figure_height + cb_gap) / figure_height
        cb_rect = (spec.axes_left / figure_width, cb_y,
                   available_width / figure_width, cb_height / figure_height)
    return PublicationGeometry(
        spec, figure_width, figure_height, tuple(rects), cb_rect,
        nrows, ncols, mode, orientation,
    )


def figure_subplots(config=None, nrows=1, ncols=1, *, figsize=None,
                    subplot_size=None, axes_aspect=None, target=None,
                    fraction=None, colorbar_mode=None,
                    colorbar_orientation=None, presentation_size=None,
                    figure_size=None, **kwargs):
    """Create a deterministic publication/presentation figure or a legacy one.

    In publication mode the returned axes are placed with explicit physical
    rectangles.  In flexible mode this is a thin wrapper around
    :func:`matplotlib.pyplot.subplots` and preserves the old size calculation.
    """
    try:
        nrows, ncols = int(nrows), int(ncols)
    except (TypeError, ValueError) as exc:
        raise ValueError("nrows and ncols must be positive integers.") from exc
    if nrows < 1 or ncols < 1:
        raise ValueError("nrows and ncols must be positive integers.")
    mode = plot_mode(config)
    if mode == "flexible":
        legacy = _legacy_figsize(figsize, subplot_size, nrows, ncols)
        if legacy is not None:
            kwargs["figsize"] = legacy
        return plt.subplots(nrows, ncols, **kwargs)
    cb_cfg = _figure_colorbar_config(config, mode)
    cb_mode = colorbar_mode if colorbar_mode is not None else cb_cfg.get("mode", "none")
    cb_orientation = colorbar_orientation or cb_cfg.get("integrated_orientation", "vertical")
    if mode == "publication":
        resolved_aspect = resolve_publication_axes_aspect(
            config, figsize=figsize, axes_aspect=axes_aspect
        )
        geometry = _publication_geometry(
            config or {}, nrows=nrows, ncols=ncols, axes_aspect=resolved_aspect,
            target=target, fraction=fraction, colorbar_mode=cb_mode,
            colorbar_orientation=cb_orientation,
        )
    else:
        resolved_aspect = resolve_presentation_axes_aspect(
            config, figsize=figsize, axes_aspect=axes_aspect
        )
        geometry = _presentation_geometry(
            config or {}, nrows=nrows, ncols=ncols, axes_aspect=resolved_aspect,
            size=presentation_size, figure_size=figure_size,
            colorbar_mode=cb_mode, colorbar_orientation=cb_orientation,
        )
    fig = Figure(figsize=(geometry.figure_width, geometry.figure_height),
                 constrained_layout=False)
    FigureCanvasAgg(fig)
    fig._plot_config = config
    kwargs = dict(kwargs)
    # ``squeeze`` is a pyplot.subplots return-shape option, not an Axes
    # constructor option.  Publication layouts always return the same shape
    # convention as pyplot below.
    squeeze = kwargs.pop("squeeze", True)
    sharex = kwargs.pop("sharex", False)
    sharey = kwargs.pop("sharey", False)
    axes = []
    for rect in geometry.axes_rects:
        local_kwargs = dict(kwargs)
        if sharex and axes:
            local_kwargs["sharex"] = axes[0] if sharex is True else sharex
        if sharey and axes:
            local_kwargs["sharey"] = axes[0] if sharey is True else sharey
        axes.append(fig.add_axes(rect, **local_kwargs))
    # Keep the historical metadata names so existing fitting and validation
    # helpers continue to serve both deterministic modes.
    fig._publication_geometry = geometry
    fig._figure_geometry = geometry
    fig._publication_axes = tuple(axes)
    if nrows == 1 and ncols == 1 and squeeze:
        axes_out = axes[0]
    else:
        import numpy as np
        axes_out = np.asarray(axes, dtype=object).reshape(nrows, ncols)
    return fig, axes_out


def publication_subplots(config=None, nrows=1, ncols=1, *, figsize=None,
                         subplot_size=None, axes_aspect=None, target=None,
                         fraction=None, colorbar_mode=None,
                         colorbar_orientation=None, **kwargs):
    """Backward-compatible wrapper for :func:`figure_subplots`."""
    return figure_subplots(
        config, nrows, ncols, figsize=figsize, subplot_size=subplot_size,
        axes_aspect=axes_aspect, target=target, fraction=fraction,
        colorbar_mode=colorbar_mode, colorbar_orientation=colorbar_orientation,
        **kwargs,
    )


class PublicationScalarFormatter(ticker.Formatter):
    """Compact linear formatter with adaptive precision and a shared exponent."""

    def __init__(self, sig_digits=2, *, axis_name=None, scientific=True,
                 scientific_threshold=1e3):
        self.sig_digits = int(sig_digits)
        self.axis_name = axis_name
        self.scientific = bool(scientific)
        self.scientific_threshold = float(scientific_threshold)
        self.exponent = 0
        self.locs = []
        self.decimals = 0

    @staticmethod
    def _clean(value, decimals=0):
        value = float(value)
        if not math.isfinite(value):
            return ""
        if abs(value) < 0.5 * 10 ** (-int(decimals)):
            return "0"
        text = format(value, f".{max(0, int(decimals))}f")
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        if text in {"-0", "-0.0", ""}:
            return "0"
        return text

    @staticmethod
    def _tick_step(locs):
        values = sorted({float(value) for value in locs if math.isfinite(float(value))})
        differences = [right - left for left, right in zip(values[:-1], values[1:])
                       if right > left]
        return min(differences) if differences else None

    @classmethod
    def _decimals_for_step(cls, step):
        if step is None or not math.isfinite(float(step)) or step <= 0:
            return 0
        # Preserve at least two meaningful digits of the spacing. The loop
        # handles awkward spacings such as 0.025 without collapsing adjacent
        # ticks to the same displayed value.
        decimals = max(0, int(math.ceil(-math.log10(float(step)) - 1e-12)) + 1)
        return min(decimals, 12)

    def _labels_for(self, exponent):
        step = self._tick_step(self.locs)
        if step is None:
            # A pruned axis may leave one fractional tick. Its value still
            # needs precision even though no adjacent spacing is available.
            nonzero = [abs(float(value)) for value in self.locs
                       if math.isfinite(float(value)) and float(value) != 0]
            step = min(nonzero) if nonzero else None
        scaled_step = None if step is None else step / (10.0 ** exponent)
        decimals = self._decimals_for_step(scaled_step)
        return [self._clean(float(value) / (10.0 ** exponent), decimals)
                for value in self.locs if math.isfinite(float(value))], decimals

    def set_locs(self, locs):
        self.locs = [] if locs is None else list(locs)
        values = [abs(float(value)) for value in self.locs if math.isfinite(float(value)) and float(value) != 0]
        if not values:
            self.exponent = 0
            self.decimals = 0
            return
        largest = max(values)
        candidate = int(math.floor(math.log10(largest)))
        if not self.scientific:
            self.exponent = 0
        elif self.axis_name == "x":
            # Coordinate axes stay ordinary through 10^3. A strict margin
            # avoids flipping a range whose largest tick is exactly 1000.
            self.exponent = candidate if largest > self.scientific_threshold * (1.0 + 1e-9) else 0
        else:
            ordinary_labels, _ = self._labels_for(0)
            scaled_labels, _ = self._labels_for(candidate)
            ordinary_score = sum(len(label) for label in ordinary_labels)
            scaled_score = sum(len(label) for label in scaled_labels)
            # Keep ordinary notation for compact values such as 0..1 and
            # use a shared exponent only when it is materially shorter.
            self.exponent = candidate if abs(candidate) >= 2 and scaled_score + 1 < ordinary_score else 0
        _, self.decimals = self._labels_for(self.exponent)

    def __call__(self, value, pos=None):
        scale = 10.0 ** self.exponent
        return self._clean(float(value) / scale, self.decimals)

    def get_offset(self):
        return "" if self.exponent == 0 else rf"$\times 10^{{{self.exponent}}}$"


def _has_explicit_formatter(axis) -> bool:
    formatter = axis.get_major_formatter()
    return not isinstance(formatter, (ticker.ScalarFormatter, ticker.LogFormatter,
                                      ticker.LogFormatterMathtext, ticker.NullFormatter))


def _publication_linear_ticks(axis):
    """Apply the default three-major/one-midpoint-minor policy."""
    major_locator = axis.get_major_locator()
    major_formatter = axis.get_major_formatter()
    if not isinstance(major_locator, ticker.AutoLocator):
        return False
    if isinstance(major_formatter, ticker.FixedFormatter):
        return False
    axis.set_major_locator(
        ticker.MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10], prune="both")
    )
    minor_locator = axis.get_minor_locator()
    if isinstance(minor_locator, (ticker.NullLocator, ticker.AutoMinorLocator)):
        axis.set_minor_locator(ticker.AutoMinorLocator(2))
        axis.set_minor_formatter(ticker.NullFormatter())
    return True


def apply_publication_axis_formatting(fig, axes=None, *, fraction=None,
                                      scientific_x=None, scientific_y=None):
    """Apply deterministic numeric/log formatting while preserving custom formatters."""
    if plot_mode(getattr(fig, "_plot_config", None)) == "flexible":
        return
    if axes is None:
        axes = getattr(fig, "_publication_axes", tuple(fig.axes))
    if not isinstance(axes, (tuple, list)):
        try:
            axes = list(axes.flat)
        except AttributeError:
            axes = [axes]
    geometry = getattr(fig, "_publication_geometry", None)
    if fraction is None and geometry is not None:
        fraction = getattr(geometry.spec, "fraction", None)
    scientific_policy = getattr(fig, "_publication_scientific", {})
    if scientific_x is None:
        scientific_x = scientific_policy.get("x", True)
    if scientific_y is None:
        scientific_y = scientific_policy.get("y", True)
    for ax in axes:
        for axis, scale in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
            explicit_formatter = _has_explicit_formatter(axis)
            if scale == "log":
                if not explicit_formatter:
                    axis.set_major_formatter(ticker.LogFormatterMathtext(base=10))
                    axis.set_minor_formatter(ticker.NullFormatter())
            elif scale == "linear" and not explicit_formatter:
                scientific = scientific_x if axis.axis_name == "x" else scientific_y
                axis.set_major_formatter(PublicationScalarFormatter(
                    axis_name=axis.axis_name, scientific=scientific,
                ))
                _publication_linear_ticks(axis)
            major_size = plt.rcParams.get(
                f"{axis.axis_name}tick.major.size", plt.rcParams.get("xtick.major.size", 3.5)
            )
            major_pad = plt.rcParams.get(
                f"{axis.axis_name}tick.major.pad", plt.rcParams.get("xtick.major.pad", 1.5)
            )
            ax.tick_params(
                axis=axis.axis_name,
                which="major",
                labelsize=plt.rcParams.get(f"{axis.axis_name}tick.labelsize", plt.rcParams.get("font.size", 9)),
                width=plt.rcParams.get(f"{axis.axis_name}tick.major.width", 0.8),
                length=major_size,
                pad=major_pad,
            )
            ax.tick_params(
                axis=axis.axis_name,
                which="minor",
                labelsize=0,
                width=plt.rcParams.get(f"{axis.axis_name}tick.minor.width", 0.7),
                length=2.0 * major_size / 3.0,
                pad=plt.rcParams.get(f"{axis.axis_name}tick.minor.pad", 1.5),
            )
            if (
                axis.axis_name == "y"
                and geometry is not None
                and plot_mode(getattr(fig, "_plot_config", None)) == "publication"
                and geometry.figure_width < 1.2
                and not explicit_formatter
                and ax in getattr(fig, "_publication_axes", ())
            ):
                # At quarter/third slots there is no physical room for full
                # y tick strings plus a 9 pt rotated ylabel. Preserve the
                # axis and label while reducing automatic information density.
                ax.tick_params(axis="y", labelleft=False, labelright=False)
        if ax.get_legend() is not None:
            for text in ax.get_legend().get_texts():
                text.set_fontsize(plt.rcParams.get("legend.fontsize", plt.rcParams.get("font.size", 9)))
    fig._publication_formatting_applied = True


def _visible_tick_labels(axis):
    try:
        lower, upper = axis.get_view_interval()
        lower, upper = min(float(lower), float(upper)), max(float(lower), float(upper))
    except (TypeError, ValueError):
        lower = upper = None
    result = []
    for tick in axis.get_major_ticks():
        try:
            location = float(tick.get_loc())
        except (TypeError, ValueError):
            location = None
        if location is not None and lower is not None and not (lower - 1e-12 <= location <= upper + 1e-12):
            continue
        for label in (tick.label1, tick.label2):
            if label.get_visible():
                result.append(label)
    return result


def validate_publication_figure(fig, *, warn=True, tolerance=3.0):
    """Warn about visible layout objects extending beyond the exact canvas."""
    if not hasattr(fig, "_publication_geometry") and not getattr(fig, "_publication_standalone_legend", False):
        return []
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    offenders = []
    artists = []

    for ax in fig.axes:
        if ax.axison:
            artists.extend([ax.xaxis.label, ax.yaxis.label])
            if ax.get_title():
                artists.append(ax.title)
            artists.extend(
                offset for offset in (ax.xaxis.get_offset_text(), ax.yaxis.get_offset_text())
                if offset.get_text()
            )
            artists.extend(_visible_tick_labels(ax.xaxis))
            artists.extend(_visible_tick_labels(ax.yaxis))
        if ax.get_legend() is not None:
            legend = ax.get_legend()
            artists.extend([legend, legend.get_frame()])
        artists.extend(ax.texts)
    for artist in artists:
        if not artist.get_visible():
            continue
        try:
            box = artist.get_window_extent(renderer)
        except (AttributeError, RuntimeError):
            continue
        if (box.x0 < bounds.x0 - tolerance or box.y0 < bounds.y0 - tolerance or
                box.x1 > bounds.x1 + tolerance or box.y1 > bounds.y1 + tolerance):
            offenders.append(artist)
    if offenders and warn:
        names = ", ".join(
            getattr(item, "get_text", lambda: "")() or type(item).__name__
            for item in offenders[:5]
        )
        warnings.warn(f"Publication figure contains artists outside its canvas: {names}.", UserWarning, stacklevel=2)
    return offenders


def fit_publication_top_colorbar_clearance(fig, colorbar=None, config=None, *, minimum_gap=None):
    """Move a horizontal integrated colorbar above its rendered tick labels.

    ``integrated_gap`` is the desired visible clearance between the lowest
    colorbar decoration and the top of the main axes.  Since horizontal tick
    labels extend below the colorbar axes rectangle, the colorbar is measured
    after rendering and translated upward when the rectangle-only gap is not
    sufficient.  The main axes retain their physical position and size.
    """
    geometry = getattr(fig, "_publication_geometry", None)
    colorbar = colorbar or getattr(fig, "_publication_colorbar", None)
    if (
        geometry is None
        or colorbar is None
        or geometry.colorbar_orientation != "horizontal"
        or geometry.colorbar_rect is None
    ):
        return 0.0
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    main_axes = getattr(fig, "_publication_axes", ())
    if not main_axes:
        return 0.0
    main_top = max(ax.get_window_extent(renderer).y1 for ax in main_axes)
    axis = colorbar.ax.xaxis
    artists = [colorbar.ax, colorbar.ax.title]
    if axis.label.get_text():
        artists.append(axis.label)
    for tick in axis.get_major_ticks():
        artists.extend(
            label for label in (tick.label1, tick.label2) if label.get_text()
        )
    boxes = []
    for artist in artists:
        if artist is None or not artist.get_visible():
            continue
        try:
            boxes.append(artist.get_window_extent(renderer))
        except (AttributeError, RuntimeError):
            continue
    if not boxes:
        return 0.0
    visible_bottom = min(box.y0 for box in boxes)
    if minimum_gap is None:
        active_config = config or getattr(fig, "_plot_config", None)
        active_mode = plot_mode(active_config)
        cb_cfg = _figure_colorbar_config(active_config, active_mode)
        if active_mode == "presentation":
            minimum_gap = cb_cfg.get("integrated_gap", cb_cfg.get("gap", 0.16))
        else:
            profile = publisher_profile(active_config, geometry.spec.publisher)
            minimum_gap = cb_cfg.get("integrated_gap", profile.horizontal_colorbar_gap)
    minimum_gap = float(minimum_gap)
    if minimum_gap < 0:
        raise ValueError("Colorbar minimum gap must be non-negative.")
    shift = (main_top + minimum_gap * float(fig.dpi) - visible_bottom) / float(fig.dpi)
    if shift <= 0:
        return 0.0

    old_height = geometry.figure_height
    new_height = old_height + shift
    fig.set_size_inches(geometry.figure_width, new_height, forward=True)

    def preserve_main_rect(rect):
        x, y, width, height = rect
        return (x, y * old_height / new_height, width, height * old_height / new_height)

    def move_colorbar_rect(rect):
        x, y, width, height = rect
        physical_y = y * old_height + shift
        return (x, physical_y / new_height, width, height * old_height / new_height)

    rects = tuple(preserve_main_rect(rect) for rect in geometry.axes_rects)
    cb_rect = move_colorbar_rect(geometry.colorbar_rect)
    for ax, rect in zip(getattr(fig, "_publication_axes", ()), rects):
        ax.set_position(rect)
    colorbar.ax.set_position(cb_rect)
    fig._publication_geometry = replace(
        geometry, figure_height=new_height, axes_rects=rects, colorbar_rect=cb_rect
    )
    return shift


def expand_publication_bottom_margin(fig, artists=None, *, pad_inches=0.02):
    """Add only the bottom canvas reserve needed by rendered labels.

    Axes physical width/height are preserved; all publication axes are moved
    upward by the added reserve. This is intended for horizontal multiline
    candidate labels, not as a replacement for deterministic geometry.
    """
    geometry = getattr(fig, "_publication_geometry", None)
    if geometry is None:
        return 0.0
    return fit_publication_vertical_margins(fig, artists, pad_inches=pad_inches)


def fit_publication_horizontal_margins(fig, artists=None, *, pad_inches=0.02):
    """Fit visible horizontal decorations by growing only the outer canvas."""
    geometry = getattr(fig, "_publication_geometry", None)
    if geometry is None:
        return 0.0
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    if artists is None:
        artists = []
        axes = list(getattr(fig, "_publication_axes", ()))
        axes.extend(ax for ax in fig.axes if ax not in axes)
        for ax in axes:
            artists.extend(_visible_tick_labels(ax.xaxis))
            artists.extend(_visible_tick_labels(ax.yaxis))
            artists.extend([ax.xaxis.label, ax.yaxis.label])
            artists.extend(
                offset for offset in (ax.xaxis.get_offset_text(), ax.yaxis.get_offset_text())
                if offset.get_text()
            )
            if ax.get_title():
                artists.append(ax.title)
            if ax.get_legend() is not None:
                artists.append(ax.get_legend())
            artists.extend(ax.texts)
    visible = [artist for artist in artists if artist is not None and artist.get_visible()]
    if not visible:
        return 0.0
    boxes = [artist.get_window_extent(renderer) for artist in visible if hasattr(artist, "get_window_extent")]
    if not boxes:
        return 0.0
    dpi = float(fig.dpi)
    extra_left = max(0.0, (bounds.x0 - min(box.x0 for box in boxes)) / dpi + float(pad_inches))
    extra_right = max(0.0, (max(box.x1 for box in boxes) - bounds.x1) / dpi + float(pad_inches))
    # A long rotated y-label can be technically inside the canvas while
    # still crowding its tick labels. Reserve a small readable gap by growing
    # the outer margin; the physical axes box remains unchanged below.
    for ax in getattr(fig, "_publication_axes", ()):
        ylabel = ax.yaxis.label
        tick_labels = _visible_tick_labels(ax.yaxis)
        if not ylabel.get_visible() or not tick_labels:
            continue
        ylabel_box = ylabel.get_window_extent(renderer)
        tick_left = min(label.get_window_extent(renderer).x0 for label in tick_labels)
        if plot_mode(getattr(fig, "_plot_config", None)) == "publication" and ax.yaxis.labelpad > 1.0:
            # Publication callers that deliberately request additional label
            # padding get a little more outer room; compact helper labels use
            # their tuned pad without changing the ACS canvas width.
            required_gap = 0.04 * dpi
            extra_left = max(extra_left, max(0.0, (required_gap - (tick_left - ylabel_box.x1)) / dpi))
    extra = extra_left + extra_right
    if extra <= 0.0:
        return 0.0
    old_width = geometry.figure_width
    new_width = old_width + extra
    fig.set_size_inches(new_width, geometry.figure_height, forward=True)

    def shifted_rect(rect):
        x, y, width, height = rect
        physical_x = x * old_width + extra_left
        return (physical_x / new_width, y,
                width * old_width / new_width, height)

    rects = tuple(shifted_rect(rect) for rect in geometry.axes_rects)
    cb_rect = shifted_rect(geometry.colorbar_rect) if geometry.colorbar_rect is not None else None
    for ax, rect in zip(getattr(fig, "_publication_axes", ()), rects):
        ax.set_position(rect)
    colorbar = getattr(fig, "_publication_colorbar", None)
    if colorbar is not None and cb_rect is not None:
        colorbar.ax.set_position(cb_rect)
    updated = replace(geometry, figure_width=new_width, axes_rects=rects, colorbar_rect=cb_rect)
    fig._publication_geometry = updated
    return extra


def fit_publication_vertical_margins(fig, artists=None, *, pad_inches=0.02):
    """Fit visible vertical decorations by growing only the outer canvas."""
    geometry = getattr(fig, "_publication_geometry", None)
    if geometry is None:
        return 0.0
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    if artists is None:
        artists = []
        axes = list(getattr(fig, "_publication_axes", ()))
        axes.extend(ax for ax in fig.axes if ax not in axes)
        for ax in axes:
            artists.extend(_visible_tick_labels(ax.xaxis))
            artists.extend(_visible_tick_labels(ax.yaxis))
            artists.extend([ax.xaxis.label, ax.yaxis.label])
            artists.extend(
                offset for offset in (ax.xaxis.get_offset_text(), ax.yaxis.get_offset_text())
                if offset.get_text()
            )
            if ax.get_title():
                artists.append(ax.title)
            artists.extend(ax.texts)
    visible = [artist for artist in artists if artist is not None and artist.get_visible()]
    if not visible:
        return 0.0
    boxes = [artist.get_window_extent(renderer) for artist in visible if hasattr(artist, "get_window_extent")]
    if not boxes:
        return 0.0
    dpi = float(fig.dpi)
    extra_bottom = max(0.0, (bounds.y0 - min(box.y0 for box in boxes)) / dpi + float(pad_inches))
    extra_top = max(0.0, (max(box.y1 for box in boxes) - bounds.y1) / dpi + float(pad_inches))
    extra = extra_bottom + extra_top
    if extra <= 0.0:
        return 0.0
    old_height = geometry.figure_height
    new_height = old_height + extra
    fig.set_size_inches(geometry.figure_width, new_height, forward=True)

    def shifted_rect(rect):
        x, y, width, height = rect
        physical_y = y * old_height + extra_bottom
        return (x, physical_y / new_height, width,
                height * old_height / new_height)

    rects = tuple(shifted_rect(rect) for rect in geometry.axes_rects)
    cb_rect = shifted_rect(geometry.colorbar_rect) if geometry.colorbar_rect is not None else None
    for ax, rect in zip(getattr(fig, "_publication_axes", ()), rects):
        ax.set_position(rect)
    colorbar = getattr(fig, "_publication_colorbar", None)
    if colorbar is not None and cb_rect is not None:
        colorbar.ax.set_position(cb_rect)
    updated = replace(geometry, figure_height=new_height, axes_rects=rects, colorbar_rect=cb_rect)
    fig._publication_geometry = updated
    return extra


def fit_publication_horizontal_tick_labels(fig, labels):
    """Keep horizontal labels inside narrow publication canvases when possible."""
    labels = [label for label in labels if label is not None and label.get_visible()]
    if not labels:
        return
    for label in labels:
        label.set_ha("center")
    fig.canvas.draw()
    bounds = fig.bbox
    renderer = fig.canvas.get_renderer()
    for label in labels:
        box = label.get_window_extent(renderer)
        if box.x0 < bounds.x0 and box.x1 <= bounds.x1:
            label.set_ha("left")
        elif box.x1 > bounds.x1 and box.x0 >= bounds.x0:
            label.set_ha("right")
    fig.canvas.draw()


def _set_style_value(params, key, value):
    target = STYLE_ALIASES.get(key, key)
    if isinstance(target, tuple):
        for item in target:
            if item in plt.rcParams:
                params[item] = value
    elif target in plt.rcParams:
        params[target] = value


def plot_style_params(config=None, font_path=None):
    """Return Matplotlib rcParams and optional custom font path."""
    if isinstance(config, str):
        font_path, config = config, None
    validate_cv_label_overrides(config)
    mode = plot_mode(config)
    if mode == "presentation":
        # Validate semantic geometry even when the caller only asks for the
        # style dictionary; configuration typos should fail early.
        resolve_presentation_spec(config)
    style = _style_config(config)
    params = dict(
        PUBLICATION_STYLE if mode == "publication" else
        PRESENTATION_STYLE if mode == "presentation" else DEFAULT_PLOT_STYLE
    )
    if mode in {"publication", "presentation"}:
        resolved_name, resolved_path, message = resolve_publication_font(config, font_path)
        _log_publication_font(message)
        params.update(
            {
                "font.family": "sans-serif",
                "font.sans-serif": [resolved_name],
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
            }
        )
        if "mathtext.fontset" not in style and "mathtext_fontset" not in style:
            params["mathtext.fontset"] = (
                "stix" if resolved_name in {"Arial", "FreeSans"} else "dejavuserif"
            )
        font_path = resolved_path
    for key, value in style.items():
        if key in {
            "mode",
            "font_path",
            "cv_label_overrides",
            "cluster_label_overrides",
        } or value is None:
            continue
        _set_style_value(params, key, value)
    if font_path is None and isinstance(config, dict):
        font_path = style.get("font_path", config.get("font_path"))
    return params, font_path


def plot_fontsize(config=None, key=None, default=None):
    style = _style_config(config)
    if key and isinstance(config, dict) and key in config:
        return config[key]
    if key and key in style:
        return style[key]
    if default is not None:
        return default
    if key == "contour_labelsize":
        return DEFAULT_CONTOUR_LABELSIZE
    mode = plot_mode(config)
    if mode == "publication":
        fallback = 9
    elif mode == "presentation":
        fallback = {
            "legend_fontsize": 18,
            "title_fontsize": 24,
            "panel_label_fontsize": 22,
            "axes_labelsize": 22,
            "tick_labelsize": 18,
            "xtick_labelsize": 18,
            "ytick_labelsize": 18,
            "colorbar_ticklabelsize": 18,
            "colorbar_labelsize": 20,
        }.get(key, PRESENTATION_STYLE["font.size"])
    else:
        fallback = DEFAULT_PLOT_STYLE["font.size"]
    return style.get("font_size", style.get("fontsize", fallback))


def plot_linewidth(config=None, key="linewidth", default=None):
    style = _style_config(config)
    if key and isinstance(config, dict) and key in config:
        return config[key]
    if key and key in style:
        return style[key]
    if key != "linewidth" and "linewidth" in style:
        return style["linewidth"]
    if key != "line_width" and "line_width" in style:
        return style["line_width"]
    if default is not None:
        return default
    mode = plot_mode(config)
    fallback = 1.2 if mode == "publication" else 2.0 if mode == "presentation" else DEFAULT_PLOT_STYLE["lines.linewidth"]
    return style.get("lines.linewidth", style.get("lines_linewidth", fallback))


def add_panel_labels(axes, labels=None, config=None, *, x=0.0, y=1.0,
                     **text_kwargs):
    """Add optional ``(a)``, ``(b)``... labels using the active figure scale."""
    if not isinstance(axes, (tuple, list)):
        try:
            axes = list(axes.flat)
        except AttributeError:
            axes = [axes]
    axes = list(axes)
    if labels is None:
        labels = [f"({chr(ord('a') + index)})" for index in range(len(axes))]
    labels = list(labels)
    if len(labels) != len(axes):
        raise ValueError("Panel label count must match the number of axes.")
    kwargs = {
        "fontsize": plot_fontsize(config, "panel_label_fontsize"),
        "fontweight": "bold",
        "ha": "left",
        "va": "bottom",
        "transform": None,
    }
    kwargs.update(text_kwargs)
    for ax, label in zip(axes, labels):
        local = dict(kwargs)
        local["transform"] = ax.transAxes
        ax.text(x, y, str(label), **local)
    return axes


def save_figure(fig, path, config=None, **savefig_kwargs):
    """Save deterministic figures without tight-bbox resizing, or legacy figures."""
    mode = plot_mode(config)
    # Bare figures created outside the centralized constructor have no
    # publication geometry to validate.  Keep direct low-level save calls
    # backward compatible; all routed publication figures carry metadata.
    if (mode == "publication" and not hasattr(fig, "_publication_geometry")
            and not fig.axes and isinstance(config, dict)
            and "publication" not in config and "plot_style" not in config):
        mode = "flexible"
    elif mode == "publication" and not hasattr(fig, "_publication_geometry") and not fig.axes and config is None:
        mode = "flexible"
    if mode in {"publication", "presentation"}:
        if hasattr(fig, "set_layout_engine"):
            fig.set_layout_engine("none")
        else:
            fig.set_constrained_layout(False)
        fig._plot_config = config
        apply_publication_axis_formatting(fig)
        fit_publication_top_colorbar_clearance(fig, config=config)
        mode_cfg = config.get(mode, {}) if isinstance(config, dict) else {}
        if mode_cfg.get("fit_horizontal_margins", True):
            fit_publication_horizontal_margins(fig)
        fit_publication_vertical_margins(fig)
        fig.canvas.draw()
        validate_publication_figure(fig)
        # Explicit save kwargs remain authoritative, but publication defaults
        # never inject bbox_inches='tight'.
        if "bbox_inches" not in savefig_kwargs:
            savefig_kwargs["bbox_inches"] = None
        fig.savefig(path, **savefig_kwargs)
        return
    layout = _layout_config(config)
    if layout.get("tight_layout", DEFAULT_PLOT_LAYOUT["tight_layout"]):
        fig.tight_layout(pad=layout.get("tight_layout_pad", DEFAULT_PLOT_LAYOUT["tight_layout_pad"]))
    bbox_inches = layout.get("bbox_inches", DEFAULT_PLOT_LAYOUT["bbox_inches"])
    if "bbox_inches_tight" in layout:
        bbox_inches = "tight" if layout["bbox_inches_tight"] else None
    if bbox_inches is True:
        bbox_inches = "tight"
    elif bbox_inches is False:
        bbox_inches = None
    if isinstance(bbox_inches, str) and bbox_inches.lower() in {"none", "false"}:
        bbox_inches = None
    if bbox_inches is not None and "bbox_inches" not in savefig_kwargs:
        savefig_kwargs["bbox_inches"] = bbox_inches
    if bbox_inches is not None and "pad_inches" not in savefig_kwargs:
        savefig_kwargs["pad_inches"] = layout.get("pad_inches", DEFAULT_PLOT_LAYOUT["pad_inches"])
    fig.savefig(path, **savefig_kwargs)


def add_publication_colorbar(fig, mappable, *, ax=None, config=None,
                            orientation=None, label=None, **kwargs):
    """Add an explicitly placed integrated colorbar to a deterministic figure."""
    if plot_mode(config) == "flexible":
        return fig.colorbar(mappable, ax=ax, orientation=orientation or "vertical", **kwargs)
    geometry = getattr(fig, "_publication_geometry", None)
    if geometry is None or geometry.colorbar_mode not in {"integrated", "both"} or geometry.colorbar_rect is None:
        raise ValueError("Integrated colorbars require a deterministic constructor with colorbar_mode='integrated'.")
    cax = fig.add_axes(geometry.colorbar_rect)
    colorbar = fig.colorbar(mappable, cax=cax, orientation=orientation or geometry.colorbar_orientation, **kwargs)
    if label is not None:
        colorbar.set_label(
            label,
            fontsize=plot_fontsize(config, "colorbar_labelsize"),
            labelpad=plot_fontsize(config, "colorbar_labelpad", 2),
        )
    apply_publication_axis_formatting(fig, [colorbar.ax])
    colorbar.ax.tick_params(
        labelsize=plot_fontsize(config, "colorbar_ticklabelsize"),
        pad=plot_fontsize(config, "colorbar_tickpad", 1.5),
    )
    colorbar.outline.set_linewidth(plt.rcParams.get("axes.linewidth", 0.8))
    fig._publication_colorbar = colorbar
    return colorbar


def configure_committor_colorbar(colorbar, config=None):
    """Apply the standard q=0..1 major/minor tick layout."""
    axis = colorbar.ax.xaxis if colorbar.orientation == "horizontal" else colorbar.ax.yaxis
    colorbar.update_ticks()
    axis.set_major_locator(ticker.FixedLocator([0.0, 0.5, 1.0]))
    axis.set_minor_locator(ticker.FixedLocator([0.25, 0.75]))
    axis.set_major_formatter(ticker.FuncFormatter(
        lambda value, _pos: {0.0: "0", 0.5: "0.5", 1.0: "1"}.get(round(float(value), 8), "")
    ))
    axis.set_minor_formatter(ticker.NullFormatter())
    colorbar.ax.tick_params(
        which="major",
        labelsize=plot_fontsize(config, "colorbar_ticklabelsize"),
        length=plt.rcParams.get("xtick.major.size", 3.5),
        width=plt.rcParams.get("xtick.major.width", 0.8),
        pad=plot_fontsize(config, "colorbar_tickpad", 1.5),
    )
    colorbar.ax.tick_params(
        which="minor",
        labelsize=0,
        length=2.0 * plt.rcParams.get("xtick.major.size", 3.5) / 3.0,
        width=plt.rcParams.get("xtick.minor.width", 0.7),
    )
    return colorbar


def _detached_colorbar_size(config, orientation):
    mode = plot_mode(config)
    cb_cfg = _figure_colorbar_config(config, mode)
    explicit = cb_cfg.get(f"detached_{orientation}_figsize") or cb_cfg.get("detached_figsize")
    if explicit is not None:
        return _positive_dimensions(explicit, f"{mode} detached colorbar figsize")
    if mode == "presentation":
        return (8.0, 0.68) if orientation == "horizontal" else (0.84, 4.0)
    if orientation == "horizontal":
        return (3.0, 0.62)
    return (0.78, 3.0)


def save_standalone_legend(handles, labels, path, config=None, *, legend_config=None,
                           handlelength=None):
    """Save a content-sized standalone legend using the active figure mode."""
    legend_config = legend_config if isinstance(legend_config, dict) else {}
    mode = plot_mode(config)
    deterministic = mode in {"publication", "presentation"}
    profile = publisher_profile(config) if mode == "publication" else None
    if mode == "publication":
        publication_cfg = config.get("publication", {}) if isinstance(config, dict) else {}
        width = float(publication_cfg.get("figure_width", profile.preferred_single_width))
        if width <= 0 or not math.isfinite(width):
            raise ValueError("publication.figure_width must be a positive finite value.")
        padding = float(legend_config.get("padding_inches", 0.08))
        max_columns = int(legend_config.get("max_ncols", len(labels) or 1))
        max_columns = max(1, min(max_columns, len(labels) or 1))
    elif mode == "presentation":
        presentation = config.get("presentation", {}) if isinstance(config, dict) else {}
        spec = resolve_presentation_spec(config)
        width = float(presentation.get("legend_width", spec.figure_width))
        if width <= 0 or not math.isfinite(width):
            raise ValueError("presentation.legend_width must be a positive finite value.")
        initial_height = float(legend_config.get("initial_height", 1.0))
        padding = float(legend_config.get("padding_inches", 0.16))
        max_columns = int(legend_config.get("max_ncols", legend_config.get("ncols", len(labels) or 1)))
        max_columns = max(1, min(max_columns, len(labels) or 1))
    else:
        figsize = legend_config.get("separate_figsize", [7.0, 1.0])
        width, initial_height = (float(figsize[0]), float(figsize[1]))
        padding = float(legend_config.get("padding_inches", 0.08))
        max_columns = int(legend_config.get("ncols", 1))
        max_columns = max(1, min(max_columns, len(labels) or 1))

    def build(height, ncols):
        fig = Figure(figsize=(width, height), constrained_layout=False)
        FigureCanvasAgg(fig)
        inner = [padding / width, padding / height,
                 max(0.01, 1.0 - 2.0 * padding / width),
                 max(0.01, 1.0 - 2.0 * padding / height)]
        axis = fig.add_axes(inner)
        axis.axis("off")
        kwargs = {
            "fancybox": False,
            "fontsize": legend_config.get("fontsize", plot_fontsize(config, "legend_fontsize")),
            "ncols": ncols,
            "columnspacing": legend_config.get("columnspacing", 0.8),
            "handletextpad": legend_config.get("handletextpad", 0.8),
            "labelspacing": legend_config.get("labelspacing", 0.25),
            "borderpad": legend_config.get("borderpad", 0.4),
            "borderaxespad": legend_config.get("borderaxespad", 0.5),
            "loc": "center",
            "bbox_to_anchor": (0.5, 0.5),
        }
        if handlelength is not None:
            kwargs["handlelength"] = handlelength
        legend = axis.legend(handles, labels, **kwargs)
        linespacing = float(legend_config.get("linespacing", 1.0))
        if linespacing <= 0 or not math.isfinite(linespacing):
            raise ValueError("legend.linespacing must be a positive finite value.")
        for text in legend.get_texts():
            text.set_linespacing(linespacing)
        fig._publication_standalone_legend = True
        return fig, axis, legend

    if deterministic:
        candidates = []
        for ncols in range(1, max_columns + 1):
            candidate, _, legend = build(1.0, ncols)
            candidate.canvas.draw()
            renderer = candidate.canvas.get_renderer()
            bbox = legend.get_window_extent(renderer)
            frame = legend.get_frame().get_window_extent(renderer)
            measured_width = max(bbox.width, frame.width) / candidate.dpi
            measured_height = max(bbox.height, frame.height) / candidate.dpi + 2.0 * padding
            plt.close(candidate)
            if measured_width <= width - 2.0 * padding + 1e-6:
                candidates.append((measured_height, -ncols, ncols))
        if candidates:
            height, _, selected = min(candidates)
        else:
            # Keep the largest requested layout when even one column is too
            # wide; save_figure will still retain the complete legend canvas.
            selected = max_columns
            probe, _, legend = build(1.0, selected)
            probe.canvas.draw()
            renderer = probe.canvas.get_renderer()
            bbox = legend.get_window_extent(renderer)
            frame = legend.get_frame().get_window_extent(renderer)
            height = max(bbox.height, frame.height) / probe.dpi + 2.0 * padding
            plt.close(probe)
        fig, legend_ax, legend = build(height, selected)
    else:
        fig, legend_ax, legend = build(initial_height, max_columns)

    os.makedirs(os.path.dirname(str(path)) or ".", exist_ok=True)
    fig._publication_legend_columns = selected if deterministic else max_columns
    if deterministic:
        fig._publication_legend_height = height
    # A standalone legend is intentionally content-cropped in every mode;
    # unlike a data figure, it has no semantic axes canvas to preserve.
    save_figure(fig, path, config, bbox_inches="tight")
    plt.close(fig)
    return path


def save_detached_colorbar(mappable, path, config=None, *, orientation="vertical",
                           label=None, **kwargs):
    """Save a colorbar using the exact mappable normalization and colormap."""
    orientation = str(orientation).lower()
    if orientation not in {"vertical", "horizontal"}:
        raise ValueError("Detached colorbar orientation must be vertical or horizontal.")
    fig = plt.figure(figsize=_detached_colorbar_size(config or {}, orientation), constrained_layout=False)
    FigureCanvasAgg(fig)
    if orientation == "vertical":
        cax = fig.add_axes([0.34, 0.10, 0.30, 0.84])
    else:
        cax = fig.add_axes([0.08, 0.43, 0.84, 0.28])
    cb = fig.colorbar(mappable, cax=cax, orientation=orientation, **kwargs)
    if label is not None:
        cb.set_label(
            label,
            fontsize=plot_fontsize(config, "colorbar_labelsize"),
            labelpad=plot_fontsize(config, "colorbar_labelpad", 2),
        )
    cb.ax.tick_params(
        labelsize=plot_fontsize(config, "colorbar_ticklabelsize"),
        pad=plot_fontsize(config, "colorbar_tickpad", 1.5),
    )
    cb.outline.set_linewidth(plt.rcParams.get("axes.linewidth", 0.8))
    # Detached bars are publication objects even though their figure has no
    # axes geometry metadata; apply the same formatter explicitly.
    for axis in (cb.ax.xaxis, cb.ax.yaxis):
        if axis.get_scale() == "linear" and not _has_explicit_formatter(axis):
            axis.set_major_formatter(PublicationScalarFormatter())
        elif axis.get_scale() == "log":
            axis.set_major_formatter(ticker.LogFormatterMathtext(base=10))
    save_figure(fig, path, config)
    plt.close(fig)
    return path


def colorbar_output_path(path, orientation):
    path = Path(path)
    return path.with_name(f"{path.stem}_colorbar_{orientation}{path.suffix}")


def no_colorbar_output_path(path):
    path = Path(path)
    return path.with_name(f"{path.stem}_no_colorbar{path.suffix}")


def save_detached_colorbars(mappable, path, config=None, *, label=None,
                            orientations=None, **kwargs):
    """Save the requested detached vertical/horizontal colorbar variants."""
    cb_cfg = _figure_colorbar_config(config)
    if orientations is None:
        orientations = cb_cfg.get("separate_orientations", ["vertical", "horizontal"])
    paths = []
    for orientation in orientations:
        orientation = str(orientation).lower()
        output = colorbar_output_path(path, orientation)
        output.parent.mkdir(parents=True, exist_ok=True)
        save_detached_colorbar(
            mappable, output, config, orientation=orientation, label=label, **kwargs
        )
        paths.append(output)
    return paths


def set_plot_style(config=None, font_path=None):
    """Set consistent global Matplotlib/Seaborn styles."""
    params, font_path = plot_style_params(config, font_path=font_path)
    params = {**params, "axes.unicode_minus": False}
    if font_path and os.path.exists(font_path):
        font_manager.fontManager.addfont(font_path)
        prop = font_manager.FontProperties(fname=font_path)
        params.update({"font.family": "sans-serif", "font.sans-serif": [prop.get_name()]})
    elif font_path:
        LOGGER.warning("Custom font not found, using the resolved publication font.")
    plt.rcParams.update(params)
    sns.set_palette("colorblind")
