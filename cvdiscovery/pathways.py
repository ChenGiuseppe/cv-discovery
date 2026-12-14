"""Helpers for plotting pathways in wrapped periodic coordinates."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def periodic_dimensions_for_columns(
    table,
    columns: Sequence[str],
    *,
    explicit_periodic_columns: Sequence[str] | None = None,
) -> tuple[bool, ...]:
    """Return periodic flags inferred from ``<cv>_sin``/``<cv>_cos`` pairs.

    The presence of both trig columns is the source of truth, even when the
    pathway table also contains a reconstructed base column.  An explicit
    column list can be supplied for legacy/external pathway tables that only
    contain already-reconstructed wrapped coordinates.
    """

    available = set(table.columns)
    explicit = set(explicit_periodic_columns or ())
    return tuple(
        column in explicit
        or (f"{column}_sin" in available and f"{column}_cos" in available)
        for column in columns
    )


def split_periodic_path_for_plotting(
    coordinates: np.ndarray,
    periodic_dimensions: Sequence[bool] | Sequence[int],
    *,
    lower: float = -180.0,
    upper: float = 180.0,
) -> list[np.ndarray]:
    """Split wrapped pathway coordinates into boundary-aware plot segments.

    ``coordinates`` are the wrapped, ordered pathway points.  A periodic
    crossing is detected with minimum-image logic using half the period.  The
    returned pieces are for plotting only: they include boundary points where
    needed and never mutate the source coordinates.
    """

    points = np.asarray(coordinates, dtype=float)
    if points.ndim != 2:
        raise ValueError("Pathway coordinates must be a two-dimensional array.")
    if upper <= lower:
        raise ValueError("The periodic upper bound must be greater than the lower bound.")

    n_dimensions = points.shape[1]
    periodic = _normalize_periodic_dimensions(periodic_dimensions, n_dimensions)
    if len(points) == 0:
        return []
    if not np.any(periodic) or len(points) == 1:
        return [points.copy()]

    period = float(upper - lower)
    half_period = period / 2.0
    periodic_indices = np.flatnonzero(periodic)
    pieces: list[np.ndarray] = []
    current_piece = [points[0].copy()]

    for previous, target in zip(points[:-1], points[1:]):
        deltas = target - previous
        unwrapped_target = target.copy()
        crossing_indices = []
        for dimension in periodic_indices:
            if deltas[dimension] > half_period:
                candidate = target[dimension] - period
                unwrapped_target[dimension] = candidate
                if candidate < lower and not np.isclose(candidate, lower):
                    crossing_indices.append(dimension)
            elif deltas[dimension] < -half_period:
                candidate = target[dimension] + period
                unwrapped_target[dimension] = candidate
                if candidate > upper and not np.isclose(candidate, upper):
                    crossing_indices.append(dimension)

        if not crossing_indices:
            # At a wrapped endpoint exactly on a boundary, retain the
            # minimum-image equivalent so the plotted line does not jump to
            # the other representation of that same boundary point.
            current_piece.append(unwrapped_target.copy())
            continue

        events = []
        for dimension in crossing_indices:
            if unwrapped_target[dimension] > upper:
                boundary = upper
            else:
                boundary = lower
            denominator = unwrapped_target[dimension] - previous[dimension]
            fraction = (boundary - previous[dimension]) / denominator
            events.append((float(fraction), dimension, boundary))
        events.sort(key=lambda event: event[0])

        offsets = np.zeros(n_dimensions, dtype=float)
        event_index = 0
        while event_index < len(events):
            fraction = events[event_index][0]
            simultaneous = []
            while event_index < len(events) and np.isclose(events[event_index][0], fraction):
                simultaneous.append(events[event_index])
                event_index += 1
            raw_event = previous + fraction * (unwrapped_target - previous)
            event_point = raw_event + offsets
            for _, dimension, boundary in simultaneous:
                event_point[dimension] = boundary + offsets[dimension]
            current_piece.append(event_point.copy())
            if len(current_piece) > 1 and not np.allclose(current_piece[-1], current_piece[-2]):
                pieces.append(np.asarray(current_piece, dtype=float))

            for _, dimension, boundary in simultaneous:
                if boundary == upper:
                    offsets[dimension] -= period
                else:
                    offsets[dimension] += period
            next_point = raw_event + offsets
            for _, dimension, boundary in simultaneous:
                next_point[dimension] = lower if boundary == upper else upper
            current_piece = [next_point.copy()]

        # ``offsets`` maps the nearest-image interpolation endpoint back into
        # the canonical box, so this is equal to the wrapped target.
        endpoint = (unwrapped_target + offsets).copy()
        if not np.allclose(current_piece[-1], endpoint):
            current_piece.append(endpoint)

    if len(current_piece) > 1 and not np.allclose(current_piece[-1], current_piece[-2]):
        pieces.append(np.asarray(current_piece, dtype=float))
    return pieces


def _normalize_periodic_dimensions(periodic_dimensions, n_dimensions: int) -> np.ndarray:
    values = list(periodic_dimensions)
    if len(values) == n_dimensions and all(isinstance(value, (bool, np.bool_)) for value in values):
        return np.asarray(values, dtype=bool)

    mask = np.zeros(n_dimensions, dtype=bool)
    for dimension in values:
        if isinstance(dimension, (bool, np.bool_)) or int(dimension) != dimension:
            raise ValueError("Periodic dimensions must be a boolean mask or integer indices.")
        index = int(dimension)
        if index < 0 or index >= n_dimensions:
            raise ValueError(f"Periodic dimension index {index} is out of range.")
        mask[index] = True
    return mask
