import glob
import os

import yaml
import pandas as pd

EXCLUDED_COLS = [
    "step",
    "weight",
    "log_weight",
    "label",
    "center",
    "Ka",
    "Kb",
    "rmsd_A",
    "rmsd_B",
]
_EXCLUDED_COLS = EXCLUDED_COLS


def load_config(path):
    """Load the configuration YAML file."""
    with open(path) as f:
        return yaml.safe_load(f)


def get_cvs(cvs, traj):
    """Resolve a CV selector into concrete trajectory column names."""
    if cvs is None:
        return [c for c in traj.columns if c not in EXCLUDED_COLS]
    elif isinstance(cvs, list):
        if all(col in traj.columns for col in cvs):
            return list(cvs)
        return [col for col in traj.columns if any(cv in col for cv in cvs)]
    elif isinstance(cvs, str):
        return list(pd.read_csv(cvs)["selected_cv"].values)

    return cvs


def _get_cvs(cvs, traj):
    """Backward-compatible alias for :func:`get_cvs`."""
    return get_cvs(cvs, traj)


def load_trajectories(traj_fn_pattern):
    """Load the trajectory CSV files matching one glob pattern or a list of them.

    The files matching each pattern are read in sorted order, a file matched by
    several patterns is read once, and several files are concatenated.
    """
    if traj_fn_pattern is None:
        raise ValueError("'traj_fn_pattern' must be provided.")

    patterns = (
        [traj_fn_pattern]
        if isinstance(traj_fn_pattern, (str, os.PathLike))
        else list(traj_fn_pattern)
    )
    if not patterns:
        raise ValueError("'traj_fn_pattern' must contain at least one pattern.")

    traj_fns = []
    seen = set()
    for pattern in patterns:
        for traj_fn in sorted(glob.glob(os.fspath(pattern))):
            if traj_fn not in seen:
                traj_fns.append(traj_fn)
                seen.add(traj_fn)

    if not traj_fns:
        raise FileNotFoundError(f"No trajectory files match pattern(s): {traj_fn_pattern}")

    if len(traj_fns) == 1:
        return pd.read_csv(traj_fns[0])

    return pd.concat([pd.read_csv(traj_fn) for traj_fn in traj_fns], ignore_index=True)
