import os
import sys
import gzip
import time
import tempfile
import numpy as np
import pandas as pd
import MDAnalysis as mda
from MDAnalysis.analysis import rms
from tqdm import tqdm
from cvdiscovery.inputs.internal import get_internal_coordinates
from cvdiscovery.inputs.utils import load_config
from cvdiscovery.inputs.label import determine_AB_functor
from cvdiscovery.vcn.Histogram.print_weight import GetTrajWeight
from cvdiscovery.vcn.Histogram.boltzmann_constant import boltzmann_constant_kcalmolk


# ------------------------------------------------------------------
# Colvars trajectory reader
# ------------------------------------------------------------------

def read_colvars_traj(colvars_fn):
    """
    Read a colvars.traj file into a DataFrame.
    The first non-comment line is treated as the header.
    The leading '#' on the header line is stripped automatically.
    """
    with open(colvars_fn, "r") as f:
        lines = f.readlines()

    header_line = None
    data_lines  = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#") and header_line is None:
            header_line = stripped.lstrip("#").split()
        elif not stripped.startswith("#"):
            data_lines.append(stripped)

    if header_line is None:
        raise ValueError(f"No header line found in {colvars_fn}")

    data = np.array([row.split() for row in data_lines], dtype=float)
    df   = pd.DataFrame(data, columns=header_line)

    print(f"Read colvars.traj: {len(df)} frames, columns: {list(df.columns)}")
    return df


def align_colvars_to_trajectory(colvars_df, n_traj_frames, config):
    """
    Align colvars DataFrame to the trajectory length.

    Rules (controlled by config key 'colvars_frame_offset'):
      - If lengths match exactly           → use as-is.
      - If colvars has exactly 1 extra frame:
          * offset=True  (default) → drop the first colvars frame.
          * offset=False           → raise an error.
      - Any other mismatch         → raise an error.
    """
    n_col = len(colvars_df)
    allow_offset = config.get("colvars_frame_offset", True)

    if n_col == n_traj_frames:
        print(f"Colvars frames ({n_col}) match trajectory frames ({n_traj_frames}).")
        return colvars_df.reset_index(drop=True)

    elif n_col == n_traj_frames + 1 and allow_offset:
        print(
            f"Colvars has 1 extra frame ({n_col}) vs trajectory ({n_traj_frames}). "
            f"Dropping first colvars frame (initial conditions)."
        )
        return colvars_df.iloc[1:].reset_index(drop=True)

    elif n_col == n_traj_frames + 1 and not allow_offset:
        raise ValueError(
            f"Colvars has {n_col} frames but trajectory has {n_traj_frames}. "
            f"Set 'colvars_frame_offset: true' in config to skip the first colvars frame."
        )

    else:
        raise ValueError(
            f"Colvars frame count ({n_col}) and trajectory frame count ({n_traj_frames}) "
            f"differ by more than 1. Cannot align automatically."
        )


# ------------------------------------------------------------------
# RMSD Calculation
# ------------------------------------------------------------------

def compute_rmsd_to_references(u, config):
    """
    Compute RMSD to reference structures.
    reference_A is required; reference_B is optional.
    """
    rmsd_config = config.get("reference_states", None)
    if rmsd_config is None:
        return {}

    sel    = rmsd_config["selection"]
    refA   = mda.Universe(rmsd_config["reference_A"])
    mobile = u.select_atoms(sel)
    refA_sel = refA.select_atoms(sel)

    if len(mobile) != len(refA_sel):
        raise ValueError(
            f"RMSD selection mismatch: mobile has {len(mobile)} atoms, "
            f"reference_A has {len(refA_sel)} atoms."
        )

    # Optional reference_B
    has_ref_B = "reference_B" in rmsd_config
    if has_ref_B:
        refB     = mda.Universe(rmsd_config["reference_B"])
        refB_sel = refB.select_atoms(sel)
        if len(mobile) != len(refB_sel):
            raise ValueError(
                f"RMSD selection mismatch: mobile has {len(mobile)} atoms, "
                f"reference_B has {len(refB_sel)} atoms."
            )

    rmsd_A = []
    rmsd_B = [] if has_ref_B else None

    print("Calculating RMSDs...")
    for ts in tqdm(u.trajectory, desc="RMSD Progress", unit="frame"):
        rmsd_A.append(rms.rmsd(mobile.positions, refA_sel.positions, center=True, superposition=True))
        if has_ref_B:
            rmsd_B.append(rms.rmsd(mobile.positions, refB_sel.positions, center=True, superposition=True))

    result = {"rmsd_A": np.asarray(rmsd_A)}
    if has_ref_B:
        result["rmsd_B"] = np.asarray(rmsd_B)

    return result


# ------------------------------------------------------------------
# Weight Calculation
# ------------------------------------------------------------------

def compute_weights(df, config):
    """
    Compute reweighting weights from a PMF file and biased CVs.
    Returns df with 'weight' and 'log_weight' columns populated.
    """
    weight_config = config.get("reweighting", None)
    if weight_config is None:
        df["weight"]     = np.ones(len(df), dtype=float)
        df["log_weight"] = np.zeros(len(df), dtype=float)
        return df

    biased_cvs  = weight_config["biased_cvs"]
    pmf_fn      = weight_config["pmf_fn"]
    temperature = weight_config["temperature"]
    kBT         = temperature * boltzmann_constant_kcalmolk

    missing = [cv for cv in biased_cvs if cv not in df.columns]
    if missing:
        raise ValueError(
            f"Biased CVs not found in dataframe columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    print(f"Computing trajectory weights using CVs: {biased_cvs}")
    get_weight_traj = GetTrajWeight(biased_cvs, pmf_fn, kBT)
    get_weight_traj.accumulate_weights_sum(df.to_dict("records"))

    tmp_path = os.path.join(
        config.get("out_dir", "./output/"),
        "_reweighted_tmp.csv.gz"
    )
    first_time = True
    with gzip.open(tmp_path, "wt") as f_out:
        first_time = get_weight_traj.parse_traj(df.to_dict("records"), f_out, first_time)

    df_reweighted = pd.read_csv(tmp_path)
    os.remove(tmp_path)

    print(
        f"Weights computed — "
        f"min={df_reweighted['weight'].min():.4e}, "
        f"max={df_reweighted['weight'].max():.4e}, "
        f"mean={df_reweighted['weight'].mean():.4e}"
    )
    return df_reweighted


# ------------------------------------------------------------------
# Main Function
# ------------------------------------------------------------------

def _frame_slice_config(config, n_frames):
    """Resolve optional frame slicing settings for process_data."""
    start = config.get("frame_start", config.get("start", None))
    stop = config.get(
        "frame_stop",
        config.get("frame_end", config.get("stop", config.get("end", None))),
    )
    stride = config.get("frame_stride", config.get("stride", 1))

    start = 0 if start is None else int(start)
    stop = n_frames if stop is None else int(stop)
    stride = int(stride)

    if start < 0:
        raise ValueError("frame_start/start must be >= 0.")
    if stop < start:
        raise ValueError("frame_stop/frame_end/stop/end must be >= frame_start/start.")
    if stop > n_frames:
        raise ValueError(f"frame_stop/frame_end/stop/end ({stop}) exceeds trajectory length ({n_frames}).")
    if stride <= 0:
        raise ValueError("frame_stride/stride must be a positive integer.")

    return start, stop, stride


def _slice_universe_if_requested(u, structure_file, out_dir, config):
    source_n_frames = len(u.trajectory)
    start, stop, stride = _frame_slice_config(config, source_n_frames)
    if start == 0 and stop == source_n_frames and stride == 1:
        return u, None, source_n_frames, source_n_frames

    fd, sliced_path = tempfile.mkstemp(prefix="_process_data_slice_", suffix=".dcd", dir=out_dir)
    os.close(fd)
    frame_count = 0
    print(
        f"Slicing trajectory frames start={start}, stop={stop}, stride={stride} "
        f"into {sliced_path}"
    )
    with mda.Writer(sliced_path, n_atoms=u.atoms.n_atoms) as writer:
        for _ts in tqdm(u.trajectory[start:stop:stride], desc="Slicing Progress", unit="frame"):
            writer.write(u.atoms)
            frame_count += 1

    if frame_count == 0:
        raise ValueError("Frame slicing selected zero frames.")

    sliced_u = mda.Universe(structure_file, sliced_path)
    print(f"Using sliced trajectory with {frame_count} frames from {source_n_frames} source frames.")
    return sliced_u, sliced_path, frame_count, source_n_frames


def _slice_colvars_if_requested(colvars_df, config, source_n_frames):
    start, stop, stride = _frame_slice_config(config, source_n_frames)
    if start == 0 and stop == source_n_frames and stride == 1:
        return colvars_df
    return colvars_df.iloc[start:stop:stride].reset_index(drop=True)


def _has_reference_state_regions(rmsd_config):
    """Return whether reference_states contains an explicit A/B definition."""
    return (
        isinstance(rmsd_config, dict)
        and "cvs" in rmsd_config
        and (
            rmsd_config.get("definition") == "mean_std"
            or (
                "region_A" in rmsd_config
                and "region_B" in rmsd_config
            )
        )
    )


def _validate_state_cv_columns(df, cv_columns, source):
    """Validate CV columns before attempting state-region classification."""
    missing_cvs = [cv for cv in cv_columns if cv not in df.columns]
    if missing_cvs:
        raise ValueError(
            f"State-definition CVs from {source} are missing from the dataframe: "
            f"{missing_cvs}. Available columns: {list(df.columns)}"
        )


def _assign_state_restraints(df, state_series, k):
    """Assign labels and endpoint restraints for an A/B/M state series."""
    df["label"] = -100
    df["center"] = -1.0
    df["Ka"] = 0.0
    df["Kb"] = 0.0

    df.loc[state_series == "A", ["label", "center", "Ka"]] = [0, 0.0, k]
    df.loc[state_series == "B", ["label", "center", "Kb"]] = [1, 1.0, k]
    df.loc[state_series == "M", "label"] = -1


def _classify_states(df, config):
    """Classify states and apply endpoint restraints when explicitly configured."""
    rmsd_config = config.get("reference_states", {})

    if _has_reference_state_regions(rmsd_config):
        state_config = rmsd_config
        source = "reference_states"
        cv_columns = list(state_config["cvs"])
        _validate_state_cv_columns(df, cv_columns, source)
        determine_state = determine_AB_functor({
            "states": state_config,
            "energy_landscape_file": config.get("energy_landscape_file"),
        })
        definition = state_config.get("definition", "ranges")
        print(
            "Classifying states using reference_states "
            f"({definition}) with CVs: {cv_columns}"
        )
        cv_data = df[cv_columns].to_numpy()
        states = [
            determine_state(pos)
            for pos in tqdm(cv_data, desc="Labeling Progress")
        ]
    elif "states" in config:
        state_config = config["states"]
        source = "states"
        cv_columns = list(state_config["cvs"])
        _validate_state_cv_columns(df, cv_columns, source)
        determine_state = determine_AB_functor(config)
        print(f"Classifying states using states regions with CVs: {cv_columns}")
        cv_data = df[cv_columns].to_numpy()
        states = [
            determine_state(pos)
            for pos in tqdm(cv_data, desc="Labeling Progress")
        ]
    elif "rmsd_A" in df.columns and "rmsd_A_threshold" in config:
        rmsd_threshold = config["rmsd_A_threshold"]
        print(
            "Using explicit single-reference binary classification: "
            f"rmsd_A <= {rmsd_threshold} Å -> A; "
            f"rmsd_A > {rmsd_threshold} Å -> B"
        )
        states = np.where(df["rmsd_A"] <= rmsd_threshold, "A", "B")
    else:
        print(
            "No explicit reference-state regions, states config, or "
            "rmsd_A_threshold found — skipping state classification."
        )
        return None

    state_series = pd.Series(states, index=df.index, name="state")
    state_counts = state_series.value_counts().reindex(["A", "B", "M"], fill_value=0)
    print("Dataset state labelling:\n", state_counts.to_string())

    _assign_state_restraints(df, state_series, config["k_constant"])
    return state_series


def process_data(config):
    """Main processing pipeline."""

    label           = config.get("label", "default_label")
    structure_file  = config.get("structure_file", "")
    trajectory_file = config.get("trajectory_file", None)
    selected_atoms  = config.get("selected_atoms", None)
    out_dir         = config.get("out_dir", "./output/")
    colvars_fn      = config.get("colvars_traj", None)

    os.makedirs(out_dir, exist_ok=True)

    u = mda.Universe(structure_file, trajectory_file)
    print(f"Loaded Universe with {len(u.trajectory)} frames")
    sliced_path = None

    try:
        u, sliced_path, n_frames, source_n_frames = _slice_universe_if_requested(
            u,
            structure_file,
            out_dir,
            config,
        )

        # --------------------------------------------------------------
        # Internal Coordinates
        # --------------------------------------------------------------
        records = {}
        print("Extracting Internal Coordinates...")
        records.update(get_internal_coordinates(
            u, selected_atoms, method=config.get("method", "bat_parallel")
        ))

        # --------------------------------------------------------------
        # RMSD
        # --------------------------------------------------------------
        if config.get("reference_states", None) is not None:
            records.update(compute_rmsd_to_references(u, config))

        df = pd.DataFrame(records)

        # --------------------------------------------------------------
        # Colvars trajectory (optional)
        # --------------------------------------------------------------
        if colvars_fn is not None:
            print(f"\nReading colvars trajectory: {colvars_fn}")
            colvars_df = read_colvars_traj(colvars_fn)
            # Remove any initial-condition record against the unsliced DCD first.
            # Slicing before alignment shifts every sliced Colvars row by one when
            # the source contains the common n_traj_frames + 1 records.
            colvars_df = align_colvars_to_trajectory(
                colvars_df, source_n_frames, config
            )
            colvars_df = _slice_colvars_if_requested(colvars_df, config, source_n_frames)
            if len(colvars_df) != n_frames:
                raise ValueError(
                    f"Sliced Colvars frame count ({len(colvars_df)}) does not match "
                    f"sliced trajectory frame count ({n_frames})."
                )

            overlap = [c for c in colvars_df.columns if c in df.columns]
            if overlap:
                print(f"  Skipping duplicate columns already in df: {overlap}")
                colvars_df = colvars_df.drop(columns=overlap)

            df = pd.concat([df.reset_index(drop=True), colvars_df], axis=1)
            print(f"  Merged colvars columns: {list(colvars_df.columns)}")

            nan_counts = df.isna().sum()
            nan_counts = nan_counts[nan_counts > 0]
            if not nan_counts.empty:
                print(f"WARNING: NaNs detected after merging colvars data:\n{nan_counts}")
            else:
                print("  No NaNs detected after merge ✓")

        # --------------------------------------------------------------
        # Reweighting (optional)
        # --------------------------------------------------------------
        df = compute_weights(df, config)

        # --------------------------------------------------------------
        # State Labeling (A/B/M)
        # --------------------------------------------------------------
        _classify_states(df, config)
        # --------------------------------------------------------------
        # Save
        # --------------------------------------------------------------
        k = config.get("k_constant", "none")
        out_file = os.path.join(out_dir, f"k_{k}_{label}.csv.gz")
        print(f"Compressing and saving to {out_file}...")
        df.to_csv(out_file, index=False, compression="gzip")
        print("Done!")
    finally:
        if sliced_path is not None and os.path.exists(sliced_path):
            os.remove(sliced_path)


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    config = load_config(config_path)
    process_data(config)
