import torch.nn as nn
import torch
import os, sys
import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import math
import csv
import warnings
from tqdm import tqdm

from cvdiscovery.plotting import add_publication_colorbar, get_cv_label, publication_subplots, save_figure, set_plot_style

from cvdiscovery.vcn.common.model import Encoder
from cvdiscovery.vcn.common.train import train_model
from cvdiscovery.vcn.vcns_soft_endpoint.loss import loss_vcns_soft_endpoints
from cvdiscovery.vcn.vcns_soft_endpoint.main import CommittorDataset
from cvdiscovery.vcn.common.custom_dataloader import MyDataLoader
from cvdiscovery.vcn.preprocess_traj.preprocess_time_lag import preprocess_traj
from cvdiscovery.inputs.utils import _get_cvs, _EXCLUDED_COLS
from cvdiscovery.inputs.utils import load_trajectories as _load_trajectories


def calc_committors_id(model, positions, device='cpu'):
    input_tensor = torch.as_tensor(positions, dtype=torch.float, device=device)
    with torch.no_grad():
        output_tensor = model.forward_id(input_tensor)

    nn_results = output_tensor.cpu().detach().numpy().flatten()
    return nn_results
 
def calc_committors_sig(model, positions, device='cpu'):
    input_tensor = torch.as_tensor(positions, dtype=torch.float, device=device)
    with torch.no_grad():
        output_tensor = model(input_tensor)

    nn_results = output_tensor.cpu().detach().numpy().flatten()
    return nn_results


def _override_restraint_strength(traj, restraint_k=None):
    """Return training data with nonzero endpoint restraints set to ``restraint_k``."""
    if restraint_k is None:
        return traj

    restraint_k = float(restraint_k)
    if not np.isfinite(restraint_k) or restraint_k <= 0:
        raise ValueError("train_vcn.restraint_k must be a positive finite number.")

    missing = [column for column in ("Ka", "Kb") if column not in traj.columns]
    if missing:
        raise ValueError(
            "train_vcn.restraint_k requires trajectory columns: " + ", ".join(missing)
        )

    adjusted = traj.copy()
    adjusted["Ka"] = np.where(adjusted["Ka"].to_numpy(dtype=float) > 0, restraint_k, 0.0)
    adjusted["Kb"] = np.where(adjusted["Kb"].to_numpy(dtype=float) > 0, restraint_k, 0.0)
    return adjusted


def _check_vcn_convention(config):
    """Accept the obsolete ``legacy_vcn_training`` key only when it is true."""
    if "legacy_vcn_training" not in config:
        return
    value = config["legacy_vcn_training"]
    if value is True:
        warnings.warn(
            "train_vcn.legacy_vcn_training is obsolete: training always uses the "
            "convention it selected. Remove the key.",
            UserWarning,
            stacklevel=3,
        )
        return
    raise ValueError(
        f"train_vcn.legacy_vcn_training: {value!r} is no longer supported. Training "
        "always uses geometric-mean pair weights, per-split weight renormalization "
        "and weight-averaged endpoint restraints. Remove the key."
    )


def _set_training_seed(seed=None):
    """Seed the split, batch ordering, and model initialization for a sweep."""
    if seed is None:
        return
    seed = int(seed)
    if seed < 0:
        raise ValueError("train_vcn.seed must be non-negative.")
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_training_seeds(config):
    """Return (seeds, ensemble_mode) while preserving legacy seed semantics."""
    has_seed = "seed" in config
    has_seeds = "seeds" in config
    if has_seed and has_seeds:
        raise ValueError("train_vcn.seed and train_vcn.seeds are mutually exclusive.")

    if has_seeds:
        seeds = config["seeds"]
        if not isinstance(seeds, list) or not seeds:
            raise ValueError("train_vcn.seeds must be a non-empty list of unique, non-negative integers.")
        validated = []
        for seed in seeds:
            if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
                raise ValueError("Every train_vcn.seeds entry must be a non-negative integer.")
            seed = int(seed)
            if seed < 0:
                raise ValueError("Every train_vcn.seeds entry must be non-negative.")
            validated.append(seed)
        if len(set(validated)) != len(validated):
            raise ValueError("train_vcn.seeds must contain unique seeds.")
        return validated, True

    return [config.get("seed")], False


def _training_output_prefix(label, extra_label, patience, seed=None):
    """Build the historical or seed-tagged model prefix."""
    parts = [label]
    if extra_label:
        parts.append(str(extra_label))
    if seed is not None:
        parts.append(f"seed{seed}")
    parts.append(f"patience{patience}")
    return "_".join(parts)


def _training_plot_label(label, extra_label, seed):
    parts = [label]
    if extra_label:
        parts.append(str(extra_label))
    if seed is not None:
        parts.append(f"seed{seed}")
    return "_".join(parts)

def _extract_cvs(traj, plot_cvs):
    """
    Extracts CVs from a dataframe. If the CV isn't found, it attempts to
    reconstruct it from _sin and _cos columns and converts to degrees.
    
    Parameters:
    traj (pd.DataFrame): The trajectory dataframe containing columns.
    plot_cvs (list): List of two strings representing the CV names.
    
    Returns:
    np.ndarray: A stacked array of shape (n_frames, 2).
    """
    extracted_data = []

    for cv in plot_cvs:
        if cv in traj.columns:
            # Case 1: Column exists directly (likely a Bond or pre-processed Angle)
            extracted_data.append(traj[cv].to_numpy())
        
        else:
            sin_col = f"{cv}_sin"
            cos_col = f"{cv}_cos"
            
            if sin_col in traj.columns and cos_col in traj.columns:
                # Case 2: Reconstruct Angle/Dihedral from sin and cos
                sines = traj[sin_col].to_numpy()
                cosines = traj[cos_col].to_numpy()
                
                # arctan2 returns values in range [-pi, pi]
                angle_rad = np.arctan2(sines, cosines)
                angle_deg = np.degrees(angle_rad)
                
                extracted_data.append(angle_deg)
            else:
                raise KeyError(f"Could not find '{cv}' or its sin/cos pairs in trajectory columns.")

    # Stack them horizontally to get (n_frames, 2)
    return np.column_stack(extracted_data)

def plot_model(traj, qvalues, plot_cvs, cvs, device, out_dir, label, font_path=None, layout_config=None):

    set_plot_style(layout_config if layout_config is not None else font_path)

    traj_to_plot = _extract_cvs(traj, plot_cvs)


    colormap = matplotlib.colormaps.get_cmap('RdBu_r').copy()
    colormap.set_over(color='lightgrey')
    colormap.set_under(color='lightgrey')

    fig, ax = publication_subplots(
        layout_config, figsize=(3.5, 3), axes_aspect=1.0,
        colorbar_mode="integrated", colorbar_orientation="vertical"
    )

    denominator,xedges,yedges = np.histogram2d(traj_to_plot[:,0], traj_to_plot[:,1], bins=[50, 50])
    nominator, _,_ = np.histogram2d(traj_to_plot[:,0], traj_to_plot[:,1], bins=[xedges, yedges], weights=qvalues)
    
    filter = denominator == 0
    average_q = nominator / denominator.clip(1)

    average_q[filter] = np.nan

    cf = ax.pcolormesh(xedges, yedges, average_q.T, cmap=colormap, vmin=0, vmax=1)

    ax.set_facecolor('lightgrey')
    ax.set_xlabel(get_cv_label(plot_cvs[0], layout_config))
    ax.set_ylabel(get_cv_label(plot_cvs[1], layout_config))

    ax.set_aspect('equal', adjustable='box')

    clb = add_publication_colorbar(fig, cf, ax=ax, config=layout_config, label=r'$q(x,y)$')
    clb.update_ticks()
    save_figure(fig, os.path.join(out_dir, f"{label}_committor.pdf"), layout_config, transparent=False)
    plt.clf()
    
    return

def train_vcn(config, traj=None):

    _check_vcn_convention(config)

    # Extracting values from the YAML configuration

    label                 = config.get('label', 'default_label')
    extra_label           = config.get('extra_label', None)

    traj_fn_pattern              = config.get('traj_fn_pattern', None)

    cvs                   = config.get('cvs', None)                 

    epochs                = config.get('epochs', 500)
    patience              = config.get('patience', 20)
    batch_size_factor     = config.get('batch_size_factor', 1.0)
    val_ratio             = config.get('val_ratio', 0.1)
    time_shift            = config.get('time_shift', 1)
    restraint_k           = config.get('restraint_k', None)
    num_layers            = config.get('num_layers', 1)
    num_nodes             = config.get('num_nodes', 32)
    out_dir               = config.get('out_dir', './output/')
    device                = config.get('device', 'cpu')
    learning_rate         = config.get('learning_rate', 0.0001)
    plot_cvs              = config.get('plot_cvs', None)
    font_path             = config.get('font_path', None)
    reuse_existing_models = bool(config.get('reuse_existing_models', False))

    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(device)

    # Create path for paths

    path_dir = os.path.join(out_dir)
    if not os.path.exists(path_dir):
        os.makedirs(path_dir)



    ##### End Inputs #####

    if traj is None:
        traj = _load_trajectories(traj_fn_pattern)

    traj = _override_restraint_strength(traj, restraint_k)
    cvs = _get_cvs(cvs, traj)
    seeds, ensemble_mode = _resolve_training_seeds(config)
    manifest_rows = []

    for seed in seeds:
        prefix_stem = _training_output_prefix(
            label, extra_label, patience, seed if ensemble_mode else None
        )
        best_model_path = os.path.join(out_dir, f'{prefix_stem}_best_model.pt')
        cpu_model_path = os.path.join(out_dir, f'{prefix_stem}_cpu_best_model.pt')
        if reuse_existing_models and os.path.isfile(best_model_path) and os.path.isfile(cpu_model_path):
            # Reuse only explicitly requested members with both serialized outputs.
            torch.jit.load(cpu_model_path, map_location='cpu')
            print(f'Reusing ensemble member seed {seed}: {cpu_model_path}')
            manifest_rows.append({
                "seed": seed,
                "model_fn": os.path.abspath(best_model_path),
                "cpu_model_fn": os.path.abspath(cpu_model_path),
                "label": label,
                "patience": patience,
            })
            continue
        _set_training_seed(seed)
        _, train_data, val_data = preprocess_traj(
            data=traj.copy(),
            val_ratio=val_ratio,
            time_shift=time_shift,
        )

        train_set = CommittorDataset(data=train_data, variables=cvs, device=device)
        val_set = CommittorDataset(data=val_data, variables=cvs, device=device)

        model_name = os.path.join(out_dir, prefix_stem)

        model_to_train = Encoder(num_input_features=len(cvs))
        model_to_train.build(
            [num_nodes for i in range(num_layers)] + [1],
            [nn.ELU() for i in range(num_layers)] + [nn.Identity()],
        )  # it currently automatically adds a Sigmoid layer
        model_to_train.to(device)
        train_model(
            model_to_train=model_to_train, output_prefix=model_name,
            train_set=train_set, val_set=val_set,
            loss_function=loss_vcns_soft_endpoints, epochs=epochs,
            patience=patience, batch_size_factor=batch_size_factor,
            learning_rate=learning_rate, dataloader=MyDataLoader)

        # train_model returns the trained module on the selected device. Release
        # it before loading the serialized best model so ensemble members are
        # never resident together on the GPU.
        del model_to_train, train_set, val_set, train_data, val_data
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        best_model = torch.jit.load(best_model_path, map_location=device)

        if plot_cvs is not None:
            qvalues = calc_committors_sig(best_model, traj[cvs].to_numpy(), device)
            plot_label = _training_plot_label(label, extra_label, seed) if ensemble_mode else label
            plot_model(
                traj, qvalues, plot_cvs, cvs, device, out_dir, plot_label,
                font_path=font_path, layout_config=config,
            )

        # Save a copy on CPU to be used in a notebook, then release this member
        # before training/loading the next ensemble member.
        best_model.to("cpu").save(cpu_model_path)
        if ensemble_mode:
            manifest_rows.append({
                "seed": seed,
                "model_fn": os.path.abspath(best_model_path),
                "cpu_model_fn": os.path.abspath(cpu_model_path),
                "label": label,
                "patience": patience,
            })
        del best_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if ensemble_mode:
        manifest_stem = _training_output_prefix(label, extra_label, patience)
        manifest_path = os.path.join(out_dir, f"{manifest_stem}_ensemble_manifest.csv")
        with open(manifest_path, "w", newline="") as manifest_file:
            writer = csv.DictWriter(
                manifest_file,
                fieldnames=["seed", "model_fn", "cpu_model_fn", "label", "patience"],
            )
            writer.writeheader()
            writer.writerows(manifest_rows)

    return

def plot_vcn(config):

    # Extracting values from the YAML configuration

    label                 = config.get('label', 'default_label')
    extra_label           = config.get('extra_label', None)

    traj_fn_pattern              = config.get('traj_fn_pattern', None)

    cvs                   = config.get('cvs', None)                 

    out_dir               = config.get('out_dir', './output/')
    device                = config.get('device', 'cpu')
    learning_rate         = config.get('learning_rate', 0.0001)
    plot_cvs              = config.get('plot_cvs', None)
    font_path             = config.get('font_path', None)
    model_fn              = config.get('model_fn', None)

    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(device)

    # Create path for paths

    path_dir = os.path.join(out_dir)
    if not os.path.exists(path_dir):
        os.makedirs(path_dir)


    model = torch.jit.load(model_fn, map_location=device).to(torch.float)
    model.eval()

    ##### End Inputs #####

    traj = _load_trajectories(traj_fn_pattern)

    cvs = _get_cvs(cvs, traj)

    qvalues = calc_committors_sig(model, traj[cvs].to_numpy(), device)
    plot_model(traj, qvalues, plot_cvs, cvs, device, out_dir, label, font_path=font_path, layout_config=config)
    if config.get("debug", False) == "logit":
        states = calc_committors_id(model, traj[cvs].to_numpy(), device)
        print(np.unique(states, return_counts=True))
        states[states == -1] = 0.5

        print(np.unique(states, return_counts=True))
        plot_model(traj, states, plot_cvs, cvs, device, out_dir, f"{label}_debug", font_path=font_path, layout_config=config)
    elif config.get("debug", False):
        states = traj["label"].values.copy().astype(float)
        print(np.unique(states, return_counts=True))
        states[states == -1] = 0.5

        print(np.unique(states, return_counts=True))
        plot_model(traj, states, plot_cvs, cvs, device, out_dir, f"{label}_debug", font_path=font_path, layout_config=config)
    return

if __name__ == "__main__":
    import yaml
    import time

    start = time.time()
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f) or {}
    train_vcn(config)
    end = time.time()
    print(end - start)
