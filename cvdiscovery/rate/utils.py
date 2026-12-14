def base_name(feature: str) -> str:
    """
    Remove _sin/_cos suffix if present
    """
    if feature.endswith("_sin") or feature.endswith("_cos"):
        return feature.rsplit("_", 1)[0]
    return feature

def sci_latex(num, precision=3):
    """Write the number in scientific notation with LaTeX formatting."""
    sci = f"{num:.{precision}e}"
    mantissa, exp = sci.split("e")
    exp = int(exp)  # remove leading zeros

    return rf"{mantissa} \times 10^{{{exp}}}"

def get_device(config):
    """Return the configured device, falling back to CPU without CUDA."""
    import torch

    requested = config.get("device")
    if requested is None:
        requested = f"cuda:{config.get('cuda_device', 0)}"

    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return device

def load_data(cvs, traj, stride, n_frames):
    """Handle trajectory loading and CV filtering."""
    traj = traj.iloc[:n_frames:stride]
        
    positions = traj[cvs].to_numpy()
    states = traj["label"].to_numpy().flatten()
    weight_col = "weight" if "weight" in traj.columns else "weights"
    weights = traj[weight_col].to_numpy().flatten()
    
    return positions, states, weights
