"""Input preparation and feature-selection helpers."""

from importlib import import_module

from cvdiscovery.inputs.utils import EXCLUDED_COLS, get_cvs, load_config

__all__ = [
    "EXCLUDED_COLS",
    "align_colvars_to_trajectory",
    "compute_rmsd_to_references",
    "compute_weights",
    "correlation",
    "determine_AB_functor",
    "generate_configs",
    "get_cvs",
    "load_config",
    "process_data",
    "read_colvars_traj",
]

_EXPORTS = {
    "align_colvars_to_trajectory": (
        "cvdiscovery.inputs.data",
        "align_colvars_to_trajectory",
    ),
    "compute_rmsd_to_references": ("cvdiscovery.inputs.data", "compute_rmsd_to_references"),
    "compute_weights": ("cvdiscovery.inputs.data", "compute_weights"),
    "correlation": ("cvdiscovery.inputs.correlation", "correlation"),
    "determine_AB_functor": ("cvdiscovery.inputs.label", "determine_AB_functor"),
    "generate_configs": ("cvdiscovery.inputs.generate", "generate_configs"),
    "process_data": ("cvdiscovery.inputs.data", "process_data"),
    "read_colvars_traj": ("cvdiscovery.inputs.data", "read_colvars_traj"),
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attr_name = _EXPORTS[name]
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value
