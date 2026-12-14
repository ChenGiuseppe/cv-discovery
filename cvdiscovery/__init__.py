"""Reusable public API for CVdiscovery.

The package keeps imports lazy so lightweight helpers can be imported without
requiring optional scientific dependencies until a workflow is actually used.
"""

from importlib import import_module

__all__ = [
    "calc_rate",
    "correlation",
    "load_config",
    "plot_vcn",
    "process_data",
    "sensitivity_analysis",
    "train_vcn",
]

_EXPORTS = {
    "calc_rate": ("cvdiscovery.rate.rate", "calc_rate"),
    "correlation": ("cvdiscovery.inputs.correlation", "correlation"),
    "load_config": ("cvdiscovery.inputs.utils", "load_config"),
    "plot_vcn": ("cvdiscovery.vcn.run", "plot_vcn"),
    "process_data": ("cvdiscovery.inputs.data", "process_data"),
    "sensitivity_analysis": ("cvdiscovery.vcn.sensitivity", "sensitivity_analysis"),
    "train_vcn": ("cvdiscovery.vcn.run", "train_vcn"),
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attr_name = _EXPORTS[name]
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value
