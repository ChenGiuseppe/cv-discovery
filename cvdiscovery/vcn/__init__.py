"""Variational committor network helpers."""

from importlib import import_module

__all__ = [
    "calc_committors_id",
    "calc_committors_sig",
    "plot_vcn",
    "sensitivity_analysis",
    "train_vcn",
]

_EXPORTS = {
    "calc_committors_id": ("cvdiscovery.vcn.run", "calc_committors_id"),
    "calc_committors_sig": ("cvdiscovery.vcn.run", "calc_committors_sig"),
    "plot_vcn": ("cvdiscovery.vcn.run", "plot_vcn"),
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
