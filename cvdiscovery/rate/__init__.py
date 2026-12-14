"""Rate calculation and plotting helpers."""

from importlib import import_module

from cvdiscovery.rate.utils import base_name, get_device, load_data, sci_latex

__all__ = [
    "base_name",
    "calc_rate",
    "calc_projected_rate",
    "calc_time_corr",
    "get_device",
    "load_data",
    "plot_rate_curves",
    "plot_separatrix",
    "calc_separatrix_normal",
    "analyze_normal_search",
    "sci_latex",
    "trend_filter_curve",
]

_EXPORTS = {
    "calc_rate": ("cvdiscovery.rate.rate", "calc_rate"),
    "calc_projected_rate": ("cvdiscovery.rate.projected", "calc_projected_rate"),
    "calc_time_corr": ("cvdiscovery.rate.rate", "calc_time_corr"),
    "plot_rate_curves": ("cvdiscovery.rate.curves", "plot"),
    "plot_separatrix": ("cvdiscovery.rate.separatrix", "plot"),
    "calc_separatrix_normal": ("cvdiscovery.rate.separatrix_normal", "calc_separatrix_normal"),
    "analyze_normal_search": ("cvdiscovery.rate.separatrix_normal_search", "analyze_normal_search"),
    "trend_filter_curve": ("cvdiscovery.rate.trend_filter", "trend_filter_curve"),
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attr_name = _EXPORTS[name]
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value
