"""Command dispatch for the CVdiscovery workflow."""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from importlib import import_module
from pathlib import Path
from typing import Any

import yaml

Command = Callable[[dict[str, Any]], Any]

COMMAND_LOADERS: dict[str, tuple[str, str]] = {
    "process_data": ("cvdiscovery.inputs.data", "process_data"),
    "correlation": ("cvdiscovery.inputs.correlation", "correlation"),
    "train_vcn": ("cvdiscovery.vcn.run", "train_vcn"),
    "plot_vcn": ("cvdiscovery.vcn.run", "plot_vcn"),
    "sensitivity": ("cvdiscovery.vcn.sensitivity", "sensitivity_analysis"),
    "rate": ("cvdiscovery.rate.rate", "calc_rate"),
    "separatrix_normal": ("cvdiscovery.rate.separatrix_normal", "calc_separatrix_normal"),
}


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a workflow YAML config."""
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def get_command_map() -> dict[str, Command]:
    """Import and return the callable backing each workflow command."""
    commands = {}
    for command, (module_name, attr_name) in COMMAND_LOADERS.items():
        commands[command] = getattr(import_module(module_name), attr_name)
    return commands


def get_command(choice: str) -> Command:
    """Import and return the callable backing one workflow command."""
    module_name, attr_name = COMMAND_LOADERS[choice]
    return getattr(import_module(module_name), attr_name)


def valid_commands() -> tuple[str, ...]:
    return tuple(COMMAND_LOADERS)


def usage(program: str = "script.py") -> str:
    return f"Usage: python {program} [{'|'.join(valid_commands())}] <config.yaml>"


def run_command(choice: str, config_path: str | Path) -> Any:
    """Run one configured workflow command."""
    config = load_yaml_config(config_path)
    params = config.get(choice)

    if params is None:
        print(f"Error: No configuration found in YAML for key: '{choice}'")
        return None

    return get_command(choice)(params)


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    if len(argv) < 2 or argv[0] not in COMMAND_LOADERS:
        print(usage(Path(sys.argv[0]).name))
        return 0

    choice, config_path = argv[0], argv[1]
    try:
        run_command(choice, config_path)
    except FileNotFoundError:
        print("Error: config.yaml not found.")
        return 0

    return 0
