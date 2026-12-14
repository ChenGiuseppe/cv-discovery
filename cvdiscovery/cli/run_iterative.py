"""CLI wrapper for iterative train_vcn/rate runs."""

from __future__ import annotations

import sys

from cvdiscovery.iterative import (
    _collect_yaml_paths,
    _load_params,
    _run_generated_iterative,
    collect_yaml_paths,
    load_params,
    main,
    run_generated_iterative,
    run_iterative,
)

__all__ = [
    "_collect_yaml_paths",
    "_load_params",
    "_run_generated_iterative",
    "collect_yaml_paths",
    "load_params",
    "main",
    "run_generated_iterative",
    "run_iterative",
]

if __name__ == "__main__":
    sys.exit(main())
