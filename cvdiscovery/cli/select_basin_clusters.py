"""CLI wrapper for basin-separating converged CV selection."""

from __future__ import annotations

import sys

from cvdiscovery.rate.basin_selection import (
    CONFIG,
    build_parser,
    evaluate_distinction,
    load_config,
    main,
    run,
    save_outputs,
    select_basin_clusters,
)

__all__ = [
    "CONFIG",
    "build_parser",
    "evaluate_distinction",
    "load_config",
    "main",
    "run",
    "save_outputs",
    "select_basin_clusters",
]


if __name__ == "__main__":
    sys.exit(main())
