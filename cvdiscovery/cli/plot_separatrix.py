"""CLI wrapper for projected-separatrix distribution plotting."""

from __future__ import annotations

import sys

from cvdiscovery.rate.separatrix import CONFIG, build_parser, load_external_config, main, plot

__all__ = [
    "CONFIG",
    "build_parser",
    "load_external_config",
    "main",
    "plot",
]


if __name__ == "__main__":
    sys.exit(main())
