"""CLI wrapper for aggregate projected-committor correlation plotting."""

from __future__ import annotations

import sys

from cvdiscovery.rate.projected_correlation import (
    CONFIG,
    build_parser,
    load_external_config,
    main,
    plot,
)

__all__ = ["CONFIG", "build_parser", "load_external_config", "main", "plot"]


if __name__ == "__main__":
    sys.exit(main())
