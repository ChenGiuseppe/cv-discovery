"""CLI wrapper for rate curve plotting."""

from __future__ import annotations

import sys

from cvdiscovery.rate.curves import (
    CONFIG,
    calc_second_derivs,
    calc_slopes,
    load_external_config,
    main,
    make_label,
    plot,
    smooth_correlation,
    smooth_curve_and_slopes,
    smooth_curve_and_derivatives,
)

__all__ = [
    "CONFIG",
    "calc_second_derivs",
    "calc_slopes",
    "load_external_config",
    "main",
    "make_label",
    "plot",
    "smooth_correlation",
    "smooth_curve_and_slopes",
    "smooth_curve_and_derivatives",
]


if __name__ == "__main__":
    sys.exit(main())
