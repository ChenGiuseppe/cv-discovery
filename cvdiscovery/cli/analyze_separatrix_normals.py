"""CLI wrapper for aggregate separatrix-normal search analysis."""

from __future__ import annotations

from cvdiscovery.rate.separatrix_normal_search import analyze_normal_search, main

__all__ = ["analyze_normal_search", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
