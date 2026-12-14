"""CLI wrapper for per-cluster input/config generation."""

from __future__ import annotations

import sys

from cvdiscovery.inputs.generate import (
    _build_cluster_config,
    _extract_clusters,
    _load_clusters,
    _load_features,
    _model_filename,
    _subtract_clusters,
    _write_csv,
    generate_configs,
    main,
)

__all__ = [
    "_build_cluster_config",
    "_extract_clusters",
    "_load_clusters",
    "_load_features",
    "_model_filename",
    "_subtract_clusters",
    "_write_csv",
    "generate_configs",
    "main",
]

if __name__ == "__main__":
    sys.exit(main())
