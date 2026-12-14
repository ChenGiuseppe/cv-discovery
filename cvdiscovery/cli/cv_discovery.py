"""CLI wrapper for the CVdiscovery workflow dispatcher."""

from __future__ import annotations

import sys
import time
from collections.abc import Sequence

from cvdiscovery.workflow import main as workflow_main, run_command

__all__ = ["main", "run_command"]


def main(argv: Sequence[str] | None = None) -> int:
    return workflow_main(argv)


if __name__ == "__main__":
    start = time.time()
    exit_code = main()
    print(time.time() - start)
    sys.exit(exit_code)
