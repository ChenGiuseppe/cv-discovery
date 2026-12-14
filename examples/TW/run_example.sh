#!/usr/bin/env bash
# Run the triple-well example end to end. Outputs go to examples/TW/output/.
# Set PYTHON to choose the interpreter, e.g. PYTHON=/path/to/env/bin/python.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${repo_root}"
PYTHON=${PYTHON:-python}

"$PYTHON" -m cvdiscovery.cli.cv_discovery train_vcn examples/TW/01_train_vcn.yaml
"$PYTHON" -m cvdiscovery.cli.cv_discovery rate examples/TW/02_rates.yaml
"$PYTHON" -m cvdiscovery.cli.run_iterative examples/TW/02_rates.yaml --only projected_rate
"$PYTHON" -m cvdiscovery.cli.plot_rates --config examples/TW/03_plot_rates.yaml
