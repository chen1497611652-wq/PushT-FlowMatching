#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python -B -m scripts.analyze
python -B -m scripts.plot_results
python -B -m scripts.smoke "$@"
