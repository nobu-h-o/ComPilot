#!/usr/bin/env bash
# Run ComPilot on 5 PolyBench MEDIUM kernels (2mm, heat3d, symm, syr2k, trisolv).
# Model and other settings come from config.yaml.
#
# Usage: ./run_medium5.sh [experiment_name] [extra compilot.py args...]
#   e.g. ./run_medium5.sh                  -> experiment "medium5_test"
#        ./run_medium5.sh my_run -i 2      -> experiment "my_run", run id 2
# Re-running with the same experiment name resumes it (finished benchmarks are skipped).
set -euo pipefail
cd "$(dirname "$0")"

NAME="${1:-medium5_test}"
[ $# -gt 0 ] && shift

PYTHON=python
[ -x .venv/bin/python ] && PYTHON=.venv/bin/python

export BENCHMARKS_DIR="./benchmarks/polybench_medium5/"
exec "$PYTHON" src/compilot.py --experiment-name "$NAME" "$@"
