#!/usr/bin/env bash
# Run ComPilot on all 30 PolyBench MEDIUM kernels.
# Model and other settings come from config.yaml.
#
# Usage: ./run_medium30.sh [experiment_name] [extra compilot.py args...]
#   e.g. ./run_medium30.sh                  -> experiment "medium30_test"
#        ./run_medium30.sh my_run -i 2      -> experiment "my_run", run id 2
# Re-running with the same experiment name resumes it (finished benchmarks are skipped).
set -euo pipefail
cd "$(dirname "$0")"

NAME="${1:-medium30_test}"
[ $# -gt 0 ] && shift

PYTHON=python
[ -x .venv/bin/python ] && PYTHON=.venv/bin/python

export BENCHMARKS_DIR="./benchmarks/polybench/MEDIUM/"
exec "$PYTHON" src/compilot.py --experiment-name "$NAME" "$@"
