#!/usr/bin/env bash
# Run ComPilot on 5 PolyBench MEDIUM kernels (2mm, heat3d, symm, syr2k, trisolv).
# Model and other settings come from config.yaml.
#
# Usage: ./run_medium5.sh [experiment_name] [extra compilot.py args...]
#   ./run_medium5.sh              -> new experiment "medium5_<branch>_<commit>_<id>"
#                                    (id = 1, 2, ... : the next one not yet in results/)
#   ./run_medium5.sh -i 2         -> same, with extra args passed through to compilot.py
#   ./run_medium5.sh my_run       -> experiment "my_run"
# The run is detached into tmux (see below) so it survives SSH disconnects.
# Every run without a name gets a fresh results folder, so nothing is skipped or reused
# from earlier runs. To resume an interrupted run, pass its experiment name explicitly
# (the part before "_<model>_T..."), e.g. ./run_medium5.sh medium5_main_a5b8f2a_1
set -euo pipefail
cd "$(dirname "$0")"

RESULTS_DIR="./results"   # keep in sync with base_results_dir in config.yaml

if [ $# -gt 0 ] && [[ "$1" != -* ]]; then
    NAME="$1"
    shift
else
    BRANCH="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo nogit)"
    BRANCH="${BRANCH//\//-}"   # e.g. feature/x -> feature-x
    COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo nocommit)"
    PREFIX="medium5_${BRANCH}_${COMMIT}"
    ID=1
    while compgen -G "$RESULTS_DIR/${PREFIX}_${ID}_*" > /dev/null; do
        ID=$((ID + 1))
    done
    NAME="${PREFIX}_${ID}"
fi
echo "Experiment name: $NAME"

# Survive SSH disconnects: unless we're already the detached copy (or DETACH=0),
# relaunch this script inside a detached tmux session (nohup+setsid if tmux is
# missing), logging everything to logs/<name>.log. Use DETACH=0 to run in the
# foreground, e.g. for a quick smoke test.
if [ -z "${COMPILOT_DETACHED:-}" ] && [ "${DETACH:-1}" != 0 ]; then
    mkdir -p logs
    LOG="logs/$NAME.log"
    SESSION="${NAME//[.:]/_}"   # tmux session names can't contain . or :
    CMD="$(printf '%q ' env COMPILOT_DETACHED=1 PYTHONUNBUFFERED=1 "./$(basename "$0")" "$NAME" "$@")"
    if command -v tmux > /dev/null; then
        if tmux has-session -t "=$SESSION" 2> /dev/null; then
            echo "tmux session '$SESSION' already exists; is this experiment already running?" >&2
            echo "Attach with: tmux attach -t $SESSION" >&2
            exit 1
        fi
        tmux new-session -d -s "$SESSION" -c "$PWD" "$CMD 2>&1 | tee -a $(printf '%q' "$LOG")"
        echo "Running in tmux session '$SESSION', logging to $LOG"
        echo "  watch:  tail -f $LOG"
        echo "  attach: tmux attach -t $SESSION   (detach again with Ctrl-b d)"
    else
        COMPILOT_DETACHED=1 PYTHONUNBUFFERED=1 nohup setsid "./$(basename "$0")" "$NAME" "$@" \
            >> "$LOG" 2>&1 < /dev/null &
        echo "tmux not found; running in background with nohup (pid $!), logging to $LOG"
        echo "  watch:  tail -f $LOG"
    fi
    exit 0
fi

PYTHON=python
[ -x .venv/bin/python ] && PYTHON=.venv/bin/python

export BENCHMARKS_DIR="./benchmarks/polybench_medium5/"
exec "$PYTHON" src/compilot.py --experiment-name "$NAME" "$@"
