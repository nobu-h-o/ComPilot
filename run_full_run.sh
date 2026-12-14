#!/usr/bin/env bash
# Full PolyBench MEDIUM comparison: 3 ComPilot variants x 3 repetitions x 30 kernels
# (270 kernel optimizations), all run one after another so timings never overlap.
#
#   vanilla                         : the `vanilla` branch (no Distribute / Expand)
#   distexp_detailedfeedback-off    : ComPilot + Distribute + Expand, plain illegality feedback
#   distexp_detailedfeedback-on     : same code, detailed_illegality: true
#
# Both distexp variants run the same commit (DISTEXP_REF, default main, which has the
# detailed-feedback code) and differ only in the detailed_illegality flag; with the
# flag off it is plain ComPilot + dist + exp. The order is interleaved (rep 1 of each variant,
# then rep 2, ...), so machine-load drift hits every variant alike and an early stop
# still leaves balanced data.
#
# Usage: ./run_full_run.sh [run_folder_name]
#   Environment: VANILLA_REF / DISTEXP_REF (code of each variant), REPS (default 3),
#   BENCH_DIR (kernel folder, default benchmarks/polybench/MEDIUM/; e.g.
#   benchmarks/polybench_medium5/ for a quick 5-kernel comparison)
#   ./run_full_run.sh                       -> new folder results/full_run_<date>_<time>/
#   ./run_full_run.sh full_run_20261212_2000 -> resume that run (finished kernels are skipped,
#                                              an interrupted kernel resumes from its checkpoint)
# Model and other settings come from each variant's own config.yaml; only the paths,
# cache folder and detailed_illegality are overridden.
#
# Layout of results/<run_folder>/:
#   <variant>_rep<N>_<model>_T1_TP1_L30_wT/results_<variant>_rep<N>_....json   per-run results
#   code/<variant>/            git worktree of the code each variant runs (+ its lookup cache)
#   configs/<variant>.yaml     the exact config used
#   manifest.txt               commits, machine, start time
#   run.log                    full console output
set -euo pipefail
cd "$(dirname "$0")"
REPO="$PWD"

VANILLA_REF="${VANILLA_REF:-vanilla}"
DISTEXP_REF="${DISTEXP_REF:-main}"
REPS="${REPS:-3}"
BENCH_DIR="$(realpath "${BENCH_DIR:-benchmarks/polybench/MEDIUM/}")/"
VARIANTS=(vanilla distexp_detailedfeedback-off distexp_detailedfeedback-on)

RUN_NAME="${1:-full_run_$(date +%Y%m%d_%H%M)}"
RUN_DIR="$REPO/results/$RUN_NAME"

# Detach into tmux (like run_medium30.sh) so the ~1.5-day run survives SSH disconnects.
if [ -z "${COMPILOT_DETACHED:-}" ] && [ "${DETACH:-1}" != 0 ]; then
    mkdir -p "$RUN_DIR"
    LOG="$RUN_DIR/run.log"
    SESSION="${RUN_NAME//[.:]/_}"
    CMD="$(printf '%q ' env COMPILOT_DETACHED=1 PYTHONUNBUFFERED=1 VANILLA_REF="$VANILLA_REF" \
        DISTEXP_REF="$DISTEXP_REF" REPS="$REPS" BENCH_DIR="$BENCH_DIR" "./$(basename "$0")" "$RUN_NAME")"
    if tmux has-session -t "=$SESSION" 2> /dev/null; then
        echo "tmux session '$SESSION' already exists; is this run already going?" >&2
        echo "Attach with: tmux attach -t $SESSION" >&2
        exit 1
    fi
    tmux new-session -d -s "$SESSION" -c "$REPO" "$CMD 2>&1 | tee -a $(printf '%q' "$LOG")"
    echo "Full run '$RUN_NAME' started in tmux session '$SESSION'"
    echo "  results: $RUN_DIR"
    echo "  watch:   tail -f $LOG"
    echo "  attach:  tmux attach -t $SESSION   (detach again with Ctrl-b d)"
    exit 0
fi

PYTHON="$REPO/.venv/bin/python"
[ -x "$PYTHON" ] || PYTHON=python
mkdir -p "$RUN_DIR/code" "$RUN_DIR/configs"

ref_of() { case "$1" in vanilla) echo "$VANILLA_REF" ;; *) echo "$DISTEXP_REF" ;; esac; }
code_dir_of() { case "$1" in vanilla) echo "$RUN_DIR/code/vanilla" ;; *) echo "$RUN_DIR/code/distexp" ;; esac; }

# One worktree per code version, pinned to the commit at the run's start, so later
# commits on these branches never change a run halfway (or on resume).
setup_worktree() {
    local dir="$1" ref="$2"
    if [ ! -d "$dir" ]; then
        git -C "$REPO" worktree add -q --detach "$dir" "$(git -C "$REPO" rev-parse "$ref")" > /dev/null
    fi
    # .env holds the API key; compilot.py loads it from its own checkout.
    [ -e "$REPO/.env" ] && ln -sf "$REPO/.env" "$dir/.env"
}
setup_worktree "$RUN_DIR/code/vanilla" "$VANILLA_REF"
setup_worktree "$RUN_DIR/code/distexp" "$DISTEXP_REF"

# Per-variant config: the variant's own config.yaml with absolute paths, the full
# 30-kernel MEDIUM suite, results in this run folder, and a fresh lookup cache per
# variant (old caches hold timings from other machines, and plain vs detailed
# feedback text must never be served to the other variant).
for v in "${VARIANTS[@]}"; do
    cfg="$RUN_DIR/configs/$v.yaml"
    [ -f "$cfg" ] && continue
    "$PYTHON" - "$(code_dir_of "$v")/config.yaml" "$cfg" "$v" "$REPO" "$RUN_DIR" "$BENCH_DIR" <<'EOF'
import sys, yaml
src, dst, variant, repo, run_dir, bench_dir = sys.argv[1:]
cfg = yaml.safe_load(open(src))
cfg.pop("search_mode", None)
cfg["benchmarks_dir"] = bench_dir
cfg["tiralib_dir"] = f"{repo}/TiraLib/"
cfg["base_results_dir"] = run_dir
cfg["lookup_dir_suffix"] = variant          # -> code/<version>/lookup_dir_<variant>/
cfg["use_response_lookup"] = True
if variant != "vanilla":
    cfg["detailed_illegality"] = variant.endswith("-on")
yaml.safe_dump(cfg, open(dst, "w"), sort_keys=False)
EOF
done

if [ ! -f "$RUN_DIR/manifest.txt" ]; then
    {
        echo "Full run: $RUN_NAME"
        echo "Started:  $(date '+%Y-%m-%d %H:%M:%S %Z')"
        echo "Host:     $(hostname)  ($(lscpu | sed -n 's/^Model name: *//p'), $(nproc) online CPUs)"
        echo "Reps:     $REPS"
        echo "Kernels:  $BENCH_DIR"
        echo "vanilla code:  $VANILLA_REF @ $(git -C "$RUN_DIR/code/vanilla" rev-parse --short HEAD)"
        echo "distexp code:  $DISTEXP_REF @ $(git -C "$RUN_DIR/code/distexp" rev-parse --short HEAD)"
        for dep in TiraLib TiraLibCPP tiramisu; do
            [ -d "$REPO/$dep/.git" ] && echo "$dep:  $(git -C "$REPO/$dep" rev-parse --abbrev-ref HEAD) @ $(git -C "$REPO/$dep" rev-parse --short HEAD)"
        done
        echo "Variants:"
        echo "  vanilla                       vanilla code"
        echo "  distexp_detailedfeedback-off  distexp code, detailed_illegality: false"
        echo "  distexp_detailedfeedback-on   distexp code, detailed_illegality: true"
    } > "$RUN_DIR/manifest.txt"
fi
cat "$RUN_DIR/manifest.txt"

# compilot.py records a kernel that fails before its first checkpoint (e.g. the very
# first LLM call gets a 402) as an error entry, and skips any recorded kernel on later
# runs. `failed_kernels clear` drops those entries so a resumed run retries them;
# `failed_kernels check` exits 3 if any failure came from the LLM API, so the run
# stops instead of racing through every remaining kernel with the same error.
failed_kernels() {
    local mode="$1" name="$2"
    "$PYTHON" - "$mode" "$name" "$RUN_DIR"/"${name}"_*/results_"${name}"_*.json <<'EOF'
import json, sys
mode, name, *files = sys.argv[1:]
api_failure = False
for path in files:
    try:
        data = json.load(open(path))
    except (OSError, ValueError):
        continue
    failed = {k: v for k, v in data.get("programs", {}).items()
              if isinstance(v, dict) and "traceback" in v}
    if mode == "clear" and failed:
        for k in failed:
            del data["programs"][k]
        json.dump(data, open(path, "w"), indent=4)
        print(f"{name}: retrying {len(failed)} kernel(s) that failed before: {', '.join(failed)}")
    elif mode == "check":
        for k, v in failed.items():
            if "openai" in v["traceback"]:
                api_failure = True
                print(f"[ERROR] {name}/{k}: LLM API failure: {v['error'][:300]}")
sys.exit(3 if api_failure else 0)
EOF
}

for rep in $(seq 1 "$REPS"); do
    for v in "${VARIANTS[@]}"; do
        name="${v}_rep${rep}"
        echo
        echo "===== $(date '+%Y-%m-%d %H:%M:%S')  $name ====="
        failed_kernels clear "$name"
        # A failed experiment should not abort the remaining ones; re-running this
        # script with the same folder name resumes whatever is unfinished.
        ( cd "$(code_dir_of "$v")" && \
          BENCHMARKS_DIR="$BENCH_DIR" \
          "$PYTHON" src/compilot.py --config "$RUN_DIR/configs/$v.yaml" --experiment-name "$name" ) \
          || echo "[WARN] $name exited with status $?; continuing"
        if ! failed_kernels check "$name"; then
            echo
            echo "===== $(date '+%Y-%m-%d %H:%M:%S')  stopped: the LLM API is failing ====="
            echo "Fix the cause (credits, key, quota), then resume with:"
            echo "  ./run_full_run.sh $RUN_NAME"
            exit 1
        fi
    done
done
echo
echo "===== $(date '+%Y-%m-%d %H:%M:%S')  full run finished ====="
