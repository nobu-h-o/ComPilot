#!/usr/bin/env bash
# Full PolyBench MEDIUM comparison: 4 ComPilot variants x 5 repetitions x 30 kernels
# (600 kernel optimizations; set REPS to change the repetitions), all run one after
# another so timings never overlap.
#
#   vanilla            : original transformations, plain illegality feedback
#   distexp            : + Distribute / Expand  (extended_transformations: true)
#   feedback           : + detailed illegality feedback (detailed_illegality: true)
#   distexp_feedback   : both
#
# Every variant runs the same commit (CODE_REF, default HEAD) and differs only in
# those two config flags. The order is interleaved (rep 1 of each variant, then
# rep 2, ...), so machine-load drift hits every variant alike and an early stop
# still leaves balanced data.
#
# Usage: ./run_full_run.sh [run_folder_name]
#   Environment: CODE_REF (code to run, default HEAD), REPS (default 5),
#   VARIANTS (space-separated subset, default all four, e.g. "vanilla distexp"),
#   BENCH_DIR (kernel folder, default benchmarks/polybench/MEDIUM/; e.g.
#   benchmarks/polybench_medium5/ for a quick 5-kernel comparison)
#   ./run_full_run.sh                       -> new folder results/full_run_<date>_<time>/
#   ./run_full_run.sh full_run_20261212_2000 -> resume that run (finished kernels are skipped,
#                                              an interrupted kernel resumes from its checkpoint);
#                                              REPS, VARIANTS and BENCH_DIR are remembered, and
#                                              REPS / VARIANTS can be overridden, e.g. to add reps
# Model and other settings come from the code's config.yaml; only the paths, cache
# folder, extended_transformations and detailed_illegality are overridden.
#
# Layout of results/<run_folder>/:
#   <variant>_rep<N>_<model>_T1_TP1_L30_wT/results_<variant>_rep<N>_....json   per-run results
#   code/                      git worktree of the code all variants run (+ their lookup caches)
#   configs/<variant>.yaml     the exact config used
#   settings.sh                REPS, VARIANTS and BENCH_DIR, read back when resuming
#   manifest.txt               commit, machine, start time
#   run.log                    full console output
set -euo pipefail
cd "$(dirname "$0")"
REPO="$PWD"

CODE_REF="${CODE_REF:-HEAD}"
# Branch name for the manifest (CODE_REF is pinned to a commit before detaching).
CODE_LABEL="${CODE_LABEL:-$( [ "$CODE_REF" = HEAD ] && git rev-parse --abbrev-ref HEAD || echo "$CODE_REF")}"

RUN_NAME="${1:-full_run_$(date +%Y%m%d_%H%M)}"
RUN_DIR="$REPO/results/$RUN_NAME"

# Resuming: settings not given in the environment come from the run itself.
SETTINGS="$RUN_DIR/settings.sh"
SAVED_REPS="" SAVED_VARIANTS="" SAVED_BENCH_DIR=""
# shellcheck disable=SC1090
[ -f "$SETTINGS" ] && . "$SETTINGS"
REPS="${REPS:-${SAVED_REPS:-5}}"
VARIANTS="${VARIANTS:-$SAVED_VARIANTS}"
BENCH_DIR="$(realpath "${BENCH_DIR:-${SAVED_BENCH_DIR:-benchmarks/polybench/MEDIUM/}}")/"
if [ -n "$SAVED_BENCH_DIR" ] && [ "$BENCH_DIR" != "$SAVED_BENCH_DIR" ]; then
    echo "$RUN_NAME was started with BENCH_DIR=$SAVED_BENCH_DIR; use a new run folder for other kernels." >&2
    exit 1
fi
ALL_VARIANTS="vanilla distexp feedback distexp_feedback"
read -r -a VARIANTS <<< "${VARIANTS:-$ALL_VARIANTS}"
for v in "${VARIANTS[@]}"; do
    case " $ALL_VARIANTS " in *" $v "*) ;; *) echo "Unknown variant '$v' (known: $ALL_VARIANTS)" >&2; exit 1 ;; esac
done

if [ -d "$RUN_DIR/code/distexp" ] || [ -d "$RUN_DIR/code/vanilla" ]; then
    echo "$RUN_DIR was started by the older 3-variant script (vanilla branch + distexp code)." >&2
    echo "Resume it with that script: git show fcfd6db:run_full_run.sh > /tmp/run_full_run_v3.sh" >&2
    exit 1
fi

# Detach into tmux (like run_medium30.sh) so the long run survives SSH disconnects.
if [ -z "${COMPILOT_DETACHED:-}" ] && [ "${DETACH:-1}" != 0 ]; then
    mkdir -p "$RUN_DIR"
    LOG="$RUN_DIR/run.log"
    SESSION="${RUN_NAME//[.:]/_}"
    CMD="$(printf '%q ' env COMPILOT_DETACHED=1 PYTHONUNBUFFERED=1 \
        CODE_REF="$(git rev-parse "$CODE_REF")" CODE_LABEL="$CODE_LABEL" REPS="$REPS" VARIANTS="${VARIANTS[*]}" \
        BENCH_DIR="$BENCH_DIR" "./$(basename "$0")" "$RUN_NAME")"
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

# Saved here, in the process that does the run, so a resume needs only the folder name.
printf 'SAVED_REPS=%q\nSAVED_VARIANTS=%q\nSAVED_BENCH_DIR=%q\n' \
    "$REPS" "${VARIANTS[*]}" "$BENCH_DIR" > "$SETTINGS"

CODE_DIR="$RUN_DIR/code"

# One worktree, pinned to the commit at the run's start, so later commits never
# change a run halfway (or on resume).
if [ ! -f "$CODE_DIR/src/compilot.py" ]; then
    rmdir "$CODE_DIR" 2> /dev/null || true
    git -C "$REPO" worktree add -q --detach "$CODE_DIR" "$(git -C "$REPO" rev-parse "$CODE_REF")" > /dev/null
fi
# .env holds the API key; compilot.py loads it from its own checkout.
[ -e "$REPO/.env" ] && ln -sf "$REPO/.env" "$CODE_DIR/.env"
if ! grep -q extended_transformations "$CODE_DIR/src/compilot.py"; then
    echo "$CODE_REF has no extended_transformations setting, so the variants cannot differ." >&2
    exit 1
fi

# Per-variant config: the code's config.yaml with absolute paths, the chosen
# kernels, results in this run folder, the variant's two flags, and a fresh lookup
# cache per variant (old caches hold timings from other machines, and plain vs
# detailed feedback text must never be served to the other variant).
for v in "${VARIANTS[@]}"; do
    cfg="$RUN_DIR/configs/$v.yaml"
    [ -f "$cfg" ] && continue
    "$PYTHON" - "$CODE_DIR/config.yaml" "$cfg" "$v" "$REPO" "$RUN_DIR" "$BENCH_DIR" <<'EOF'
import sys, yaml
src, dst, variant, repo, run_dir, bench_dir = sys.argv[1:]
cfg = yaml.safe_load(open(src))
cfg.pop("search_mode", None)
cfg["benchmarks_dir"] = bench_dir
cfg["tiralib_dir"] = f"{repo}/TiraLib/"
cfg["base_results_dir"] = run_dir
cfg["lookup_dir_suffix"] = variant          # -> code/lookup_dir_<variant>/
cfg["use_response_lookup"] = True
cfg["extended_transformations"] = variant.startswith("distexp")
cfg["detailed_illegality"] = variant.endswith("feedback")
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
        echo "Code:     $CODE_LABEL @ $(git -C "$CODE_DIR" rev-parse --short HEAD)"
        for dep in TiraLib TiraLibCPP tiramisu; do
            [ -d "$REPO/$dep/.git" ] && echo "$dep:  $(git -C "$REPO/$dep" rev-parse --abbrev-ref HEAD) @ $(git -C "$REPO/$dep" rev-parse --short HEAD)"
        done
        echo "Variants (extended_transformations / detailed_illegality):"
        for v in "${VARIANTS[@]}"; do
            ext=false; fb=false
            [[ $v == distexp* ]] && ext=true
            [[ $v == *feedback ]] && fb=true
            printf '  %-18s %s / %s\n' "$v" "$ext" "$fb"
        done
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
        ( cd "$CODE_DIR" && \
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
