# Test environment and available transformations

## Test environment

- **Machine:** `wce31`
- **CPU:** one AMD EPYC 7443P, 24 cores, 1 thread per core, 1 NUMA node, up to 4.035 GHz, `performance` governor
- **Cache (total):** 768 KiB L1d, 12 MiB L2, 128 MiB L3 (4 instances)
- **Memory:** 503 GiB
- **System:** Ubuntu 24.04.4, kernel 6.8, GCC 13.3, LLVM 14
- **Compiler stack:** Tiramisu, lowered through Halide and LLVM, driven by TiraLib
- **Instruction set:** AVX and SSE4.1 only. AVX2 and FMA are disabled in Tiramisu's target.
- **Threading:** 24-thread pool by default, used only by parallel loops. `HL_NUM_THREADS` controls it; `OMP_NUM_THREADS` has no effect.
- **Benchmarks:** the 30 PolyBench MEDIUM kernels, double precision. Quick tests use five of them: 2mm, heat3d, symm, syr2k, trisolv
- **Timing:** minimum over 15 runs for the baseline, and over 3-10 runs per candidate, with a budget of 10x the baseline time
- **Output check:** each schedule that runs is also compared with the original program's output, and rejected if it differs (`verify_output`)
- **Search:** `gemini-3.8-flash`, thinking on, conversational mode, up to 50 responses per kernel, nudged to continue until 30 schedules are tried

These are the defaults in `config.yaml`, used by `run_full_run.sh`. Results from November 2026 (folders with `epyc` in the name) came from a different machine, a 64-core EPYC 7702P, so their timings are not comparable.

## Available transformations

Every schedule is also checked by Tiramisu for data-dependency legality.

| Transformation | Syntax | What it does | Main restrictions |
|---|---|---|---|
| **Fusion** | `compA.Fuse(compB, L1)` | Merges two computations' loops down to a level | Two different computations; level must exist in both; best placed first |
| **Distribution** (extended) | `comp.Distribute(L0)` | Splits a loop into one copy per element of its body: one per nested loop and one per computation block directly in it | The loop's body must have more than one element |
| **Array expansion** (extended) | `comp.Expand(L0)` | Gives each iteration of a loop its own copy of the temporary buffers the block writes, removing dependences caused only by reusing memory | Before any other transformation; the block must write a temporary buffer |
| **Interchange** | `comp.Interchange(L0, L1)` | Swaps two loops | Perfectly nested; can't follow parallelization of either loop |
| **Parallelization** | `comp.Parallelize(L0)` | Runs a loop's iterations across threads | `L0` or `L1` only |
| **2D tiling** | `comp.Tile2D(L0, L1, 32, 32)` | Splits two loops into blocks | Consecutive, perfectly nested*; can't start above an already parallelized loop |
| **3D tiling** | `comp.Tile3D(L0, L1, L2, 32, 32, 32)` | Splits three loops into blocks | Same as 2D tiling |
| **Unrolling** | `comp.Unroll(L-1, 8)` | Repeats the loop body to cut loop overhead | Last on a computation; once per computation; factor above 1 and at most the trip count |
| **Skewing** | `comp.Skew(L0, L1)` | Shifts iterations to enable parallelism or improve locality; a solver picks the factors | Consecutive, perfectly nested |
| **Reversal** | `comp.Reverse(L0)` | Runs a loop backwards | No extra ComPilot rule |

\* The prompt tells the LLM this, but ComPilot's own tiling check only enforces consecutive levels and the parallelization rule.

- **Scope:** a command affects every computation sharing the target loop. For example, tiling `comp01` in 2mm also tiles `comp00`.
- **Levels:** `L0` is outermost and `L-1` is innermost. Tiling renumbers the deeper loops.
- **Extended transformations:** Distribution and Expansion are offered when `extended_transformations` is `true` (the default). With `false`, the LLM only gets the original eight.
- **Not included:** TiraLib also has a matrix module, but the prompt doesn't offer it to the LLM.
