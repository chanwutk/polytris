# Plan: shared pipelines for profiling sweeps

Status: agreed in review on 2026-11-30; implemented (profiling/shared.py, profiling/main.py).
Pending until the current sweep ends (about 2026-12-02): the GPU equivalence test (`experiments/tests/integration/test_shared_pipeline_equivalence.py`, needs Gurobi) and the both-ways run (`experiments/measurements_gpu/shared_vs_isolated.py`).
Goal: cut each configuration's ~20 s of repeated startup (imports, worker spawn, model loads, pools, shutdown) without changing what `runtime_s` measures or how execution's stages behave.

## Measured startup (GPU 5, 2026-11-30, s=16, r=0.5, no pruning, two runs each)

| Phase | caldot1 | ams | jnc0 | Shared pipelines remove it |
| --- | --- | --- | --- | --- |
| Interpreter start and imports | 2.5-2.7 s | 2.6 s | 2.5-2.7 s | yes |
| Probe videos, copy the dummy | 0.7 s | 1.1-1.2 s | 0.0 s | yes |
| Pools: create and pre-touch | 0.7 s | 1.7 s | 1.7 s | yes |
| Worker spawn and imports | 2.5-3.4 s | 2.7-4.6 s | 2.5-2.9 s | yes |
| Setups (classify 8-11 s is the critical path; detect 4-7 s in parallel) | +8.5-8.9 s | +7-8 s | +7.9-11 s | yes |
| The dummy's pass after the last setup | 4.0-6.3 s | 3.9-5.9 s | 6.0-6.1 s | no |
| Shutdown and writing outputs | 4.6-6.1 s | 4.5-6.6 s | 5.0-5.2 s | mostly |
| Outside the timed window | 25-29 s | 28-29 s | 26-29 s | about 20 s |

## Decisions (numbers are the review's issues)

1. **1A** The reuse lives in `profiling/`, wrapping execution's unchanged stages (the `with_savers` pattern): `build_stages(cfg, stores)` per configuration, each message wrapped as `(config id, message)`.
2. **2A** Each worker builds the state of every configuration of its pipeline at setup, keyed by id; a message is then a dict lookup, never a build inside the timed window (a stage's second worker never sees the dummy).
3. **3A** Each pipeline runs in a subprocess started by `profiling.main`; when a configuration fails it is recorded as failed and a new subprocess runs the rest.
4. **4A** Each configuration keeps its timing dummy, behind a barrier: its videos are fed only after the previous configuration's last result. `runtime_s` keeps its definition.
5. **5A** `execution/main.py:execute` is split, behaviour unchanged, into helpers (probe, timed results with the exactly-once check, write outputs and summary) that the pipeline runner also calls, so `runtime_s` has one definition.
6. **6A** `SHARED_SETUP = ('classify', 'detect')` in profiling: those stages are set up once per worker; every other known stage once per configuration; an unknown stage name or a fan-out stage is refused.
7. **7A** With `--save`, `profiling.main` keeps today's one subprocess per configuration.
8. **8A** A configuration's `wall_s` runs from feeding its dummy to writing its `summary.json`; `pipelines/<n>.json` records each pipeline's startup, shutdown, configurations, and the 14A repeat. **8A+** `profiling.main` appends one line per invocation to `invocations.jsonl` (start, end, wall_s, ran, skipped, failed, mode), also when it raises; the sweep's wall time is their sum.
9. **13A** A pipeline is the configurations with the same `(uses pruning, sample rate)` and equal fixed fields; its pools are sized exactly as an isolated run of its configurations would size them (canvas scale is not swept). About 10 pipelines per dataset.
10. **14A** Each pipeline runs its first configuration again at the end; both `runtime_s` go in `pipelines/<n>.json`, a warning when they differ by more than a set fraction, and the repeat's tracks must be byte-identical.

## What may change between a pipeline's configurations

Fixed (must be equal, else refused naming the field): `system`, every `artifacts` entry, `tile_size`, `canvas_format`, `canvas_scale` (13A), whether pruning runs, and the sample rate (13A).
Swept: relevance threshold, mistrack tolerance (non-null), tile padding, tracker.
Classify reads only fixed fields (classifier, compilation benchmark, never-relevant bitmap, tile size); detect reads only the detector and tile size.

## Pieces

- `execution/main.py`: the 5A helpers; `execute()` calls them in its current order.
- `profiling/shared.py` (new): grouping and validation, the stage wrapper (envelope, per-configuration state, `SHARED_SETUP`), and the runner entry point (`python -m profiling.shared`) that probes once, sizes the pools, runs each configuration behind the barrier, writes each configuration's tracks and `summary.json` as it finishes, then the 14A repeat and `pipelines/<n>.json`.
- `profiling/main.py`: groups the pending configurations, starts a subprocess per pipeline, writes `result.json` per finished configuration, records the in-flight one as failed and restarts with the rest, `--save` keeps the per-configuration path, `invocations.jsonl`.
- `profiling/README.md`: the new outputs and what `wall_s` means.

## Tests

- **9A** Stand-in stages without a GPU: the envelope at every hop, per-configuration state, the barrier. GPU integration test (`POLYIS_INTEGRATION=1`): about 4 caldot1 configurations across both pruning modes, every swept parameter changed at least once, tracks byte-identical to `execute()` on each alone.
- **10A** Model setups get identical arguments (recorded `load_classifier_state`, `load_detector`) for configurations differing in every swept parameter; a differing fixed field is refused and named; unknown stage refused; fan-out stage refused.
- **11A** A stage raising on one configuration; SIGKILL of the subprocess; a startup failure (shm budget); every configuration failing still terminates; resume skips finished configurations; `invocations.jsonl` is written when the invocation raises.
- **12A** `runtime_s` counts only a configuration's own dummy to its own last arrival; the next dummy is fed only after the previous last result (checked by event order, not sleeps); pools sized per pipeline and every slot returned after each configuration; unit tests for the 5A helpers; the 188 execution tests pass unchanged.
- After the current sweep ends (about 2026-12-02): `experiments/measurements_gpu/` script running about 20 configurations both ways (tracks byte-identical, per-configuration `runtime_s` ratio).

## Constraints until the current sweep ends

No timing on GPU 0, no Gurobi sessions, no memory-heavy jobs on ace; rough benchmarks only on GPUs 4-7.
