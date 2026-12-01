# profiling: choose operating points on a validation split

Profiling runs the execution pipeline once per configuration of a parameter grid, over every video of a dataset's validation split, and picks the Pareto-optimal configurations (HOTA vs throughput).
Each configuration is timed exactly as `python -m execution.main` times a run (its own timing dummy, then its videos), so its runtime is execution's end-to-end measurement, not a sum of overlapping stage times.

The earlier fan-out sweep, which ran every configuration at once and shared intermediates, is kept as an experiment in `experiments/fanout_profiling/`.

## Steps

```sh
python -m profiling.main --config experiments/configs/profiling/<dataset>.yaml [--save] [--isolated]
python -m profiling.evaluate --config experiments/configs/profiling/<dataset>.yaml [--procs N] [--force]
python -m profiling.aggregate --config experiments/configs/profiling/<dataset>.yaml
```

1. `profiling.main` runs the configurations one at a time, through shared pipelines (below) unless `--isolated` or `--save`.
   A rerun resumes: configurations with `result.json` are skipped, failed or interrupted ones are cleaned and retried.
   A different sweep document is refused in an output that holds another sweep (its hash is in `sweep.json`).
   Exit code 1 when any configuration failed (`runs/<id>/error.txt` has the exit code and the end of stderr).
2. `profiling.evaluate` scores every finished configuration's tracks against the reference tracks with p110's settings (TrackEval: HOTA, Count), in parallel over configurations.
   It never overlaps a timed run, and can be rerun alone (`--force`).
3. `profiling.aggregate` combines each configuration's per-video results into the dataset HOTA (TrackEval's `combine_sequences`, as p110 and p111), and writes the Pareto fronts of every ablation condition in `tetris.ablation` (full, no sampling, no sampling or pruning): `configurations.json`, `pareto.json`, and `pareto.html` (click a point to get its execution YAML).

## Test split

The Pareto configurations chosen on the validation split are rerun on the test split by the same three steps.
`python -m experiments.tools.profiling.make_test_configs` writes `experiments/configs/profiling-test/<dataset>.yaml` from each aggregated validation sweep: the same document with `videoset: test`, results under `/polyis-data/profiling/test`, and `configurations` listing the ids in its `pareto.json` (every ablation condition's front).
A sweep config's optional `configurations` restricts any sweep to those ids of its grid (in grid order; dedup applies among them).
The test sweep's `configurations.json` holds each configuration's test HOTA and end-to-end throughput, and its `pareto.json` the test-split fronts.

## Shared pipelines

Configurations that need the same stages and models share one long-lived execution pipeline, `python -m profiling.shared` (`profiling/shared.py`, plan and measurements in `PLAN-shared-pipelines.md`), so the imports, worker start, model loads, and shared-memory pools (about 20 s per run) are paid once per pipeline.
A pipeline is the configurations with the same sample rate and pruning on or off, everything else that is not swept being equal: about 10 per dataset, each with pools sized exactly as an isolated run's.
execution's stages run unchanged: each message carries its configuration's id, each worker sets up every configuration's state when it starts (classify and detect load their models once), and each configuration's dummy and videos are fed only after the previous configuration's last result (the barrier), so `runtime_s` keeps its definition.
The pipeline's decode gate (`execution.main.DecodeGate`) is re-armed before each configuration, so that configuration's dummy leaves its 2 decode workers before any real video and, through the single-worker stages after decode, finishes first; a configuration whose first result is not its dummy's fails.
After its last configuration, each pipeline runs its first one again (the drift check): the record holds both runtimes, and a ratio off by more than 10% or different tracks print a warning.
When a configuration fails, it gets `error.txt` and a new pipeline runs the rest; when a pipeline cannot start (a stage's setup fails, shared memory is short), all of its configurations fail.
`--isolated` runs each configuration as its own `execution.main`, as `--save` always does (savers name their outputs by the configuration they were built with).
`experiments/measurements_gpu/shared_vs_isolated.py` runs the same configurations both ways and compares runtimes and tracks.

## Identical pruning runs once

With `params.dedup_pruning` (default true), tolerances whose per-tile sampling gaps are identical on every tile the never-relevant mask allows give the same pruning ILP, so the same outputs and the same work (`profiling/reduction.py`).
Only the first tolerance of each group runs; the others get a copy of its `result.json` with `duplicate_of` set, and are scored through it.

## Saving stage outputs

Off by default.
`--save` passes `--save <output_root>/<dataset>` to execution, which writes every stage's non-pixel outputs (scores, pruned grids with each solve's record, index maps and offsets, detections, tracks) in the scripts' formats at the cache's paths (`execution/save.py`); frames and canvases are never saved.
Saving shares the machine with the timed run, so such runs are marked `saved` and the aggregator warns about them.

## Config

One YAML per dataset, written by `python -m experiments.tools.profiling.make_configs` (see `profiling/config.py` for every key):
`dataset`, `videoset`, `output_root`; `params` with a list per swept parameter (`sample_rates`, `relevance_thresholds`, `mistrack_tolerances` with `null` for no pruning, `tile_paddings`, `canvas_scales`, `trackers`) plus the fixed `classifier`, `tile_size`, `canvas_format`, and `dedup_pruning`; explicit `artifacts`; `evaluation` (each video's reference tracks); and execution's `system` section, used for every configuration.
Every configuration's execution config is validated by `execution.config.parse_config` when the sweep loads.

## Output

Under `<output_root>/<dataset>/profiling/`:

| Path | What |
| --- | --- |
| `sweep.json` | the sweep document and its hash |
| `invocations.jsonl` | one line per `profiling.main` run: start, end, `wall_s`, mode, ran, skipped, failed, error; the sweep's wall time is their sum |
| `runs/<id>/config.yaml` | the configuration's execution config (`<id>` is the scripts' 060 directory name) |
| `runs/<id>/tracks/` | execution's `--out`: `<video stem>.jsonl` per video and `summary.json` |
| `runs/<id>/stdout.log`, `stderr.log` | execution's output (isolated runs) |
| `runs/<id>/result.json` | written last: parameters, `runtime_s`, frames, video files, `saved`, `duplicate_of`, `wall_s`, `pipeline` |
| `pipelines/<n>.plan.json`, `<n>.json`, `<n>.std*.log`, `<n>-repeat/` | shared runs: the plan, the record (`startup_s`, each configuration's `runtime_s` and `wall_s`, the repeat, `shutdown_s`), the logs, the repeat's tracks |
| `runs/<id>/evaluation.json` | per-video TrackEval results (configurations that ran) |
| `configurations.json`, `pareto.json`, `pareto.html` | the aggregator's outputs |

`wall_s` is the whole execution process for an isolated run, and from feeding the dummy to `summary.json` written for a shared one (its pipeline's startup and shutdown are in the pipeline's record).
