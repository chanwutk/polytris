#!/usr/local/bin/python
"""
Run a profiling sweep: every configuration of a dataset's split, each timed as a whole execution run
(profiling/README.md).

    python -m profiling.main --config <sweep yaml> [--save] [--isolated]

By default the configurations that can share an execution pipeline (profiling/shared.py: the same sample rate and
pruning on or off, everything else that is not swept equal) run through one, `python -m profiling.shared`, so models
load once per pipeline; each configuration is still timed as execute() times it, its own timing dummy included.
With --isolated or --save, each configuration is its own `python -m execution.main` (savers write per build, so --save
always runs isolated).  dedup_pruning leaves out duplicates either way.  Under <output_root>/<dataset>/profiling/:

  sweep.json                   the sweep document and its hash; a different sweep is refused in the same output
  invocations.jsonl            one line per run of this command: start, end, wall_s, mode, ran, skipped, failed, error
  runs/<id>/config.yaml        the configuration's execution config
  runs/<id>/tracks/            execution's --out: <video stem>.jsonl per video and summary.json
                               (shared pipelines also write counts.jsonl, each stage's counts per video)
  runs/<id>/result.json        written last: parameters, runtime_s, frames, video files, saved, duplicate_of, wall_s,
                               pipeline (its number; null when isolated)
  runs/<id>/error.txt          instead of result.json when the configuration failed (why, and the end of stderr)
  runs/<id>/stdout.log, stderr.log                       isolated runs
  pipelines/<n>.plan.json, <n>.json, <n>.stdout.log, <n>.stderr.log, <n>-repeat/    shared runs: the plan, the
                               record (startup_s, each configuration's runtime_s and wall_s, the drift check's repeat,
                               shutdown_s), the logs, and the repeat's tracks

wall_s: isolated, the whole execution process; shared, from feeding the configuration's dummy to its summary.json
written (the pipeline's startup and shutdown are in its record).  The sweep's wall time is the sum of the invocations'.
A rerun skips configurations that have result.json, cleans and retries the rest, and copies each finished
configuration's result to its duplicates (duplicate_of names it; their runtime is the one measured for it).
When a configuration fails inside a shared pipeline it is recorded as failed and a new pipeline runs the rest; when a
pipeline cannot start, all of its configurations are recorded as failed.  --save passes --save <output_root>/<dataset>
to execution (every stage's non-pixel outputs, cache-shaped); such runs are marked saved, since saving shares the
machine with the timed run.  Evaluation and Pareto selection are separate steps (profiling.evaluate,
profiling.aggregate).  Exit code 1 when any configuration failed.
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

import yaml

from execution.config import ConfigError, parse_config
from execution.main import StartupError, list_videos
from profiling.config import Configuration, SweepConfig, configurations, load_sweep_config, sweep_hash
from profiling.evaluate import missing_references
from profiling.files import write_json_atomically
from profiling.reduction import duplicates
from profiling.shared import Entry, pipeline_key, write_plan

REPO = Path(__file__).resolve().parents[1]
# How much of a failed run's stderr goes into error.txt.
STDERR_TAIL_CHARS = 20000
# profiling.shared's exit code when its pipeline could not start.
PIPELINE_STARTUP_FAILED = 2

# Runs one execution: (config path, videos dir, out dir, save root or None, log dir) -> exit code.
Runner = Callable[[str, str, str, str | None, str], int]
# Runs one shared pipeline: (plan path, videos dir, record path, log path prefix) -> exit code.
PipelineRunner = Callable[[str, str, str, str], int]


def parse_args():
    parser = argparse.ArgumentParser(description='Run a profiling sweep: every configuration timed as an execution run.')
    parser.add_argument('--config', required=True)
    parser.add_argument('--save', action='store_true')
    parser.add_argument('--isolated', action='store_true')
    return parser.parse_args()


def run_execution(config_path: str, videos_dir: str, out_dir: str, save_root: str | None, log_dir: str,
                  module: str = 'execution.main') -> int:
    """`python -m execution.main` in a fresh interpreter from the repo root; stdout and stderr go to log files.

    module replaces execution.main only in tests (a stand-in with the same command line).
    """
    command = [sys.executable, '-m', module, '--config', config_path, '--videos', videos_dir, '--out', out_dir]
    if save_root is not None:
        command += ['--save', save_root]
    with open(os.path.join(log_dir, 'stdout.log'), 'w') as out, open(os.path.join(log_dir, 'stderr.log'), 'w') as err:
        return subprocess.run(command, cwd=REPO, stdout=out, stderr=err).returncode


def run_shared(plan_path: str, videos_dir: str, record_path: str, log_prefix: str,
               module: str = 'profiling.shared') -> int:
    """`python -m profiling.shared` in a fresh interpreter from the repo root; logs go to <log_prefix>.std*.log.

    module replaces profiling.shared only in tests (a stand-in with the same command line).
    """
    # The launch time lets the pipeline count its interpreter start and imports in startup_s.
    command = [sys.executable, '-m', module, '--plan', plan_path, '--videos', videos_dir, '--record', record_path,
               '--launched-at', repr(time.time())]
    with open(log_prefix + '.stdout.log', 'w') as out, open(log_prefix + '.stderr.log', 'w') as err:
        return subprocess.run(command, cwd=REPO, stdout=out, stderr=err).returncode


def videos_dir(cfg: SweepConfig) -> str:
    """The split's videos (the repo's dataset layout)."""
    # Imported here: tetris.io.store reads the repo config on import.
    from tetris.io import store
    return str(store.dataset(cfg.dataset, cfg.videoset))


def claim_output(cfg: SweepConfig) -> None:
    """Create the sweep's directory, or accept it when it holds the same sweep (a resume); refuse otherwise."""
    path = os.path.join(cfg.profiling_dir, 'sweep.json')
    digest = sweep_hash(cfg)
    if os.path.exists(path):
        recorded = json.load(open(path))['hash']
        if recorded != digest:
            raise StartupError(f'{cfg.profiling_dir} holds a different sweep (hash {recorded[:12]}, this one '
                               f'{digest[:12]}); choose another output_root so its results are kept')
        return
    os.makedirs(os.path.join(cfg.profiling_dir, 'runs'), exist_ok=True)
    write_json_atomically(path, {'hash': digest, 'sweep': cfg.raw})


def run_dir_of(cfg: SweepConfig, c: Configuration) -> str:
    """runs/<id>: everything one configuration produces."""
    return os.path.join(cfg.profiling_dir, 'runs', c.id)


def fresh_run_dir(cfg: SweepConfig, c: Configuration) -> tuple[str, str]:
    """A clean runs/<id>/ holding the configuration's execution config; returns (config path, tracks dir)."""
    run_dir = run_dir_of(cfg, c)
    # A directory without result.json is a crashed or failed attempt: start it over.
    shutil.rmtree(run_dir, ignore_errors=True)
    os.makedirs(run_dir)
    config_path = os.path.join(run_dir, 'config.yaml')
    with open(config_path, 'w') as f:
        yaml.safe_dump(c.execution, f, sort_keys=False)
    return config_path, os.path.join(run_dir, 'tracks')


def stderr_tail(path: str) -> str:
    """The end of a log file, or nothing when it does not exist."""
    return open(path).read()[-STDERR_TAIL_CHARS:] if os.path.exists(path) else ''


def write_error(cfg: SweepConfig, c: Configuration, error: str, tail: str) -> None:
    """runs/<id>/error.txt: why the configuration failed, then the end of the stderr that explains it."""
    with open(os.path.join(run_dir_of(cfg, c), 'error.txt'), 'w') as f:
        f.write(f'{error}\n\n{tail}')
    print(f'{c.id}: {error}', file=sys.stderr, flush=True)


def write_result(cfg: SweepConfig, c: Configuration, video_files: list[str], wall_s: float,
                 pipeline: int | None) -> None:
    """runs/<id>/result.json from the configuration's summary.json; written last, so it marks the run finished."""
    summary = json.load(open(os.path.join(run_dir_of(cfg, c), 'tracks', 'summary.json')))
    write_json_atomically(os.path.join(run_dir_of(cfg, c), 'result.json'), {
        'id': c.id, 'params': c.params, 'runtime_s': summary['runtime_s'], 'frames': summary['frames'],
        'videos': summary['videos'], 'video_files': video_files, 'saved': summary['saved'], 'duplicate_of': None,
        # Wall clock, not the measured runtime (see the module docstring for what it spans in each mode).
        'wall_s': wall_s, 'pipeline': pipeline,
    })


def run_configuration(cfg: SweepConfig, c: Configuration, videos: str, video_files: list[str], save: bool,
                      runner: Runner) -> str | None:
    """Run one configuration as its own execution into a clean runs/<id>/; returns None on success or the error."""
    config_path, tracks = fresh_run_dir(cfg, c)
    start = time.time()
    code = runner(config_path, videos, tracks, cfg.save_root if save else None, run_dir_of(cfg, c))
    wall = time.time() - start
    has_summary = os.path.exists(os.path.join(tracks, 'summary.json'))
    if code != 0 or not has_summary:
        error = f'execution exited with {code}' + ('' if has_summary else ' and wrote no summary.json')
        write_error(cfg, c, error, stderr_tail(os.path.join(run_dir_of(cfg, c), 'stderr.log')))
        return error
    write_result(cfg, c, video_files, wall, pipeline=None)
    return None


def pipelines_of(pending: list[Configuration]) -> list[list[Configuration]]:
    """The pending configurations split into those that can share a pipeline, each in grid order."""
    groups: dict[str, list[Configuration]] = {}
    # Insertion order keeps the pipelines in the order their first configuration appears in the grid.
    for c in pending:
        groups.setdefault(pipeline_key(parse_config(c.execution)), []).append(c)
    return list(groups.values())


def next_pipeline_number(cfg: SweepConfig) -> int:
    """One more than the highest pipeline number in pipelines/ (1 for the first), so no record is overwritten."""
    plans = glob.glob(os.path.join(cfg.profiling_dir, 'pipelines', '*.plan.json'))
    return 1 + max((int(os.path.basename(p).split('.')[0]) for p in plans), default=0)


def run_pipelines(cfg: SweepConfig, group: list[Configuration], videos: str, video_files: list[str],
                  pipeline_runner: PipelineRunner, stats: dict) -> None:
    """Run one group of configurations through shared pipelines until each has finished or failed."""
    remaining = list(group)
    while remaining:
        n = next_pipeline_number(cfg)
        base = os.path.join(cfg.profiling_dir, 'pipelines', str(n))
        os.makedirs(os.path.dirname(base), exist_ok=True)
        # Every remaining configuration gets a clean run directory and its place in the plan.
        entries = [Entry(c.id, *fresh_run_dir(cfg, c)) for c in remaining]
        write_plan(base + '.plan.json', entries, base + '-repeat')
        code = pipeline_runner(base + '.plan.json', videos, base + '.json', base)
        record = json.load(open(base + '.json')) if os.path.exists(base + '.json') else {'ran': []}
        finished = {r['id']: r for r in record['ran']}
        rest = []
        for c in remaining:
            # Finished means both: the summary is written, and the record holds the configuration's wall time.
            if c.id in finished and os.path.exists(os.path.join(run_dir_of(cfg, c), 'tracks', 'summary.json')):
                write_result(cfg, c, video_files, finished[c.id]['wall_s'], pipeline=n)
                stats['ran'] += 1
            else:
                rest.append(c)
        tail = stderr_tail(base + '.stderr.log')
        if not rest:
            # Every configuration finished; a failure in the repeat or the shutdown is reported, not retried.
            if code != 0:
                print(f'pipeline {n}: exited with {code} after its last configuration\n{tail}', file=sys.stderr,
                      flush=True)
                stats['pipeline_errors'].append(n)
            return
        if code == PIPELINE_STARTUP_FAILED or code == 0:
            # It could not start (or ended without running them): every remaining configuration fails alike.
            why = 'could not start' if code else 'exited 0 without running it'
            for c in rest:
                write_error(cfg, c, f'pipeline {n} {why} (exit code {code})', tail)
                stats['ran'] += 1
                stats['failed'].append(c.id)
            return
        # The first unfinished configuration was the one running when the pipeline failed; a new one runs the rest.
        write_error(cfg, rest[0], f'failed in pipeline {n} (exit code {code})', tail)
        stats['ran'] += 1
        stats['failed'].append(rest[0].id)
        remaining = rest[1:]


def copy_to_duplicate(cfg: SweepConfig, c: Configuration, source_id: str) -> bool:
    """Write a duplicate's result.json from the configuration that ran for it; False when that has no result yet."""
    source = os.path.join(cfg.profiling_dir, 'runs', source_id, 'result.json')
    if not os.path.exists(source):
        return False
    run_dir = run_dir_of(cfg, c)
    os.makedirs(run_dir, exist_ok=True)
    result = json.load(open(source))
    write_json_atomically(os.path.join(run_dir, 'result.json'),
                          {**result, 'id': c.id, 'params': c.params, 'duplicate_of': source_id})
    return True


def append_invocation(cfg: SweepConfig, started: float, mode: str, stats: dict, error: str | None) -> None:
    """One line in invocations.jsonl for this run of the command, whether it finished or raised."""
    ended = time.time()
    line = {'started_at': started, 'ended_at': ended, 'wall_s': ended - started, 'mode': mode, 'ran': stats['ran'],
            'skipped': stats['skipped'], 'failed': len(stats['failed']), 'error': error}
    with open(os.path.join(cfg.profiling_dir, 'invocations.jsonl'), 'a') as f:
        f.write(json.dumps(line) + '\n')


def sweep(cfg: SweepConfig, save: bool = False, isolated: bool = False, runner: Runner = run_execution,
          pipeline_runner: PipelineRunner = run_shared, videos: str | None = None) -> dict:
    """Run every pending configuration; returns the sweep's summary (failed lists configuration ids)."""
    videos = videos if videos is not None else videos_dir(cfg)
    video_files = [os.path.basename(v) for v in list_videos(videos)]
    # Every video needs its reference tracks, or the evaluation step would fail after hours of runs.
    missing = missing_references(cfg.evaluation.reference_dir, cfg.evaluation.reference_file, video_files)
    if missing:
        raise StartupError(f'reference tracks missing for {len(missing)} videos, e.g. {missing[0]}')
    claim_output(cfg)
    # Savers name their outputs by the configuration they were built with, so saving always runs isolated.
    mode = 'isolated' if save or isolated else 'shared'
    started = time.time()
    stats: dict = {'ran': 0, 'skipped': 0, 'failed': [], 'pipeline_errors': []}
    error = None
    try:
        configs = configurations(cfg)
        dup = duplicates(cfg, configs)
        pending = []
        for c in configs:
            if c.id in dup:
                continue
            if os.path.exists(os.path.join(run_dir_of(cfg, c), 'result.json')):
                stats['skipped'] += 1
                continue
            pending.append(c)
        if mode == 'isolated':
            for c in pending:
                failure = run_configuration(cfg, c, videos, video_files, save, runner)
                stats['ran'] += 1
                if failure is not None:
                    stats['failed'].append(c.id)
        else:
            for group in pipelines_of(pending):
                run_pipelines(cfg, group, videos, video_files, pipeline_runner, stats)
        # Duplicates follow the configuration that ran for them (a failed one leaves its duplicates pending).
        copied = sum(copy_to_duplicate(cfg, c, dup[c.id]) for c in configs if c.id in dup
                     and not os.path.exists(os.path.join(run_dir_of(cfg, c), 'result.json')))
        summary = {'configurations': len(configs), 'duplicates': len(dup), 'ran': stats['ran'],
                   'skipped': stats['skipped'], 'duplicates_copied': copied, 'failed': stats['failed']}
        # Shared runs also report pipelines that failed after their last configuration (the repeat or shutdown).
        if mode == 'shared':
            summary['pipeline_errors'] = stats['pipeline_errors']
        return summary
    except BaseException as e:
        error = f'{type(e).__name__}: {e}'
        raise
    finally:
        # Recorded even when interrupted, so the sweep's wall time is the sum over its invocations.
        append_invocation(cfg, started, mode, stats, error)


def main() -> int:
    args = parse_args()
    try:
        summary = sweep(load_sweep_config(args.config), save=args.save, isolated=args.isolated)
    except (StartupError, ConfigError) as e:
        print(f'error: {e}', file=sys.stderr)
        return 2
    print(json.dumps(summary))
    return 1 if summary['failed'] or summary.get('pipeline_errors') else 0


if __name__ == '__main__':
    sys.exit(main())
