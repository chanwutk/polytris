#!/usr/local/bin/python
"""
Shared pipelines for a profiling sweep (profiling/PLAN-shared-pipelines.md): one execution pipeline runs several
configurations, so the imports, worker start, model loads, and pool allocation happen once per pipeline instead of
once per configuration.

    python -m profiling.shared --plan <plan.json> --videos <dir> --record <pipeline.json> --launched-at <epoch s>

A pipeline is the configurations whose execution configs are equal once the fields that may change inside one pipeline
(relevance threshold, mistrack tolerance, tile padding, tracker, and the tracker's max-rate table) are blanked
(fixed_part): the same system section, classifier, detector, never-relevant bitmap, tile size, canvas format and scale,
sample rate, and whether pruning runs.  Its stages are execution's own (build_stages), unchanged: every message travels
in a Job naming its configuration, each worker sets up every configuration's state when it starts (the model stages in
SHARED_SETUP once, shared by all), and each message is processed with its own configuration's state.

Each configuration is timed exactly as execute() times it: its own timing dummy first, then its videos, and only after
its last result has arrived are the next configuration's fed (the barrier), so runtime_s keeps its definition.  The
pipeline's one DecodeGate is re-armed before each configuration, so that configuration's dummy leaves decode first
too (timed_results fails a configuration whose first result is not its dummy's); it is opened once, for the warm-up
marker, which is no video.  Its
tracks and summary.json are written as execute() writes them, then its entry is added to the record.

Every job also carries each stage's counts of what it produced (COUNTERS: frames, tiles, polyominoes, canvases,
boxes, tracks), read from the messages execution's stages already return, so execution itself records nothing.  A
stage's input is the previous stage's output.  Each configuration's counts.jsonl (one line per video, the dummy left
out) is written after its clock has stopped, beside its tracks.  After the last
one, the first configuration runs again into repeat_out (the drift check).

The plan (JSON): {"configurations": [{"id", "config", "out"}], "repeat_out"}: each configuration's execution config path
and tracks directory (execute()'s --out), in run order.

The record (rewritten atomically after every step):
  configurations   the planned ids, in order
  startup_s        from launch until a warm-up marker has passed every stage (every model loaded)
  ran              [{id, runtime_s, wall_s}]; wall_s runs from feeding the dummy to summary.json written
  repeat           the first configuration's second run: runtime_s, wall_s, ratio to the first, tracks_identical
  shutdown_s       from the end of the repeat until the workers have exited and the pools are freed

Exit codes: 0 done; 2 the pipeline could not start (a bad or mismatched config, the videos, shared memory, or a
stage's setup failed); 1 a configuration failed (the record lists those that finished).
"""

import argparse
import dataclasses
import filecmp
import itertools
import json
import os
import queue
import shutil
import sys
import tempfile
import time
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterator, NamedTuple

import numpy as np

from execution import frames
from execution.config import Config, ConfigError, load_config
from execution.main import (DecodeGate, is_video, VideoInfo, StartupError, check_shm_budget, copy_dummy, create_pools,
                            pool_sizes, probe_videos, timed_results, write_outputs)
from execution.pipeline import PipelineError, Stage, Worker, run
from execution.stages import Classified, Decoded, Detected, Packed, Tracked, build_stages
from profiling.files import write_json_atomically

# Stages whose setup loads a model and reads only fields fixed within a pipeline: set up once per worker.
SHARED_SETUP = ('classify', 'detect')
# Stages whose setup is cheap and reads the configuration's own parameters: set up once per configuration.
PER_CONFIGURATION_SETUP = ('decode', 'prune', 'pack', 'track')
# The drift check warns when the first configuration's repeat differs from its first run by more than this fraction.
DRIFT_WARN_FRACTION = 0.10
# Ends the pipeline's input stream after the last configuration.
END = None

Build = Callable[[Config, frames.Stores], list[Stage]]


def parse_args():
    parser = argparse.ArgumentParser(description='Run several configurations through one execution pipeline.')
    parser.add_argument('--plan', required=True)
    parser.add_argument('--videos', required=True)
    parser.add_argument('--record', required=True)
    parser.add_argument('--launched-at', type=float, required=True)
    return parser.parse_args()


class Job(NamedTuple):
    """What travels between the shared stages: a stage's own message and the configuration it belongs to."""
    config: str
    message: Any
    # The warm-up marker passes every stage without being processed (startup_s).
    warm_up: bool = False
    # (stage, counts) for every stage the job has passed, in pipeline order (COUNTERS).
    counts: tuple = ()


class Entry(NamedTuple):
    """One configuration of a plan."""
    id: str
    config: str     # its execution config file
    out: str        # its tracks directory (execute()'s --out)


# ---------------------------------------------------------------- which configurations share a pipeline

def fixed_part(cfg: Config) -> Config:
    """cfg with every field that may change within a pipeline blanked: equal for all configurations of one pipeline."""
    # Swept parameters a pipeline's stages take per configuration; whether pruning runs stays (it changes the stages).
    params = dataclasses.replace(cfg.params, relevance_threshold=0.0, tile_padding='', tracker='',
                                 mistrack_tolerance=None if cfg.params.mistrack_tolerance is None else 0.0)
    # The max-rate table is chosen by tracker; only its presence is fixed.
    artifacts = dataclasses.replace(cfg.artifacts,
                                    max_rate_table=None if cfg.artifacts.max_rate_table is None else '')
    return dataclasses.replace(cfg, params=params, artifacts=artifacts)


def pipeline_key(cfg: Config) -> str:
    """A string equal for exactly the configurations that can share a pipeline."""
    return json.dumps(dataclasses.asdict(fixed_part(cfg)), sort_keys=True)


def _first_difference(a: Any, b: Any, where: str) -> str | None:
    """The dotted path of the first field where two asdict() trees differ, or None when they are equal."""
    # Mappings are compared key by key, in sorted order so the reported field is deterministic.
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(a.keys() | b.keys()):
            found = _first_difference(a.get(key), b.get(key), f'{where}.{key}')
            if found is not None:
                return found
        return None
    return None if a == b else where


def check_one_pipeline(cfgs: dict[str, Config]) -> None:
    """Refuse configurations that cannot share a pipeline, naming the first field where they differ."""
    ids = list(cfgs)
    base = dataclasses.asdict(fixed_part(cfgs[ids[0]]))
    for cid in ids[1:]:
        field = _first_difference(base, dataclasses.asdict(fixed_part(cfgs[cid])), 'config')
        if field is not None:
            raise StartupError(f'configurations {ids[0]} and {cid} cannot share a pipeline: they differ in {field}')


# ---------------------------------------------------------------- what each stage produced

def count_decoded(d: Decoded) -> dict:
    """decode: the video's frames, the frames sampled, and the frames decoded (sampled plus their diff partners)."""
    return {'frames': int(d.frame_count), 'sampled': len(d.sampled), 'decoded': len(d.needed)}


def count_classified(c: Classified) -> dict:
    """classify: the tiles scored (every tile of every sampled frame)."""
    return {'tiles_scored': int(c.scores.size)}


def count_pruned(c: Classified) -> dict:
    """prune: its ILP record (tiles and polyominoes in and kept, the solve's status and time)."""
    return dict(c.ilp)


def count_packed(p: Packed) -> dict:
    """pack: canvases drawn, and the polyominoes and tiles placed on them (pack's own grouping, with padding)."""
    return {'canvases': int(p.index_maps.shape[0]), 'polyominoes_placed': sum(len(o) for o in p.offset_lookups),
            'tiles_placed': int(np.count_nonzero(p.index_maps))}


def count_detected(d: Detected) -> dict:
    """detect: the boxes found, in original coordinates."""
    return {'boxes': sum(len(boxes) for boxes in d.detections.values())}


def count_tracked(t: Tracked) -> dict:
    """track: the track boxes written (interpolated ones included) and the distinct track ids."""
    return {'track_boxes': sum(len(boxes) for boxes in t.frame_tracks.values()),
            'tracks': len({int(box[0]) for boxes in t.frame_tracks.values() for box in boxes})}


# Each execution stage's counter, called on the stage's output in its worker (a few array lengths and counts).
COUNTERS: dict[str, Callable[[Any], dict]] = {
    'decode': count_decoded, 'classify': count_classified, 'prune': count_pruned, 'pack': count_packed,
    'detect': count_detected, 'track': count_tracked,
}


def write_counts(out_dir: str, counts: dict[str, dict]) -> None:
    """<out_dir>/counts.jsonl: one line per video, {"video": stem, <stage>: {...}, ...}, in video order."""
    # The tracks share the directory as <stem>.jsonl, so a video named counts would be overwritten.
    if any(Path(v).stem == 'counts' for v in counts):
        raise ValueError(f'a video named counts would collide with {out_dir}/counts.jsonl')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'counts.jsonl'), 'w') as f:
        for video in sorted(counts, key=lambda v: Path(v).stem):
            f.write(json.dumps({'video': Path(video).stem, **counts[video]}) + '\n')


# ---------------------------------------------------------------- execution's stages, shared by configurations

def setup_every_configuration(shared: bool, setups: dict[str, Callable[[Worker], Any]], worker: Worker) -> dict:
    """A worker's state for every configuration of its pipeline, keyed by configuration id."""
    # A model stage's setup reads only fixed fields, so one setup serves every configuration.
    if shared:
        state = next(iter(setups.values()))(worker)
        return dict.fromkeys(setups, state)
    # Every other stage builds each configuration's state now, so none is built inside a timed run.
    return {cid: setup(worker) for cid, setup in setups.items()}


def process_job(name: str, process: Callable[[Any, Any], Any], count: Callable[[Any], dict], states: dict,
                job: Job) -> Job:
    """Process the job's message with its own configuration's state, keeping the job's configuration, and add the
    stage's counts of its output."""
    # The warm-up marker only proves the stage is set up; it carries no message.
    if job.warm_up:
        return job
    if job.config not in states:
        raise KeyError(f'no state for configuration {job.config}; this pipeline has {sorted(states)}')
    out = process(states[job.config], job.message)
    return Job(job.config, out, counts=(*job.counts, (name, count(out))))


def job_is_video(video: str, job: Job) -> bool:
    """DecodeGate's dummy test for a shared pipeline: whether a decode output's Job holds video's (never the marker)."""
    return not job.warm_up and is_video(video, job.message)


def shared_stages(builds: dict[str, list[Stage]],
                  counters: dict[str, Callable[[Any], dict]] = COUNTERS) -> list[Stage]:
    """One stage list running every configuration: builds maps each configuration id to its build_stages() list.

    counters maps each stage name to the function that counts its output (COUNTERS for execution's stages).
    """
    ids = list(builds)
    first = builds[ids[0]]
    names = [s.name for s in first]
    # Every configuration must have the same stages in the same order.
    for cid in ids[1:]:
        if [s.name for s in builds[cid]] != names:
            raise StartupError(f'configurations {ids[0]} and {cid} have different stages: '
                               f'{names} and {[s.name for s in builds[cid]]}')
    out = []
    for i, stage in enumerate(first):
        # Each stage's setup must be known to be either a model load or cheap per-configuration state.
        if stage.name not in SHARED_SETUP + PER_CONFIGURATION_SETUP:
            raise StartupError(f'stage {stage.name}: not in SHARED_SETUP or PER_CONFIGURATION_SETUP; decide which '
                               f'before sharing it between configurations')
        # Every stage's output is counted, so each needs a counter.
        if stage.name not in counters:
            raise StartupError(f'stage {stage.name}: no counter for its output; add one to COUNTERS')
        # A fan-out stage's outputs would need each one wrapped; savers name outputs by the build-time configuration.
        if stage.fan_out:
            raise StartupError(f'stage {stage.name}: fan-out stages are not supported in a shared pipeline')
        if stage.save is not None:
            raise StartupError(f'stage {stage.name}: savers are not supported in a shared pipeline (use --save, which '
                               f'runs one execution per configuration)')
        # Only the setup may differ between configurations; what runs, and where, must be the same.
        for cid in ids[1:]:
            other = builds[cid][i]
            if (other.process, other.procs, other.gpu, other.fan_out, other.save, other.out_queue) != \
                    (stage.process, stage.procs, stage.gpu, stage.fan_out, stage.save, stage.out_queue):
                raise StartupError(f'stage {stage.name}: configurations {ids[0]} and {cid} differ in how it runs')
        setups = {cid: builds[cid][i].setup for cid in ids}
        out.append(stage._replace(setup=partial(setup_every_configuration, stage.name in SHARED_SETUP, setups),
                                  process=partial(process_job, stage.name, stage.process, counters[stage.name])))
    return out


# ---------------------------------------------------------------- the runner

def _results_of(stream: Iterator[Job], cid: str, count: int, counts: dict[str, dict]) -> Iterator[Tracked]:
    """The next count results from the pipeline, each checked to belong to configuration cid; each result's stage
    counts go into counts, keyed by video."""
    for job in itertools.islice(stream, count):
        # The barrier means nothing of another configuration can still be in flight.
        if job.warm_up or job.config != cid:
            raise RuntimeError(f'expected a result of {cid}, got {"the warm-up marker" if job.warm_up else job.config}')
        # Kept aside here; written only after the clock has stopped (run_one).
        counts[job.message.video] = dict(job.counts)
        yield job.message


def run_one(stream: Iterator[Job], feed: queue.Queue, gate: DecodeGate, cid: str, videos: list[str],
            infos: list[VideoInfo], stores: frames.Stores, out_dir: str) -> tuple[dict, float]:
    """One configuration, timed as execute() times it (its dummy first); returns its summary and its wall time."""
    start = time.perf_counter()
    # The previous configuration has fully come out (the barrier), so nothing is in flight: close the decode gate
    # again, or this configuration's first real video could leave decode before its dummy.
    gate.rearm()
    # The dummy first, then every video.
    for video in [gate.dummy, *videos]:
        feed.put(Job(cid, video))
    counts: dict[str, dict] = {}
    runtime_s, results = timed_results(_results_of(stream, cid, len(videos) + 1, counts), gate.dummy, videos)
    # Every slot is back after each configuration, as after each execute() run; the check takes every slot out of
    # the free queue, so they are put back for the next configuration.
    for pool in (stores.frames, stores.canvases):
        frames.check_returned(pool)
        for name in pool.slots:
            pool.free.put(name)
    # The counts first (the dummy's left out), so summary.json stays the last file written.
    write_counts(out_dir, {video: c for video, c in counts.items() if video != gate.dummy})
    summary = write_outputs(out_dir, results, infos, runtime_s, saved=False)
    return summary, time.perf_counter() - start


def same_tracks(a: str, b: str, videos: list[str]) -> bool:
    """Whether two tracks directories hold byte-identical track files for every video."""
    stems = [Path(v).stem + '.jsonl' for v in videos]
    return all(filecmp.cmp(os.path.join(a, s), os.path.join(b, s), shallow=False) for s in stems)


def run_pipeline(entries: list[Entry], videos_dir: str, record_path: str, launched_at: float, repeat_out: str,
                 build: Build = build_stages, counters: dict[str, Callable[[Any], dict]] = COUNTERS) -> dict:
    """Run every configuration of entries through one pipeline, then the first again; returns the record."""
    # Everything that can be checked before a worker starts is checked here (exit code 2).
    if not entries:
        raise StartupError('a pipeline needs at least one configuration')
    ids = [e.id for e in entries]
    if len(set(ids)) != len(ids):
        raise StartupError(f'configuration ids must be distinct within a pipeline: {ids}')
    cfgs = {e.id: load_config(e.config) for e in entries}
    check_one_pipeline(cfgs)
    first = cfgs[ids[0]]
    videos, infos = probe_videos(videos_dir)
    # Equal fixed parts mean equal pool sizes: the pools are exactly an isolated run's.
    check_shm_budget(first, infos)
    record: dict = {'configurations': ids, 'startup_s': None, 'ran': [], 'repeat': None, 'shutdown_s': None}
    write_json_atomically(record_path, record)

    tmp = tempfile.mkdtemp(prefix='execution-')
    prefix = frames.new_prefix()
    feed: queue.Queue = queue.Queue()
    stream: Iterator[Job] | None = None
    end = 0.0
    try:
        dummy = copy_dummy(tmp, videos)
        stores = create_pools(prefix, pool_sizes(first, infos))
        # One decode gate for the pipeline's life, re-armed before each configuration (run_one); it gives every
        # configuration's build the same gated output queue for decode, as shared_stages requires.  Messages are Jobs.
        gate = DecodeGate(dummy, partial(job_is_video, dummy))
        stages = shared_stages({cid: gate.wrap(build(cfg, stores)) for cid, cfg in cfgs.items()}, counters)
        # One input stream for the pipeline's whole life: configurations are fed into it one at a time.
        stream = run(stages, iter(feed.get, END), first.system.queue_maxsize)
        # The warm-up marker comes out once a worker of every stage has finished its setup; a setup that fails
        # (a model that will not load) fails every configuration alike, so it is a startup error.
        # The marker is no video: the gate is open for it, and run_one closes it before the first configuration.
        gate.open()
        feed.put(Job(ids[0], None, warm_up=True))
        try:
            warm = next(stream)
        except PipelineError as e:
            raise StartupError(f'the pipeline failed to start:\n{e}') from e
        if not warm.warm_up:
            raise RuntimeError('the first result was not the warm-up marker')
        record['startup_s'] = time.time() - launched_at
        write_json_atomically(record_path, record)
        # Each configuration in plan order, its files written before the next starts.
        for e in entries:
            summary, wall = run_one(stream, feed, gate, e.id, videos, infos, stores, e.out)
            record['ran'].append({'id': e.id, 'runtime_s': summary['runtime_s'], 'wall_s': wall})
            write_json_atomically(record_path, record)
        # The drift check: the first configuration again, after every other.
        summary, wall = run_one(stream, feed, gate, ids[0], videos, infos, stores, repeat_out)
        before = record['ran'][0]['runtime_s']
        record['repeat'] = {'id': ids[0], 'runtime_s': summary['runtime_s'], 'wall_s': wall,
                            'ratio': summary['runtime_s'] / before if before > 0 else None,
                            'tracks_identical': same_tracks(entries[0].out, repeat_out, videos)}
        write_json_atomically(record_path, record)
        _warn_on_drift(record['repeat'])
        end = time.perf_counter()
        # Ending the input lets every worker finish; draining the stream runs the engine's clean-shutdown checks.
        feed.put(END)
        leftover = list(stream)
        if leftover:
            raise RuntimeError(f'{len(leftover)} results arrived after the last configuration')
    finally:
        # Unblock the feeder thread (it waits on the feed) and stop every worker when anything failed.
        feed.put(END)
        if stream is not None:
            stream.close()
        shutil.rmtree(tmp, ignore_errors=True)
        # The pools, and after a failure anything else under the prefix, are freed whatever happened.
        frames.unlink_all(prefix)
    record['shutdown_s'] = time.perf_counter() - end
    write_json_atomically(record_path, record)
    return record


def _warn_on_drift(repeat: dict) -> None:
    """Print a warning when the repeat's tracks or runtime differ from the first run's."""
    # Tracks can differ only where an ILP solve stopped at its time limit, which depends on timing.
    if not repeat['tracks_identical']:
        print(f'warning: {repeat["id"]} repeated with different tracks (an ILP stopped at its time limit, or a bug)',
              file=sys.stderr, flush=True)
    if repeat['ratio'] is not None and abs(repeat['ratio'] - 1) > DRIFT_WARN_FRACTION:
        print(f'warning: {repeat["id"]} repeated with runtime ratio {repeat["ratio"]:.3f} (drift over '
              f'{DRIFT_WARN_FRACTION:.0%})', file=sys.stderr, flush=True)


def read_plan(path: str) -> tuple[list[Entry], str]:
    """The plan file's configurations and repeat directory."""
    with open(path) as f:
        plan = json.load(f)
    return [Entry(c['id'], c['config'], c['out']) for c in plan['configurations']], plan['repeat_out']


def write_plan(path: str, entries: list[Entry], repeat_out: str) -> None:
    """The plan file profiling.main hands to this module."""
    write_json_atomically(path, {'configurations': [e._asdict() for e in entries], 'repeat_out': repeat_out})


def main() -> int:
    args = parse_args()
    entries, repeat_out = read_plan(args.plan)
    try:
        record = run_pipeline(entries, args.videos, args.record, args.launched_at, repeat_out)
    except (StartupError, ConfigError) as e:
        print(f'error: {e}', file=sys.stderr)
        return 2
    print(json.dumps({'ran': len(record['ran']), 'startup_s': record['startup_s']}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
