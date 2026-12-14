#!/usr/local/bin/python
"""
Run the execution pipeline over a directory of videos (PLAN.md "Interface", "Timing").

    python -m execution.main --config <yaml> --videos <dir> --out <dir> [--save <dir>]

Writes one <out>/<video stem>.jsonl per video (p060's tracking format) and <out>/summary.json (the run's
runtime, videos, frames, and whether it saved), and prints the summary as one JSON line.
With --save, every stage's non-pixel results also go to <dir>/execution/... (execution/save.py); savers share
the machine with the timed run, so such a run's runtime is marked saved.  Timing lives here, not in the pipeline: a copy of the last video is fed
first as a dummy (it also warms every model up), each result's arrival time is recorded, and the
runtime is the last arrival minus the first, so N real videos span N intervals.  The dummy's result must
arrive first: decode may have several workers, so a DecodeGate holds real videos' frames until the dummy's are in
decode's output queue, every later stage's single worker keeps that order, and a run whose first result is not the dummy's
fails.  The dummy's result is discarded and its copy deleted.  Outputs are written only after the last arrival.
Every shared block of the run comes from two pools (frames, canvases) allocated before the dummy starts,
so the timed run allocates no shared memory (execution/frames.py, "Pools").
"""

import argparse
import fcntl
import json
import math
import os
import queue
import shutil
import sys
import tempfile
import time
from collections import Counter
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterable, NamedTuple

import cv2
import multiprocessing as mp
import multiprocessing.queues as mp_queues
from multiprocessing.reduction import ForkingPickler

from execution import frames
from execution.config import Config, ConfigError, load_config
from execution.pipeline import STOP, Stage, run
from execution.save import SAVERS, with_savers
from execution.stages import Tracked, build_stages, frame_selection
from tetris.utilities import save_tracking_results

VIDEO_EXTENSIONS = ('.mp4', '.avi', '.mov', '.mkv')
SHM_DIR = '/dev/shm'
# How long a real video's decode worker waits for the gate before failing the run (the dummy failed or hung).
GATE_WAIT_S = 600.0
# The gated queue's pipe buffer: decode's messages are at most ~25 KB (1,075 frames' index arrays at s=1), so 1 MB holds
# queue_maxsize of them many times over and an inline write never waits for classify to read (Linux's default is 64 KB).
GATE_PIPE_BYTES = 1 << 20
# Canvases a canvases slot holds per sampled frame: pack can need more canvases than sampled frames (padded, densely
# tiled frames; jnc2 packed 119 sampled frames into 120 canvases), and a block bigger than its slot fails the video.
# ponytail: a guessed margin (a video over it still fails, loudly, in frames.acquire); the planned cap (more canvases
# than frames: pass the frames whole) makes the bound exactly the sampled frames.
CANVASES_PER_SAMPLED_FRAME = 1.25


def parse_args():
    parser = argparse.ArgumentParser(description='Run the pipeline-parallel Tetris execution over a video directory.')
    parser.add_argument('--config', required=True)
    parser.add_argument('--videos', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--save', default=None)
    return parser.parse_args()


class VideoInfo(NamedTuple):
    path: str
    width: int
    height: int
    frame_count: int


class PoolSize(NamedTuple):
    count: int
    slot_bytes: int


class StartupError(ValueError):
    """The inputs cannot be run; raised before any worker starts."""


def list_videos(videos_dir: str) -> list[str]:
    """Sorted video files in videos_dir; other files are ignored, but outputs must not collide."""
    if not os.path.isdir(videos_dir):
        raise StartupError(f'--videos: {videos_dir} is not a directory')
    videos = sorted(os.path.join(videos_dir, f) for f in os.listdir(videos_dir)
                    if f.lower().endswith(VIDEO_EXTENSIONS) and os.path.isfile(os.path.join(videos_dir, f)))
    if not videos:
        raise StartupError(f'--videos: no {"/".join(VIDEO_EXTENSIONS)} files in {videos_dir}')
    # Outputs are named by stem, so a.mp4 and a.avi would overwrite each other.
    clashes = [stem for stem, n in Counter(Path(v).stem for v in videos).items() if n > 1]
    if clashes:
        raise StartupError(f'--videos: several videos share a stem and would write the same output: {clashes}')
    return videos


def probe(path: str) -> VideoInfo:
    """Container metadata, checked enough that decode will not fail on it."""
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise StartupError(f'cannot open video {path}')
        info = VideoInfo(path, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                         int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    finally:
        cap.release()
    if info.frame_count < 2:
        raise StartupError(f'{path}: has {info.frame_count} frame(s); the classifier diff needs at least 2')
    if info.width <= 0 or info.height <= 0:
        raise StartupError(f'{path}: invalid frame size {info.width}x{info.height}')
    return info


def _holders(cfg: Config, names: tuple[str, ...]) -> int:
    """Most videos inside a run of consecutive stages: one per worker plus every queue between them full."""
    present = [n for n in names if n in cfg.system.stages]
    return sum(cfg.system.stages[n].procs for n in present) + cfg.system.queue_maxsize * (len(present) - 1)


def videos_holding_frames(cfg: Config) -> int:
    """A frames block lives from decode until pack frees it."""
    return _holders(cfg, ('decode', 'classify', 'prune', 'pack'))


def videos_holding_canvases(cfg: Config) -> int:
    """A canvases block lives from pack until detect frees it (pack workers briefly hold both blocks)."""
    return _holders(cfg, ('pack', 'detect'))


def frames_block_bytes(info: VideoInfo, sample_rate: int) -> int:
    """Exact size of one video's frames block: its needed frames, BGR uint8."""
    _, _, needed = frame_selection(info.frame_count, sample_rate)
    return len(needed) * info.height * info.width * 3


def canvases_block_bytes(info: VideoInfo, sample_rate: int, tile_size: int, canvas_scale: float) -> int:
    """Estimated size of one video's canvases block: exact canvas size times an assumed collage count."""
    sampled, _, _ = frame_selection(info.frame_count, sample_rate)
    # Canvas pixel size exactly as pack computes it.
    canvas_h = max(1, int(round(info.height // tile_size * canvas_scale))) * tile_size
    canvas_w = max(1, int(round(info.width // tile_size * canvas_scale))) * tile_size
    # Room for CANVASES_PER_SAMPLED_FRAME collages per sampled frame, rounded up.
    collages = math.ceil(len(sampled) * CANVASES_PER_SAMPLED_FRAME)
    return collages * canvas_h * canvas_w * 3


def pool_sizes(cfg: Config, infos: list[VideoInfo]) -> tuple[PoolSize, PoolSize]:
    """The frames and canvases pools: a slot per video that can hold that block at once, sized for the largest video."""
    p = cfg.params
    frames_max = max(frames_block_bytes(i, p.sample_rate) for i in infos)
    canvases_max = max(canvases_block_bytes(i, p.sample_rate, p.tile_size, p.canvas_scale) for i in infos)
    return PoolSize(videos_holding_frames(cfg), frames_max), PoolSize(videos_holding_canvases(cfg), canvases_max)


def worst_case_shm_bytes(cfg: Config, infos: list[VideoInfo]) -> int:
    """Every frames holder and every canvases holder occupied by the largest video: the pools' total size."""
    return sum(size.count * size.slot_bytes for size in pool_sizes(cfg, infos))


def check_shm_budget(cfg: Config, infos: list[VideoInfo], shm_dir: str = SHM_DIR) -> None:
    """Refuse to start when the worst case cannot fit in free shared memory (PLAN.md 15A)."""
    check_pools_fit(pool_sizes(cfg, infos), shm_dir)


def check_pools_fit(sizes: tuple[PoolSize, PoolSize], shm_dir: str = SHM_DIR) -> None:
    """Refuse to start when the frames and canvases pools, every slot full, cannot fit in free shared memory."""
    frames_size, canvases_size = sizes
    worst = sum(size.count * size.slot_bytes for size in sizes)
    stat = os.statvfs(shm_dir)
    free = stat.f_bavail * stat.f_frsize
    if worst > free:
        raise StartupError(
            f'worst-case shared memory {worst / 2**30:.1f} GiB (up to {frames_size.count} videos holding frames, '
            f'{canvases_size.count} holding canvases) exceeds {free / 2**30:.1f} GiB free in {shm_dir}; '
            f'lower system.queue_maxsize or stage procs, or raise shm_size')


def probe_videos(videos_dir: str) -> tuple[list[str], list[VideoInfo]]:
    """The directory's videos, sorted, and each one's checked metadata."""
    videos = list_videos(videos_dir)
    return videos, [probe(v) for v in videos]


def copy_dummy(tmp: str, videos: list[str]) -> str:
    """The timing dummy: the last video under another path in tmp, so the pipeline treats it as any other video."""
    dummy = os.path.join(tmp, 'timing-dummy' + Path(videos[-1]).suffix)
    shutil.copyfile(videos[-1], dummy)
    return dummy


def create_pools(prefix: str, sizes: tuple[PoolSize, PoolSize]) -> frames.Stores:
    """The frames and canvases pools, every page allocated, before anything is timed."""
    frames_size, canvases_size = sizes
    return frames.Stores(frames.create_pool(prefix, 'frames', *frames_size),
                         frames.create_pool(prefix, 'canvases', *canvases_size))


def timed_results(results: Iterable[Tracked], dummy: str, videos: list[str]) -> tuple[float, dict[str, Tracked]]:
    """Time a run from its results: (last arrival minus the dummy's, each real video's result).

    results yields the dummy's result and every video's, in arrival order; the dummy is fed first (and kept first by
    DecodeGate), so its arrival starts the clock and N real videos span N intervals.
    """
    arrivals: list[float] = []
    out: dict[str, Tracked] = {}
    first = None
    for result in results:
        arrivals.append(time.perf_counter())
        first = result.video if first is None else first
        if result.video != dummy:
            out[result.video] = result
    # Every video must come back exactly once (the engine guarantees it; check before writing anything).
    if sorted(out) != videos or len(arrivals) != len(videos) + 1:
        raise RuntimeError(f'expected {len(videos)} results plus the dummy, got {len(arrivals)} '
                           f'covering {len(out)} videos')
    # The clock starts at the first arrival, so it must be the dummy's: then runtime_s spans exactly the real videos.
    if first != dummy:
        raise RuntimeError(f'the first result was {Path(first).name}, not the timing dummy: a real video overtook it, '
                           f'so runtime_s would not cover every real video')
    return arrivals[-1] - arrivals[0], out


def write_outputs(out_dir: str, results: dict[str, Tracked], infos: list[VideoInfo], runtime_s: float,
                  saved: bool) -> dict:
    """Each video's tracks, then summary.json (the contract callers read, so written last); returns the summary."""
    os.makedirs(out_dir, exist_ok=True)
    for video, result in results.items():
        save_tracking_results(result.frame_tracks, os.path.join(out_dir, Path(video).stem + '.jsonl'))
    summary = {'videos': len(infos), 'runtime_s': runtime_s,
               'frames': sum(i.frame_count for i in infos), 'saved': saved,
               'video_frames': {Path(i.path).stem: i.frame_count for i in infos}}
    with open(os.path.join(out_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    return summary


class DecodeGate:
    """Keeps the timing dummy's decoded frames ahead of every real video's when decode has several workers.

    The dummy is fed first, but two decode workers start it and the first real video together, and either can finish
    first.  wrap() gives decode a GatedQueue as its output queue: the dummy's message is written to the pipe at once and
    then opens the gate, and a real video's message waits for the gate before it is written.  Every message is written
    in the order put() is called, so the dummy's is in the pipe before any real video's; every later stage has one
    worker, which keeps that order, and the dummy's result arrives first (execute() checks it).  The gate starts closed
    and stays open once opened; rearm() closes it for the next dummy of a long-lived pipeline, while nothing is in
    flight, and open() lets through what is not a video (a shared pipeline's warm-up marker).  Stages built without
    wrap() (no dummy) run as before.
    """

    def __init__(self, dummy: str, is_dummy: Callable[[Any], bool] | None = None, wait_s: float = GATE_WAIT_S):
        self.dummy = dummy
        # A spawn-context event, shared with the decode workers through their output queue.
        self.event = mp.get_context('spawn').Event()
        # One factory for the gate's life, so every build wrapped by this gate shares it (profiling's shared pipelines
        # require each configuration's stage to be the same).  By default a message is the dummy's when its video is.
        self.queue = partial(gated_queue, self.event, is_dummy or partial(is_video, dummy), wait_s)

    def wrap(self, stages: list[Stage]) -> list[Stage]:
        """The stages with decode's output queue behind the gate; every other stage unchanged."""
        return [s._replace(out_queue=self.queue) if s.name == 'decode' else s for s in stages]

    def open(self) -> None:
        """Let every message through, until rearm()."""
        self.event.set()

    def rearm(self) -> None:
        """Close the gate for the next dummy (only while nothing is in flight)."""
        self.event.clear()


def is_video(video: str, message) -> bool:
    """Whether a decode output (anything with a .video path) belongs to video."""
    return message.video == video


def gated_queue(event, is_dummy: Callable[[Any], bool], wait_s: float, ctx, maxsize: int) -> 'GatedQueue':
    """A Stage.out_queue factory: the pipeline calls it with its context and queue size."""
    return GatedQueue(event, is_dummy, wait_s, maxsize, ctx=ctx)


class GatedQueue(mp_queues.Queue):
    """A bounded multiprocessing queue whose put() writes to the pipe itself, behind a gate (DecodeGate).

    multiprocessing.Queue.put only appends to a buffer that a background thread writes later, so a message put first
    can reach the pipe second.  Here put() takes a slot, pickles, and writes under the queue's write lock, as that
    thread does, before returning: pipe order is call order.  get() is inherited.  This uses the base class's private
    _sem, _wlock and _writer (unchanged since Python 3.4); __init__ checks they are there, so a Python that changed them
    fails at pipeline start, not mid-run.
    """

    def __init__(self, event, is_dummy: Callable[[Any], bool], wait_s: float, maxsize: int = 0, *, ctx):
        super().__init__(maxsize, ctx=ctx)
        for name in ('_sem', '_wlock', '_writer'):
            if getattr(self, name, None) is None:
                raise RuntimeError(f'GatedQueue needs multiprocessing.Queue.{name}, which this Python does not have')
        self._gate = (event, is_dummy, wait_s)
        # A bigger pipe, so a write never waits for the reader (GATE_PIPE_BYTES); Linux only.
        if hasattr(fcntl, 'F_SETPIPE_SZ'):
            fcntl.fcntl(self._writer.fileno(), fcntl.F_SETPIPE_SZ, GATE_PIPE_BYTES)

    def __getstate__(self):
        # Spawned workers get the gate with the queue.
        return super().__getstate__(), self._gate

    def __setstate__(self, state):
        base, self._gate = state
        super().__setstate__(base)

    def put(self, obj, block: bool = True, timeout: float | None = None) -> None:
        if self._closed:
            raise ValueError(f'Queue {self!r} is closed')
        event, is_dummy, wait_s = self._gate
        # The shutdown marker is never held; the dummy's message never waits.
        dummy = obj is not STOP and is_dummy(obj)
        # A real video waits before taking a slot, so waiting messages cannot fill the queue and keep the dummy out.
        if obj is not STOP and not dummy and not event.wait(wait_s):
            raise TimeoutError(f'{_video_of(obj)}: waited {wait_s:g} s for the timing dummy to leave decode')
        if not self._sem.acquire(block, timeout):
            raise queue.Full
        data = ForkingPickler.dumps(obj)
        with self._wlock:
            self._writer.send_bytes(data)
        # The dummy's message is in the pipe: every later write lands behind it.
        if dummy:
            event.set()


def _video_of(message) -> str:
    """A message's video for error reports (decode outputs carry .video; shared pipelines wrap them in a Job)."""
    inner = getattr(message, 'message', message)
    return str(getattr(inner, 'video', inner))[:300]


def execute(cfg: Config, videos_dir: str, out_dir: str,
            build: Callable[[Config, frames.Stores], list[Stage]] = build_stages, save_root: str | None = None,
            savers: dict | None = None) -> dict:
    """Validate, run timed, then write outputs.  Returns the runtime summary (also written to summary.json).

    save_root turns on per-stage saving (execution/save.py); savers replaces its saver functions (tests).
    """
    videos, infos = probe_videos(videos_dir)
    # Saving is opt-in; the dummy's results are never saved.
    wrap = None
    if save_root is not None:
        wrap = lambda stages, dummy: with_savers(stages, cfg, save_root, skip=dummy, savers=savers or SAVERS)
    return run_timed(videos, infos, out_dir, cfg.system.queue_maxsize, pool_sizes(cfg, infos), partial(build, cfg),
                     wrap=wrap, saved=save_root is not None)


def run_timed(videos: list[str], infos: list[VideoInfo], out_dir: str, queue_maxsize: int,
              sizes: tuple[PoolSize, PoolSize], build: Callable[[frames.Stores], list[Stage]],
              wrap: Callable[[list[Stage], str], list[Stage]] | None = None, saved: bool = False) -> dict:
    """The timing core, independent of any pipeline's config (execution and reference both run through it).

    Pools of sizes are allocated before anything is timed, build(stores) gives the stages, wrap(stages, dummy) may
    add to them (savers), and the run is timed from the dummy's result to the last one.  Writes the outputs.
    """
    check_pools_fit(sizes)
    os.makedirs(out_dir, exist_ok=True)

    tmp = tempfile.mkdtemp(prefix='execution-')
    prefix = frames.new_prefix()
    try:
        dummy = copy_dummy(tmp, videos)
        # Every frames and canvases block comes from these pools, allocated before anything is timed.
        stores = create_pools(prefix, sizes)
        # The decode gate keeps the dummy's frames ahead of every real video's out of decode.
        stages = DecodeGate(dummy).wrap(build(stores))
        if wrap is not None:
            stages = wrap(stages, dummy)
        runtime_s, results = timed_results(run(stages, [dummy, *videos], queue_maxsize), dummy, videos)
        # A clean run gives every slot back exactly once (a missing or double release is a lifetime bug).
        frames.check_returned(stores.frames)
        frames.check_returned(stores.canvases)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        # The pools (and, after a failure, anything else under the prefix) are freed whatever happened.
        frames.unlink_all(prefix)

    # Writing happens after the last arrival so it cannot slow the timed run.
    return write_outputs(out_dir, results, infos, runtime_s, saved=saved)


def main() -> int:
    args = parse_args()
    try:
        summary = execute(load_config(args.config), args.videos, args.out, save_root=args.save)
    except (StartupError, ConfigError) as e:
        print(f'error: {e}', file=sys.stderr)
        return 2
    print(json.dumps(summary))
    return 0


if __name__ == '__main__':
    sys.exit(main())
