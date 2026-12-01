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
arrive first: decode may have several workers, so a DecodeGate holds real videos' frames until the dummy's are out
of decode, every later stage's single worker keeps that order, and a run whose first result is not the dummy's
fails.  The dummy's result is discarded and its copy deleted.  Outputs are written only after the last arrival.
Every shared block of the run comes from two pools (frames, canvases) allocated before the dummy starts,
so the timed run allocates no shared memory (execution/frames.py, "Pools").
"""

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import time
from collections import Counter
from functools import partial
from pathlib import Path
from typing import Callable, Iterable, NamedTuple

import cv2
import multiprocessing as mp

from execution import frames
from execution.config import Config, ConfigError, load_config
from execution.pipeline import Stage, run
from execution.save import SAVERS, with_savers
from execution.stages import Tracked, build_stages, frame_selection
from tetris.utilities import save_tracking_results

VIDEO_EXTENSIONS = ('.mp4', '.avi', '.mov', '.mkv')
SHM_DIR = '/dev/shm'
# How long after the timing dummy leaves decode the decode gate opens: time for the queue's background thread to send
# the dummy's frames, so they reach classify ahead of any real video's (DecodeGate).
GATE_DELAY_S = 0.1
# How long a real video's decode worker waits for the gate before failing the run (the dummy failed or hung).
GATE_WAIT_S = 600.0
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
    worst = worst_case_shm_bytes(cfg, infos)
    stat = os.statvfs(shm_dir)
    free = stat.f_bavail * stat.f_frsize
    if worst > free:
        raise StartupError(
            f'worst-case shared memory {worst / 2**30:.1f} GiB (up to {videos_holding_frames(cfg)} videos holding frames, '
            f'{videos_holding_canvases(cfg)} holding canvases) exceeds {free / 2**30:.1f} GiB free in {shm_dir}; '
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
    first.  Gated decode workers share one event: the worker that decoded the dummy sets it delay_s later (from a
    timer thread, so its own result goes out at once and the queue's background thread has time to send it), and a
    worker that decoded a real video waits for it before handing its result on.  Every later stage has one worker,
    which keeps that order, so the dummy's result arrives first (execute() checks it).  Once set the event stays set,
    so no later video waits.  rearm() clears it for the next dummy of a long-lived pipeline, while nothing is in
    flight; it also starts a new generation, so a previous dummy's timer that fires late cannot open the new round's
    gate.  Stages built without wrap() (no dummy) run as before.
    """

    def __init__(self, dummy: str, delay_s: float = GATE_DELAY_S, wait_s: float = GATE_WAIT_S):
        self.dummy, self.delay_s, self.wait_s = dummy, delay_s, wait_s
        ctx = mp.get_context('spawn')
        # A spawn-context event and round counter, handed to the decode workers when they start.
        self.event = ctx.Event()
        self.generation = ctx.Value('q', 0)
        # One gated function per original decode function, so every build wrapped by this gate shares it (profiling's
        # shared pipelines require each configuration's stage to run the same process).
        self._gated: dict[Callable, Callable] = {}

    def wrap(self, stages: list[Stage]) -> list[Stage]:
        """The stages with decode's process behind the gate; every other stage unchanged."""
        return [s._replace(process=self._gated_process(s.process)) if s.name == 'decode' else s for s in stages]

    def _gated_process(self, process: Callable) -> Callable:
        """The gated version of a decode process, made once per process."""
        if process not in self._gated:
            self._gated[process] = partial(gated_decode, self.event, self.generation, self.dummy, self.delay_s,
                                           self.wait_s, process)
        return self._gated[process]

    def rearm(self) -> None:
        """Close the gate for the next dummy (only while nothing is in flight), in a new generation."""
        # Under the counter's lock, so a pending timer either opened the old round before this or sees the new one.
        with self.generation.get_lock():
            self.generation.value += 1
            self.event.clear()


def _open_gate(event, generation, round_: int) -> None:
    """The dummy's timer: open the gate, unless rearm() has started another round since the dummy left decode."""
    with generation.get_lock():
        if generation.value == round_:
            event.set()


def gated_decode(event, generation, dummy: str, delay_s: float, wait_s: float, process: Callable, state, video: str):
    """decode's process behind the gate: the dummy's worker opens it, a real video's worker waits for it."""
    decoded = process(state, video)
    if video == dummy:
        # Open the gate a moment after this result is handed on.  Not a daemon thread: when this worker gets no more
        # videos it exits right away, and the interpreter waits for the timer (at most delay_s) instead of killing it
        # unfired, which would leave the other decode workers waiting on a gate that never opens.
        timer = threading.Timer(delay_s, _open_gate, args=(event, generation, generation.value))
        timer.start()
    elif not event.wait(wait_s):
        # The dummy never left decode (it failed or hung): fail rather than wait forever.
        raise TimeoutError(f'{video}: waited {wait_s:g} s for the timing dummy to leave decode')
    return decoded


def execute(cfg: Config, videos_dir: str, out_dir: str,
            build: Callable[[Config, frames.Stores], list[Stage]] = build_stages, save_root: str | None = None,
            savers: dict | None = None) -> dict:
    """Validate, run timed, then write outputs.  Returns the runtime summary (also written to summary.json).

    save_root turns on per-stage saving (execution/save.py); savers replaces its saver functions (tests).
    """
    videos, infos = probe_videos(videos_dir)
    check_shm_budget(cfg, infos)
    os.makedirs(out_dir, exist_ok=True)

    tmp = tempfile.mkdtemp(prefix='execution-')
    prefix = frames.new_prefix()
    try:
        dummy = copy_dummy(tmp, videos)
        # Every frames and canvases block comes from these pools, allocated before anything is timed.
        stores = create_pools(prefix, pool_sizes(cfg, infos))
        # The decode gate keeps the dummy's frames ahead of every real video's out of decode.
        stages = DecodeGate(dummy).wrap(build(cfg, stores))
        # Saving is opt-in; the dummy's results are never saved.
        if save_root is not None:
            stages = with_savers(stages, cfg, save_root, skip=dummy, savers=savers or SAVERS)
        runtime_s, results = timed_results(run(stages, [dummy, *videos], cfg.system.queue_maxsize), dummy, videos)
        # A clean run gives every slot back exactly once (a missing or double release is a lifetime bug).
        frames.check_returned(stores.frames)
        frames.check_returned(stores.canvases)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        # The pools (and, after a failure, anything else under the prefix) are freed whatever happened.
        frames.unlink_all(prefix)

    # Writing happens after the last arrival so it cannot slow the timed run.
    return write_outputs(out_dir, results, infos, runtime_s, saved=save_root is not None)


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
