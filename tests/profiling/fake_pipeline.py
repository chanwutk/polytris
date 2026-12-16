"""Stand-in stages with execution's stage names, for profiling/shared.py's tests; top-level so spawned workers import them.

Each stage's setup records itself in an event log and returns a state naming the configuration it was built for (its
swept parameters); each process appends (stage, state) to the message, so the final tracks show which configuration's
state every stage used.  decode takes a frames slot and pack gives it back, like the real stages.  All writers append
one line at a time to one log file (O_APPEND), so the log is a total order of events across processes.
"""

import json
import os
import time
from functools import partial
from pathlib import Path
from typing import NamedTuple

from execution import frames
from execution.pipeline import Stage
from execution.stages import Tracked


class Msg(NamedTuple):
    """What travels between the fake stages; like execution's Decoded, it names its video (the decode gate reads it)."""
    video: str
    block: frames.Block
    seen: list


def tag_of(cfg) -> str:
    """The swept parameters that may differ inside one pipeline: unique per configuration of a pipeline."""
    p = cfg.params
    return f'{p.relevance_threshold}/{p.mistrack_tolerance}/{p.tile_padding}/{p.tracker}'


def log(log_path: str, *fields) -> None:
    """Append one event line (a single write, so lines from different processes never interleave)."""
    with open(log_path, 'a') as f:
        f.write(' '.join(str(x) for x in fields) + '\n')


def setup_stage(log_path: str, stage: str, cfg, extra: dict, worker) -> dict:
    """Record the setup call and return this configuration's state."""
    log(log_path, 'setup', stage, worker.index, tag_of(cfg), os.getpid())
    return {'log': log_path, 'stage': stage, 'tag': tag_of(cfg), **extra}


def fail_setup(stage: str, worker) -> dict:
    raise RuntimeError(f'{stage} setup failed (a model that will not load)')


def decode(state: dict, video: str) -> Msg:
    """Begin a video: log it, take a frames slot, start its list of (stage, configuration tag).

    The timing dummy takes dummy_decode_s, so without the decode gate a real video would leave decode first.
    """
    log(state['log'], 'begin', state['tag'], Path(video).name)
    if Path(video).name.startswith('timing-dummy'):
        time.sleep(state['dummy_decode_s'])
    with frames.new_block(state['frames'], (2, 2), 'uint8') as m:
        m.array[:] = 1
    return Msg(video, m.block, [('decode', state['tag'])])


def middle(state: dict, msg: Msg) -> Msg:
    """classify, prune, detect: record which configuration's state processed the message."""
    if state.get('fail_on') == (state['tag'], Path(msg.video).name):
        raise ValueError(f'{state["stage"]} failed on {msg.video}')
    return msg._replace(seen=[*msg.seen, (state['stage'], state['tag'])])


def pack(state: dict, msg: Msg) -> Msg:
    """Give the frames slot back (unless leaking on purpose) and record the configuration."""
    if not state.get('leak'):
        frames.free(state['frames'], msg.block)
    return middle(state, msg)


def track(state: dict, msg: Msg) -> Tracked:
    """Finish a video: sleep the configuration's delay, log it, and encode what every stage saw in the tracks."""
    time.sleep(state['delay_s'])
    seen = [*msg.seen, ('track', state['tag'])]
    log(state['log'], 'done', state['tag'], Path(msg.video).name, json.dumps(seen))
    # The tracks depend only on the configuration and the video's name, so repeats are byte-identical.
    return Tracked(msg.video, {0: [[float(len(Path(msg.video).name)), float(len(seen))]]})


def build(log_path: str, delay_by_tracker: dict | None = None, leak: bool = False, fail_on: tuple | None = None,
          fail_setup_of: str | None = None, extra_stage: str | None = None, fan_out: bool = False,
          dummy_decode_s: float = 0.0):
    """A build_stages stand-in for run_pipeline: build(cfg, stores) -> stages named as execution's, with the
    generated configs' workers (2 decode, 1 elsewhere)."""
    delays = delay_by_tracker or {}

    def make(cfg, stores) -> list[Stage]:
        def stage(name, process, procs, **extra):
            setup = partial(setup_stage, log_path, name, cfg, extra)
            if name == fail_setup_of:
                setup = partial(fail_setup, name)
            return Stage(name, setup, process, procs, fan_out=fan_out and name == 'track')

        stages = [stage('decode', decode, 2, frames=stores.frames, dummy_decode_s=dummy_decode_s),
                  stage('classify', middle, 1, fail_on=fail_on)]
        if cfg.use_prune:
            stages.append(stage('prune', middle, 1, fail_on=fail_on))
        stages += [stage('pack', pack, 1, frames=stores.frames, leak=leak, fail_on=fail_on),
                   stage('detect', middle, 1, fail_on=fail_on),
                   stage('track', track, 1, delay_s=delays.get(cfg.params.tracker, 0.0))]
        if extra_stage is not None:
            stages.append(stage(extra_stage, middle, 1))
        return stages

    return make


def count(msg) -> dict:
    """The stand-in stages' counter: the video each output belongs to, so tests can check counts reach the right line."""
    return {'video': Path(msg.video).name}


# A counter for every stand-in stage (they share execution's stage names), passed to run_pipeline as counters.
COUNTERS = dict.fromkeys(('decode', 'classify', 'prune', 'pack', 'detect', 'track'), count)


def events(log_path: str) -> list[list[str]]:
    """The event log's lines, split into fields (the last field of a 'done' line is JSON)."""
    out = []
    for line in Path(log_path).read_text().splitlines():
        head, _, rest = line.partition(' [')
        out.append(head.split(' ') + ([f'[{rest}'] if rest else []))
    return out
