"""Pure-Python stages for engine tests; top-level so spawned workers can import them."""

import os
import signal
import time

import numpy as np

from execution import frames


def worker_setup(worker):
    """State is just the worker's identity."""
    return worker


def failing_setup(worker):
    raise RuntimeError(f'setup exploded in {worker.stage}')


def tag(state, msg):
    """Append (stage, worker index) to the message's path."""
    return {**msg, 'path': [*msg['path'], (state.stage, state.index)]}


def fail_on(target, state, msg):
    """Raise on one specific input; tag everything else."""
    if msg['id'] == target:
        raise ValueError(f'bad input {target}')
    return tag(state, msg)


def kill_on(target, state, msg):
    """SIGKILL this worker on one specific input (no report, like an OOM kill)."""
    if msg['id'] == target:
        os.kill(os.getpid(), signal.SIGKILL)
    return tag(state, msg)


def return_none(state, msg):
    return None


def report_gpu(state, msg):
    """Record what the worker sees as its GPU."""
    return {**msg, 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'gpu': state.gpu}


def count_then_tag(counter, state, msg):
    """Increment a shared counter as each message is processed."""
    with counter.get_lock():
        counter.value += 1
    return tag(state, msg)


def slow_count_then_tag(counter, delay_s, state, msg):
    """Like count_then_tag, after sleeping delay_s (a slow downstream stage)."""
    time.sleep(delay_s)
    return count_then_tag(counter, state, msg)


def make_block(prefix, state, msg):
    """Write the message id into a new shared block and pass the handle on."""
    with frames.create(prefix, (4, 4), 'uint8') as m:
        m.array[:] = msg['id']
    return {**msg, 'block': m.block}


def read_and_free_block(state, msg):
    """Read the block back, free it, and report the value seen."""
    with frames.attach(msg['block']) as m:
        value = int(m.array.max())
    frames.unlink(msg['block'])
    return {**msg, 'value': value}


def read_and_keep_block(state, msg):
    """Read the block back but forget to free it (a lifetime bug)."""
    with frames.attach(msg['block']) as m:
        value = int(m.array.max())
    return {**msg, 'value': value}


def make_from_store(store, state, msg):
    """Write the message id into a block from store (a prefix or a Pool) and pass the handle on."""
    with frames.new_block(store, (4, 4), 'uint8') as m:
        m.array[:] = msg['id']
    return {**msg, 'block': m.block}


def read_and_free_to_store(store, state, msg):
    """Read the block back, give it back to its store, and report the value seen."""
    with frames.attach(msg['block']) as m:
        value = int(m.array.max())
    frames.free(store, msg['block'])
    return {**msg, 'value': value}


def make_block_then_fail(prefix, target, state, msg):
    """Create a block, then fail on one input after the block exists."""
    out = make_block(prefix, state, msg)
    if msg['id'] == target:
        raise ValueError('failed after creating a block')
    return out


def sleep_then_tag(delay_s, state, msg):
    time.sleep(delay_s)
    return tag(state, msg)


def np_payload(state, msg):
    """Return a numpy array, to check ordinary pickled payloads pass through."""
    return {**msg, 'array': np.full(3, msg['id'])}


def fake_tracked(state, video):
    """Stand-in for the whole pipeline: one track per video, tagged with the video's frame count."""
    from execution.stages import Tracked
    import cv2
    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return Tracked(video, {0: [[1.0, 0.0, 0.0, 10.0, float(n)]]})


def fake_build(cfg, stores):
    """build_stages replacement for main tests: one two-process stage named decode (so execute() gates it), no models."""
    from execution.pipeline import Stage
    return [Stage('decode', worker_setup, fake_tracked, 2)]


def sleepy(delays, state, video):
    """Sleep the video's delay (by file name, 0 when absent), then answer like fake_tracked."""
    time.sleep(delays.get(os.path.basename(video), 0.0))
    return fake_tracked(state, video)


def sleepy_echo(delays, state, video):
    """Sleep the video's delay (by name, 0 when absent), then return the video itself."""
    time.sleep(delays.get(os.path.basename(video), 0.0))
    return video


def slow_dummy_build(delay_s):
    """build_stages replacement: two decode workers where the timing dummy takes delay_s and real videos none."""
    from functools import partial
    from execution.pipeline import Stage

    def build(cfg, stores):
        return [Stage('decode', worker_setup, partial(sleepy, {'timing-dummy.avi': delay_s}), 2)]
    return build


def fan_out(state, msg):
    """One output per child, msg['n'] of them (possibly none), each tagged with its child index."""
    return [{**tag(state, msg), 'child': i} for i in range(msg['n'])]


def timed_tag(state, msg):
    """Tag, recording how long process itself took (start and end inside process)."""
    start = time.perf_counter()
    out = tag(state, msg)
    return {**out, 'process_s': time.perf_counter() - start}


def save_json(directory, msg):
    """Saver: one JSON file per message, named by id (and child when present)."""
    import json
    name = f"{msg['id']}" + (f"-{msg['child']}" if 'child' in msg else '')
    with open(os.path.join(directory, f'{name}.json'), 'w') as f:
        json.dump({k: v for k, v in msg.items() if k != 'path'}, f)


def slow_save_json(directory, delay_s, msg):
    """Saver that takes delay_s per message before writing."""
    time.sleep(delay_s)
    save_json(directory, msg)


def failing_save(target, msg):
    """Saver that raises on one message."""
    if msg['id'] == target:
        raise OSError(f'disk full on {target}')


def none_in_fan_out(state, msg):
    """A fan-out stage that wrongly emits None among its outputs."""
    return [tag(state, msg), None]


def fake_build_track(cfg, stores):
    """fake_build with the stage named 'track', so execution's track saver attaches to it (one worker: only decode
    is gated, so a later stage keeps the dummy first only with a single worker)."""
    from execution.pipeline import Stage
    return [Stage('track', worker_setup, fake_tracked, 1)]


def fake_build_leaking_a_slot(cfg, stores):
    """fake_build whose one stage takes a frames slot per video and never gives it back."""
    from functools import partial
    from execution.pipeline import Stage
    return [Stage('fake', worker_setup, partial(take_slot_then_track, stores.frames), 1)]


def take_slot_then_track(pool, state, video):
    """Take a frames slot and forget it (a lifetime bug), then answer like fake_tracked."""
    with frames.acquire(pool, (1,), 'uint8'):
        pass
    return fake_tracked(state, video)


def record_saved(directory, params, skip, msg):
    """Saver stand-in with the real savers' signature: one marker file per saved video, skipping `skip`."""
    if msg.video == skip:
        return
    with open(os.path.join(directory, os.path.basename(msg.video) + '.saved'), 'w') as f:
        f.write(params['tracker'])


def failing_saver(target, directory, params, skip, msg):
    """Saver stand-in that raises on one video."""
    if os.path.basename(msg.video) == target:
        raise OSError(f'disk full on {target}')


def prune_without_solution(state, video):
    """A prune whose solve stopped at its time limit with no solution: check_solved must fail the run."""
    from tetris.sample.ilp.gurobi import ILPResult, check_solved
    check_solved(ILPResult(set(), 1.0, 1.0, status=9, sol_count=0), video)
    return video
