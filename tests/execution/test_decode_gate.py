"""execution/main.py's DecodeGate and the dummy-first check: the timing dummy's result must arrive first."""

import queue
import threading
import time
from functools import partial
from pathlib import Path

import pytest

from execution import main as m
from execution.pipeline import PipelineError, Stage, run
from tests.execution import fake_stages as fs
from tests.execution.test_main import cfg_with, write_video

DUMMY = '/videos/timing-dummy.avi'


@pytest.fixture
def videos(tmp_path) -> Path:
    d = tmp_path / 'videos'
    d.mkdir()
    for name, n in [('a.avi', 5), ('b.avi', 8), ('c.avi', 3)]:
        write_video(d / name, n)
    return d


def two_decode_workers(delays: dict) -> list[Stage]:
    """One stage, decode, with two workers that sleep per video name and return the video."""
    return [Stage('decode', fs.worker_setup, partial(fs.sleepy_echo, delays), 2)]


# ---------------------------------------------------------------- through execute()

def test_a_slow_dummy_still_arrives_first_with_two_decode_workers(tmp_path, videos):
    # The dummy's decode takes 1 s; real videos take none, so ungated they would finish first.
    summary = m.execute(cfg_with(tmp_path), str(videos), str(tmp_path / 'out'), build=fs.slow_dummy_build(1.0))
    assert summary['videos'] == 3
    # The real videos were held until the dummy left decode, so they all arrive after it: the window holds no 1 s wait.
    assert summary['runtime_s'] < 0.9


def test_execute_fails_when_a_real_video_overtakes_the_dummy(tmp_path, videos, monkeypatch):
    # Without the gate the same build lets a real video finish first; execute() must refuse to time that run.
    monkeypatch.setattr(m.DecodeGate, 'wrap', lambda self, stages: stages)
    with pytest.raises(RuntimeError, match='overtook'):
        m.execute(cfg_with(tmp_path), str(videos), str(tmp_path / 'out'), build=fs.slow_dummy_build(1.0))
    # Nothing was written for the refused run.
    assert not (tmp_path / 'out' / 'summary.json').exists()


# ---------------------------------------------------------------- the gate in a pipeline

def test_without_the_gate_a_fast_real_video_finishes_before_a_slow_dummy():
    stages = two_decode_workers({'timing-dummy.avi': 1.0})
    assert list(run(stages, [DUMMY, '/videos/a.avi', '/videos/b.avi'], queue_maxsize=2))[0] == '/videos/a.avi'


def test_with_the_gate_the_dummy_leaves_decode_first():
    stages = m.DecodeGate(DUMMY).wrap(two_decode_workers({'timing-dummy.avi': 1.0}))
    results = list(run(stages, [DUMMY, '/videos/a.avi', '/videos/b.avi'], queue_maxsize=2))
    assert results[0] == DUMMY and sorted(results[1:]) == ['/videos/a.avi', '/videos/b.avi']


def test_a_real_video_waiting_past_the_timeout_fails_the_run():
    # The dummy is never fed, so the gate never opens.
    stages = m.DecodeGate(DUMMY, wait_s=0.5).wrap(two_decode_workers({}))
    with pytest.raises(PipelineError, match='a.avi: waited 0.5 s for the timing dummy to leave decode'):
        list(run(stages, ['/videos/a.avi'], queue_maxsize=2))


def test_rearm_keeps_each_rounds_dummy_first_in_one_long_lived_pipeline():
    gate = m.DecodeGate(DUMMY)
    feed: queue.Queue = queue.Queue()
    stream = run(gate.wrap(two_decode_workers({'timing-dummy.avi': 1.0})), iter(feed.get, None), queue_maxsize=2)
    try:
        for round_ in range(2):
            # Each round: close the gate (nothing in flight), then the dummy and the real videos.
            gate.rearm()
            for video in (DUMMY, '/videos/a.avi', '/videos/b.avi'):
                feed.put(video)
            got = [next(stream) for _ in range(3)]
            assert got[0] == DUMMY, (round_, got)
    finally:
        feed.put(None)
        stream.close()


# ---------------------------------------------------------------- the worker side, in this process

def frames_of(state, video):
    return 'frames'


def test_the_dummys_worker_never_waits_and_opens_the_gate_later_from_a_timer_that_outlives_it():
    gate = m.DecodeGate(DUMMY, delay_s=0.2, wait_s=5.0)
    decode = gate.wrap([Stage('decode', fs.worker_setup, frames_of, 2)])[0].process
    start = time.perf_counter()
    assert decode(None, DUMMY) == 'frames'
    # Returned at once, gate still closed; a timer opens it about delay_s later.
    assert time.perf_counter() - start < 0.1 and not gate.event.is_set()
    # Not a daemon: a worker that exits right after the dummy still lets it fire.
    timers = [t for t in threading.enumerate() if isinstance(t, threading.Timer)]
    assert timers and not any(t.daemon for t in timers)
    assert gate.event.wait(2.0)


def test_the_gate_opens_even_when_the_dummys_worker_gets_no_more_videos():
    # One real video and two decode workers: the dummy's worker stops right after the dummy.
    stages = m.DecodeGate(DUMMY, wait_s=5.0).wrap(two_decode_workers({'timing-dummy.avi': 0.3}))
    results = list(run(stages, [DUMMY, '/videos/a.avi'], queue_maxsize=2))
    assert results == [DUMMY, '/videos/a.avi']


def test_a_real_videos_worker_returns_once_the_gate_is_open_and_times_out_otherwise():
    gate = m.DecodeGate(DUMMY, delay_s=0.1, wait_s=0.2)
    decode = gate.wrap([Stage('decode', fs.worker_setup, frames_of, 2)])[0].process
    with pytest.raises(TimeoutError, match='a.avi: waited 0.2 s'):
        decode(None, '/videos/a.avi')
    gate.event.set()
    assert decode(None, '/videos/a.avi') == 'frames'


def test_a_previous_rounds_timer_firing_after_rearm_does_not_open_the_new_round():
    gate = m.DecodeGate(DUMMY, delay_s=0.2, wait_s=5.0)
    decode = gate.wrap([Stage('decode', fs.worker_setup, frames_of, 2)])[0].process
    # The dummy leaves decode and its timer is pending; the next round starts before it fires.
    decode(None, DUMMY)
    gate.rearm()
    time.sleep(0.5)
    assert not gate.event.is_set()
    # The new round's own dummy opens it.
    decode(None, DUMMY)
    assert gate.event.wait(2.0)


def test_wrap_gives_every_build_the_same_gated_function():
    gate = m.DecodeGate(DUMMY)
    one = gate.wrap([Stage('decode', fs.worker_setup, fs.tag, 2)])
    two = gate.wrap([Stage('decode', fs.worker_setup, fs.tag, 2)])
    # Profiling's shared pipelines require each configuration's build to run the same process object.
    assert one[0].process is two[0].process
    # Another gate, or another original function, gets its own.
    assert m.DecodeGate(DUMMY).wrap(one)[0].process is not one[0].process
    assert gate.wrap([Stage('decode', fs.worker_setup, fs.timed_tag, 2)])[0].process is not one[0].process


def test_wrap_changes_only_the_decode_stage_and_rearm_closes_the_gate():
    stages = [Stage('decode', fs.worker_setup, fs.tag, 2), Stage('track', fs.worker_setup, fs.tag, 1)]
    gate = m.DecodeGate(DUMMY)
    wrapped = gate.wrap(stages)
    assert wrapped[1] is stages[1] and wrapped[0].process is not stages[0].process
    assert wrapped[0]._replace(process=stages[0].process) == stages[0]
    gate.event.set()
    gate.rearm()
    assert not gate.event.is_set()
