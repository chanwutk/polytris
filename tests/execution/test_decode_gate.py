"""execution/main.py's DecodeGate, its GatedQueue, and the dummy-first check: the timing dummy's result must arrive first."""

import fcntl
import multiprocessing as mp
import operator
import queue
import threading
import time
from functools import partial
from pathlib import Path

import pytest

from execution import main as m
from execution.pipeline import STOP, PipelineError, Stage, run
from tests.execution import fake_stages as fs
from tests.execution.test_main import cfg_with, write_video

DUMMY = '/videos/timing-dummy.avi'
CTX = mp.get_context('spawn')


@pytest.fixture
def videos(tmp_path) -> Path:
    d = tmp_path / 'videos'
    d.mkdir()
    for name, n in [('a.avi', 5), ('b.avi', 8), ('c.avi', 3)]:
        write_video(d / name, n)
    return d


def string_gate(**kw) -> m.DecodeGate:
    """A gate for stand-in decode stages whose outputs are the video paths themselves."""
    return m.DecodeGate(DUMMY, partial(operator.eq, DUMMY), **kw)


def two_decode_workers(delays: dict) -> list[Stage]:
    """One stage, decode, with two workers that sleep per video name and return the video."""
    return [Stage('decode', fs.worker_setup, partial(fs.sleepy_echo, delays), 2)]


def put_in(q, message) -> None:
    """A spawned process's put (top level, so it can be spawned)."""
    q.put(message)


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
    stages = string_gate().wrap(two_decode_workers({'timing-dummy.avi': 1.0}))
    results = list(run(stages, [DUMMY, '/videos/a.avi', '/videos/b.avi'], queue_maxsize=2))
    assert results[0] == DUMMY and sorted(results[1:]) == ['/videos/a.avi', '/videos/b.avi']


def test_the_gate_opens_even_when_the_dummys_worker_gets_no_more_videos():
    # One real video and two decode workers: the dummy's worker stops right after the dummy (the old timer's bug).
    stages = string_gate(wait_s=5.0).wrap(two_decode_workers({'timing-dummy.avi': 0.3}))
    assert list(run(stages, [DUMMY, '/videos/a.avi'], queue_maxsize=2)) == [DUMMY, '/videos/a.avi']


def test_a_real_video_waiting_past_the_timeout_fails_the_run():
    # The dummy is never fed, so the gate never opens.
    stages = string_gate(wait_s=0.5).wrap(two_decode_workers({}))
    with pytest.raises(PipelineError, match='a.avi: waited 0.5 s for the timing dummy to leave decode'):
        list(run(stages, ['/videos/a.avi'], queue_maxsize=2))


def test_rearm_keeps_each_rounds_dummy_first_in_one_long_lived_pipeline():
    gate = string_gate()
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


def test_wrap_gives_decode_the_gates_one_queue_factory_and_changes_nothing_else():
    stages = [Stage('decode', fs.worker_setup, fs.tag, 2), Stage('track', fs.worker_setup, fs.tag, 1)]
    gate = string_gate()
    one, two = gate.wrap(stages), gate.wrap(stages)
    assert one[1] is stages[1] and one[0]._replace(out_queue=None) == stages[0]
    # Profiling's shared pipelines require each configuration's build to have the same stage.
    assert one[0].out_queue is two[0].out_queue is gate.queue
    assert string_gate().queue is not gate.queue


def test_the_default_dummy_test_reads_the_decode_outputs_video():
    gate = m.DecodeGate(DUMMY)
    q = gate.queue(CTX, 2)
    # Any decode output with .video counts: execution's Decoded, the stand-ins' Tracked.
    assert m.is_video(DUMMY, m.Tracked(DUMMY, {})) and not m.is_video(DUMMY, m.Tracked('/videos/a.avi', {}))
    q.put(m.Tracked(DUMMY, {}))
    assert gate.event.is_set()


# ---------------------------------------------------------------- the queue, in this process

def test_the_dummys_message_is_in_the_pipe_when_put_returns_and_opens_the_gate():
    gate = string_gate()
    q = gate.queue(CTX, 2)
    q.put(DUMMY)
    assert gate.event.is_set()
    # A plain multiprocessing.Queue may not have sent it yet (its background thread writes later); this one has.
    assert q.get(block=False) == DUMMY


def test_a_real_video_waits_for_the_gate_and_times_out_while_stop_markers_pass():
    gate = string_gate(wait_s=0.2)
    q = gate.queue(CTX, 4)
    start = time.perf_counter()
    with pytest.raises(TimeoutError, match='/videos/a.avi: waited 0.2 s'):
        q.put('/videos/a.avi')
    assert time.perf_counter() - start >= 0.2
    # The shutdown marker is never held.
    q.put(STOP)
    assert q.get(block=False) is STOP
    # Once open (here by hand), real videos go straight through.
    gate.open()
    q.put('/videos/a.avi')
    assert q.get(block=False) == '/videos/a.avi'


def test_a_waiting_real_video_holds_no_slot_so_the_dummy_still_gets_in():
    # A one-slot queue: if the waiting real video had taken the slot, the dummy's put would raise queue.Full.
    gate = string_gate(wait_s=5.0)
    q = gate.queue(CTX, 1)
    waiting = threading.Thread(target=q.put, args=('/videos/a.avi',))
    waiting.start()
    time.sleep(0.2)
    q.put(DUMMY, timeout=1.0)
    # The dummy is first; taking it frees the slot for the real video.
    assert q.get(timeout=1.0) == DUMMY
    assert q.get(timeout=5.0) == '/videos/a.avi'
    waiting.join(5.0)


def test_messages_leave_in_the_order_they_were_put():
    gate = string_gate()
    q = gate.queue(CTX, 8)
    for message in (DUMMY, '/videos/a.avi', '/videos/b.avi', STOP, '/videos/c.avi'):
        q.put(message)
    assert [q.get(block=False) for _ in range(5)] == [DUMMY, '/videos/a.avi', '/videos/b.avi', STOP, '/videos/c.avi']


def test_the_queue_is_bounded_like_a_plain_one():
    gate = string_gate()
    gate.open()
    q = gate.queue(CTX, 2)
    q.put('/videos/a.avi')
    q.put('/videos/b.avi')
    with pytest.raises(queue.Full):
        q.put('/videos/c.avi', timeout=0.1)


def test_a_spawned_worker_shares_the_gate_and_the_pipe():
    gate = string_gate()
    q = gate.queue(CTX, 2)
    p = CTX.Process(target=put_in, args=(q, DUMMY))
    p.start()
    p.join(30)
    assert p.exitcode == 0
    # The worker's put opened the parent's gate and wrote to the parent's pipe.
    assert gate.event.is_set() and q.get(timeout=5.0) == DUMMY


def test_the_pipe_is_widened_so_a_write_never_waits_for_the_reader():
    q = string_gate().queue(CTX, 2)
    if not hasattr(fcntl, 'F_GETPIPE_SZ'):
        pytest.skip('pipe sizes are Linux only')
    assert fcntl.fcntl(q._writer.fileno(), fcntl.F_GETPIPE_SZ) == m.GATE_PIPE_BYTES


def test_a_python_without_the_queue_internals_is_refused_at_start(monkeypatch):
    real = m.mp_queues.Queue.__init__

    def without_wlock(self, *args, **kwargs):
        real(self, *args, **kwargs)
        self._wlock = None
    monkeypatch.setattr(m.mp_queues.Queue, '__init__', without_wlock)
    with pytest.raises(RuntimeError, match='needs multiprocessing.Queue._wlock'):
        string_gate().queue(CTX, 2)
