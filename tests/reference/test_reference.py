"""reference/: the reference pipeline's config, pool sizing, and detect stage (fake detector, no GPU)."""

import numpy as np
import pytest

from execution import frames, operators as ops
from execution.config import ConfigError, StageSystem, System
from execution.main import frames_block_bytes, probe_videos
from reference import main as rm, stages as rs
from reference.config import ReferenceConfig, parse_reference_config
from tests.execution.test_main import write_video

SYSTEM = {'queue_maxsize': 2, 'stages': {'decode': {'procs': 2}, 'detect': {'procs': 1, 'gpu': 0},
                                         'track': {'procs': 1}}}


def doc(**extra) -> dict:
    return {'detector': {'type': 'retina', 'config_path': '/'}, 'tracker': 'bytetrackcython', 'system': SYSTEM,
            **extra}


# ---------------------------------------------------------------- config

def test_the_default_batch_size_is_p002s_one_frame_per_call():
    cfg = parse_reference_config(doc())
    assert cfg.batch_size == 1 and cfg.tracker == 'bytetrackcython' and cfg.detector.type == 'retina'
    assert set(cfg.system.stages) == {'decode', 'detect', 'track'}


def test_a_batch_size_can_be_set():
    assert parse_reference_config(doc(batch_size=4)).batch_size == 4


@pytest.mark.parametrize('batch_size', [0, -1, True, 1.5, '4'])
def test_a_bad_batch_size_is_refused(batch_size):
    with pytest.raises(ConfigError, match='batch_size'):
        parse_reference_config(doc(batch_size=batch_size))


@pytest.mark.parametrize('change, match', [
    # Tetris's knobs have no place in the reference pipeline.
    ({'classifier': 'C'}, 'unknown keys'),
    ({'tracker': None}, 'tracker'),
    ({'detector': {'type': 'nope'}}, 'detector.type'),
    ({'detector': {'type': 'retina', 'config_path': '/does/not/exist'}}, 'does not exist'),
    # Exactly decode, detect, track: none missing, no Tetris stage.
    ({'system': {'queue_maxsize': 2, 'stages': {'decode': {'procs': 1}, 'detect': {'procs': 1, 'gpu': 0}}}},
     'missing keys'),
    ({'system': {**SYSTEM, 'stages': {**SYSTEM['stages'], 'pack': {'procs': 1}}}}, 'unknown keys'),
    # Detect runs on a GPU; decode and track do not.
    ({'system': {**SYSTEM, 'stages': {**SYSTEM['stages'], 'detect': {'procs': 1}}}}, 'gpu: required'),
    ({'system': {**SYSTEM, 'stages': {**SYSTEM['stages'], 'track': {'procs': 1, 'gpu': 0}}}}, 'gpu: not allowed'),
    ({'system': {**SYSTEM, 'stages': {**SYSTEM['stages'], 'decode': {'procs': 0}}}}, 'procs'),
    ({'system': {**SYSTEM, 'queue_maxsize': 0}}, 'queue_maxsize'),
])
def test_a_malformed_config_is_refused(change, match):
    with pytest.raises(ConfigError, match=match):
        parse_reference_config(doc(**change))


# ---------------------------------------------------------------- pool sizing

def cfg(decode=2, detect=1, queue_maxsize=2, batch_size=1) -> ReferenceConfig:
    stages = {'decode': StageSystem(decode, None), 'detect': StageSystem(detect, 0), 'track': StageSystem(1, None)}
    return ReferenceConfig(parse_reference_config(doc()).detector, 'bytetrackcython', batch_size,
                           System(queue_maxsize, stages))


@pytest.mark.parametrize('decode, detect, queue_maxsize', [(2, 1, 2), (1, 1, 1), (3, 2, 4)])
def test_frames_are_held_from_decode_until_detect(decode, detect, queue_maxsize):
    # One per decode and detect worker, plus the one queue between them full.
    assert rm.videos_holding_frames(cfg(decode, detect, queue_maxsize)) == decode + detect + queue_maxsize


def test_each_frames_slot_holds_every_frame_of_the_largest_video_and_there_are_no_canvases(tmp_path):
    for name, n in [('a.avi', 5), ('b.avi', 8)]:
        write_video(tmp_path / name, n)
    _, infos = probe_videos(str(tmp_path))
    frames_size, canvases_size = rm.pool_sizes(cfg(), infos)
    assert frames_size == (5, 8 * 24 * 32 * 3) == (5, max(frames_block_bytes(i, 1) for i in infos))
    assert canvases_size == (1, 0)


# ---------------------------------------------------------------- detect stage

class Calls:
    """A fake detector backend: frame k's boxes are [[k, k, k + 1, k + 1, 0.9]]; every call is recorded."""

    def __init__(self):
        self.single, self.batches = [], []

    @staticmethod
    def boxes(image):
        # write_video encodes frame k as pixel value 5k; MJPG shifts it by a little, so round.
        k = float(round(image.mean() / 5))
        return np.array([[k, k, k + 1, k + 1, 0.9]])

    def detect(self, image, detector):
        self.single.append(image.shape)
        return self.boxes(image)

    def detect_batch(self, images, detector):
        self.batches.append(len(images))
        return [self.boxes(i) for i in images]


@pytest.fixture
def decoded(tmp_path):
    """One 10-frame video decoded into a one-slot pool, as the reference pipeline's decode stage does."""
    video = write_video(tmp_path / 'v.avi', 10)
    _, infos = probe_videos(str(tmp_path))
    prefix = frames.new_prefix()
    pool = frames.create_pool(prefix, 'frames', 1, frames_block_bytes(infos[0], 1))
    try:
        yield ops.decode_video(video, pool, 1), pool
    finally:
        frames.unlink_all(prefix)


@pytest.mark.parametrize('batch_size, single, batches', [(1, 10, []), (4, 0, [4, 4, 2]), (16, 0, [10])])
def test_detect_runs_the_detector_on_every_frame_and_frees_the_frames(decoded, monkeypatch, batch_size, single,
                                                                       batches):
    d, pool = decoded
    calls = Calls()
    monkeypatch.setattr(ops, 'detect', calls.detect)
    monkeypatch.setattr(ops, 'detect_batch', calls.detect_batch)
    out = rs.detect({'detector': object(), 'batch_size': batch_size, 'frames': pool}, d)
    # Batch 1 is p002's per-frame detect(); larger sizes go through detect_batch in order.
    assert len(calls.single) == single and calls.batches == batches
    assert (out.video, out.width, out.height, out.frame_count) == (d.video, 32, 24, 10)
    # Every frame has its own boxes, keyed by its index in the video.
    assert sorted(out.detections) == list(range(10))
    assert all(out.detections[k] == [[k, k, k + 1, k + 1, 0.9]] for k in range(10))
    # Detect is the frames' last user: the slot is back.
    frames.check_returned(pool)


def test_no_boxes_from_the_detector_is_an_empty_list(decoded, monkeypatch):
    d, pool = decoded
    monkeypatch.setattr(ops, 'detect', lambda image, detector: None)
    out = rs.detect({'detector': object(), 'batch_size': 1, 'frames': pool}, d)
    assert out.detections == {k: [] for k in range(10)}
    frames.check_returned(pool)


def test_the_pipeline_is_decode_detect_track_on_the_configured_workers():
    built = rs.build_stages(cfg(decode=3, detect=1), frames.Stores('p', 'p'))
    assert [(s.name, s.procs, s.gpu) for s in built] == [('decode', 3, None), ('detect', 1, 0), ('track', 1, None)]

