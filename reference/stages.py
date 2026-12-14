"""
The reference pipeline's three stages, p002's computation run through execution's engine:

  decode    every frame of the video into one shared block (execution's decode at sample rate 1)
  detect    the detector on every frame (execution.operators.detect_frames), then free the frames
  track     execution's track stage (p060's tracker with trajectory interpolation)
"""

from functools import partial

from execution import frames, operators as ops
from execution.pipeline import Stage, Worker
from execution.stages import Detected, decode, track
from reference.config import ReferenceConfig


def decode_setup(stores: frames.Stores, worker: Worker) -> dict:
    # Sample rate 1: every frame is decoded and detected.
    return {'sample_rate': 1, 'frames': stores.frames}


def detect_setup(cfg: ReferenceConfig, stores: frames.Stores, worker: Worker) -> dict:
    return {'detector': ops.load_detector(cfg.detector.type, cfg.detector.options, cfg.batch_size),
            'batch_size': cfg.batch_size, 'frames': stores.frames}


def detect(state: dict, d: ops.Decoded) -> Detected:
    """p002: the detector on every frame; then free the frames."""
    detections = ops.detect_frames(state['detector'], d, state['batch_size'])
    # Detect is the frames' last user.
    frames.free(state['frames'], d.frames)
    return Detected(d.video, d.width, d.height, d.frame_count, detections)


def track_setup(cfg: ReferenceConfig, worker: Worker) -> dict:
    return {'tracker': cfg.tracker}


def build_stages(cfg: ReferenceConfig, stores: frames.Stores) -> list[Stage]:
    """decode -> detect -> track, with process counts and the GPU from cfg.system."""
    s = cfg.system.stages
    return [
        Stage('decode', partial(decode_setup, stores), decode, s['decode'].procs),
        Stage('detect', partial(detect_setup, cfg, stores), detect, s['detect'].procs, s['detect'].gpu),
        Stage('track', partial(track_setup, cfg), track, s['track'].procs),
    ]
