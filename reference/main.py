#!/usr/local/bin/python
"""
Run the reference pipeline (p002: detector on every frame, then the tracker) over a directory of videos, timed
exactly as execution.main times Tetris (the same dummy, decode gate, pools, and clock: execution.main.run_timed).

    python -m reference.main --config <yaml> --videos <dir> --out <dir>

Writes <out>/<video stem>.jsonl per video (p060's tracking format) and <out>/summary.json, as execution.main does.
"""

import argparse
import json
import sys
from functools import partial

from execution.config import ConfigError
from execution.main import PoolSize, StartupError, VideoInfo, frames_block_bytes, probe_videos, run_timed
from reference.config import ReferenceConfig, load_reference_config
from reference.stages import build_stages


def parse_args():
    parser = argparse.ArgumentParser(description='Run the reference pipeline over a directory of videos, timed.')
    parser.add_argument('--config', required=True)
    parser.add_argument('--videos', required=True)
    parser.add_argument('--out', required=True)
    return parser.parse_args()


def videos_holding_frames(cfg: ReferenceConfig) -> int:
    """A frames block lives from decode until detect frees it: one per worker plus the queue between them full."""
    s = cfg.system.stages
    return s['decode'].procs + s['detect'].procs + cfg.system.queue_maxsize


def pool_sizes(cfg: ReferenceConfig, infos: list[VideoInfo]) -> tuple[PoolSize, PoolSize]:
    """Every frame of the largest video per frames slot; no canvases (one 1-byte slot, never taken)."""
    frames_max = max(frames_block_bytes(i, 1) for i in infos)
    return PoolSize(videos_holding_frames(cfg), frames_max), PoolSize(1, 0)


def execute(cfg: ReferenceConfig, videos_dir: str, out_dir: str) -> dict:
    """Run timed, then write outputs.  Returns the runtime summary (also written to summary.json)."""
    videos, infos = probe_videos(videos_dir)
    return run_timed(videos, infos, out_dir, cfg.system.queue_maxsize, pool_sizes(cfg, infos),
                     partial(build_stages, cfg))


def main() -> int:
    args = parse_args()
    try:
        summary = execute(load_reference_config(args.config), args.videos, args.out)
    except (StartupError, ConfigError) as e:
        print(f'error: {e}', file=sys.stderr)
        return 2
    print(json.dumps(summary))
    return 0


if __name__ == '__main__':
    sys.exit(main())
