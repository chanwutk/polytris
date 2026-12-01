"""main.py tests: startup checks, dummy-video timing, outputs (PLAN.md step 5).  The pipeline is a fake."""

import glob
import json
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from execution import main as m
from execution.config import Config, StageSystem, System
from tests.execution import fake_stages as fs
from execution.stages import frame_selection
from tests.execution.test_stages import TS, make_cfg


def write_video(path: Path, n_frames: int, size=(32, 24)) -> str:
    """A small MJPG video whose pixels encode the frame index."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, size)
    for t in range(n_frames):
        writer.write(np.full((size[1], size[0], 3), t * 5 % 256, dtype=np.uint8))
    writer.release()
    return str(path)


def cfg_with(tmp_path: Path, queue_maxsize=2, mistrack_tolerance=None) -> Config:
    base = make_cfg(tmp_path, mistrack_tolerance=mistrack_tolerance)
    stages = {'decode': StageSystem(2, None), 'classify': StageSystem(1, 0), 'pack': StageSystem(2, None),
              'detect': StageSystem(1, 0), 'track': StageSystem(3, None)}
    if mistrack_tolerance is not None:
        stages['prune'] = StageSystem(1, None)
    return Config(base.params, base.artifacts, System(queue_maxsize, stages))


@pytest.fixture
def videos(tmp_path) -> Path:
    d = tmp_path / 'videos'
    d.mkdir()
    for name, n in [('a.avi', 5), ('b.avi', 8), ('c.avi', 3)]:
        write_video(d / name, n)
    (d / 'README.txt').write_text('not a video')
    return d


def test_execute_writes_one_file_per_video_and_drops_the_dummy(tmp_path, videos):
    out = tmp_path / 'out'
    before = set(glob.glob(os.path.join(tempfile.gettempdir(), 'execution-*')))
    summary = m.execute(cfg_with(tmp_path), str(videos), str(out), build=fs.fake_build)
    assert sorted(os.listdir(out)) == ['a.jsonl', 'b.jsonl', 'c.jsonl', 'summary.json']
    # Each file holds that video's own result (the fake tags it with the video's frame count).
    for stem, n in [('a', 5), ('b', 8), ('c', 3)]:
        rows = [json.loads(line) for line in (out / f'{stem}.jsonl').read_text().splitlines()]
        assert rows == [{'frame_idx': 0, 'tracks': [[1.0, 0.0, 0.0, 10.0, float(n)]]}]
    assert summary['videos'] == 3 and summary['frames'] == 16 and summary['runtime_s'] >= 0
    # The dummy copy's temp dir is gone.
    assert set(glob.glob(os.path.join(tempfile.gettempdir(), 'execution-*'))) == before


def test_summary_json_is_the_returned_summary_and_saving_is_off_by_default(tmp_path, videos):
    out = tmp_path / 'out'
    summary = m.execute(cfg_with(tmp_path), str(videos), str(out), build=fs.fake_build_track)
    # The file is the contract callers read; it equals what execute returns and main prints.
    assert json.loads((out / 'summary.json').read_text()) == summary
    assert summary['saved'] is False
    assert summary['video_frames'] == {'a': 5, 'b': 8, 'c': 3}
    # Nothing besides the tracks and the summary is written without --save.
    assert sorted(os.listdir(out)) == ['a.jsonl', 'b.jsonl', 'c.jsonl', 'summary.json']
    assert sorted(os.listdir(tmp_path)) == sorted(['videos', 'out', 'bench.jsonl', 'never.npy', 'rates.npy'])


def test_save_root_saves_every_video_but_the_dummy_and_leaves_the_tracks_unchanged(tmp_path, videos):
    saved = tmp_path / 'saved'
    saved.mkdir()
    plain = m.execute(cfg_with(tmp_path), str(videos), str(tmp_path / 'plain'), build=fs.fake_build_track)
    with_save = m.execute(cfg_with(tmp_path), str(videos), str(tmp_path / 'with-save'), build=fs.fake_build_track,
                          save_root=str(saved), savers={'track': fs.record_saved})
    # One saved result per real video; the timing dummy is never saved.
    assert sorted(os.listdir(saved)) == ['a.avi.saved', 'b.avi.saved', 'c.avi.saved']
    assert (saved / 'a.avi.saved').read_text() == 'sortcython'
    assert with_save['saved'] is True and plain['saved'] is False
    # Saving changes no output.
    for stem in ('a', 'b', 'c'):
        assert (tmp_path / 'with-save' / f'{stem}.jsonl').read_text() == (tmp_path / 'plain' / f'{stem}.jsonl').read_text()


def test_a_failing_saver_fails_the_run_before_any_summary(tmp_path, videos):
    from functools import partial
    from execution.pipeline import PipelineError
    out = tmp_path / 'out'
    with pytest.raises(PipelineError, match='disk full on b.avi'):
        m.execute(cfg_with(tmp_path), str(videos), str(out), build=fs.fake_build_track,
                  save_root=str(tmp_path), savers={'track': partial(fs.failing_saver, 'b.avi')})
    assert not (out / 'summary.json').exists()


def test_single_video_still_times_one_interval(tmp_path):
    d = tmp_path / 'one'
    d.mkdir()
    write_video(d / 'only.avi', 4)
    summary = m.execute(cfg_with(tmp_path), str(d), str(tmp_path / 'out'), build=fs.fake_build)
    assert summary['videos'] == 1 and sorted(os.listdir(tmp_path / 'out')) == ['only.jsonl', 'summary.json']


@pytest.fixture
def run_prefixes(monkeypatch) -> list[str]:
    """The shared-memory prefixes execute() makes, recorded."""
    made = []
    real = m.frames.new_prefix

    def recording():
        made.append(real())
        return made[-1]

    monkeypatch.setattr(m.frames, 'new_prefix', recording)
    return made


def test_execute_sizes_its_pools_from_the_budget_and_frees_them(tmp_path, videos, monkeypatch, run_prefixes):
    created = []
    real = m.frames.create_pool

    def recording(prefix, kind, count, slot_bytes):
        created.append((kind, count, slot_bytes))
        return real(prefix, kind, count, slot_bytes)

    monkeypatch.setattr(m.frames, 'create_pool', recording)
    cfg = cfg_with(tmp_path)
    m.execute(cfg, str(videos), str(tmp_path / 'out'), build=fs.fake_build)
    infos = [m.probe(v) for v in m.list_videos(str(videos))]
    frames_size, canvases_size = m.pool_sizes(cfg, infos)
    assert created == [('frames', *frames_size), ('canvases', *canvases_size)]
    # The pools are the /dev/shm budget, and nothing of the run is left in shared memory.
    assert frames_size.count * frames_size.slot_bytes + canvases_size.count * canvases_size.slot_bytes == \
        m.worst_case_shm_bytes(cfg, infos)
    assert m.frames.leftover(run_prefixes[0]) == []


def test_a_slot_never_released_fails_the_run_and_the_pools_are_freed(tmp_path, videos, monkeypatch, run_prefixes):
    # The leaking stage keeps one slot per video (3 videos + the dummy); give it enough slots not to wait.
    monkeypatch.setattr(m, 'videos_holding_frames', lambda cfg: 10)
    with pytest.raises(RuntimeError, match='4 frames slots were never released'):
        m.execute(cfg_with(tmp_path), str(videos), str(tmp_path / 'out'), build=fs.fake_build_leaking_a_slot)
    assert m.frames.leftover(run_prefixes[0]) == []
    assert not (tmp_path / 'out' / 'summary.json').exists()


def test_list_videos_ignores_other_files_and_sorts(videos):
    assert [Path(v).name for v in m.list_videos(str(videos))] == ['a.avi', 'b.avi', 'c.avi']


def test_empty_or_missing_video_dir_is_rejected(tmp_path):
    (tmp_path / 'empty').mkdir()
    (tmp_path / 'empty' / 'notes.txt').write_text('x')
    with pytest.raises(m.StartupError, match='no .mp4'):
        m.list_videos(str(tmp_path / 'empty'))
    with pytest.raises(m.StartupError, match='not a directory'):
        m.list_videos(str(tmp_path / 'missing'))


def test_videos_sharing_a_stem_are_rejected(videos):
    write_video(videos / 'a.mp4', 3)
    with pytest.raises(m.StartupError, match=r"share a stem.*\['a'\]"):
        m.list_videos(str(videos))


def test_probe_rejects_unreadable_and_one_frame_videos(tmp_path):
    bad = tmp_path / 'broken.mp4'
    bad.write_text('not a video')
    with pytest.raises(m.StartupError, match='cannot open'):
        m.probe(str(bad))
    with pytest.raises(m.StartupError, match='at least 2'):
        m.probe(write_video(tmp_path / 'one.avi', 1))
    info = m.probe(write_video(tmp_path / 'ok.avi', 6))
    assert (info.width, info.height, info.frame_count) == (32, 24, 6)


def test_execute_fails_before_running_on_a_bad_video(tmp_path, videos):
    write_video(videos / 'z.avi', 1)
    with pytest.raises(m.StartupError, match='z.avi'):
        m.execute(cfg_with(tmp_path), str(videos), str(tmp_path / 'out'), build=fs.fake_build)
    assert not (tmp_path / 'out').exists()


def test_videos_holding_blocks(tmp_path):
    # Frames: decode 2 + classify 1 + pack 2 workers, 2 queues between them.  Canvases: pack 2 + detect 1, 1 queue.
    cfg = cfg_with(tmp_path, queue_maxsize=2)
    assert (m.videos_holding_frames(cfg), m.videos_holding_canvases(cfg)) == (5 + 2 * 2, 3 + 2)
    # Prune adds a worker and a queue to the frames region only.
    cfg = cfg_with(tmp_path, queue_maxsize=2, mistrack_tolerance=0.4)
    assert (m.videos_holding_frames(cfg), m.videos_holding_canvases(cfg)) == (6 + 2 * 3, 3 + 2)


def test_block_size_estimates():
    info = m.VideoInfo('v', 130, 70, 10)
    # s=4 over 10 frames: sampled [0,4,8,9], needed [0,1,3,4,7,8,9].
    assert m.frames_block_bytes(info, 4) == 7 * 70 * 130 * 3
    # Canvases: ceil(1.25) per sampled frame (4 -> 5), sized as pack sizes them (7x13 grid of 10 px tiles at scale 1).
    assert m.CANVASES_PER_SAMPLED_FRAME == 1.25
    assert m.canvases_block_bytes(info, 4, 10, 1.0) == 5 * 70 * 130 * 3
    # Scale 1.5: grid round(7*1.5)=10 by round(13*1.5)=20 tiles.
    assert m.canvases_block_bytes(info, 4, 10, 1.5) == 5 * 100 * 200 * 3
    # Rounding up: the smallest video (2 frames, both sampled) gets room for 3 canvases; 119 (jnc2's failing video) get 149.
    assert len(frame_selection(2, 4)[0]) == 2
    assert m.canvases_block_bytes(m.VideoInfo('v', 130, 70, 2), 4, 10, 1.0) == 3 * 70 * 130 * 3
    assert m.canvases_block_bytes(m.VideoInfo('v', 130, 70, 237), 2, 10, 1.0) == 149 * 70 * 130 * 3


def test_a_canvases_slot_holds_more_canvases_than_sampled_frames(tmp_path):
    # s=2 over 237 frames samples 119, as jnc2's failing video did; it packed them into 120 canvases.
    cfg = cfg_with(tmp_path)
    info = m.VideoInfo('v', 2 * TS, TS, 237)
    assert cfg.params.sample_rate == 2 and len(frame_selection(info.frame_count, 2)[0]) == 119
    canvas = (TS, 2 * TS, 3)
    # A pool sized as execute() sizes it.
    _, canvases = m.pool_sizes(cfg, [info])
    prefix = m.frames.new_prefix()
    try:
        pool = m.frames.create_pool(prefix, 'canvases', 1, canvases.slot_bytes)
        # 120 canvases (the failure) and 149 (the headroom's end) fit.
        for n in (120, 149):
            with m.frames.acquire(pool, (n, *canvas), 'uint8') as block:
                block.array[-1] = 255
            m.frames.release(pool, block.block)
        # Past the headroom the video still fails loudly instead of overrunning the slot.
        with pytest.raises(ValueError, match=r'canvases block of shape \(150, .* but the pool\'s slots hold'):
            with m.frames.acquire(pool, (150, *canvas), 'uint8'):
                pass
    finally:
        m.frames.unlink_all(prefix)


def test_worst_case_uses_the_largest_video_in_each_region(tmp_path):
    cfg = cfg_with(tmp_path, queue_maxsize=2)
    small, large = m.VideoInfo('s', 80, 60, 10), m.VideoInfo('l', 160, 120, 40)
    expected = (m.videos_holding_frames(cfg) * m.frames_block_bytes(large, 2)
                + m.videos_holding_canvases(cfg) * m.canvases_block_bytes(large, 2, 10, 1.0))
    assert m.worst_case_shm_bytes(cfg, [small, large]) == expected


def test_shm_budget_refuses_an_oversized_run(tmp_path, videos):
    infos = [m.probe(v) for v in m.list_videos(str(videos))]
    m.check_shm_budget(cfg_with(tmp_path), infos)
    with pytest.raises(m.StartupError, match='exceeds'):
        m.check_shm_budget(cfg_with(tmp_path, queue_maxsize=10**9), infos)


def test_cli_reports_config_errors_with_exit_code_2(tmp_path, monkeypatch, capsys, videos):
    bad = tmp_path / 'bad.yaml'
    bad.write_text('params: {}\n')
    monkeypatch.setattr('sys.argv', ['main', '--config', str(bad), '--videos', str(videos), '--out', str(tmp_path / 'o')])
    assert m.main() == 2
    assert 'error: config: missing keys' in capsys.readouterr().err
