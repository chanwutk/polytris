"""profiling/shared.py: which configurations share a pipeline, the stage wrapper, and the runner, with stand-in stages."""

import dataclasses
import json
import os
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import yaml

from execution import frames
from execution import operators as ops
from execution import stages as execution_stages
from execution.config import load_config, parse_config
from execution.main import StartupError, execute, pool_sizes, probe_videos
from execution.pipeline import PipelineError, Stage, Worker
from execution.stages import Classified, Decoded, Detected, Packed, Tracked
from profiling import shared as sh
from profiling.config import configurations, parse_sweep_config
from tests.execution.test_main import write_video
from tests.profiling import fake_pipeline as fp
from tests.profiling.fixtures import sweep_doc

# One pipeline: one sample rate, no pruning, every other swept parameter with two values (8 configurations).
ONE_PIPELINE = {'sample_rates': [4], 'relevance_thresholds': [0.25, 0.5], 'mistrack_tolerances': [None],
                'tile_paddings': ['none', 'tr'], 'trackers': ['sortcython', 'bytetrackcython']}


def config_docs(tmp_path, **params) -> dict[str, dict]:
    """Each configuration's execution config document, keyed by id, in grid order."""
    return {c.id: c.execution for c in configurations(parse_sweep_config(sweep_doc(tmp_path, **params)))}


def entries_for(tmp_path, docs: dict[str, dict]) -> list[sh.Entry]:
    """A plan: each document written to a config file, each configuration's tracks under tmp_path/out/<id>."""
    (tmp_path / 'configs').mkdir(exist_ok=True)
    out = []
    for cid, doc in docs.items():
        path = tmp_path / 'configs' / f'{cid}.yaml'
        path.write_text(yaml.safe_dump(doc))
        out.append(sh.Entry(cid, str(path), str(tmp_path / 'out' / cid)))
    return out


@pytest.fixture
def videos(tmp_path) -> str:
    d = tmp_path / 'videos'
    d.mkdir()
    for name, n in [('a.avi', 5), ('b.avi', 8), ('c.avi', 3), ('d.avi', 4)]:
        write_video(d / name, n)
    return str(d)


def run(tmp_path, videos, docs, **build_kw) -> tuple[dict, list[sh.Entry], str]:
    """run_pipeline over docs with the stand-in stages; returns the record, the entries, and the event log path."""
    log_path = str(tmp_path / 'events.log')
    entries = entries_for(tmp_path, docs)
    record = sh.run_pipeline(entries, videos, str(tmp_path / 'record.json'), launched_at=0.0,
                             repeat_out=str(tmp_path / 'repeat'), build=fp.build(log_path, **build_kw),
                             counters=fp.COUNTERS)
    return record, entries, log_path


# ---------------------------------------------------------------- which configurations share a pipeline

def test_configurations_differing_only_in_swept_parameters_share_a_pipeline(tmp_path):
    cfgs = {cid: parse_config(doc) for cid, doc in config_docs(tmp_path, **ONE_PIPELINE).items()}
    assert len(cfgs) == 8 and len({sh.pipeline_key(c) for c in cfgs.values()}) == 1
    sh.check_one_pipeline(cfgs)


def test_pruning_configurations_with_different_trackers_share_a_pipeline_despite_their_tables(tmp_path):
    docs = config_docs(tmp_path, **{**ONE_PIPELINE, 'mistrack_tolerances': [0.4, 0.6]})
    cfgs = {cid: parse_config(doc) for cid, doc in docs.items()}
    # Each tracker has its own max-rate table; only its presence is fixed.
    assert len({c.artifacts.max_rate_table for c in cfgs.values()}) == 2
    sh.check_one_pipeline(cfgs)


@pytest.mark.parametrize('change, field', [
    (lambda d: d['params'].update(sample_rate=8), 'config.params.sample_rate'),
    (lambda d: d['params'].update(canvas_scale=0.5), 'config.params.canvas_scale'),
    (lambda d: d['params'].update(canvas_format='raw'), 'config.params.canvas_format'),
    (lambda d: d['params'].update(tile_size=30), 'config.params.tile_size'),
    (lambda d: d['system'].update(queue_maxsize=7), 'config.system.queue_maxsize'),
    (lambda d: d['system']['stages']['pack'].update(procs=5), 'config.system.stages.pack.procs'),
    (lambda d: d['artifacts']['classifier'].update(name='Other'), 'config.artifacts.classifier.name'),
])
def test_a_differing_fixed_field_is_refused_and_named(tmp_path, change, field):
    docs = list(config_docs(tmp_path, **ONE_PIPELINE).values())[:2]
    change(docs[1])
    with pytest.raises(StartupError, match=f'differ in {field}$'):
        sh.check_one_pipeline({'a': parse_config(docs[0]), 'b': parse_config(docs[1])})


def test_pruning_and_no_pruning_cannot_share_a_pipeline(tmp_path):
    docs = config_docs(tmp_path, **{**ONE_PIPELINE, 'mistrack_tolerances': [None, 0.4]})
    cfgs = {cid: parse_config(doc) for cid, doc in docs.items()}
    assert len({sh.pipeline_key(c) for c in cfgs.values()}) == 2
    with pytest.raises(StartupError, match='max_rate_table'):
        sh.check_one_pipeline(cfgs)


def test_model_setups_get_identical_arguments_for_configurations_differing_in_every_swept_parameter(tmp_path,
                                                                                                    monkeypatch):
    # Two configurations that differ in every swept parameter, sample rate and canvas scale included.
    docs = list(config_docs(tmp_path, sample_rates=[1, 4], relevance_thresholds=[0.25, 0.5],
                            mistrack_tolerances=[0.4, 0.6], tile_paddings=['none', 'tr'], canvas_scales=[1.0, 0.5],
                            trackers=['sortcython', 'bytetrackcython']).values())
    a, b = parse_config(docs[0]), parse_config(docs[-1])
    assert all(getattr(a.params, f) != getattr(b.params, f) for f in
               ('sample_rate', 'relevance_threshold', 'mistrack_tolerance', 'tile_padding', 'canvas_scale', 'tracker'))
    calls = []
    monkeypatch.setattr(ops, 'load_classifier_state', lambda *args: calls.append(('classify', args)))
    monkeypatch.setattr(ops, 'load_detector', lambda *args: calls.append(('detect', args)))
    stores = frames.Stores('prefix-', 'prefix-')
    for cfg in (a, b):
        for stage in execution_stages.build_stages(cfg, stores):
            if stage.name in sh.SHARED_SETUP:
                stage.setup(Worker(stage.name, 0, None))
    # The classifier and the detector are loaded with the same arguments whatever the swept parameters.
    assert [name for name, _ in calls] == ['classify', 'detect', 'classify', 'detect']
    assert calls[0] == calls[2] and calls[1] == calls[3]


def test_every_execution_stage_is_classified_as_shared_or_per_configuration():
    from execution.config import STAGES
    assert sorted(sh.SHARED_SETUP + sh.PER_CONFIGURATION_SETUP) == sorted(STAGES)
    assert not set(sh.SHARED_SETUP) & set(sh.PER_CONFIGURATION_SETUP)


def test_every_execution_stage_has_a_counter():
    from execution.config import STAGES
    assert sorted(sh.COUNTERS) == sorted(STAGES)


# ---------------------------------------------------------------- the stage wrapper

def _stage(name, process=fp.middle, **kw) -> Stage:
    return Stage(name, partial(fp.fail_setup, name), process, **kw)


@pytest.mark.parametrize('builds, match', [
    ({'a': [_stage('resize')], 'b': [_stage('resize')]}, 'resize: not in SHARED_SETUP'),
    ({'a': [_stage('track', fan_out=True)], 'b': [_stage('track', fan_out=True)]}, 'fan-out'),
    ({'a': [_stage('track', save=print)], 'b': [_stage('track', save=print)]}, 'savers'),
    ({'a': [_stage('decode')], 'b': [_stage('decode'), _stage('track')]}, 'different stages'),
    ({'a': [_stage('pack', procs=2)], 'b': [_stage('pack', procs=3)]}, 'differ in how it runs'),
    ({'a': [_stage('pack')], 'b': [_stage('pack', process=fp.pack)]}, 'differ in how it runs'),
    ({'a': [_stage('detect', gpu=0)], 'b': [_stage('detect', gpu=1)]}, 'differ in how it runs'),
    # Two gates would be two output queues for one decode stage.
    ({'a': [_stage('decode', out_queue=sh.DecodeGate('d').queue)],
      'b': [_stage('decode', out_queue=sh.DecodeGate('d').queue)]}, 'differ in how it runs'),
])
def test_stages_that_cannot_be_shared_are_refused(builds, match):
    with pytest.raises(StartupError, match=match):
        sh.shared_stages(builds)


def test_a_stage_without_a_counter_is_refused():
    with pytest.raises(StartupError, match='track: no counter'):
        sh.shared_stages({cid: [_stage('decode'), _stage('track')] for cid in 'ab'}, {'decode': fp.count})


def test_one_gate_wraps_every_configurations_decode_alike():
    gate = sh.DecodeGate('d')
    stages = sh.shared_stages({cid: gate.wrap([_stage('decode'), _stage('track')]) for cid in 'ab'})
    assert stages[0].out_queue is gate.queue and stages[1].out_queue is None


def test_the_gate_knows_a_jobs_dummy_and_never_takes_the_warm_up_marker_for_it():
    dummy = '/tmp/timing-dummy.avi'
    assert sh.job_is_video(dummy, sh.Job('a', fp.Msg(dummy, None, [])))
    assert not sh.job_is_video(dummy, sh.Job('a', fp.Msg('/videos/a.avi', None, [])))
    # The marker carries no message; it is no video.
    assert not sh.job_is_video(dummy, sh.Job('a', None, warm_up=True))


def test_a_model_stage_is_set_up_once_and_a_cheap_stage_once_per_configuration():
    calls = []

    def setup(cid, worker):
        calls.append(cid)
        return f'state of {cid}'

    setups = {'a': partial(setup, 'a'), 'b': partial(setup, 'b')}
    worker = Worker('x', 0, None)
    assert sh.setup_every_configuration(True, setups, worker) == {'a': 'state of a', 'b': 'state of a'}
    assert calls == ['a']
    assert sh.setup_every_configuration(False, setups, worker) == {'a': 'state of a', 'b': 'state of b'}
    assert calls == ['a', 'a', 'b']


def test_a_job_is_processed_with_its_own_configurations_state_and_keeps_its_configuration():
    states = {'a': 'A', 'b': 'B'}
    out = sh.process_job('s', lambda state, msg: (state, msg), lambda o: {}, states, sh.Job('b', 'm'))
    assert out.config == 'b' and out.message == ('B', 'm')
    # The warm-up marker passes without being processed or counted.
    marker = sh.Job('a', None, warm_up=True)
    assert sh.process_job('s', lambda *_: pytest.fail('processed the marker'),
                          lambda o: pytest.fail('counted the marker'), states, marker) is marker
    with pytest.raises(KeyError, match='no state for configuration c'):
        sh.process_job('s', lambda *_: None, lambda o: {}, states, sh.Job('c', 'm'))


def test_each_stage_appends_its_counts_of_its_own_output_in_order():
    states = {'a': None}
    job = sh.Job('a', 1)
    # Two stages: each doubles the message and counts what it produced.
    for name in ('first', 'second'):
        job = sh.process_job(name, lambda _, m: m * 2, lambda o: {'value': o}, states, job)
    assert job.message == 4 and job.counts == (('first', {'value': 2}), ('second', {'value': 4}))


# ---------------------------------------------------------------- counting execution's messages

def test_the_counters_read_execution_messages():
    block = frames.Block('unused', (0,), '|u1')
    decoded = Decoded('/v/a.avi', 80, 60, 10, np.array([0, 4, 8]), np.array([1, 5, 9]), np.array([0, 1, 4, 5, 8, 9]),
                      block)
    assert sh.count_decoded(decoded) == {'frames': 10, 'sampled': 3, 'decoded': 6}
    assert sh.count_classified(Classified(decoded, np.zeros((3, 6, 8), np.uint8))) == {'tiles_scored': 144}
    ilp = {'status': 2, 'solve_ms': 1.5, 'tiles_in': 8, 'kept_tiles': 4, 'polyominoes_in': 3, 'polyominoes_kept': 1}
    assert sh.count_pruned(Classified(decoded, np.zeros((3, 6, 8), np.uint8), ilp)) == ilp
    # Two canvases: three placements over five tiles (index map values are 1-based placement ids, 0 empty).
    index_maps = np.zeros((2, 4, 4), np.uint16)
    index_maps[0, 0, 0:2] = 1
    index_maps[0, 2, 2] = 2
    index_maps[1, 3, 1:3] = 1
    lookups = [[((0, 0), (0, 0), 0), ((2, 2), (1, 1), 4)], [((3, 1), (2, 2), 8)]]
    packed = Packed('/v/a.avi', 80, 60, 10, block, index_maps, lookups)
    assert sh.count_packed(packed) == {'canvases': 2, 'polyominoes_placed': 3, 'tiles_placed': 5}
    detected = Detected('/v/a.avi', 80, 60, 10, {0: [[0, 0, 1, 1, 0.9]], 1: [], 2: [[0, 0, 1, 1, 0.9]] * 2})
    assert sh.count_detected(detected) == {'boxes': 3}
    # Track 7 in two frames, track 9 in one; boxes are [track_id, x1, y1, x2, y2].
    tracked = Tracked('/v/a.avi', {0: [[7, 0, 0, 1, 1], [9, 0, 0, 1, 1]], 1: [[7, 0, 0, 1, 1]]})
    assert sh.count_tracked(tracked) == {'track_boxes': 3, 'tracks': 2}


def test_counters_of_empty_outputs_are_zero():
    block = frames.Block('unused', (0,), '|u1')
    empty = np.zeros(0, np.int64)
    assert sh.count_decoded(Decoded('/v/a.avi', 80, 60, 0, empty, empty, empty, block)) == \
        {'frames': 0, 'sampled': 0, 'decoded': 0}
    assert sh.count_packed(Packed('/v/a.avi', 80, 60, 10, block, np.zeros((0, 4, 4), np.uint16), [])) == \
        {'canvases': 0, 'polyominoes_placed': 0, 'tiles_placed': 0}
    assert sh.count_detected(Detected('/v/a.avi', 80, 60, 10, {0: [], 1: []})) == {'boxes': 0}
    assert sh.count_tracked(Tracked('/v/a.avi', {})) == {'track_boxes': 0, 'tracks': 0}


def test_write_counts_writes_one_line_per_video_in_video_order(tmp_path):
    sh.write_counts(str(tmp_path / 'out'), {'/v/b.avi': {'track': {'tracks': 1}}, '/v/a.avi': {'track': {'tracks': 2}}})
    lines = [json.loads(line) for line in (tmp_path / 'out' / 'counts.jsonl').read_text().splitlines()]
    assert lines == [{'video': 'a', 'track': {'tracks': 2}}, {'video': 'b', 'track': {'tracks': 1}}]


def test_write_counts_refuses_a_video_whose_tracks_file_it_would_overwrite(tmp_path):
    with pytest.raises(ValueError, match='collide'):
        sh.write_counts(str(tmp_path), {'/v/counts.avi': {}})


# ---------------------------------------------------------------- the runner (spawned workers, stand-in stages)

def test_every_stage_uses_its_messages_configuration_and_writes_executes_outputs(tmp_path, videos):
    docs = config_docs(tmp_path, **ONE_PIPELINE)
    record, entries, log_path = run(tmp_path, videos, docs)
    tags = {cid: fp.tag_of(parse_config(doc)) for cid, doc in docs.items()}
    first_tag = tags[entries[0].id]
    done = [e for e in fp.events(log_path) if e[0] == 'done']
    # Every configuration ran every video (plus its dummy), and the repeat ran the first configuration again.
    assert len(done) == (len(docs) + 1) * 5
    for _, tag, _, seen in done:
        for stage, used in json.loads(seen):
            # Model stages use the one shared state; every other stage uses the message's own configuration.
            assert used == (first_tag if stage in sh.SHARED_SETUP else tag), (stage, used, tag)
    for e in entries:
        assert sorted(os.listdir(e.out)) == ['a.jsonl', 'b.jsonl', 'c.jsonl', 'counts.jsonl', 'd.jsonl',
                                             'summary.json']
        # One counts line per real video (no dummy), with every stage's counts of that video's own outputs.
        lines = [json.loads(line) for line in Path(e.out, 'counts.jsonl').read_text().splitlines()]
        assert [line['video'] for line in lines] == ['a', 'b', 'c', 'd']
        for line in lines:
            assert {stage: c['video'] for stage, c in line.items() if stage != 'video'} == \
                dict.fromkeys(['decode', 'classify', 'pack', 'detect', 'track'], f'{line["video"]}.avi')
        summary = json.loads(Path(e.out, 'summary.json').read_text())
        assert summary['videos'] == 4 and summary['frames'] == 20 and summary['saved'] is False
        assert summary['video_frames'] == {'a': 5, 'b': 8, 'c': 3, 'd': 4}


def test_outputs_are_byte_identical_to_execute_on_each_configuration_alone(tmp_path, videos):
    docs = config_docs(tmp_path, **ONE_PIPELINE)
    _, entries, _ = run(tmp_path, videos, docs)
    for e in entries:
        alone = tmp_path / 'alone' / e.id
        summary = execute(load_config(e.config), videos, str(alone), build=fp.build(str(tmp_path / 'alone.log')))
        for name in ['a.jsonl', 'b.jsonl', 'c.jsonl', 'd.jsonl']:
            assert Path(e.out, name).read_bytes() == (alone / name).read_bytes()
        # The summaries match but for the measured runtime.
        shared = json.loads(Path(e.out, 'summary.json').read_text())
        assert {k: v for k, v in shared.items() if k != 'runtime_s'} == \
            {k: v for k, v in summary.items() if k != 'runtime_s'}


def test_model_stages_set_up_once_per_worker_and_other_stages_once_per_configuration_at_start(tmp_path, videos):
    docs = config_docs(tmp_path, **{**ONE_PIPELINE, 'mistrack_tolerances': [0.4, 0.6]})
    _, _, log_path = run(tmp_path, videos, docs)
    log = fp.events(log_path)
    setups = [e for e in log if e[0] == 'setup']
    count = {stage: sum(1 for e in setups if e[1] == stage) for stage in {e[1] for e in setups}}
    # The stand-in's procs: decode 2, every other stage 1.
    n = len(docs)
    assert count == {'classify': 1, 'detect': 1, 'decode': 2 * n, 'prune': n, 'pack': n, 'track': n}
    # The single track worker builds every configuration's state before it finishes any video.
    first_done = next(i for i, e in enumerate(log) if e[0] == 'done')
    assert all(i < first_done for i, e in enumerate(log) if e[0] == 'setup' and e[1] == 'track')


def test_the_next_configuration_is_fed_only_after_the_previous_ones_last_result(tmp_path, videos):
    docs = config_docs(tmp_path, **ONE_PIPELINE)
    _, entries, log_path = run(tmp_path, videos, docs)
    log = fp.events(log_path)
    tags = [fp.tag_of(load_config(e.config)) for e in entries]

    def at(kind: str, tag: str) -> list[int]:
        return [i for i, e in enumerate(log) if e[0] == kind and e[1] == tag]

    # Each run's event positions, in plan order: the first configuration's first 5 videos (dummy included), every
    # other configuration's, then the first configuration's repeat.
    runs = [(at('begin', tag)[:5], at('done', tag)[:5]) for tag in tags]
    runs.append((at('begin', tags[0])[5:], at('done', tags[0])[5:]))
    for (_, done_before), (begun, done) in zip(runs, runs[1:]):
        assert len(begun) == len(done) == 5
        # Nothing of a configuration began before the previous one's last result was logged.
        assert min(begun) > max(done_before)


def test_every_configurations_dummy_leaves_decode_first_with_two_decode_workers(tmp_path, videos):
    # Each dummy decodes 0.5 s, real videos at once: only the gate, re-armed per configuration, keeps the dummy first
    # (timed_results fails the run otherwise).
    docs = config_docs(tmp_path, **ONE_PIPELINE)
    record, entries, log_path = run(tmp_path, videos, docs, dummy_decode_s=0.5)
    assert [r['id'] for r in record['ran']] == [e.id for e in entries] and record['repeat']['id'] == entries[0].id
    done = [e for e in fp.events(log_path) if e[0] == 'done']
    # Every run's first finished video, in order, is its dummy (dummy plus 4 videos per run).
    assert all(done[k][2] == 'timing-dummy.avi' for k in range(0, len(done), 5))


def test_without_rearming_a_later_configurations_real_video_overtakes_its_dummy(tmp_path, videos, monkeypatch):
    # Close the gate before the first configuration only (it is open after the warm-up marker).
    closed = []
    real = sh.DecodeGate.rearm

    def first_only(self):
        if not closed:
            real(self)
        closed.append(True)
    monkeypatch.setattr(sh.DecodeGate, 'rearm', first_only)
    docs = config_docs(tmp_path, **ONE_PIPELINE)
    with pytest.raises(RuntimeError, match='overtook'):
        run(tmp_path, videos, docs, dummy_decode_s=0.5)
    # The first configuration (gate closed) finished; the second (gate left open) was refused.
    assert [r['id'] for r in json.loads((tmp_path / 'record.json').read_text())['ran']] == list(docs)[:1]


def test_runtime_counts_only_a_configurations_own_dummy_to_its_own_last_result(tmp_path, videos):
    # The slow tracker sleeps 0.5 s per video in the single track worker; the fast one does not sleep.
    docs = config_docs(tmp_path, **{**ONE_PIPELINE, 'relevance_thresholds': [0.5], 'tile_paddings': ['none']})
    record, entries, _ = run(tmp_path, videos, docs, delay_by_tracker={'bytetrackcython': 0.5})
    runtime = {r['id']: r['runtime_s'] for r in record['ran']}
    slow = next(e.id for e in entries if 'bytetrack' in e.id)
    fast = next(e.id for e in entries if 'sortcython' in e.id)
    # Four videos after the dummy, one worker: at least 4 x 0.5 s; the fast one is far below one sleep.
    assert runtime[slow] >= 4 * 0.5 - 0.05
    assert runtime[fast] < 0.5
    for r in record['ran']:
        assert json.loads(Path(tmp_path, 'out', r['id'], 'summary.json').read_text())['runtime_s'] == r['runtime_s']
        assert r['wall_s'] >= r['runtime_s']


def test_the_record_holds_startup_each_configuration_the_repeat_and_shutdown(tmp_path, videos):
    docs = config_docs(tmp_path, **ONE_PIPELINE)
    record, entries, _ = run(tmp_path, videos, docs)
    assert json.loads((tmp_path / 'record.json').read_text()) == record
    assert record['configurations'] == [e.id for e in entries]
    assert [r['id'] for r in record['ran']] == [e.id for e in entries]
    # launched_at=0.0 makes startup_s the epoch time at warm-up: just check it was measured after the launch.
    assert record['startup_s'] > 0 and record['shutdown_s'] >= 0
    repeat = record['repeat']
    assert repeat['id'] == entries[0].id and repeat['tracks_identical'] is True
    assert repeat['ratio'] == pytest.approx(repeat['runtime_s'] / record['ran'][0]['runtime_s'])
    assert sorted(os.listdir(tmp_path / 'repeat')) == ['a.jsonl', 'b.jsonl', 'c.jsonl', 'counts.jsonl', 'd.jsonl',
                                                       'summary.json']


def test_drift_and_different_repeat_tracks_are_warned_about(capsys):
    sh._warn_on_drift({'id': 'x', 'tracks_identical': False, 'ratio': 1.25})
    err = capsys.readouterr().err
    assert 'x repeated with different tracks' in err and 'runtime ratio 1.250' in err
    sh._warn_on_drift({'id': 'x', 'tracks_identical': True, 'ratio': 1.05})
    assert capsys.readouterr().err == ''


def test_the_pools_are_sized_as_an_isolated_run_of_any_of_its_configurations(tmp_path, videos, monkeypatch):
    docs = config_docs(tmp_path, **ONE_PIPELINE)
    sizes = []
    real = sh.create_pools
    monkeypatch.setattr(sh, 'create_pools', lambda prefix, s: (sizes.append(s), real(prefix, s))[1])
    run(tmp_path, videos, docs)
    _, infos = probe_videos(videos)
    assert sizes == [pool_sizes(parse_config(next(iter(docs.values()))), infos)]
    assert all(pool_sizes(parse_config(doc), infos) == sizes[0] for doc in docs.values())


def _leftover_blocks(made: list[str]) -> list[str]:
    return [b for prefix in made for b in frames.leftover(prefix)]


@pytest.fixture
def prefixes(monkeypatch) -> list[str]:
    """The shared-memory prefixes run_pipeline makes, recorded."""
    made = []
    real = frames.new_prefix
    monkeypatch.setattr(frames, 'new_prefix', lambda: (made.append(real()), made[-1])[1])
    return made


def test_a_slot_not_given_back_fails_the_first_configuration_and_frees_the_pools(tmp_path, videos, prefixes):
    docs = config_docs(tmp_path, **ONE_PIPELINE)
    with pytest.raises(RuntimeError, match='never|returned|slot'):
        run(tmp_path, videos, docs, leak=True)
    assert json.loads((tmp_path / 'record.json').read_text())['ran'] == []
    assert _leftover_blocks(prefixes) == []


def test_a_stage_failing_on_one_configuration_leaves_the_earlier_ones_recorded(tmp_path, videos, prefixes):
    docs = config_docs(tmp_path, **ONE_PIPELINE)
    ids = list(docs)
    third = fp.tag_of(parse_config(docs[ids[2]]))
    with pytest.raises(PipelineError, match='pack failed on'):
        run(tmp_path, videos, docs, fail_on=(third, 'b.avi'))
    record = json.loads((tmp_path / 'record.json').read_text())
    assert [r['id'] for r in record['ran']] == ids[:2]
    assert _leftover_blocks(prefixes) == []


def test_a_failing_setup_is_a_startup_error(tmp_path, videos, prefixes):
    with pytest.raises(StartupError, match='failed to start'):
        run(tmp_path, videos, config_docs(tmp_path, **ONE_PIPELINE), fail_setup_of='detect')
    assert json.loads((tmp_path / 'record.json').read_text())['ran'] == []
    assert _leftover_blocks(prefixes) == []


def test_a_stage_the_wrapper_does_not_know_is_refused_before_any_configuration(tmp_path, videos, prefixes):
    with pytest.raises(StartupError, match='resize: not in SHARED_SETUP'):
        run(tmp_path, videos, config_docs(tmp_path, **ONE_PIPELINE), extra_stage='resize')
    assert _leftover_blocks(prefixes) == []


def test_mismatched_configurations_are_refused_before_anything_is_written(tmp_path, videos):
    docs = config_docs(tmp_path, **{**ONE_PIPELINE, 'sample_rates': [1, 4]})
    with pytest.raises(StartupError, match='params.sample_rate'):
        run(tmp_path, videos, docs)
    assert not (tmp_path / 'record.json').exists()


@pytest.mark.parametrize('pick, match', [(lambda e: [], 'at least one'), (lambda e: [e[0], e[0]], 'distinct')])
def test_an_empty_plan_or_repeated_ids_are_refused(tmp_path, videos, pick, match):
    entries = entries_for(tmp_path, config_docs(tmp_path, **ONE_PIPELINE))
    with pytest.raises(StartupError, match=match):
        sh.run_pipeline(pick(entries), videos, str(tmp_path / 'record.json'), 0.0, str(tmp_path / 'repeat'),
                        build=fp.build(str(tmp_path / 'events.log')))


def test_the_plan_file_round_trips(tmp_path):
    entries = [sh.Entry('a', '/c/a.yaml', '/o/a'), sh.Entry('b', '/c/b.yaml', '/o/b')]
    sh.write_plan(str(tmp_path / 'plan.json'), entries, '/o/repeat')
    assert sh.read_plan(str(tmp_path / 'plan.json')) == (entries, '/o/repeat')
