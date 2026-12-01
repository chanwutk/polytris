"""profiling/main.py in shared mode: pipelines per (sample rate, pruning), restarts after failures, invocations.jsonl."""

import json
import os
from functools import partial
from pathlib import Path

import pytest

from profiling import main as pm
from profiling.config import parse_sweep_config
from tests.profiling.fixtures import FakePipelineRunner, FakeRunner, sweep_doc, videos_with_references

# The fixture grid's pending configurations by pipeline, in grid order (s=4 tolerance 0.8 duplicates 0.6).
TRACKERS = ('sortcython', 'bytetrackcython')
S1_NONE = [f'C_60_1_r050_none_s100_{t}' for t in TRACKERS]
S1_PRUNE = [f'C_60_1_{tol}_r050_none_s100_{t}' for tol in ('040', '060', '080') for t in TRACKERS]
S4_NONE = [f'C_60_4_r050_none_s100_{t}' for t in TRACKERS]
S4_PRUNE = [f'C_60_4_{tol}_r050_none_s100_{t}' for tol in ('040', '060') for t in TRACKERS]
ALL = S1_NONE + S1_PRUNE + S4_NONE + S4_PRUNE


def setup(tmp_path, **params):
    cfg = parse_sweep_config(sweep_doc(tmp_path, **params))
    return cfg, videos_with_references(tmp_path)


def result(cfg, run_id) -> dict:
    return json.loads(Path(cfg.profiling_dir, 'runs', run_id, 'result.json').read_text())


def invocations(cfg) -> list[dict]:
    return [json.loads(line) for line in Path(cfg.profiling_dir, 'invocations.jsonl').read_text().splitlines()]


def never(*args):
    raise AssertionError('this runner must not be called')


def test_each_pipeline_runs_once_with_its_configurations_in_grid_order(tmp_path):
    cfg, videos = setup(tmp_path)
    runner = FakePipelineRunner()
    summary = pm.sweep(cfg, runner=never, pipeline_runner=runner, videos=videos)
    assert runner.calls == [S1_NONE, S1_PRUNE, S4_NONE, S4_PRUNE]
    assert summary == {'configurations': 16, 'duplicates': 2, 'ran': 14, 'skipped': 0, 'duplicates_copied': 2,
                       'failed': [], 'pipeline_errors': []}
    for n, ids in enumerate([S1_NONE, S1_PRUNE, S4_NONE, S4_PRUNE], start=1):
        for cid in ids:
            r = result(cfg, cid)
            # The configuration's own wall time comes from its pipeline's record.
            assert r['pipeline'] == n and r['wall_s'] == 2.5 and r['runtime_s'] == 2.0 and r['duplicate_of'] is None
            assert r['video_files'] == ['va00.mp4', 'va01.mp4'] and r['saved'] is False
        plan = json.loads(Path(cfg.profiling_dir, 'pipelines', f'{n}.plan.json').read_text())
        assert [c['id'] for c in plan['configurations']] == ids
        assert plan['repeat_out'] == os.path.join(cfg.profiling_dir, 'pipelines', f'{n}-repeat')
        for c in plan['configurations']:
            run_dir = os.path.join(cfg.profiling_dir, 'runs', c['id'])
            assert c['config'] == os.path.join(run_dir, 'config.yaml') and c['out'] == os.path.join(run_dir, 'tracks')
    # Duplicates copy their representative's result, pipeline included.
    assert result(cfg, 'C_60_4_080_r050_none_s100_sortcython')['pipeline'] == 4


def test_a_configuration_failing_in_a_pipeline_is_recorded_and_a_new_pipeline_runs_the_rest(tmp_path):
    cfg, videos = setup(tmp_path)
    bad = S1_PRUNE[2]
    runner = FakePipelineRunner(fail={bad: 1})
    summary = pm.sweep(cfg, runner=never, pipeline_runner=runner, videos=videos)
    assert runner.calls == [S1_NONE, S1_PRUNE, S1_PRUNE[3:], S4_NONE, S4_PRUNE]
    assert summary['failed'] == [bad] and summary['ran'] == 14
    assert [result(cfg, c)['pipeline'] for c in S1_PRUNE[:2]] == [2, 2]
    assert [result(cfg, c)['pipeline'] for c in S1_PRUNE[3:]] == [3, 3, 3]
    run = Path(cfg.profiling_dir, 'runs', bad)
    error = (run / 'error.txt').read_text()
    assert 'failed in pipeline 2 (exit code 1)' in error and 'stderr of pipeline 2' in error
    assert not (run / 'result.json').exists()
    # A rerun runs only it, in the next pipeline number, and cleans its error.
    runner = FakePipelineRunner()
    summary = pm.sweep(cfg, runner=never, pipeline_runner=runner, videos=videos)
    assert runner.calls == [[bad]] and summary['failed'] == [] and summary['skipped'] == 13
    assert result(cfg, bad)['pipeline'] == 6 and not (run / 'error.txt').exists()


def test_a_pipeline_killed_without_a_report_fails_the_configuration_it_was_running(tmp_path):
    cfg, videos = setup(tmp_path)
    runner = FakePipelineRunner(fail={S4_PRUNE[0]: -9})
    summary = pm.sweep(cfg, runner=never, pipeline_runner=runner, videos=videos)
    assert runner.calls[-2:] == [S4_PRUNE, S4_PRUNE[1:]] and summary['failed'] == [S4_PRUNE[0]]
    assert 'exit code -9' in Path(cfg.profiling_dir, 'runs', S4_PRUNE[0], 'error.txt').read_text()


def test_a_pipeline_that_cannot_start_fails_all_of_its_configurations_once(tmp_path):
    cfg, videos = setup(tmp_path)
    runner = FakePipelineRunner(fail={S1_PRUNE[0]: 2})
    summary = pm.sweep(cfg, runner=never, pipeline_runner=runner, videos=videos)
    assert runner.calls == [S1_NONE, S1_PRUNE, S4_NONE, S4_PRUNE]
    assert summary['failed'] == S1_PRUNE and summary['ran'] == 14
    for cid in S1_PRUNE:
        assert 'pipeline 2 could not start (exit code 2)' in Path(cfg.profiling_dir, 'runs', cid, 'error.txt').read_text()


def test_when_every_configuration_fails_the_restarts_end(tmp_path):
    cfg, videos = setup(tmp_path)
    runner = FakePipelineRunner(fail={cid: 1 for cid in ALL})
    summary = pm.sweep(cfg, runner=never, pipeline_runner=runner, videos=videos)
    # One pipeline per configuration, each a shorter plan than the last.
    assert len(runner.calls) == len(ALL) and sorted(summary['failed']) == sorted(ALL)
    assert runner.calls[:2] == [S1_NONE, S1_NONE[1:]]


def test_a_pipeline_exiting_cleanly_without_running_its_configurations_fails_them(tmp_path):
    cfg, videos = setup(tmp_path, sample_rates=[1], mistrack_tolerances=[None])
    summary = pm.sweep(cfg, runner=never, pipeline_runner=lambda plan, v, record, log: 0, videos=videos)
    assert summary['failed'] == S1_NONE
    assert 'exited 0 without running it' in Path(cfg.profiling_dir, 'runs', S1_NONE[0], 'error.txt').read_text()


def test_a_failure_after_the_last_configuration_keeps_the_results_and_is_reported(tmp_path):
    cfg, videos = setup(tmp_path)
    summary = pm.sweep(cfg, runner=never, pipeline_runner=FakePipelineRunner(exit_after_all=1), videos=videos)
    assert summary['failed'] == [] and summary['pipeline_errors'] == [1, 2, 3, 4]
    assert all(result(cfg, cid)['pipeline'] for cid in ALL)


def test_a_rerun_skips_finished_configurations_and_starts_no_pipeline(tmp_path):
    cfg, videos = setup(tmp_path)
    pm.sweep(cfg, runner=never, pipeline_runner=FakePipelineRunner(), videos=videos)
    runner = FakePipelineRunner()
    summary = pm.sweep(cfg, runner=never, pipeline_runner=runner, videos=videos)
    assert runner.calls == [] and summary['skipped'] == 14 and summary['ran'] == 0


def test_a_crashed_attempts_directory_is_started_over(tmp_path):
    cfg, videos = setup(tmp_path, sample_rates=[1], mistrack_tolerances=[None], trackers=['sortcython'])
    run = Path(cfg.profiling_dir, 'runs', S1_NONE[0])
    run.mkdir(parents=True)
    (run / 'leftover.txt').write_text('from a killed run')
    pm.claim_output(cfg)
    pm.sweep(cfg, runner=never, pipeline_runner=FakePipelineRunner(), videos=videos)
    assert not (run / 'leftover.txt').exists() and (run / 'result.json').exists()


def test_save_and_isolated_run_one_execution_per_configuration(tmp_path):
    cfg, videos = setup(tmp_path, sample_rates=[1], mistrack_tolerances=[None])
    runner = FakeRunner()
    pm.sweep(cfg, save=True, runner=runner, pipeline_runner=never, videos=videos)
    assert sorted(c['id'] for c in runner.calls) == sorted(S1_NONE)
    assert all(result(cfg, cid)['pipeline'] is None for cid in S1_NONE)
    assert [i['mode'] for i in invocations(cfg)] == ['isolated']


def test_every_invocation_appends_its_wall_time_and_counts(tmp_path):
    cfg, videos = setup(tmp_path)
    pm.sweep(cfg, runner=never, pipeline_runner=FakePipelineRunner(fail={S4_NONE[1]: 1}), videos=videos)
    pm.sweep(cfg, runner=never, pipeline_runner=FakePipelineRunner(), videos=videos)
    first, second = invocations(cfg)
    assert {k: first[k] for k in ('mode', 'ran', 'skipped', 'failed', 'error')} == \
        {'mode': 'shared', 'ran': 14, 'skipped': 0, 'failed': 1, 'error': None}
    assert {k: second[k] for k in ('mode', 'ran', 'skipped', 'failed', 'error')} == \
        {'mode': 'shared', 'ran': 1, 'skipped': 13, 'failed': 0, 'error': None}
    for line in (first, second):
        assert line['wall_s'] == pytest.approx(line['ended_at'] - line['started_at']) and line['wall_s'] >= 0
    assert first['ended_at'] <= second['started_at']


def test_an_interrupted_invocation_still_records_what_it_ran(tmp_path):
    cfg, videos = setup(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        pm.sweep(cfg, runner=never, pipeline_runner=FakePipelineRunner(raise_on=S4_NONE[0]), videos=videos)
    (line,) = invocations(cfg)
    assert line['ran'] == len(S1_NONE + S1_PRUNE) and line['error'] == 'KeyboardInterrupt: interrupted'


def test_nothing_is_recorded_when_the_sweep_cannot_claim_its_output(tmp_path):
    cfg, videos = setup(tmp_path)
    os.remove(Path(cfg.evaluation.reference_dir, 'va01.mp4', '002_naive', 'tracking.jsonl'))
    with pytest.raises(pm.StartupError):
        pm.sweep(cfg, runner=never, pipeline_runner=never, videos=videos)
    assert not os.path.exists(cfg.profiling_dir)


def test_the_real_subprocess_path_runs_the_command_line_and_reads_its_files(tmp_path):
    cfg, videos = setup(tmp_path, sample_rates=[1], mistrack_tolerances=[None], trackers=['sortcython'],
                        relevance_thresholds=[0.5, 0.75, 0.25])
    runner = partial(pm.run_shared, module='tests.profiling.stand_in_shared')
    summary = pm.sweep(cfg, runner=never, pipeline_runner=runner, videos=videos)
    # 0.75 kills its pipeline with SIGKILL: it fails, and a new pipeline runs 0.25.
    assert summary['failed'] == ['C_60_1_r075_none_s100_sortcython']
    error = Path(cfg.profiling_dir, 'runs', 'C_60_1_r075_none_s100_sortcython', 'error.txt').read_text()
    assert 'failed in pipeline 1 (exit code -9)' in error and 'stand-in pipeline stderr line' in error
    assert result(cfg, 'C_60_1_r050_none_s100_sortcython')['pipeline'] == 1
    assert result(cfg, 'C_60_1_r025_none_s100_sortcython')['pipeline'] == 2
    base = os.path.join(cfg.profiling_dir, 'pipelines', '2')
    argv = json.loads(Path(base + '.json').read_text())['argv']
    assert {k: argv[k] for k in ('plan', 'videos', 'record')} == \
        {'plan': base + '.plan.json', 'videos': videos, 'record': base + '.json'}
    assert isinstance(argv['launched_at'], float)
    assert Path(base + '.stderr.log').read_text() == 'stand-in pipeline stderr line\n'
