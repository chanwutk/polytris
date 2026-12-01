"""experiments/measurements_gpu/profiling_all.sh: each step's real exit code is logged, later steps still run, and the
failed steps are listed at the end.  docker is a stand-in on PATH, so no container or GPU is needed."""

import os
import stat
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / 'experiments' / 'measurements_gpu' / 'profiling_all.sh'
# Exits 3 when its arguments contain $FAIL_ON (when set), 0 otherwise, and records every call.
FAKE_DOCKER = """#!/usr/bin/env bash
echo "$*" >> "$CALLS"
if [[ -n "${FAIL_ON:-}" && "$*" == *"$FAIL_ON"* ]]; then exit 3; fi
exit 0
"""


def run_driver(tmp_path: Path, fail_on: str | None, **pinning: str) -> tuple[subprocess.CompletedProcess, str, list[str]]:
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    docker = bin_dir / 'docker'
    docker.write_text(FAKE_DOCKER)
    docker.chmod(docker.stat().st_mode | stat.S_IXUSR)
    calls = tmp_path / 'calls.txt'
    env = {**os.environ, 'PATH': f'{bin_dir}:{os.environ["PATH"]}', 'DATA_ROOT': str(tmp_path / 'data'),
           'HOME': str(tmp_path), 'CALLS': str(calls), **pinning}
    if fail_on is not None:
        env['FAIL_ON'] = fail_on
    done = subprocess.run(['bash', str(SCRIPT), str(REPO), 'a', 'b'], env=env, capture_output=True, text=True,
                          timeout=60)
    driver_log = (tmp_path / 'data' / 'polyis-data' / 'profiling' / 'logs' / 'profiling' / 'driver.log').read_text()
    return done, driver_log, calls.read_text().splitlines()


def exit_codes(driver_log: str) -> list[str]:
    """Each step's logged exit code, in order."""
    return [line.split()[-1] for line in driver_log.splitlines() if line.strip().split()[1:2] == ['exit']]


def test_every_step_runs_on_gpu_0_pinned_to_its_numa_node_and_the_log_records_it(tmp_path):
    _, log, calls = run_driver(tmp_path, fail_on=None)
    assert all(' --gpus device=0 --cpuset-cpus 0-19,40-59 --cpuset-mems 0 ' in c for c in calls)
    assert log.splitlines()[0].endswith('GPU 0, CPUs 0-19,40-59, memory node 0')


def test_gpu_cpuset_and_mems_overrides_reach_every_step(tmp_path):
    _, log, calls = run_driver(tmp_path, fail_on=None, GPU='5', CPUSET='20-39,60-79', MEMS='1')
    assert len(calls) == 6 and all(' --gpus device=5 --cpuset-cpus 20-39,60-79 --cpuset-mems 1 ' in c for c in calls)
    assert log.splitlines()[0].endswith('GPU 5, CPUs 20-39,60-79, memory node 1')


def test_a_failed_step_is_logged_with_its_code_later_steps_run_and_the_summary_names_it(tmp_path):
    done, log, calls = run_driver(tmp_path, fail_on='profiling.aggregate --config experiments/configs/profiling/a.yaml')
    # Two datasets x (main, evaluate, aggregate): every step ran, including b's after a's failure.
    assert len(calls) == 6
    assert exit_codes(log) == ['0', '0', '3', '0', '0', '0']
    assert done.returncode == 1
    # The summary comes last and names exactly the failed step.
    tail = log.splitlines()[-2:]
    assert tail[0].endswith('1 steps failed:')
    assert tail[1].strip() == 'a: python -m profiling.aggregate --config experiments/configs/profiling/a.yaml (exit 3)'


def test_a_clean_run_logs_every_step_as_exit_0_and_exits_0(tmp_path):
    done, log, calls = run_driver(tmp_path, fail_on=None)
    assert len(calls) == 6 and exit_codes(log) == ['0'] * 6
    assert done.returncode == 0
    assert log.splitlines()[-1].endswith('all datasets done') and 'failed' not in log
