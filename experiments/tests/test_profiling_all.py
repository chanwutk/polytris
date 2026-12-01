"""experiments/measurements_gpu/profiling_all.sh: each step's real exit code is logged, later steps still run, and the
failed steps are listed at the end.  docker is a stand-in on PATH, so no container or GPU is needed."""

import os
import stat
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / 'experiments' / 'measurements_gpu' / 'profiling_all.sh'
# Answers the pinning check with $PINNED_CPUS (default: the list it was asked to pin to, as the kernel would), records
# every other call, and exits 3 when its arguments contain $FAIL_ON (when set), 0 otherwise.
FAKE_DOCKER = """#!/usr/bin/env bash
if [[ "$*" == *Cpus_allowed_list* ]]; then
  args=("$@")
  for i in "${!args[@]}"; do [[ "${args[$i]}" == -c ]] && asked="${args[$((i + 1))]}"; done
  echo "banner from the image's entrypoint"
  printf 'Cpus_allowed_list:\\t%s\\n' "${PINNED_CPUS:-$asked}"
  exit 0
fi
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
    return done, driver_log, calls.read_text().splitlines() if calls.exists() else []


def exit_codes(driver_log: str) -> list[str]:
    """Each step's logged exit code, in order."""
    return [line.split()[-1] for line in driver_log.splitlines() if line.strip().split()[1:2] == ['exit']]


def test_every_step_runs_on_gpu_0_under_taskset_for_its_numa_nodes_cpus_and_the_log_records_it(tmp_path):
    _, log, calls = run_driver(tmp_path, fail_on=None)
    assert len(calls) == 6
    assert all(' --gpus device=0 ' in c and ' polyis-polyis taskset -c 0-19,40-59 python -m profiling.' in c
               for c in calls)
    # Rootless docker ignores these, so they must not suggest a pinning that does not happen.
    assert not any('--cpuset' in c for c in calls)
    assert log.splitlines()[0].endswith('GPU 0, CPUs 0-19,40-59 (taskset; memory follows first touch)')


def test_gpu_and_cpuset_overrides_reach_every_step(tmp_path):
    _, log, calls = run_driver(tmp_path, fail_on=None, GPU='5', CPUSET='20-39,60-79')
    assert len(calls) == 6
    assert all(' --gpus device=5 ' in c and ' taskset -c 20-39,60-79 python ' in c for c in calls)
    assert log.splitlines()[0].endswith('GPU 5, CPUs 20-39,60-79 (taskset; memory follows first touch)')


def test_a_pinning_that_does_not_take_effect_stops_the_driver_before_any_step(tmp_path):
    # What rootless docker did with --cpuset-cpus: the container ran on every CPU.
    done, log, calls = run_driver(tmp_path, fail_on=None, PINNED_CPUS='0-79')
    assert done.returncode == 2 and calls == []
    assert "pinning failed: a pinned container runs on CPUs '0-79', not 0-19,40-59; nothing was run" in log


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
