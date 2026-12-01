"""The generated system section (2 decode workers, 1 in every other stage) and every committed config generated with it."""

from pathlib import Path

import pytest
import yaml

from execution.config import GPU_STAGES, STAGES, _system
from experiments.tools.execution.make_paper_configs import DECODE_WORKERS, one_gpu_system

REPO = Path(__file__).resolve().parents[2]
# Every config written with one_gpu_system: the profiling sweeps and the paper's operating points.
GENERATED = sorted([*(REPO / 'experiments' / 'configs' / 'profiling').glob('*.yaml'),
                    *(REPO / 'experiments' / 'configs' / 'execution' / 'paper').glob('*.yaml')])


@pytest.mark.parametrize('pruned', [True, False])
def test_decode_has_two_workers_every_other_stage_one_and_the_gpu_stages_use_gpu_0(pruned):
    system = one_gpu_system(pruned)
    # execution's stages in pipeline order, prune only when pruning.
    assert list(system['stages']) == [s for s in STAGES if s != 'prune' or pruned]
    assert DECODE_WORKERS == 2
    for name, entry in system['stages'].items():
        procs = DECODE_WORKERS if name == 'decode' else 1
        assert entry == ({'procs': procs, 'gpu': 0} if name in GPU_STAGES else {'procs': procs}), name
    assert system['queue_maxsize'] == 2
    # execution's own validation accepts the section for that pruning mode.
    _system(system, use_prune=pruned)


def test_the_committed_generated_configs_are_all_found():
    # 7 profiling sweeps and 14 paper operating points (2 HOTA-loss levels for each of 7 datasets).
    assert len(GENERATED) == 21


@pytest.mark.parametrize('path', GENERATED, ids=lambda p: f'{p.parent.name}/{p.name}')
def test_every_committed_generated_config_has_one_worker_after_decode(path):
    system = yaml.safe_load(path.read_text())['system']
    # Only decode may have several workers: every later stage keeps the order the decode gate establishes.
    later = [name for name in system['stages'] if name != 'decode']
    assert {name: system['stages'][name]['procs'] for name in later} == dict.fromkeys(later, 1)
    # The file is what the generator writes now, so a stale or hand-edited one fails here.
    assert system == one_gpu_system(pruned='prune' in system['stages'])
