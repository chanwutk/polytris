"""The generated system section (one worker per stage) and every committed config generated with it."""

from pathlib import Path

import pytest
import yaml

from execution.config import GPU_STAGES, STAGES, _system
from experiments.tools.execution.make_paper_configs import one_gpu_system

REPO = Path(__file__).resolve().parents[2]
# Every config written with one_gpu_system: the profiling sweeps and the paper's operating points.
GENERATED = sorted([*(REPO / 'experiments' / 'configs' / 'profiling').glob('*.yaml'),
                    *(REPO / 'experiments' / 'configs' / 'execution' / 'paper').glob('*.yaml')])


@pytest.mark.parametrize('pruned', [True, False])
def test_every_stage_has_one_worker_and_the_gpu_stages_use_gpu_0(pruned):
    system = one_gpu_system(pruned)
    # execution's stages in pipeline order, prune only when pruning.
    assert list(system['stages']) == [s for s in STAGES if s != 'prune' or pruned]
    for name, entry in system['stages'].items():
        assert entry == ({'procs': 1, 'gpu': 0} if name in GPU_STAGES else {'procs': 1}), name
    assert system['queue_maxsize'] == 2
    # execution's own validation accepts the section for that pruning mode.
    _system(system, use_prune=pruned)


def test_the_committed_generated_configs_are_all_found():
    # 7 profiling sweeps and 14 paper operating points (2 HOTA-loss levels for each of 7 datasets).
    assert len(GENERATED) == 21


@pytest.mark.parametrize('path', GENERATED, ids=lambda p: f'{p.parent.name}/{p.name}')
def test_every_committed_generated_config_runs_one_worker_per_stage(path):
    system = yaml.safe_load(path.read_text())['system']
    assert {name: entry['procs'] for name, entry in system['stages'].items()} == dict.fromkeys(system['stages'], 1)
    # The file is what the generator writes now, so a stale or hand-edited one fails here.
    assert system == one_gpu_system(pruned='prune' in system['stages'])
