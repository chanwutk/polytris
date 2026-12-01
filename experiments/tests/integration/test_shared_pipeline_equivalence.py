"""
Validation: a sweep through shared pipelines (profiling/shared.py) against the same configurations each run as its own
execution (--isolated), on committed clips with the real stages.

Two pipelines (with and without pruning), two configurations each, and inside each pipeline every swept parameter
differs.  Tracks must be byte-identical, except a pruned video whose ILP stopped at its time limit in the isolated run
(the isolated run saves, so each solve's status is known): a stopped solve is not unique.  Each pipeline's drift check
must have rerun its first configuration.
"""

import json
from pathlib import Path

import pytest

from execution.save import PRUNE_PARAMS, param_str
from tetris.io.cache import EXEC_STAGE_MAP
from experiments.tests.integration import harness

GUROBI_OPTIMAL = 2
GRID = {'sample_rates': [4], 'relevance_thresholds': [0.25, 0.5], 'mistrack_tolerances': [None, 0.4],
        'tile_paddings': ['none', 'tr'], 'canvas_scales': [1.0], 'trackers': ['sortcython', 'bytetrackcython']}
# Within each pipeline the two configurations differ in relevance threshold, padding, and tracker.
SELECTED = ['ShuffleNet05_60_4_r025_none_s100_sortcython', 'ShuffleNet05_60_4_r050_tr_s100_bytetrackcython',
            'ShuffleNet05_60_4_040_r025_tr_s100_sortcython', 'ShuffleNet05_60_4_040_r050_none_s100_bytetrackcython']


@pytest.mark.integration
def test_shared_pipelines_give_the_isolated_runs_tracks(tmp_path):
    dataset = 'caldot1-y05'
    harness.require_detector(dataset)
    tree = harness.make_tree(tmp_path, dataset, 'valid', GRID)
    harness.reference(tree)
    shared_out, isolated_out = tmp_path / 'shared', tmp_path / 'isolated'
    selection = {'configurations': sorted(SELECTED)}
    shared = str(harness.sweep_config(tree, tmp_path / 'shared.yaml', shared_out, GRID, **selection))
    isolated = str(harness.sweep_config(tree, tmp_path / 'isolated.yaml', isolated_out, GRID, **selection))
    # Shared first, then each configuration alone with --save (which runs isolated) for each solve's status.
    tree.run('-m', 'profiling.main', '--config', shared)
    tree.run('-m', 'profiling.main', '--config', isolated, '--save')

    shared_dir, isolated_dir = shared_out / dataset / 'profiling', isolated_out / dataset / 'profiling'
    compared, exact, stopped = 0, 0, []
    for cid in SELECTED:
        result = json.loads((shared_dir / 'runs' / cid / 'result.json').read_text())
        pruned = result['params']['mistrack_tolerance'] is not None
        assert result['pipeline'] is not None and result['wall_s'] >= result['runtime_s'] > 0
        for video in tree.videos:
            name = Path(video).stem + '.jsonl'
            same = (shared_dir / 'runs' / cid / 'tracks' / name).read_bytes() == \
                (isolated_dir / 'runs' / cid / 'tracks' / name).read_bytes()
            compared += 1
            exact += same
            if same:
                continue
            # Only a pruned video whose isolated solve stopped at its time limit may differ.
            assert pruned, f'{cid} {video}: tracks differ without pruning'
            prune_dir = param_str(result['params'], *PRUNE_PARAMS)
            ilp = json.loads((isolated_out / dataset / 'execution' / video / EXEC_STAGE_MAP['pruned-polyominoes'] / prune_dir /
                              'ilp.json').read_text())
            assert ilp['status'] != GUROBI_OPTIMAL, f'{cid} {video}: tracks differ although the solve was optimal'
            stopped.append((cid, video))
    print(json.dumps({'compared': compared, 'exact': exact, 'stopped_solves': stopped}, indent=1))
    assert compared == len(SELECTED) * len(tree.videos)

    # One pipeline per pruning mode, each with its drift check.
    records = sorted((shared_dir / 'pipelines').glob('[0-9]*.json'))
    records = [json.loads(p.read_text()) for p in records if not p.name.endswith('.plan.json')]
    assert len(records) == 2
    for record in records:
        assert record['repeat']['id'] == record['configurations'][0] and record['startup_s'] > 0
        assert [r['id'] for r in record['ran']] == record['configurations'] and record['shutdown_s'] >= 0
        print(json.dumps({k: record[k] for k in ('startup_s', 'repeat', 'shutdown_s')}))
    lines = [json.loads(line) for line in (shared_dir / 'invocations.jsonl').read_text().splitlines()]
    assert [(line['mode'], line['ran'], line['failed']) for line in lines] == [('shared', 4, 0)]
