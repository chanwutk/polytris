"""
Validation: the reference pipeline (python -m reference.main) against the scripts' reference tracks (p002 detection and
tracking), on committed clips: byte-identical tracks per video.
"""

from pathlib import Path

import pytest
import yaml

from experiments.tests.integration import harness

# make_tree writes the scripts' config with a grid; p002 reads none of it.
GRID = {'sample_rates': [1], 'relevance_thresholds': [0.5], 'mistrack_tolerances': [None], 'tile_paddings': ['none'],
        'canvas_scales': [1.0], 'trackers': ['bytetrackcython']}


def reference_config(tree: harness.Tree, path: Path) -> Path:
    """The dataset's detector, as its generated sweep config names it, with p002's tracker and batch size."""
    sweep = yaml.safe_load(harness.sweep_config(tree, path.with_name('sweep.yaml'), path.parent / 'unused', GRID)
                           .read_text())
    stages = sweep['system']['stages']
    config = {'detector': sweep['artifacts']['detector'], 'tracker': 'bytetrackcython', 'batch_size': 1,
              'system': {'queue_maxsize': sweep['system']['queue_maxsize'],
                         'stages': {n: stages[n] for n in ('decode', 'detect', 'track')}}}
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


@pytest.mark.integration
@pytest.mark.parametrize('dataset', ['caldot1-y05', 'jnc0'])
def test_the_reference_pipeline_matches_p002(dataset, tmp_path):
    harness.require_detector(dataset)
    tree = harness.make_tree(tmp_path, dataset, 'valid', GRID)
    # The scripts' reference tracks: p002 detection, then p002 tracking.
    harness.reference(tree)
    out = tmp_path / 'reference-out'
    tree.run('-m', 'reference.main', '--config', str(reference_config(tree, tmp_path / 'reference.yaml')),
             '--videos', str(tree.clips), '--out', str(out))
    for video in tree.videos:
        ours = (out / f'{Path(video).stem}.jsonl').read_text()
        scripts = (tree.execution / video / harness.REFERENCE_FILE).read_text()
        assert ours == scripts, video
