"""experiments/measurements_gpu/shared_vs_isolated.py: the selection and the comparison, on synthetic results."""

import json
from pathlib import Path

import pytest
import yaml

from experiments.measurements_gpu import shared_vs_isolated as m
from profiling.config import configurations, parse_sweep_config
from profiling.reduction import duplicates
from tests.profiling.fixtures import sweep_doc


def test_pick_spreads_over_the_grid_without_duplicates(tmp_path):
    path = tmp_path / 'sweep.yaml'
    path.write_text(yaml.safe_dump(sweep_doc(tmp_path)))
    cfg = parse_sweep_config(sweep_doc(tmp_path))
    configs = configurations(cfg)
    runs = [c.id for c in configs if c.id not in duplicates(cfg, configs)]
    picked = m.pick(str(path), 5)
    # Five distinct runs in grid order, from the first to the last.
    assert len(picked) == 5 and picked == [i for i in runs if i in picked]
    assert picked[0] == runs[0] and picked[-1] == runs[-1]
    # Asking for more than there are gives every run once.
    assert m.pick(str(path), 100) == runs


def test_write_config_restricts_the_sweep_and_moves_its_output(tmp_path):
    source = tmp_path / 'sweep.yaml'
    source.write_text(yaml.safe_dump(sweep_doc(tmp_path)))
    out = m.write_config(str(source), tmp_path / 'c' / 'x.yaml', '/elsewhere', ['a', 'b'])
    doc = yaml.safe_load(Path(out).read_text())
    assert doc['output_root'] == '/elsewhere' and doc['configurations'] == ['a', 'b']
    assert {k: v for k, v in doc.items() if k not in ('output_root', 'configurations')} == \
        {k: v for k, v in sweep_doc(tmp_path).items() if k != 'output_root'}


def _run(root: Path, cid: str, runtime_s: float, wall_s: float, tracks: dict[str, str]) -> None:
    run = root / 'runs' / cid
    (run / 'tracks').mkdir(parents=True)
    (run / 'result.json').write_text(json.dumps({'id': cid, 'runtime_s': runtime_s, 'wall_s': wall_s}))
    for name, text in tracks.items():
        (run / 'tracks' / name).write_text(text)


def test_compare_reports_each_ratio_identical_tracks_and_the_summary(tmp_path):
    iso, sha = tmp_path / 'iso', tmp_path / 'sha'
    _run(iso, 'a', 2.0, 30.0, {'v.jsonl': 'x'})
    _run(sha, 'a', 2.2, 3.0, {'v.jsonl': 'x'})
    _run(iso, 'b', 4.0, 32.0, {'v.jsonl': 'y'})
    _run(sha, 'b', 4.0, 5.0, {'v.jsonl': 'z'})
    report = m.compare('ds', iso, sha, ['a', 'b'])
    rows = {r['id']: r for r in report['configurations']}
    assert rows['a']['ratio'] == pytest.approx(1.1) and rows['a']['tracks_identical'] is True
    assert rows['b']['ratio'] == 1.0 and rows['b']['tracks_identical'] is False
    s = report['summary']
    assert s['compared'] == 2 and s['tracks_identical'] == 1 and s['ratio_max'] == pytest.approx(1.1) and s['ratio_min'] == 1.0
    assert s['isolated_wall_s_total'] == 62.0 and s['shared_wall_s_total'] == 8.0


def test_tracks_differing_in_their_files_are_not_identical(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    a.mkdir(), b.mkdir()
    (a / 'v.jsonl').write_text('x')
    (b / 'v.jsonl').write_text('x')
    assert m.identical_tracks(a, b)
    (b / 'w.jsonl').write_text('x')
    assert not m.identical_tracks(a, b)
