#!/usr/local/bin/python
"""
Both ways (profiling/PLAN-shared-pipelines.md): the same configurations of a dataset's validation sweep, run through
shared pipelines and each as its own execution, to check that shared pipelines measure what isolated runs measure.

    python -m experiments.measurements_gpu.shared_vs_isolated --dataset caldot1-y05 [--count 20]

Picks count configurations evenly over the sweep's grid without its duplicates, writes two copies of the sweep config
restricted to them (results under <output-root>/isolated and <output-root>/shared), runs profiling.main on each
(isolated first, then shared), and writes experiments/measurements-results/shared_vs_isolated/<dataset>.json: each
configuration's runtime_s both ways, their ratio (shared / isolated), and whether every track file is byte-identical,
then the ratio's summary.  Run on one otherwise idle GPU, after any timed sweep has finished.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import duckdb
import numpy as np
import yaml

from profiling.config import configurations, load_sweep_config
from profiling.reduction import duplicates

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / 'experiments' / 'measurements-results' / 'shared_vs_isolated'


def parse_args():
    parser = argparse.ArgumentParser(description='Run the same configurations through shared pipelines and isolated.')
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--count', type=int, default=20)
    parser.add_argument('--output-root', default='/polyis-data/profiling/shared-vs-isolated')
    return parser.parse_args()


def pick(config_path: str, count: int) -> list[str]:
    """count configuration ids spread evenly over the grid without its duplicates (all when there are fewer)."""
    cfg = load_sweep_config(config_path)
    configs = configurations(cfg)
    dup = duplicates(cfg, configs)
    ids = [c.id for c in configs if c.id not in dup]
    # Evenly spaced positions cover every sample rate and both pruning modes of the grid.
    positions = np.unique(np.linspace(0, len(ids) - 1, min(count, len(ids))).round().astype(int))
    return [ids[i] for i in positions]


def write_config(source: str, path: Path, output_root: str, ids: list[str]) -> str:
    """A copy of the sweep config restricted to ids, with its own output root."""
    doc = yaml.safe_load(Path(source).read_text())
    doc.update(output_root=output_root, configurations=ids)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return str(path)


def identical_tracks(a: Path, b: Path) -> bool:
    """Whether two configurations' tracks directories hold the same track files, byte for byte."""
    names = sorted(p.name for p in a.glob('*.jsonl'))
    return names == sorted(p.name for p in b.glob('*.jsonl')) and \
        all((a / n).read_bytes() == (b / n).read_bytes() for n in names)


def compare(dataset: str, isolated_dir: Path, shared_dir: Path, ids: list[str]) -> dict:
    """Per configuration: both runtimes, their ratio, identical tracks; then the ratio's summary."""
    con = duckdb.connect()
    # Every finished configuration's result.json, from each side.
    for side, directory in (('isolated', isolated_dir), ('shared', shared_dir)):
        con.execute(f"""CREATE TABLE {side} AS
                        SELECT id, runtime_s, wall_s FROM read_json_auto('{directory}/runs/*/result.json')""")
    # Track identity is a byte comparison of files, one row per configuration.
    same = [(cid, identical_tracks(isolated_dir / 'runs' / cid / 'tracks', shared_dir / 'runs' / cid / 'tracks'))
            for cid in ids]
    con.execute('CREATE TABLE tracks (id VARCHAR, identical BOOLEAN)')
    con.executemany('INSERT INTO tracks VALUES (?, ?)', same)
    rows = con.execute("""
        SELECT i.id, i.runtime_s AS isolated_runtime_s, s.runtime_s AS shared_runtime_s,
               s.runtime_s / i.runtime_s AS ratio, i.wall_s AS isolated_wall_s, s.wall_s AS shared_wall_s,
               t.identical AS tracks_identical
        FROM isolated i JOIN shared s USING (id) JOIN tracks t USING (id)
        ORDER BY i.id""").fetchall()
    columns = ['id', 'isolated_runtime_s', 'shared_runtime_s', 'ratio', 'isolated_wall_s', 'shared_wall_s',
               'tracks_identical']
    summary = con.execute("""
        SELECT count(*), min(ratio), median(ratio), avg(ratio), max(ratio), sum(CASE WHEN tracks_identical THEN 1 END),
               sum(isolated_wall_s), sum(shared_wall_s)
        FROM (SELECT s.runtime_s / i.runtime_s AS ratio, t.identical AS tracks_identical, i.wall_s AS isolated_wall_s,
                     s.wall_s AS shared_wall_s
              FROM isolated i JOIN shared s USING (id) JOIN tracks t USING (id))""").fetchone()
    keys = ['compared', 'ratio_min', 'ratio_median', 'ratio_mean', 'ratio_max', 'tracks_identical',
            'isolated_wall_s_total', 'shared_wall_s_total']
    return {'dataset': dataset, 'selected': ids, 'summary': dict(zip(keys, summary)),
            'configurations': [dict(zip(columns, r)) for r in rows]}


def main() -> int:
    args = parse_args()
    source = str(REPO / 'experiments' / 'configs' / 'profiling' / f'{args.dataset}.yaml')
    ids = pick(source, args.count)
    scratch = Path(args.output_root)
    results = {}
    # Isolated first, then shared, each with its own output root, so neither touches the sweep's results.
    for mode in ('isolated', 'shared'):
        config = write_config(source, scratch / 'configs' / mode / f'{args.dataset}.yaml', str(scratch / mode), ids)
        command = [sys.executable, '-m', 'profiling.main', '--config', config] + (['--isolated'] if mode == 'isolated'
                                                                                   else [])
        code = subprocess.run(command, cwd=REPO).returncode
        if code != 0:
            print(f'{mode}: profiling.main exited with {code}', file=sys.stderr)
            return code
        results[mode] = scratch / mode / args.dataset / 'profiling'
    report = compare(args.dataset, results['isolated'], results['shared'], ids)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f'{args.dataset}.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report['summary'], indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
