"""
Write one reference-pipeline config per dataset (reference/config.py) from its validation sweep config
(experiments/configs/profiling/<dataset>.yaml): the same detector and the same decode/detect/track workers, with p002's
tracker.  batch_size 1 (p002's per-frame detect) goes to experiments/configs/reference/, and each other --batch-sizes
value to experiments/configs/reference-batch<n>/.  Run in the polyis container (the detector paths must exist):

    python -m experiments.tools.reference.make_configs [--datasets caldot1-y05 ...] [--batch-sizes 1 4]
"""

import argparse
from pathlib import Path

import yaml

from reference.config import STAGES, parse_reference_config

ROOT = Path(__file__).resolve().parents[2]   # experiments/
VALID = ROOT / 'configs' / 'profiling'
# p002_preprocess_naive_tracking's tracker.
TRACKER = 'bytetrackcython'


def parse_args():
    parser = argparse.ArgumentParser(description='Write reference-pipeline configs from the validation sweep configs.')
    parser.add_argument('--datasets', nargs='+', default=None)
    parser.add_argument('--batch-sizes', nargs='+', type=int, default=[1, 4])
    return parser.parse_args()


def out_dir(batch_size: int) -> Path:
    """Where the configs of one batch size go: p002's batch size 1 is the plain reference."""
    return ROOT / 'configs' / ('reference' if batch_size == 1 else f'reference-batch{batch_size}')


def reference_doc(sweep: dict, batch_size: int) -> dict:
    """The sweep's detector and its decode, detect and track workers; nothing of Tetris's own knobs."""
    stages = sweep['system']['stages']
    return {'detector': sweep['artifacts']['detector'], 'tracker': TRACKER, 'batch_size': batch_size,
            'system': {'queue_maxsize': sweep['system']['queue_maxsize'], 'stages': {n: stages[n] for n in STAGES}}}


def main() -> None:
    args = parse_args()
    datasets = args.datasets or sorted(p.stem for p in VALID.glob('*.yaml'))
    for batch_size in args.batch_sizes:
        out = out_dir(batch_size)
        out.mkdir(parents=True, exist_ok=True)
        for dataset in datasets:
            doc = reference_doc(yaml.safe_load((VALID / f'{dataset}.yaml').read_text()), batch_size)
            # Every path must exist and every field be valid before the file is written.
            parse_reference_config(doc)
            path = out / f'{dataset}.yaml'
            path.write_text(f'# {dataset} reference pipeline, batch size {batch_size} (written by '
                            f'experiments/tools/reference/make_configs.py from profiling/{dataset}.yaml).\n'
                            + yaml.safe_dump(doc, sort_keys=False))
            print(f'{path.relative_to(ROOT.parent)}')


if __name__ == '__main__':
    main()
