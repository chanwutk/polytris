"""A stand-in for `python -m profiling.shared` with the same command line, for profiling's subprocess test.

Writes each planned configuration's outputs and the record as profiling.shared does (the record also holds its
arguments), and kills itself with SIGKILL on reaching a configuration whose relevance_threshold is 0.75 (no report,
like an out-of-memory kill).
"""

import argparse
import os
import signal
import sys

import yaml

from profiling.files import write_json_atomically
from profiling.shared import read_plan
from tests.profiling.fixtures import write_fake_outputs


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', required=True)
    parser.add_argument('--videos', required=True)
    parser.add_argument('--record', required=True)
    parser.add_argument('--launched-at', type=float, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    entries, _ = read_plan(args.plan)
    record = {'configurations': [e.id for e in entries], 'startup_s': 1.0, 'ran': [], 'repeat': None,
              'shutdown_s': None, 'argv': vars(args)}
    write_json_atomically(args.record, record)
    print('stand-in pipeline stderr line', file=sys.stderr, flush=True)
    for e in entries:
        if yaml.safe_load(open(e.config))['params']['relevance_threshold'] == 0.75:
            os.kill(os.getpid(), signal.SIGKILL)
        write_fake_outputs(e.out, args.videos, 3.5, saved=False)
        record['ran'].append({'id': e.id, 'runtime_s': 3.5, 'wall_s': 4.0})
        write_json_atomically(args.record, record)
    return 0


if __name__ == '__main__':
    sys.exit(main())
