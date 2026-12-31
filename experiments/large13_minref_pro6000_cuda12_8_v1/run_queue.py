#!/usr/bin/env python3
"""Run a comma-separated subset serially on one physical GPU."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('/output/Partition')
HERE = ROOT / 'experiments/large13_minref_pro6000_cuda12_8_v1'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', required=True)
    parser.add_argument('--targets', required=True)
    args = parser.parse_args()
    targets = [value for value in args.targets.split(',') if value]
    for index, name in enumerate(targets, 1):
        env = os.environ.copy()
        env.update(TARGET_MATRIX=name, TARGET_GPU=args.gpu)
        print(f'QUEUE gpu={args.gpu} matrix={index}/{len(targets)} name={name} '
              f'time={time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}', flush=True)
        returncode = subprocess.call([sys.executable, str(HERE / 'run_matrix.py')],
                                     cwd=ROOT, env=env)
        if returncode:
            raise SystemExit(f'{name} failed rc={returncode}')
    print(f'QUEUE_COMPLETE gpu={args.gpu} matrices={len(targets)}', flush=True)


if __name__ == '__main__':
    main()
