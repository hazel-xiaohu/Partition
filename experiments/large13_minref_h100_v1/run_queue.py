#!/usr/bin/env python3
"""Run the minimum-budget reference experiment serially on one H100."""
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('/output/Partition')
HERE = ROOT / 'experiments/large13_minref_h100_v1'
ART = ROOT / 'artifacts/large13_minref_h100_v1'
TARGETS = ['HTC_336_4438', 'a2nnsnsl', 'Ga3As3H12', 'a0nsdsil', 'rajat21', 'c-55',
           'webbase-1M', 'delaunay_n17', 'tmt_sym', 'va2010', 'epb3', 'thermal2', 'thermomech_TC']


def write_status(active=''):
    rows = []
    for name in TARGETS:
        base = ART / name
        pool = list(csv.DictReader((base / 'screen_pool64.csv').open())) if (base / 'screen_pool64.csv').exists() else []
        screen = list(csv.DictReader((base / 'gpu_screen64/screen.csv').open())) if (base / 'gpu_screen64/screen.csv').exists() else []
        ok = sum(r['status'] == 'OK' for r in screen)
        result_path = base / 'interleaved_refine64/result.json'
        rows.append({'matrix': name, 'active': int(name == active), 'unique_candidates': len(pool),
                     'screen_ok': ok, 'screen_rows': len(screen), 'refine_complete': int(result_path.exists()),
                     'regret_percent': json.loads(result_path.read_text()).get('greedy_empirical_regret_percent', '')
                                       if result_path.exists() else ''})
    ART.mkdir(parents=True, exist_ok=True)
    with (ART / 'queue_status.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)


def run(name, script):
    env = os.environ.copy(); env['TARGET_MATRIX'] = name
    print(f'[{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}] {name}: {script}', flush=True)
    returncode = subprocess.call([sys.executable, str(HERE / script)], cwd=ROOT, env=env)
    if returncode:
        raise SystemExit(f'{name} {script} failed rc={returncode}')


def main():
    write_status()
    for name in TARGETS:
        write_status(name)
        run(name, 'generate_candidates.py')
        run(name, 'select_screen64.py'); write_status(name)
        run(name, 'run_gpu_screen.py'); write_status(name)
        run(name, 'run_interleaved_refine.py'); write_status()
    write_status(); print('ALL 13 MATRICES COMPLETE', flush=True)


if __name__ == '__main__':
    main()
