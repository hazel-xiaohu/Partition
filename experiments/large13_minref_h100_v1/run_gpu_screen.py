#!/usr/bin/env python3
"""Direct H100 numerical-time screen of every unique candidate."""
import csv
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path('/output/Partition')
NAME = os.environ['TARGET_MATRIX']
BASE = ROOT / 'artifacts/large13_minref_h100_v1'
OUT = BASE / NAME
SCREEN = OUT / 'gpu_screen64'
LOGS = SCREEN / 'logs'
LOGS.mkdir(parents=True, exist_ok=True)
MATRIX = ROOT / 'artifacts/generality835_main_structure_h100_cuda12_1_v1/matrix_cache' / f'{NAME}.mtx'
EXE = ROOT / 'artifacts/a2nnsnsl_backward_greedy_strict_proof_h100_v1/bin/PanguLU_output_matrices.h100_cuda12_1_sm90_bound_diag'
NUM = re.compile(r'the numerical time is\s+(\S+)\s+s')
PIPE = re.compile(r'wall_clock pipeline_total_ms=(\S+)')
SYM = re.compile(r'wall_clock symbolic_total_ms=(\S+)')
RES = re.compile(r'error is\s+(\S+)')
FIELDS = ['candidate_id', 'primary_source', 'sources', 'groups', 'ptr', 'returncode', 'status',
          'numerical_ms', 'pipeline_ms', 'symbolic_ms', 'residual', 'elapsed_s', 'measurement_origin',
          'log', 'finished_at_utc']


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def value(rx, text, scale=1):
    match = rx.search(text)
    if not match:
        return ''
    try:
        return float(match.group(1)) * scale
    except ValueError:
        return ''


def atomic(rows):
    path = SCREEN / 'screen.csv'
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader(); writer.writerows(rows)
    os.replace(tmp, path)


def run(candidate, log):
    ptr = candidate['ptr'].split(';')
    env = os.environ.copy()
    env.update(PANGULU_PARTITION_ALGORITHM='no_merge', PANGULU_PARTITION_VERBOSE='0',
               PANGULU_PARTITION_CPU_THREADS='8',
               LD_LIBRARY_PATH=':'.join(['/usr/local/cuda-12.1/lib64',
                   '/usr/local/cuda-12.1/targets/x86_64-linux/lib', '/openbayes/home/mpich-install/lib',
                   '/usr/local/nvidia/lib', '/usr/local/nvidia/lib64']))
    started = time.time()
    try:
        process = subprocess.run([str(EXE), '-F', str(MATRIX), '-N', str(len(ptr) - 2),
                                  '-P', ','.join(ptr)], env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, errors='replace', timeout=1800)
        text = process.stdout; returncode = process.returncode
    except subprocess.TimeoutExpired as exc:
        text = exc.stdout or ''
        if isinstance(text, bytes):
            text = text.decode(errors='replace')
        returncode = 124
    log.write_text(text)
    numerical = value(NUM, text, 1000)
    return {'returncode': returncode,
            'status': 'OK' if returncode == 0 and numerical != '' else ('TIMEOUT' if returncode == 124 else 'FAILED'),
            'numerical_ms': numerical, 'pipeline_ms': value(PIPE, text), 'symbolic_ms': value(SYM, text),
            'residual': value(RES, text), 'elapsed_s': time.time() - started,
            'measurement_origin': 'new_direct_h100', 'log': str(log),
            'finished_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}


def compatible_reuse_index(matrix_sha, binary_sha):
    old_base = (ROOT / 'artifacts/dp_reference_htc336_h100_v1' if NAME == 'HTC_336_4438'
                else ROOT / 'artifacts/dp_reference_large12_h100_v1' / NAME)
    sources = [(old_base / 'gpu_screen/run_config.json', old_base / 'gpu_screen/screen.csv'),
               (OUT / 'gpu_screen/run_config.json', OUT / 'gpu_screen/screen.csv')]
    index = {}
    for config_path, screen_path in sources:
        if not config_path.exists() or not screen_path.exists():
            continue
        config = json.loads(config_path.read_text())
        if config.get('matrix_sha256') != matrix_sha or config.get('binary_sha256') != binary_sha:
            continue
        for row in csv.DictReader(screen_path.open()):
            if row.get('status') == 'OK' and row.get('numerical_ms'):
                index[row['ptr']] = row
    return index


def main():
    pool = list(csv.DictReader((OUT / 'screen_pool64.csv').open()))
    matrix_sha = sha(MATRIX); binary_sha = sha(EXE)
    output = SCREEN / 'screen.csv'
    rows = list(csv.DictReader(output.open())) if output.exists() else []
    done = {int(r['candidate_id']) for r in rows if r['status'] == 'OK'}
    reuse = compatible_reuse_index(matrix_sha, binary_sha)
    reused_now = 0
    for candidate in pool:
        cid = int(candidate['candidate_id'])
        if cid in done or candidate['ptr'] not in reuse:
            continue
        old = reuse[candidate['ptr']]
        rows.append({'candidate_id': cid, 'primary_source': candidate['primary_source'],
                     'sources': candidate['sources'], 'groups': candidate['groups'], 'ptr': candidate['ptr'],
                     'returncode': old.get('returncode', 0), 'status': 'OK',
                     'numerical_ms': old['numerical_ms'], 'pipeline_ms': old.get('pipeline_ms', ''),
                     'symbolic_ms': old.get('symbolic_ms', ''), 'residual': old.get('residual', ''),
                     'elapsed_s': old.get('elapsed_s', ''), 'measurement_origin': 'reused_compatible_h100',
                     'log': old.get('log', ''), 'finished_at_utc': old.get('finished_at_utc', '')})
        done.add(cid); reused_now += 1
    if reused_now:
        atomic(rows)

    config = {'matrix': str(MATRIX), 'matrix_sha256': matrix_sha, 'binary': str(EXE),
              'binary_sha256': binary_sha, 'platform': 'NVIDIA H100 80GB HBM3', 'cuda': '12.1',
              'metric': 'single-run numerical_ms',
              'selection': 'all unique candidates; no cost-model filtering',
              'candidate_count': len(pool), 'compatible_measurements_reused': reused_now,
              'started_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    (SCREEN / 'run_config.json').write_text(json.dumps(config, indent=2) + '\n')
    if not (SCREEN / 'warmup.done').exists():
        warmup = next((x for x in pool if 'greedy' in x['sources'].split('|')), pool[0])
        result = run(warmup, LOGS / 'warmup.log')
        if result['status'] != 'OK':
            raise SystemExit(f'warmup failed: {result}')
        (SCREEN / 'warmup.done').write_text('OK\n')

    for candidate in pool:
        cid = int(candidate['candidate_id'])
        if cid in done:
            continue
        print(f'[{len(done)+1}/{len(pool)}] {NAME} id={cid} source={candidate["primary_source"]} '
              f'groups={candidate["groups"]}', flush=True)
        result = run(candidate, LOGS / f'candidate_{cid:04d}.log')
        row = {key: candidate.get(key, '') for key in ('candidate_id', 'primary_source', 'sources', 'groups', 'ptr')}
        row.update(result); rows.append(row); atomic(rows)
        if result['status'] == 'OK':
            done.add(cid)
        print(result['status'], f'numerical_ms={result["numerical_ms"]}',
              f'elapsed_s={result["elapsed_s"]:.2f}', flush=True)
    print(f'DONE {NAME} successful={len(done)}/{len(pool)} reused_now={reused_now}', flush=True)


if __name__ == '__main__':
    main()
