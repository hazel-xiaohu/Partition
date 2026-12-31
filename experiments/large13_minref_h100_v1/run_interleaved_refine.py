#!/usr/bin/env python3
"""Three-round interleaved confirmation of greedy and each source's top-3."""
import csv
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path('/output/Partition')
NAME = os.environ['TARGET_MATRIX']
OUT = ROOT / 'artifacts/large13_minref_h100_v1' / NAME
SCREEN = OUT / 'gpu_screen64'
REFINE = OUT / 'interleaved_refine64'
LOGS = REFINE / 'logs'
LOGS.mkdir(parents=True, exist_ok=True)
MATRIX = ROOT / 'artifacts/generality835_main_structure_h100_cuda12_1_v1/matrix_cache' / f'{NAME}.mtx'
EXE = ROOT / 'artifacts/a2nnsnsl_backward_greedy_strict_proof_h100_v1/bin/PanguLU_output_matrices.h100_cuda12_1_sm90_bound_diag'
NUM = re.compile(r'the numerical time is\s+(\S+)\s+s')
RES = re.compile(r'error is\s+(\S+)')
SOURCES = ('beam512', 'stratified_random', 'sobol_dirichlet')
REPEATS = 3
TOP_PER_SOURCE = 3
FIELDS = ['round', 'order', 'candidate_id', 'primary_source', 'sources', 'groups', 'ptr',
          'status', 'returncode', 'numerical_ms', 'residual', 'elapsed_s', 'log']


def run(candidate, log):
    ptr = candidate['ptr'].split(';')
    env = os.environ.copy()
    env.update(PANGULU_PARTITION_ALGORITHM='no_merge', PANGULU_PARTITION_VERBOSE='0',
               PANGULU_PARTITION_CPU_THREADS='8')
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
    numerical = NUM.search(text); residual = RES.search(text)
    return {'status': 'OK' if returncode == 0 and numerical else ('TIMEOUT' if returncode == 124 else 'FAILED'),
            'returncode': returncode, 'numerical_ms': float(numerical.group(1)) * 1000 if numerical else '',
            'residual': residual.group(1) if residual else '', 'elapsed_s': time.time() - started,
            'log': str(log)}


def atomic(rows):
    path = REFINE / 'measurements.csv'; tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader(); writer.writerows(rows)
    os.replace(tmp, path)


def median(values):
    values = sorted(values)
    n = len(values)
    if not n:
        return math.nan
    return values[n // 2] if n % 2 else (values[n // 2 - 1] + values[n // 2]) / 2


def main():
    screen_rows = [r for r in csv.DictReader((SCREEN / 'screen.csv').open()) if r['status'] == 'OK']
    selected = {}
    greedy = next(r for r in screen_rows if 'greedy' in r['sources'].split('|'))
    selected[greedy['candidate_id']] = greedy
    for source in SOURCES:
        eligible = [r for r in screen_rows if source in r['sources'].split('|')]
        eligible.sort(key=lambda r: float(r['numerical_ms']))
        for row in eligible[:TOP_PER_SOURCE]:
            selected[row['candidate_id']] = row
    candidates = sorted(selected.values(), key=lambda r: int(r['candidate_id']))
    with (REFINE / 'selected_candidates.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=screen_rows[0].keys())
        writer.writeheader(); writer.writerows(candidates)

    output = REFINE / 'measurements.csv'
    measurements = list(csv.DictReader(output.open())) if output.exists() else []
    done = {(int(r['round']), r['candidate_id']) for r in measurements if r['status'] == 'OK'}
    for round_index in range(REPEATS):
        offset = round_index * max(1, len(candidates) // REPEATS)
        order = candidates[offset:] + candidates[:offset]
        if round_index % 2:
            order = list(reversed(order))
        for position, candidate in enumerate(order):
            key = (round_index, candidate['candidate_id'])
            if key in done:
                continue
            print(f'{NAME} round={round_index+1}/{REPEATS} order={position+1}/{len(order)} '
                  f'id={candidate["candidate_id"]}', flush=True)
            result = run(candidate, LOGS / f'r{round_index+1:02d}_o{position+1:02d}_id{int(candidate["candidate_id"]):04d}.log')
            row = {'round': round_index, 'order': position, 'candidate_id': candidate['candidate_id'],
                   'primary_source': candidate['primary_source'], 'sources': candidate['sources'],
                   'groups': candidate['groups'], 'ptr': candidate['ptr'], **result}
            measurements.append(row); atomic(measurements)

    summary = []
    for candidate in candidates:
        values = [float(r['numerical_ms']) for r in measurements
                  if r['candidate_id'] == candidate['candidate_id'] and r['status'] == 'OK']
        summary.append({'candidate_id': candidate['candidate_id'], 'primary_source': candidate['primary_source'],
                        'sources': candidate['sources'], 'groups': candidate['groups'], 'repeats': len(values),
                        'median_numerical_ms': median(values), 'ptr': candidate['ptr']})
    summary.sort(key=lambda r: r['median_numerical_ms'])
    with (REFINE / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader(); writer.writerows(summary)

    best = summary[0]
    greedy_summary = next(r for r in summary if 'greedy' in r['sources'].split('|'))
    source_best = {}
    for source in SOURCES:
        eligible = [r for r in summary if source in r['sources'].split('|')]
        source_best[source] = min(r['median_numerical_ms'] for r in eligible)
    result = {'matrix': NAME, 'screened_unique_candidates': len(screen_rows),
              'refine_repeats': REPEATS, 'top_per_source': TOP_PER_SOURCE,
              'best_candidate_id': best['candidate_id'], 'best_sources': best['sources'],
              'best_median_ms': best['median_numerical_ms'], 'source_best_median_ms': source_best,
              'greedy_candidate_id': greedy_summary['candidate_id'],
              'greedy_median_ms': greedy_summary['median_numerical_ms'],
              'greedy_empirical_regret_percent':
                  (greedy_summary['median_numerical_ms'] / best['median_numerical_ms'] - 1) * 100}
    (REFINE / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
