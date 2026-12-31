#!/usr/bin/env python3
"""PRO6000 screen (64/source) and interleaved confirmation for one matrix."""
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path('/output/Partition')
SOURCE = ROOT / 'artifacts/large13_minref_h100_v1'
LEGACY = ROOT / 'artifacts/large_matrix_greedy_quality_h100_v1'
BASE = ROOT / 'artifacts/large13_minref_pro6000_cuda12_8_v1'
NAME = os.environ['TARGET_MATRIX']
GPU = os.environ.get('TARGET_GPU', '0')
OUT = BASE / NAME
SCREEN = OUT / 'gpu_screen64'
REFINE = OUT / 'interleaved_refine64'
SCREEN_LOGS = SCREEN / 'logs'
REFINE_LOGS = REFINE / 'logs'
EXE = (ROOT / 'artifacts/greedy_ge1p2_structural30_main_8nb_backward_exact_'
       'rtx_pro6000_cuda12_8_v1/binaries/'
       'PanguLU_partition_sm120_cuda12_8_profile29_plain_direct_log_abcd')
SOURCES = ('beam512', 'stratified_random', 'sobol_dirichlet')
REPEATS = 3
TIMEOUT = 1800
NUM = re.compile(r'the numerical time is\s+(\S+)\s+s')
PIPE = re.compile(r'wall_clock pipeline_total_ms=(\S+)')
SYM = re.compile(r'wall_clock symbolic_total_ms=(\S+)')
RES = re.compile(r'error is\s+(\S+)')
SCREEN_FIELDS = ['candidate_id', 'primary_source', 'sources', 'groups', 'ptr', 'returncode',
                 'status', 'numerical_ms', 'pipeline_ms', 'symbolic_ms', 'residual',
                 'elapsed_s', 'measurement_origin', 'log', 'finished_at_utc']
REFINE_FIELDS = ['round', 'order', 'candidate_id', 'primary_source', 'sources', 'groups',
                 'ptr', 'status', 'returncode', 'numerical_ms', 'residual', 'elapsed_s', 'log']


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def parse(rx, text, scale=1.0):
    match = rx.search(text)
    if not match:
        return ''
    try:
        return float(match.group(1)) * scale
    except ValueError:
        return ''


def atomic_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def invoke(candidate, matrix, log):
    ptr = candidate['ptr'].split(';')
    env = os.environ.copy()
    cuda = '/output/toolchains/cuda-12.8'
    libraries = [f'{cuda}/lib64', f'{cuda}/targets/x86_64-linux/lib',
                 '/openbayes/home/mpich-install/lib', '/usr/local/nvidia/lib',
                 '/usr/local/nvidia/lib64']
    if env.get('LD_LIBRARY_PATH'):
        libraries.append(env['LD_LIBRARY_PATH'])
    env.update(CUDA_VISIBLE_DEVICES=GPU, PANGULU_PARTITION_ALGORITHM='no_merge',
               PANGULU_PARTITION_VERBOSE='0', PANGULU_PARTITION_CPU_THREADS='8',
               LD_LIBRARY_PATH=':'.join(libraries))
    started = time.time()
    try:
        process = subprocess.run(
            [str(EXE), '-F', str(matrix), '-N', str(len(ptr) - 2), '-P', ','.join(ptr)],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            errors='replace', timeout=TIMEOUT)
        text = process.stdout
        returncode = process.returncode
    except subprocess.TimeoutExpired as error:
        text = error.stdout or ''
        if isinstance(text, bytes):
            text = text.decode(errors='replace')
        returncode = 124
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(text)
    numerical = parse(NUM, text, 1000)
    return {
        'returncode': returncode,
        'status': 'OK' if returncode == 0 and numerical != '' else
                  ('TIMEOUT' if returncode == 124 else 'FAILED'),
        'numerical_ms': numerical,
        'pipeline_ms': parse(PIPE, text),
        'symbolic_ms': parse(SYM, text),
        'residual': RES.search(text).group(1) if RES.search(text) else '',
        'elapsed_s': time.time() - started,
        'log': str(log),
        'finished_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }


def median(values):
    values = sorted(values)
    size = len(values)
    if not size:
        return math.nan
    return values[size // 2] if size % 2 else (values[size // 2 - 1] + values[size // 2]) / 2


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    SCREEN_LOGS.mkdir(parents=True, exist_ok=True)
    REFINE_LOGS.mkdir(parents=True, exist_ok=True)
    generation = json.loads((SOURCE / NAME / 'generation_config.json').read_text())
    matrix = Path(generation['matrix_path'])
    pool = list(csv.DictReader((SOURCE / NAME / 'screen_pool64.csv').open()))
    membership = {source: sum(source in row['sources'].split('|') for row in pool)
                  for source in (*SOURCES, 'greedy')}
    if any(membership[source] != 64 for source in SOURCES) or membership['greedy'] != 1:
        raise SystemExit(f'invalid source membership: {membership}')
    if sha256(matrix) != generation['matrix_sha256']:
        raise SystemExit(f'matrix hash changed: {matrix}')

    screen_path = SCREEN / 'screen.csv'
    rows = list(csv.DictReader(screen_path.open())) if screen_path.exists() else []
    done_ptrs = {row['ptr'] for row in rows if row['status'] == 'OK'}

    # The user explicitly authorized reusing the prior same-platform Beam screen.
    # Match by complete ptr, never by candidate id or rank.  A shared ptr may also
    # belong to an independent source after global deduplication.
    legacy_path = LEGACY / NAME / 'gpu_screen_pro6000_cuda12_8/screen.csv'
    legacy = {row['ptr']: row for row in csv.DictReader(legacy_path.open())
              if row['status'] == 'OK' and row.get('numerical_ms')}
    reused = 0
    for candidate in pool:
        if candidate['ptr'] in done_ptrs or candidate['ptr'] not in legacy:
            continue
        old = legacy[candidate['ptr']]
        row = {key: candidate.get(key, '') for key in
               ('candidate_id', 'primary_source', 'sources', 'groups', 'ptr')}
        row.update(returncode=old.get('returncode', '0'), status='OK',
                   numerical_ms=old['numerical_ms'], pipeline_ms=old.get('pipeline_ms', ''),
                   symbolic_ms=old.get('symbolic_ms', ''), residual=old.get('residual', ''),
                   elapsed_s=old.get('elapsed_s', ''),
                   measurement_origin='reused_legacy_pro6000_ptr_exact',
                   log=old.get('log', ''), finished_at_utc='')
        rows.append(row)
        done_ptrs.add(candidate['ptr'])
        reused += 1
    if reused:
        atomic_csv(screen_path, rows, SCREEN_FIELDS)

    config = {
        'matrix': NAME, 'matrix_path': str(matrix), 'matrix_sha256': sha256(matrix),
        'binary': str(EXE), 'binary_sha256': sha256(EXE),
        'platform': 'NVIDIA RTX PRO 6000 Blackwell Server Edition',
        'cuda': '12.8', 'gpu_arch': 'sm_120', 'physical_gpu_index': int(GPU),
        'metric': 'single-run numerical_ms', 'source_membership': membership,
        'unique_candidates_including_greedy': len(pool),
        'selection': {
            'beam512': 'model ranks 1-64 from the existing 512-candidate beam',
            'stratified_random': 'K-balanced deterministic 64 of 512; no cost model',
            'sobol_dirichlet': 'K-balanced deterministic 64 of 256; no cost model',
        },
        'legacy_reuse': 'exact ptr match; explicitly authorized by user',
        'legacy_reused_this_invocation': reused,
        'refine': 'one screen winner per source plus greedy, 3 interleaved rounds',
    }
    (OUT / 'run_config.json').write_text(json.dumps(config, indent=2) + '\n')

    if not (SCREEN / 'warmup.done').exists():
        warmup = next(row for row in pool if 'greedy' in row['sources'].split('|'))
        result = invoke(warmup, matrix, SCREEN_LOGS / 'warmup.log')
        if result['status'] != 'OK':
            raise SystemExit(f'warmup failed: {result}')
        (SCREEN / 'warmup.done').write_text('OK\n')

    for candidate in pool:
        if candidate['ptr'] in done_ptrs:
            continue
        print(f'SCREEN {NAME} gpu={GPU} done={len(done_ptrs)}/{len(pool)} '
              f'id={candidate["candidate_id"]} sources={candidate["sources"]}', flush=True)
        result = invoke(candidate, matrix,
                        SCREEN_LOGS / f'candidate_{int(candidate["candidate_id"]):04d}.log')
        row = {key: candidate.get(key, '') for key in
               ('candidate_id', 'primary_source', 'sources', 'groups', 'ptr')}
        row.update(result, measurement_origin='new_direct_pro6000')
        rows.append(row)
        atomic_csv(screen_path, rows, SCREEN_FIELDS)
        if result['status'] == 'OK':
            done_ptrs.add(candidate['ptr'])
        print(result['status'], f'numerical_ms={result["numerical_ms"]}',
              f'elapsed_s={result["elapsed_s"]:.2f}', flush=True)
    if len(done_ptrs) != len(pool):
        raise SystemExit(f'screen incomplete: {len(done_ptrs)}/{len(pool)}')

    screen_rows = [row for row in csv.DictReader(screen_path.open()) if row['status'] == 'OK']
    selected = {}
    greedy = next(row for row in screen_rows if 'greedy' in row['sources'].split('|'))
    selected[greedy['ptr']] = greedy
    source_screen_best = {}
    for source in SOURCES:
        eligible = [row for row in screen_rows if source in row['sources'].split('|')]
        best = min(eligible, key=lambda row: float(row['numerical_ms']))
        selected[best['ptr']] = best
        source_screen_best[source] = {'candidate_id': best['candidate_id'],
                                      'numerical_ms': float(best['numerical_ms'])}
    candidates = sorted(selected.values(), key=lambda row: int(row['candidate_id']))
    atomic_csv(REFINE / 'selected_candidates.csv', candidates, SCREEN_FIELDS)

    measurements_path = REFINE / 'measurements.csv'
    measurements = (list(csv.DictReader(measurements_path.open()))
                    if measurements_path.exists() else [])
    complete = {(int(row['round']), row['ptr']) for row in measurements if row['status'] == 'OK'}
    for round_index in range(REPEATS):
        offset = round_index % len(candidates)
        order = candidates[offset:] + candidates[:offset]
        if round_index % 2:
            order.reverse()
        for position, candidate in enumerate(order):
            if (round_index, candidate['ptr']) in complete:
                continue
            print(f'REFINE {NAME} gpu={GPU} round={round_index+1}/{REPEATS} '
                  f'order={position+1}/{len(order)} id={candidate["candidate_id"]}', flush=True)
            result = invoke(candidate, matrix, REFINE_LOGS /
                            f'r{round_index+1:02d}_o{position+1:02d}_id{int(candidate["candidate_id"]):04d}.log')
            row = {'round': round_index, 'order': position,
                   **{key: candidate.get(key, '') for key in
                      ('candidate_id', 'primary_source', 'sources', 'groups', 'ptr')},
                   **{key: result[key] for key in
                      ('status', 'returncode', 'numerical_ms', 'residual', 'elapsed_s', 'log')}}
            measurements.append(row)
            atomic_csv(measurements_path, measurements, REFINE_FIELDS)
            if result['status'] != 'OK':
                raise SystemExit(f'refine failed: {row}')
            complete.add((round_index, candidate['ptr']))

    candidate_summary = []
    for candidate in candidates:
        values = [float(row['numerical_ms']) for row in measurements
                  if row['ptr'] == candidate['ptr'] and row['status'] == 'OK']
        candidate_summary.append({
            'candidate_id': candidate['candidate_id'], 'primary_source': candidate['primary_source'],
            'sources': candidate['sources'], 'groups': candidate['groups'], 'repeats': len(values),
            'median_numerical_ms': median(values), 'ptr': candidate['ptr'],
        })
    candidate_summary.sort(key=lambda row: row['median_numerical_ms'])
    atomic_csv(REFINE / 'summary.csv', candidate_summary, list(candidate_summary[0]))
    source_best = {}
    for source in SOURCES:
        eligible = [row for row in candidate_summary if source in row['sources'].split('|')]
        source_best[source] = min(row['median_numerical_ms'] for row in eligible)
    greedy_result = next(row for row in candidate_summary if 'greedy' in row['sources'].split('|'))
    best = candidate_summary[0]
    result = {
        'matrix': NAME, 'gpu_index': int(GPU), 'unique_screened_candidates': len(screen_rows),
        'per_source_screen_budget': 64, 'source_screen_best': source_screen_best,
        'refine_repeats': REPEATS, 'refined_unique_candidates': len(candidates),
        'source_best_median_ms': source_best, 'best_candidate_id': best['candidate_id'],
        'best_sources': best['sources'], 'best_median_ms': best['median_numerical_ms'],
        'greedy_candidate_id': greedy_result['candidate_id'],
        'greedy_median_ms': greedy_result['median_numerical_ms'],
        'greedy_empirical_regret_percent':
            (greedy_result['median_numerical_ms'] / best['median_numerical_ms'] - 1) * 100,
    }
    (REFINE / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print('MATRIX_COMPLETE', json.dumps(result, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
