#!/usr/bin/env python3
"""Model-independent multi-start variable-neighborhood search for HTC_336_4438.

Partitions are bounded compositions of ceil(N / P) base blocks.  Candidate
quality is obtained only from direct H100 numerical-factorization time; this
script never loads or queries the learned/XGBoost cost model.
"""

import csv
import hashlib
import json
import math
import os
import random
import re
import subprocess
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path


ROOT = Path('/output/Partition')
NAME = 'HTC_336_4438'
P = 2048
MAX_NUM = 8
SEED = 3364438
RANDOM_K = (18, 32, 56)
NEIGHBOR_BATCH = 16
MAX_NEW_EVALS_PER_START = 96
MIN_IMPROVEMENT = 0.01
REFINE_REPEATS = 3

MATRIX = (ROOT / 'artifacts/generality835_main_structure_h100_cuda12_1_v1'
          / 'matrix_cache' / f'{NAME}.mtx')
EXE = (ROOT / 'artifacts/a2nnsnsl_backward_greedy_strict_proof_h100_v1'
       / 'bin/PanguLU_output_matrices.h100_cuda12_1_sm90_bound_diag')
STRUCTURE_LOG = (ROOT / 'artifacts/h100_sptrsv_stage16_cuda12_1_v1/logs'
                 / NAME / 'structure-aware.log')
GREEDY_POOL = ROOT / 'artifacts/large13_minref_h100_v1' / NAME / 'candidate_pool.csv'
OUT = ROOT / 'artifacts/htc336_multistart_vns_h100_v1'
LOGS = OUT / 'logs'
REFINE_LOGS = OUT / 'refine_logs'
MEASUREMENTS = OUT / 'measurements.csv'
TRAJECTORY = OUT / 'trajectory.csv'

NUM = re.compile(r'the numerical time is\s+(\S+)\s+s')
PIPE = re.compile(r'wall_clock pipeline_total_ms=(\S+)')
SYM = re.compile(r'wall_clock symbolic_total_ms=(\S+)')
RES = re.compile(r'error is\s+(\S+)')

MEASUREMENT_FIELDS = [
    'candidate_id', 'start', 'iteration', 'neighborhood', 'parent_candidate_id',
    'groups', 'widths', 'ptr', 'status', 'returncode', 'numerical_ms',
    'pipeline_ms', 'symbolic_ms', 'residual', 'elapsed_s', 'log',
    'finished_at_utc',
]
TRAJECTORY_FIELDS = [
    'start', 'iteration', 'neighborhood', 'decision', 'candidate_id',
    'numerical_ms', 'previous_candidate_id', 'previous_numerical_ms',
    'relative_improvement', 'groups', 'widths', 'ptr',
]


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_csv(path, rows, fields):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def read_shape(path):
    with path.open() as source:
        banner = source.readline().lower()
        if not banner.startswith('%%matrixmarket matrix coordinate'):
            raise ValueError(f'coordinate Matrix Market required: {path}')
        line = source.readline()
        while line.startswith('%'):
            line = source.readline()
        nrows, ncols, nnz = map(int, line.split()[:3])
    if nrows != ncols:
        raise ValueError(f'square matrix required: {nrows}x{ncols}')
    return nrows, nnz


def widths_to_ptr(widths, n):
    if not widths or sum(widths) != math.ceil(n / P):
        raise ValueError(f'invalid total width: {widths}')
    if min(widths) < 1 or max(widths) > MAX_NUM:
        raise ValueError(f'invalid bounded composition: {widths}')
    cumulative = 0
    ptr = [0]
    for width in widths:
        cumulative += width
        ptr.append(min(n, cumulative * P))
    if ptr[-1] != n or ptr != sorted(set(ptr)):
        raise ValueError(f'invalid ptr: {ptr}')
    return tuple(ptr)


def ptr_text(widths, n):
    return ';'.join(map(str, widths_to_ptr(widths, n)))


def ptr_to_widths(text, blocks):
    ptr = [int(value) for value in text.split(';')]
    base_boundaries = [value // P for value in ptr[:-1]] + [blocks]
    widths = tuple(b - a for a, b in zip(base_boundaries, base_boundaries[1:]))
    if sum(widths) != blocks or min(widths) < 1 or max(widths) > MAX_NUM:
        raise ValueError(f'ptr is not legal on the base grid: {text}')
    return widths


@lru_cache(maxsize=None)
def composition_count(total, parts):
    if parts == 0:
        return int(total == 0)
    if total < parts or total > MAX_NUM * parts:
        return 0
    return sum(composition_count(total - width, parts - 1)
               for width in range(1, MAX_NUM + 1))


def unrank_composition(total, parts, rank):
    widths = []
    while parts:
        for width in range(1, MAX_NUM + 1):
            count = composition_count(total - width, parts - 1)
            if rank < count:
                widths.append(width)
                total -= width
                parts -= 1
                break
            rank -= count
        else:
            raise RuntimeError('composition unranking failed')
    return tuple(widths)


def projected_structure_widths(n, blocks):
    text = STRUCTURE_LOG.read_text(errors='replace')
    raw = [int(value) for value in re.findall(r'ptr\[\d+\]=(\d+)', text)]
    if not raw:
        raise RuntimeError(f'no structure-aware ptr found in {STRUCTURE_LOG}')
    boundaries = sorted(set(max(1, min(blocks - 1, round(value / P))) for value in raw))
    widths = []
    previous = 0
    for boundary in boundaries + [blocks]:
        widths.append(boundary - previous)
        previous = boundary
    if max(widths) > MAX_NUM:
        raise RuntimeError('projected structure-aware partition violates MAX_NUM')
    return tuple(widths)


def initial_partitions(n, blocks):
    uniform = tuple([MAX_NUM] * (blocks // MAX_NUM)
                    + ([blocks % MAX_NUM] if blocks % MAX_NUM else []))
    starts = [('uniform_max8', uniform),
              ('projected_structure', projected_structure_widths(n, blocks))]
    rng = random.Random(SEED)
    for index, k in enumerate(RANDOM_K, 1):
        capacity = composition_count(blocks, k)
        widths = unrank_composition(blocks, k, rng.randrange(capacity))
        starts.append((f'random_{index}_k{k}', widths))
    if len({ptr_text(widths, n) for _, widths in starts}) != len(starts):
        raise RuntimeError('duplicate initial partitions')
    return starts


def neighbors(widths, kind):
    output = set()
    widths = tuple(widths)
    if kind == 'move_boundary':
        for i in range(len(widths) - 1):
            left, right = widths[i], widths[i + 1]
            if left > 1 and right < MAX_NUM:
                output.add(widths[:i] + (left - 1, right + 1) + widths[i + 2:])
            if right > 1 and left < MAX_NUM:
                output.add(widths[:i] + (left + 1, right - 1) + widths[i + 2:])
    elif kind == 'merge':
        for i in range(len(widths) - 1):
            if widths[i] + widths[i + 1] <= MAX_NUM:
                output.add(widths[:i] + (widths[i] + widths[i + 1],) + widths[i + 2:])
    elif kind == 'split':
        for i, width in enumerate(widths):
            for left in range(1, width):
                output.add(widths[:i] + (left, width - left) + widths[i + 1:])
    else:
        raise ValueError(kind)
    output.discard(widths)
    return sorted(output)


def parse_value(regex, text, scale=1.0):
    match = regex.search(text)
    if not match:
        return ''
    try:
        return float(match.group(1)) * scale
    except ValueError:
        return ''


def execute(ptr, log):
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES='0',
        PANGULU_PARTITION_ALGORITHM='no_merge',
        PANGULU_PARTITION_VERBOSE='0',
        PANGULU_PARTITION_CPU_THREADS='8',
        LD_LIBRARY_PATH=':'.join([
            '/usr/local/cuda-12.1/lib64',
            '/usr/local/cuda-12.1/targets/x86_64-linux/lib',
            '/openbayes/home/mpich-install/lib',
            '/usr/local/nvidia/lib',
            '/usr/local/nvidia/lib64',
        ]),
    )
    started = time.time()
    try:
        process = subprocess.run(
            [str(EXE), '-F', str(MATRIX), '-N', str(len(ptr) - 2),
             '-P', ','.join(map(str, ptr))],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors='replace', timeout=1800,
        )
        output = process.stdout
        returncode = process.returncode
    except subprocess.TimeoutExpired as error:
        output = error.stdout or ''
        if isinstance(output, bytes):
            output = output.decode(errors='replace')
        returncode = 124
    log.write_text(output)
    numerical_ms = parse_value(NUM, output, 1000.0)
    return {
        'status': ('OK' if returncode == 0 and numerical_ms != ''
                   else ('TIMEOUT' if returncode == 124 else 'FAILED')),
        'returncode': returncode,
        'numerical_ms': numerical_ms,
        'pipeline_ms': parse_value(PIPE, output),
        'symbolic_ms': parse_value(SYM, output),
        'residual': parse_value(RES, output),
        'elapsed_s': time.time() - started,
        'log': str(log),
        'finished_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }


def read_greedy(blocks):
    for row in csv.DictReader(GREEDY_POOL.open()):
        if 'greedy' in row['sources'].split('|'):
            return ptr_to_widths(row['ptr'], blocks)
    raise RuntimeError('greedy partition not found')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    REFINE_LOGS.mkdir(parents=True, exist_ok=True)
    n, nnz = read_shape(MATRIX)
    blocks = math.ceil(n / P)
    starts = initial_partitions(n, blocks)

    config = {
        'matrix': NAME, 'matrix_path': str(MATRIX), 'matrix_sha256': sha256(MATRIX),
        'binary': str(EXE), 'binary_sha256': sha256(EXE),
        'platform': 'NVIDIA H100 80GB HBM3', 'cuda': '12.1',
        'objective': 'direct single-run GPU numerical_ms during search',
        'uses_xgboost_or_learned_predictor': False,
        'P': P, 'base_blocks': blocks, 'MAX_NUM': MAX_NUM,
        'starts': [{'name': name, 'groups': len(widths),
                    'widths': ';'.join(map(str, widths)),
                    'ptr': ptr_text(widths, n)} for name, widths in starts],
        'random_seed': SEED, 'random_k': list(RANDOM_K),
        'neighborhoods': ['move_boundary', 'merge', 'split'],
        'neighbor_batch': NEIGHBOR_BATCH,
        'max_new_evaluations_per_start': MAX_NEW_EVALS_PER_START,
        'minimum_single_run_improvement_fraction': MIN_IMPROVEMENT,
        'final_confirmation': {'repeats': REFINE_REPEATS,
                               'metric': 'median numerical_ms'},
    }
    (OUT / 'run_config.json').write_text(json.dumps(config, indent=2) + '\n')

    measurements = list(csv.DictReader(MEASUREMENTS.open())) if MEASUREMENTS.exists() else []
    by_ptr = {row['ptr']: row for row in measurements if row['status'] == 'OK'}
    trajectory = []
    next_id = 1 + max([int(row['candidate_id']) for row in measurements] or [-1])

    def measure(widths, start, iteration, neighborhood, parent_id):
        nonlocal next_id
        key = ptr_text(widths, n)
        if key in by_ptr:
            return by_ptr[key], False
        candidate_id = next_id
        next_id += 1
        print(f'MEASURE id={candidate_id} start={start} iter={iteration} '
              f'neighborhood={neighborhood} groups={len(widths)}', flush=True)
        result = execute(widths_to_ptr(widths, n), LOGS / f'candidate_{candidate_id:05d}.log')
        row = {
            'candidate_id': candidate_id, 'start': start, 'iteration': iteration,
            'neighborhood': neighborhood, 'parent_candidate_id': parent_id,
            'groups': len(widths), 'widths': ';'.join(map(str, widths)),
            'ptr': key, **result,
        }
        measurements.append(row)
        atomic_csv(MEASUREMENTS, measurements, MEASUREMENT_FIELDS)
        if result['status'] != 'OK':
            raise RuntimeError(f'candidate {candidate_id} failed: {result}')
        by_ptr[key] = row
        print(f'  OK numerical_ms={result["numerical_ms"]:.3f} '
              f'elapsed_s={result["elapsed_s"]:.2f}', flush=True)
        return row, True

    if not (OUT / 'warmup.done').exists():
        warmup_ptr = widths_to_ptr(starts[0][1], n)
        warmup = execute(warmup_ptr, LOGS / 'warmup.log')
        if warmup['status'] != 'OK':
            raise RuntimeError(f'warmup failed: {warmup}')
        (OUT / 'warmup.done').write_text('OK\n')

    incumbents = []
    neighborhoods = ('move_boundary', 'merge', 'split')
    for start_index, (start_name, initial) in enumerate(starts):
        rng = random.Random(SEED + start_index * 1009)
        current, created = measure(initial, start_name, 0, 'initial', '')
        new_evaluations = int(created)
        current_widths = tuple(map(int, current['widths'].split(';')))
        neighborhood_index = 0
        iteration = 0
        trajectory.append({
            'start': start_name, 'iteration': 0, 'neighborhood': 'initial',
            'decision': 'initialize', 'candidate_id': current['candidate_id'],
            'numerical_ms': current['numerical_ms'], 'previous_candidate_id': '',
            'previous_numerical_ms': '', 'relative_improvement': '',
            'groups': current['groups'], 'widths': current['widths'], 'ptr': current['ptr'],
        })
        while (neighborhood_index < len(neighborhoods)
               and new_evaluations < MAX_NEW_EVALS_PER_START):
            iteration += 1
            kind = neighborhoods[neighborhood_index]
            candidates = neighbors(current_widths, kind)
            rng.shuffle(candidates)
            remaining = MAX_NEW_EVALS_PER_START - new_evaluations
            # Cap the complete neighborhood batch, including cached candidates.
            # This makes a resumed deterministic run revisit exactly the same
            # sampled batch instead of expanding it merely because old members
            # are now present in the measurement cache.
            selected = candidates[:min(NEIGHBOR_BATCH, remaining)]
            if not selected:
                neighborhood_index += 1
                continue
            evaluated = []
            for widths in selected:
                row, created = measure(widths, start_name, iteration, kind,
                                       current['candidate_id'])
                new_evaluations += int(created)
                evaluated.append(row)
            best = min(evaluated, key=lambda row: float(row['numerical_ms']))
            previous_ms = float(current['numerical_ms'])
            best_ms = float(best['numerical_ms'])
            improvement = (previous_ms - best_ms) / previous_ms
            if improvement >= MIN_IMPROVEMENT:
                previous = current
                current = best
                current_widths = tuple(map(int, current['widths'].split(';')))
                neighborhood_index = 0
                decision = 'accept'
                print(f'ACCEPT start={start_name} kind={kind} id={current["candidate_id"]} '
                      f'{previous_ms:.3f}->{best_ms:.3f} ms ({100*improvement:.2f}%)', flush=True)
            else:
                previous = current
                neighborhood_index += 1
                decision = 'reject_neighborhood'
                print(f'REJECT start={start_name} kind={kind} best={best_ms:.3f} '
                      f'current={previous_ms:.3f}', flush=True)
            trajectory.append({
                'start': start_name, 'iteration': iteration, 'neighborhood': kind,
                'decision': decision, 'candidate_id': best['candidate_id'],
                'numerical_ms': best['numerical_ms'],
                'previous_candidate_id': previous['candidate_id'],
                'previous_numerical_ms': previous['numerical_ms'],
                'relative_improvement': improvement,
                'groups': best['groups'], 'widths': best['widths'], 'ptr': best['ptr'],
            })
            atomic_csv(TRAJECTORY, trajectory, TRAJECTORY_FIELDS)
        current = dict(current)
        current['start'] = start_name
        incumbents.append(current)
        print(f'DONE_START {start_name} incumbent={current["candidate_id"]} '
              f'numerical_ms={float(current["numerical_ms"]):.3f} '
              f'new_evaluations={new_evaluations}', flush=True)

    # Confirm every start incumbent, the best three search measurements, and
    # the published greedy partition in an interleaved three-round experiment.
    finalist_by_ptr = {row['ptr']: row for row in incumbents}
    searched = sorted((row for row in measurements if row['status'] == 'OK'),
                      key=lambda row: float(row['numerical_ms']))
    for row in searched[:3]:
        finalist_by_ptr[row['ptr']] = row
    greedy_widths = read_greedy(blocks)
    greedy_key = ptr_text(greedy_widths, n)
    if greedy_key in by_ptr:
        greedy = dict(by_ptr[greedy_key])
    else:
        greedy, _ = measure(greedy_widths, 'greedy_comparator', 0, 'comparator', '')
    greedy = dict(greedy)
    greedy['start'] = 'greedy_comparator'
    finalist_by_ptr[greedy_key] = greedy
    finalists = sorted(finalist_by_ptr.values(), key=lambda row: int(row['candidate_id']))

    refine_path = OUT / 'refine_measurements.csv'
    refine_fields = ['round', 'order', 'candidate_id', 'source', 'groups', 'widths', 'ptr',
                     'status', 'returncode', 'numerical_ms', 'pipeline_ms', 'symbolic_ms',
                     'residual', 'elapsed_s', 'log', 'finished_at_utc']
    refine = list(csv.DictReader(refine_path.open())) if refine_path.exists() else []
    done = {(int(row['round']), row['candidate_id']) for row in refine if row['status'] == 'OK'}
    for round_index in range(REFINE_REPEATS):
        offset = round_index % len(finalists)
        order = finalists[offset:] + finalists[:offset]
        if round_index % 2:
            order = list(reversed(order))
        for position, candidate in enumerate(order):
            key = (round_index, str(candidate['candidate_id']))
            if key in done:
                continue
            print(f'REFINE round={round_index+1}/{REFINE_REPEATS} '
                  f'order={position+1}/{len(order)} id={candidate["candidate_id"]}', flush=True)
            result = execute(tuple(map(int, candidate['ptr'].split(';'))),
                             REFINE_LOGS / (f'r{round_index+1:02d}_o{position+1:02d}_'
                                            f'id{int(candidate["candidate_id"]):05d}.log'))
            row = {
                'round': round_index, 'order': position,
                'candidate_id': candidate['candidate_id'], 'source': candidate['start'],
                'groups': candidate['groups'], 'widths': candidate['widths'],
                'ptr': candidate['ptr'], **result,
            }
            refine.append(row)
            atomic_csv(refine_path, refine, refine_fields)
            if result['status'] != 'OK':
                raise RuntimeError(f'refine failed: {row}')

    grouped = defaultdict(list)
    for row in refine:
        if row['status'] == 'OK':
            grouped[str(row['candidate_id'])].append(float(row['numerical_ms']))
    summary = []
    for candidate in finalists:
        values = sorted(grouped[str(candidate['candidate_id'])])
        median = values[len(values) // 2]
        summary.append({
            'candidate_id': candidate['candidate_id'], 'source': candidate['start'],
            'groups': candidate['groups'], 'median_numerical_ms': median,
            'min_numerical_ms': min(values), 'max_numerical_ms': max(values),
            'repeats': len(values), 'widths': candidate['widths'], 'ptr': candidate['ptr'],
        })
    summary.sort(key=lambda row: row['median_numerical_ms'])
    summary_fields = list(summary[0])
    atomic_csv(OUT / 'refine_summary.csv', summary, summary_fields)
    best = summary[0]
    greedy_summary = next(row for row in summary if row['source'] == 'greedy_comparator')
    best_vns = min((row for row in summary if row['source'] != 'greedy_comparator'),
                   key=lambda row: row['median_numerical_ms'])
    result = {
        'matrix': NAME,
        'unique_search_candidates_measured': len(measurements),
        'starts': len(starts),
        'best_overall_source': best['source'],
        'best_overall_median_ms': best['median_numerical_ms'],
        'best_vns_source': best_vns['source'],
        'best_vns_median_ms': best_vns['median_numerical_ms'],
        'greedy_median_ms': greedy_summary['median_numerical_ms'],
        'greedy_regret_vs_vns_union_percent':
            (greedy_summary['median_numerical_ms'] / best['median_numerical_ms'] - 1) * 100,
        'vns_regret_vs_greedy_percent':
            (best_vns['median_numerical_ms'] / greedy_summary['median_numerical_ms'] - 1) * 100,
        'uses_xgboost_or_learned_predictor': False,
    }
    (OUT / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
