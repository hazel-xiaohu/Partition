#!/usr/bin/env python3
"""Generate a small-budget, model-independent reference pool.

Raw budgets per matrix:
  * all 512 existing beam candidates;
  * 512 K-stratified uniformly sampled legal compositions;
  * 256 Sobol points transformed to Dirichlet weights.

The latter two sources never call the learned partition cost model.
"""
import csv
import hashlib
import json
import math
import os
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import gammaincinv
from scipy.stats import qmc

ROOT = Path('/output/Partition')
SRC = ROOT / 'artifacts/large_matrix_greedy_quality_h100_v1'
BASE = ROOT / 'artifacts/large13_minref_h100_v1'
NAME = os.environ['TARGET_MATRIX']
OUT = BASE / NAME
P = 2048
MAX_WIDTH = 8
STRATIFIED_BUDGET = 512
SOBOL_BUDGET = 256
BEAM_BUDGET = 512


def matrix_path(name):
    return ROOT / 'artifacts/generality835_main_structure_h100_cuda12_1_v1/matrix_cache' / f'{name}.mtx'


def read_shape(path):
    with path.open() as f:
        banner = f.readline().lower()
        if not banner.startswith('%%matrixmarket matrix coordinate'):
            raise ValueError(f'coordinate Matrix Market required: {path}')
        line = f.readline()
        while line.startswith('%'):
            line = f.readline()
        nrows, ncols, nnz = map(int, line.split())
    if nrows != ncols:
        raise ValueError(f'square matrix required: {nrows}x{ncols}')
    return nrows, nnz


@lru_cache(maxsize=None)
def ways(total, parts):
    if parts == 0:
        return int(total == 0)
    if total < parts or total > MAX_WIDTH * parts:
        return 0
    return sum(ways(total - width, parts - 1) for width in range(1, MAX_WIDTH + 1))


def unrank_composition(total, parts, rank):
    result = []
    while parts:
        for width in range(1, MAX_WIDTH + 1):
            count = ways(total - width, parts - 1)
            if rank < count:
                result.append(width)
                total -= width
                parts -= 1
                break
            rank -= count
        else:
            raise RuntimeError('composition unrank failed')
    return result


def k_strata(blocks, count=16):
    kmin = math.ceil(blocks / MAX_WIDTH)
    available = blocks - kmin + 1
    wanted = min(count, available)
    if wanted == available:
        return list(range(kmin, blocks + 1))
    values = []
    for i in range(wanted):
        value = round(kmin * (blocks / kmin) ** (i / (wanted - 1)))
        if value not in values:
            values.append(value)
    # Rounding can collapse neighboring geometric quantiles. Fill with the
    # farthest legal K values until the requested number of strata is reached.
    while len(values) < wanted:
        candidates = [k for k in range(kmin, blocks + 1) if k not in values]
        value = max(candidates, key=lambda k: min(abs(k - x) for x in values))
        values.append(value)
    return sorted(values)


def quotas(blocks, budget, strata):
    capacity = {k: ways(blocks, k) for k in strata}
    quota = {k: 0 for k in strata}
    while sum(quota.values()) < budget:
        progressed = False
        for k in strata:
            if quota[k] < capacity[k]:
                quota[k] += 1
                progressed = True
                if sum(quota.values()) == budget:
                    break
        if not progressed:
            raise RuntimeError(f'only {sum(capacity.values())} partitions available for budget {budget}')
    return quota


def widths_to_ptr(widths, n):
    blocks = 0
    ptr = [0]
    for width in widths:
        blocks += width
        ptr.append(min(n, blocks * P))
    if ptr[-1] != n:
        raise ValueError((ptr[-1], n))
    return ';'.join(map(str, ptr))


def stratified_candidates(blocks, n, seed):
    strata = k_strata(blocks)
    quota = quotas(blocks, STRATIFIED_BUDGET, strata)
    rng = random.Random(seed)
    rows = []
    for k in strata:
        selected = set()
        capacity = ways(blocks, k)
        while len(selected) < quota[k]:
            selected.add(rng.randrange(capacity))
        for rank in sorted(selected):
            widths = unrank_composition(blocks, k, rank)
            rows.append({'source': 'stratified_random', 'detail': f'K={k};uniform_rank={rank}',
                         'groups': k, 'ptr': widths_to_ptr(widths, n)})
    if len(rows) != STRATIFIED_BUDGET:
        raise RuntimeError(len(rows))
    return rows, strata, quota


def bounded_apportion(weights, total):
    """Round positive weights to integers in [1,8] summing to total."""
    k = len(weights)
    remaining = total - k
    extra = np.zeros(k, dtype=np.int64)
    active = np.ones(k, dtype=bool)
    while True:
        idx = np.flatnonzero(active)
        if not len(idx):
            break
        w = weights[idx]
        ideal = remaining * w / w.sum()
        capped = ideal >= (MAX_WIDTH - 1)
        if not np.any(capped):
            floor = np.floor(ideal).astype(np.int64)
            extra[idx] = floor
            left = remaining - int(floor.sum())
            order = idx[np.argsort(-(ideal - floor), kind='stable')]
            for i in order[:left]:
                extra[i] += 1
            break
        cap_idx = idx[capped]
        extra[cap_idx] = MAX_WIDTH - 1
        remaining -= (MAX_WIDTH - 1) * len(cap_idx)
        active[cap_idx] = False
    widths = (extra + 1).tolist()
    if sum(widths) != total or min(widths) < 1 or max(widths) > MAX_WIDTH:
        raise RuntimeError((sum(widths), min(widths), max(widths), total))
    return widths


def sobol_dirichlet_candidates(blocks, n, seed):
    strata = k_strata(blocks)
    quota = quotas(blocks, SOBOL_BUDGET, strata)
    # A scrambled Sobol design is transformed with Gamma inverse CDFs. After
    # normalization this is a Dirichlet draw; alpha is stratified to cover
    # skewed, neutral, and balanced partitions.
    design = qmc.Sobol(d=blocks, scramble=True, seed=seed).random_base2(m=13)
    alphas = (0.35, 1.0, 3.0)
    rows = []
    for stratum_index, k in enumerate(strata):
        seen = set()
        for j in range(len(design)):
            # Sequential traversal covers the complete 2^m Sobol design.  A
            # stratum-specific odd offset avoids giving every K the same prefix.
            point = design[(j + stratum_index * 521) % len(design), :k]
            alpha = alphas[j % len(alphas)]
            weights = gammaincinv(alpha, np.clip(point, 1e-12, 1 - 1e-12))
            ptr = widths_to_ptr(bounded_apportion(weights, blocks), n)
            if ptr in seen:
                continue
            seen.add(ptr)
            rows.append({'source': 'sobol_dirichlet',
                         'detail': f'K={k};alpha={alpha};sobol_index={j}',
                         'groups': k, 'ptr': ptr})
            if len(seen) == quota[k]:
                break
        if len(seen) != quota[k]:
            raise RuntimeError(f'Sobol uniqueness shortfall K={k}: {len(seen)}/{quota[k]}')
    if len(rows) != SOBOL_BUDGET:
        raise RuntimeError(len(rows))
    return rows, strata, quota


def valid_ptr(text, n, blocks):
    ptr = list(map(int, text.split(';')))
    if ptr[0] != 0 or ptr[-1] != n or ptr != sorted(set(ptr)):
        return False
    block_path = [x // P for x in ptr[:-1]] + [blocks]
    return all(1 <= b - a <= MAX_WIDTH for a, b in zip(block_path, block_path[1:]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    matrix = matrix_path(NAME)
    n, nnz = read_shape(matrix)
    blocks = math.ceil(n / P)
    seed = int.from_bytes(hashlib.sha256(NAME.encode()).digest()[:8], 'little')
    records = []

    beam = list(csv.DictReader((SRC / NAME / 'beam_w512.csv').open()))
    if len(beam) != BEAM_BUDGET:
        raise RuntimeError(f'{NAME}: beam count {len(beam)} != {BEAM_BUDGET}')
    for row in beam:
        records.append({'source': 'beam512', 'detail': f'model_rank={row["rank"]}',
                        'groups': int(row['groups']), 'ptr': row['ptr']})

    random_rows, random_strata, random_quota = stratified_candidates(blocks, n, seed)
    sobol_rows, sobol_strata, sobol_quota = sobol_dirichlet_candidates(blocks, n, seed ^ 0x5A17)
    records.extend(random_rows)
    records.extend(sobol_rows)

    greedy = next(r for r in csv.DictReader((SRC / 'greedy_candidates.csv').open()) if r['matrix'] == NAME)
    records.append({'source': 'greedy', 'detail': 'published_greedy',
                    'groups': int(greedy['selected_blocks']), 'ptr': greedy['ptr']})

    for row in records:
        if not valid_ptr(row['ptr'], n, blocks):
            raise ValueError(f'invalid ptr: {row}')

    merged = {}
    for row in records:
        ptr = row['ptr']
        if ptr not in merged:
            merged[ptr] = {'primary_source': row['source'], 'sources': [row['source']],
                           'details': [row['detail']], 'groups': row['groups'], 'ptr': ptr}
        else:
            if row['source'] not in merged[ptr]['sources']:
                merged[ptr]['sources'].append(row['source'])
            merged[ptr]['details'].append(row['detail'])

    # Hash ordering removes source-by-time confounding during the one-shot GPU screen.
    rows = sorted(merged.values(), key=lambda r: hashlib.sha256((NAME + '|' + r['ptr']).encode()).hexdigest())
    output = []
    for candidate_id, row in enumerate(rows):
        output.append({'candidate_id': candidate_id, 'primary_source': row['primary_source'],
                       'sources': '|'.join(row['sources']), 'details': '|'.join(row['details']),
                       'groups': row['groups'], 'ptr': row['ptr']})
    fields = ['candidate_id', 'primary_source', 'sources', 'details', 'groups', 'ptr']
    with (OUT / 'candidate_pool.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(output)

    source_counts = {source: sum(source in r['sources'].split('|') for r in output)
                     for source in ('beam512', 'stratified_random', 'sobol_dirichlet', 'greedy')}
    config = {
        'matrix': NAME, 'matrix_path': str(matrix), 'n': n, 'nnz': nnz,
        'base_nb': P, 'base_blocks': blocks, 'max_width': MAX_WIDTH,
        'raw_budgets': {'beam512': BEAM_BUDGET, 'stratified_random': STRATIFIED_BUDGET,
                        'sobol_dirichlet': SOBOL_BUDGET, 'greedy': 1},
        'raw_records': len(records), 'unique_ptrs': len(output),
        'source_membership_after_global_dedup': source_counts,
        'stratified_k_values': random_strata, 'stratified_quota_by_k': random_quota,
        'sobol_k_values': sobol_strata, 'sobol_quota_by_k': sobol_quota,
        'sobol_dirichlet_alphas': [0.35, 1.0, 3.0],
        'selection': 'all unique candidates go directly to GPU; no cost-model preselection',
        'matrix_sha256': hashlib.sha256(matrix.read_bytes()).hexdigest(),
    }
    (OUT / 'generation_config.json').write_text(json.dumps(config, indent=2) + '\n')
    print(json.dumps(config, indent=2), flush=True)


if __name__ == '__main__':
    main()
