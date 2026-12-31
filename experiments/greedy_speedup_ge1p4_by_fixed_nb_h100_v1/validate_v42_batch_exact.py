#!/usr/bin/env python3
import csv
import math
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path('/output/Partition/artifacts/v42_fast_features_shadow_h100_v1')
EXE = ROOT / 'PanguLU_output_matrices.batch_exact_test'
MATRICES = {
    't3dl_e': Path('/output/Partition/artifacts/fixed_nb_oracle_balanced40_h100_v1/matrices/t3dl_e.mtx'),
    'bcsstm25': Path('/output/Partition/artifacts/greedy_speedup_ge1p4_by_fixed_nb_h100_v1/expansion/matrices/bcsstm25.mtx'),
    'F2': Path('/output/Partition/artifacts/p0_calibration_v1/matrices/F2.mtx'),
    'delaunay_n17': Path('/output/Partition/artifacts/v4_1_exact_vs_expanded_oracle_h100_20260804/matrices/delaunay_n17.mtx'),
    'NotreDame_www': Path('/output/Partition/artifacts/p0_calibration_v1/matrices/NotreDame_www.mtx'),
}
PATS = {
    'build_ms': re.compile(r'partition greedy v1:.*?build=([0-9.eE+-]+) ms'),
    'search_ms': re.compile(r'partition greedy v1:.*?search=([0-9.eE+-]+) ms'),
    'predicted_ms': re.compile(r'partition greedy v1:.*?predicted=([0-9.eE+-]+) ms'),
    'selected_blocks': re.compile(r'partition greedy v1:.*?selected_blocks=([0-9]+)'),
    'cache_build_ms': re.compile(r'interval_cache=enabled.*?build=([0-9.eE+-]+)_ms'),
}


def run(matrix, path, mode):
    out = ROOT / 'batch_runs' / matrix / mode
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        PANGULU_PARTITION_MODEL_MODE='exact',
        PANGULU_PARTITION_ALGORITHM='greedy_backward_cached',
        PANGULU_PARTITION_BACKWARD_MODEL='v4_2',
        PANGULU_PARTITION_CPU_THREADS='8',
        PANGULU_PARTITION_VERBOSE='0',
        PANGULU_PARTITION_PTR_AUDIT=str(out / 'ptr.csv'),
        PANGULU_PARTITION_BACKWARD_AUDIT=str(out / 'boundary.csv'),
    )
    env.pop('PANGULU_PARTITION_INTERVAL_CACHE_SHADOW', None)
    env.pop('PANGULU_PARTITION_JOINT_SHADOW', None)
    if mode == 'batch':
        env['PANGULU_PARTITION_V42_FAST_FEATURES'] = '1'
        env['PANGULU_PARTITION_V42_BATCH'] = '1'
        env['PANGULU_PARTITION_SORTED_PANEL_FAST'] = '1'
    else:
        env['PANGULU_PARTITION_V42_FAST_FEATURES'] = '0'
        env['PANGULU_PARTITION_V42_BATCH'] = '0'
        env['PANGULU_PARTITION_SORTED_PANEL_FAST'] = '0'
    started = time.monotonic()
    proc = subprocess.run(
        [str(EXE), '-F', str(path)], stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, errors='replace', env=env,
        timeout=900,
    )
    wall = time.monotonic() - started
    (out / 'run.log').write_text(proc.stdout)
    parsed = {}
    for key, pattern in PATS.items():
        match = pattern.search(proc.stdout)
        parsed[key] = (int(match.group(1)) if key == 'selected_blocks' else float(match.group(1))) if match else None
    return proc.returncode, wall, parsed, out


def compare(scalar, batch):
    ptr_same = (scalar / 'ptr.csv').read_bytes() == (batch / 'ptr.csv').read_bytes()
    left = list(csv.DictReader(open(scalar / 'boundary.csv')))
    right = list(csv.DictReader(open(batch / 'boundary.csv')))
    actions_same = len(left) == len(right) and all(
        a['action'] == b['action'] and a['forced_action'] == b['forced_action']
        for a, b in zip(left, right)
    )
    fields = ['keep_layer_ms', 'first_suffix_layer_ms', 'split_affected_ms',
              'merged_layer_ms', 'benefit_ratio', 'suffix_total_ms']
    max_rel = math.inf if len(left) != len(right) else 0.0
    if len(left) == len(right):
        for a, b in zip(left, right):
            for field in fields:
                x, y = float(a[field]), float(b[field])
                max_rel = max(max_rel, abs(x - y) / (1.0 + abs(x)))
    return ptr_same, actions_same, max_rel, len(left)


def main():
    rows = []
    for matrix, path in MATRICES.items():
        print('[scalar]', matrix, flush=True)
        src, swall, scalar, sdir = run(matrix, path, 'scalar')
        print('[batch]', matrix, flush=True)
        brc, bwall, batch, bdir = run(matrix, path, 'batch')
        ptr, actions, error, boundaries = compare(sdir, bdir)
        row = {
            'matrix': matrix, 'scalar_returncode': src, 'batch_returncode': brc,
            'boundaries': boundaries, 'ptr_exact_match': int(ptr),
            'actions_exact_match': int(actions), 'max_cost_relative_error': error,
            'predicted_scalar_ms': scalar['predicted_ms'], 'predicted_batch_ms': batch['predicted_ms'],
            'selected_blocks_scalar': scalar['selected_blocks'], 'selected_blocks_batch': batch['selected_blocks'],
            'scalar_search_ms': scalar['search_ms'], 'batch_search_ms': batch['search_ms'],
            'search_speedup': scalar['search_ms'] / batch['search_ms'],
            'scalar_cache_build_ms': scalar['cache_build_ms'], 'batch_cache_build_ms': batch['cache_build_ms'],
            'scalar_process_wall_s': swall, 'batch_process_wall_s': bwall,
        }
        rows.append(row)
        print('[result]', row, flush=True)
        tmp = ROOT / 'batch_comparison.csv.tmp'
        with tmp.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(ROOT / 'batch_comparison.csv')
        if src or brc or not ptr or not actions or error > 1e-12:
            raise SystemExit('strict batch equivalence failed')


if __name__ == '__main__':
    main()
