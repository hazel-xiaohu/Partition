#!/usr/bin/env python3
"""Create a 498-row NIST manifest with exact PanguLU FLOP counts where valid."""
import csv
import hashlib
import json
import os
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

ROOT = Path('/output/Partition')
SOURCE = ROOT / 'artifacts/nist_dedup891_threeway_h100_v1'
MANIFEST = SOURCE / 'download_manifest.csv'
ART = ROOT / 'artifacts/nist498_flops_h100_v1'
LOGS = ART / 'logs'
OUT = ART / 'nist498_flops.csv'
PUBLIC_OUT = Path('/output/PanguLU-main/matrix/NIST/nist498_flops.csv')
SUMMARY = ART / 'summary.json'
EXE = ROOT / 'artifacts/a2nnsnsl_backward_greedy_strict_proof_h100_v1/bin/PanguLU_output_matrices.h100_cuda12_1_sm90_bound_diag'
FLOPS_RX = re.compile(r'^Flops:\s*(\d+)\s*$', re.MULTILINE)
NUM_RX = re.compile(r'the numerical time is\s+(\S+)\s+s\s+(\S+)\s+GFLOPs')
RES_RX = re.compile(r'error is\s+(\S+)')
FIELDS = ['index', 'nist_name', 'normalized_name', 'manifest_status', 'manifest_reason',
          'nrows', 'ncols', 'stored_nnz', 'field', 'symmetry', 'flop_status',
          'factorization_flops', 'factorization_gflop', 'gflops_numerator_for_ms',
          'validation_numerical_s', 'validation_reported_gflops',
          'validation_recomputed_gflops', 'validation_residual', 'source_kind',
          'source_matrix', 'dedup_match', 'matrix_sha256', 'binary_sha256',
          'count_definition', 'run_returncode', 'process_wall_s', 'log']


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader(); writer.writerows(rows)
    os.replace(tmp, path)


def find_named_duplicate(name):
    direct = ROOT / 'artifacts/generality835_main_structure_h100_cuda12_1_v1/matrix_cache' / f'{name}.mtx'
    if direct.exists():
        return direct
    base = Path('/output/PanguLU-main/matrix')
    matches = list(base.rglob(f'{name}.mtx'))
    return matches[0] if matches else None


def base_row(source, binary_sha):
    row = {field: '' for field in FIELDS}
    row.update(index=source['index'], nist_name=source['nist_name'],
               normalized_name=source['normalized_name'], manifest_status=source['status'],
               manifest_reason=source['reason'], nrows=source['nrows'], ncols=source['ncols'],
               stored_nnz=source['stored_nnz'], field=source['field'], symmetry=source['symmetry'],
               dedup_match=source['dedup_match'], binary_sha256=binary_sha,
               count_definition='2*sum_i((1+nnz_U_column_i)*nnz_L_row_i)')
    return row


def classify(source, binary_sha):
    row = base_row(source, binary_sha)
    if source['status'] == 'ELIGIBLE':
        path = Path(source['cache_path'])
        if path.exists():
            row.update(flop_status='PENDING', source_kind='eligible_cache', source_matrix=str(path))
        else:
            row.update(flop_status='MISSING_ELIGIBLE_CACHE')
    elif source['status'] == 'DUPLICATE_891' and source['reason'] == 'normalized_name':
        path = find_named_duplicate(source['dedup_match'])
        if path:
            row.update(flop_status='PENDING', source_kind='normalized_name_duplicate', source_matrix=str(path))
        else:
            row.update(flop_status='MISSING_NAMED_DUPLICATE')
    elif source['status'] == 'DUPLICATE_891':
        row.update(flop_status='UNAVAILABLE_WEAK_DIMENSION_NNZ_DEDUP',
                   source_kind='dimensions_stored_nnz_only')
    elif source['status'] == 'UNSUPPORTED':
        row.update(flop_status='UNSUPPORTED_' + source['reason'].replace('=', '_').upper())
    elif source['status'] == 'DOWNLOAD_FAILED':
        row.update(flop_status='DOWNLOAD_FAILED_' + source['reason'])
    else:
        row.update(flop_status='UNAVAILABLE_' + source['status'])
    return row


def run_one(row):
    matrix = Path(row['source_matrix'])
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=os.getenv('NIST_FLOPS_GPU', '1'),
               PANGULU_LOG_VERBOSE='1', PANGULU_PARTITION_ALGORITHM='no_merge',
               PANGULU_PARTITION_VERBOSE='0', PANGULU_PARTITION_CPU_THREADS='8')
    log = LOGS / f'{int(row["index"]):04d}_{row["nist_name"]}.log'
    started = time.time()
    try:
        process = subprocess.run([str(EXE), '-F', str(matrix)], env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, errors='replace', timeout=1800)
        text = process.stdout; returncode = process.returncode
    except subprocess.TimeoutExpired as exc:
        text = exc.stdout or ''
        if isinstance(text, bytes):
            text = text.decode(errors='replace')
        returncode = 124
    log.write_text(text)
    values = [int(x) for x in FLOPS_RX.findall(text)]
    row.update(run_returncode=returncode, process_wall_s=time.time() - started, log=str(log),
               matrix_sha256=sha256(matrix))
    if not values:
        row['flop_status'] = 'RUN_TIMEOUT_NO_FLOPS' if returncode == 124 else 'RUN_FAILED_NO_FLOPS'
        return
    if len(set(values)) != 1:
        row['flop_status'] = 'INCONSISTENT_FLOP_OUTPUT'
        return
    flops = values[0]
    numerical = NUM_RX.search(text); residual = RES_RX.search(text)
    numerical_s = float(numerical.group(1)) if numerical else ''
    reported = float(numerical.group(2)) if numerical else ''
    row.update(flop_status='EXACT', factorization_flops=flops,
               factorization_gflop=flops / 1e9, gflops_numerator_for_ms=flops / 1e6,
               validation_numerical_s=numerical_s, validation_reported_gflops=reported,
               validation_recomputed_gflops=flops / numerical_s / 1e9 if numerical_s else '',
               validation_residual=residual.group(1) if residual else '')


def main():
    ART.mkdir(parents=True, exist_ok=True); LOGS.mkdir(parents=True, exist_ok=True)
    binary_sha = sha256(EXE)
    source_rows = list(csv.DictReader(MANIFEST.open()))
    if len(source_rows) != 498:
        raise RuntimeError(f'expected 498 manifest rows, found {len(source_rows)}')
    rows = [classify(source, binary_sha) for source in source_rows]
    previous = {}
    if OUT.exists():
        previous = {row['index']: row for row in csv.DictReader(OUT.open()) if row['flop_status'] == 'EXACT'}
    for row in rows:
        if row['index'] in previous:
            row.update(previous[row['index']]); continue
        if row['flop_status'] != 'PENDING':
            continue
        print(f'[{row["index"]}/498] {row["nist_name"]}', flush=True)
        run_one(row)
        atomic_write(OUT, rows)
        if row['flop_status'] != 'EXACT':
            print(f'  {row["flop_status"]} rc={row["run_returncode"]}', flush=True)
    atomic_write(OUT, rows); atomic_write(PUBLIC_OUT, rows)
    counts = Counter(row['flop_status'] for row in rows)
    summary = {'manifest_rows': len(rows), 'status_counts': dict(counts),
               'exact_flop_rows': counts['EXACT'], 'output': str(OUT),
               'public_output': str(PUBLIC_OUT), 'binary': str(EXE),
               'binary_sha256': binary_sha, 'finished_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    SUMMARY.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
