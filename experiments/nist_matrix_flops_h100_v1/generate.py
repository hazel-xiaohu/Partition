#!/usr/bin/env python3
"""Generate exact PanguLU factorization FLOP counts for local NIST matrices."""
import csv
import hashlib
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path('/output/Partition')
MATRIX_DIR = Path('/output/PanguLU-main/matrix/NIST')
ART = ROOT / 'artifacts/nist_matrix_flops_h100_v1'
LOGS = ART / 'logs'
EXE = ROOT / 'artifacts/a2nnsnsl_backward_greedy_strict_proof_h100_v1/bin/PanguLU_output_matrices.h100_cuda12_1_sm90_bound_diag'
OUTPUTS = [ART / 'nist_matrix_flops.csv', MATRIX_DIR / 'nist_matrix_flops.csv']
FLOPS_RX = re.compile(r'^Flops:\s*(\d+)\s*$', re.MULTILINE)
NUM_RX = re.compile(r'the numerical time is\s+(\S+)\s+s\s+(\S+)\s+GFLOPs')
RES_RX = re.compile(r'error is\s+(\S+)')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def matrix_metadata(path):
    with path.open() as f:
        banner = f.readline().strip().split()
        if len(banner) != 5 or banner[:3] != ['%%MatrixMarket', 'matrix', 'coordinate']:
            raise ValueError(f'unsupported Matrix Market banner: {path}')
        field, symmetry = banner[3], banner[4]
        line = f.readline()
        while line.startswith('%'):
            line = f.readline()
        nrows, ncols, stored_nnz = map(int, line.split())
    return nrows, ncols, stored_nnz, field, symmetry


def run(path):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=os.getenv('NIST_FLOPS_GPU', '1'),
               PANGULU_LOG_VERBOSE='1', PANGULU_PARTITION_ALGORITHM='no_merge',
               PANGULU_PARTITION_VERBOSE='0', PANGULU_PARTITION_CPU_THREADS='8')
    started = time.time()
    process = subprocess.run([str(EXE), '-F', str(path)], env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, errors='replace', timeout=1800)
    log = LOGS / f'{path.stem}.log'
    log.write_text(process.stdout)
    values = [int(x) for x in FLOPS_RX.findall(process.stdout)]
    if process.returncode or not values:
        raise RuntimeError(f'{path.stem}: rc={process.returncode}, exact Flops line missing; see {log}')
    if len(set(values)) != 1:
        raise RuntimeError(f'{path.stem}: inconsistent FLOP values {values}')
    numerical = NUM_RX.search(process.stdout)
    residual = RES_RX.search(process.stdout)
    return values[0], numerical, residual, time.time() - started, log


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    os.replace(tmp, path)


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    binary_sha = sha256(EXE)
    rows = []
    for matrix in sorted(MATRIX_DIR.glob('*.mtx')):
        print(f'processing {matrix.stem}', flush=True)
        nrows, ncols, stored_nnz, field, symmetry = matrix_metadata(matrix)
        flops, numerical, residual, wall_s, log = run(matrix)
        time_s = float(numerical.group(1)) if numerical else ''
        reported = float(numerical.group(2)) if numerical else ''
        recomputed = flops / time_s / 1e9 if time_s else ''
        rows.append({
            'matrix': matrix.stem, 'nrows': nrows, 'ncols': ncols,
            'stored_nnz': stored_nnz, 'field': field, 'symmetry': symmetry,
            'factorization_flops': flops, 'factorization_gflop': flops / 1e9,
            'gflops_numerator_for_ms': flops / 1e6,
            'validation_numerical_s': time_s,
            'validation_reported_gflops': reported,
            'validation_recomputed_gflops': recomputed,
            'validation_residual': residual.group(1) if residual else '',
            'count_definition': '2*sum_i((1+nnz_U_column_i)*nnz_L_row_i)',
            'matrix_sha256': sha256(matrix), 'binary_sha256': binary_sha,
            'binary': str(EXE), 'log': str(log), 'process_wall_s': wall_s,
        })
    for output in OUTPUTS:
        write_csv(output, rows)
    print(f'wrote {len(rows)} rows to {OUTPUTS[0]} and {OUTPUTS[1]}', flush=True)


if __name__ == '__main__':
    main()
