#!/usr/bin/env python3
"""H100 ablation: P=2048 and MAX_NUM in 2..7 over the stage-16 matrices."""
import csv
import math
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path('/output/Partition')
OUT = ROOT / 'artifacts/h100_p2048_maxnum_2_7_stage16_cuda12_1_v1'
NAMES = '''Trefethen_20000b a2nnsnsl Ga3As3H12 a0nsdsil rajat21 lowThrust_6 c-55 jan99jac060sc webbase-1M delaunay_n17 HTC_336_4438 tmt_sym epb3 cz40948 thermal2 thermomech_TC'''.split()
MAX_NUMS = range(2, 8)
FIELDS = ['matrix','P','MAX_NUM','max_block_size','method','status','correctness_status',
          'total_ms','partition_decision_ms','symbolic_exclusive_ms','symbolic_cumulative_ms',
          'preprocess_ms','numerical_ms','solve_ms','unattributed_overhead_ms',
          'residual_factorization','residual_solve','returncode','process_wall_s','matrix_path','log']
FP = r'([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)'


def one(pattern, text, scale=1.0, default=''):
    match = re.search(pattern, text, re.I | re.M)
    return float(match.group(1)) * scale if match else default


def correctness(raw):
    try:
        value = float(raw)
    except Exception:
        return 'MISSING'
    if not math.isfinite(value):
        return 'NONFINITE'
    return 'PASS_LE_1E-5' if abs(value) <= 1e-5 else 'LARGE_FINITE'


def write(rows):
    path = OUT / 'measurements.csv'
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def matrix_index():
    found = {}
    roots = [OUT / 'matrices', ROOT / 'artifacts/h100_sptrsv_stage16_cuda12_1_v1/matrices',
             ROOT / 'artifacts/case_study16_candidate_download_20260814/matrices']
    for directory in roots:
        for name in NAMES:
            path = directory / f'{name}.mtx'
            if path.is_file():
                found[name] = path
    baseline = ROOT / 'artifacts/pro6000_sptrsv_stage16_cuda12_8_v1/main_structure_greedy_sptrsv_stage_times.csv'
    if baseline.is_file():
        for row in csv.DictReader(baseline.open()):
            path = Path(row.get('matrix_path', ''))
            if row.get('matrix') in NAMES and path.is_file():
                found.setdefault(row['matrix'], path)
    missing = set(NAMES) - set(found)
    if missing:
        raise SystemExit(f'missing matrices: {sorted(missing)}')
    return found


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'logs').mkdir(exist_ok=True)
    matrices = matrix_index()
    csv_path = OUT / 'measurements.csv'
    rows = list(csv.DictReader(csv_path.open())) if csv_path.exists() else []
    done = {(r['matrix'], int(r['MAX_NUM'])) for r in rows if r['status'] == 'OK'}
    env0 = os.environ.copy()
    env0['LD_LIBRARY_PATH'] = ':'.join(['/usr/local/cuda-12.1/lib64',
        '/usr/local/cuda-12.1/targets/x86_64-linux/lib','/openbayes/home/mpich-install/lib',
        '/usr/local/nvidia/lib','/usr/local/nvidia/lib64'])
    env0.update(PANGULU_PARTITION_MODEL_MODE='exact',
        PANGULU_PARTITION_ALGORITHM='greedy_backward_cached',
        PANGULU_PARTITION_BACKWARD_MODEL='v4_2', PANGULU_PARTITION_CPU_THREADS='8',
        PANGULU_PARTITION_VERBOSE='0', PANGULU_PARTITION_V42_FAST_FEATURES='1',
        PANGULU_PARTITION_V42_BATCH='1', PANGULU_PARTITION_SORTED_PANEL_FAST='1',
        PANGULU_PARTITION_V42_PANEL_BATCH='0', PANGULU_PARTITION_SYMMETRY_REUSE='1',
        PANGULU_PARTITION_SORTED_PANEL_CURSOR='1', PANGULU_PARTITION_SUFFIX_STATE_REUSE='1')
    total = len(NAMES) * len(MAX_NUMS)
    completed = len(done)
    for max_num in MAX_NUMS:
        exe = OUT / 'bin' / f'PanguLU_p2048_max_num_{max_num}'
        for name in NAMES:
            if (name, max_num) in done:
                continue
            completed += 1
            print(f'[{completed}/{total}] MAX_NUM={max_num} {name}', flush=True)
            log = OUT / 'logs' / f'max_num_{max_num}' / f'{name}.log'
            log.parent.mkdir(parents=True, exist_ok=True)
            started = time.monotonic()
            try:
                proc = subprocess.run([str(exe), '-F', str(matrices[name])], env=env0,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                    errors='replace', timeout=1800)
                text, code = proc.stdout, proc.returncode
            except subprocess.TimeoutExpired as exc:
                text = exc.stdout or ''
                if isinstance(text, bytes):
                    text = text.decode(errors='replace')
                code = 124
            wall = time.monotonic() - started
            log.write_text(text)
            config_ok = re.search(rf'partition greedy v1:.*\bP=2048\s+max_num={max_num}\b', text) is not None
            sym = one(r'wall_clock symbolic_total_ms=' + FP, text)
            prep = one(r'the preprocess time is\s+' + FP + r'\s+s', text, 1000.0)
            numerical = one(r'the numerical time is\s+' + FP + r'\s+s', text, 1000.0)
            pipeline = one(r'wall_clock pipeline_total_ms=' + FP, text)
            solve = one(r'the sptrsv time is\s+' + FP + r'\s+s', text, 1000.0)
            decision = one(r'wall_clock partition_decision_total_ms=' + FP, text, default=0.0)
            residuals = re.findall(r'error is\s+([^\s]+)', text, re.I)
            ok = (code == 0 and config_ok and len(residuals) >= 2 and
                  all(x != '' for x in (sym, prep, numerical, pipeline, solve)))
            total_ms = pipeline + solve if ok else ''
            row = {'matrix': name, 'P': 2048, 'MAX_NUM': max_num,
                   'max_block_size': 2048 * max_num, 'method': 'backward greedy exact',
                   'status': 'OK' if ok else ('TIMEOUT' if code == 124 else 'FAILED'),
                   'correctness_status': correctness(residuals[-1] if residuals else ''),
                   'total_ms': total_ms, 'partition_decision_ms': decision,
                   'symbolic_exclusive_ms': sym - decision if sym != '' else '',
                   'symbolic_cumulative_ms': sym, 'preprocess_ms': prep,
                   'numerical_ms': numerical, 'solve_ms': solve,
                   'unattributed_overhead_ms': total_ms-sym-prep-numerical-solve if ok else '',
                   'residual_factorization': residuals[0] if residuals else '',
                   'residual_solve': residuals[-1] if residuals else '',
                   'returncode': code, 'process_wall_s': wall,
                   'matrix_path': str(matrices[name]), 'log': str(log)}
            rows.append(row)
            write(rows)
            print(row['status'], f'total={total_ms} numerical={numerical} residual={row["residual_solve"]}', flush=True)


if __name__ == '__main__':
    main()
