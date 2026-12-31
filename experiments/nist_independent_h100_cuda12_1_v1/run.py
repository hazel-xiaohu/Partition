#!/usr/bin/env python3
import csv
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path('/output/Partition')
MATRIX_DIR = Path('/output/PanguLU-main/matrix/NIST')
OUT = ROOT / 'artifacts/nist_independent_h100_cuda12_1_v1'
NATIVE = ROOT / 'experiments/h100_sptrsv_stage16_cuda12_1_v1/build_native/test/PanguLU'
STRUCT = ROOT / 'experiments/h100_sptrsv_stage16_cuda12_1_v1/build_structure/test/PanguLU_output_matrices'
DYNAMIC = ROOT / 'experiments/h100_sptrsv_stage16_cuda12_1_v1/build_dynamic/test/PanguLU_output_matrices'
FP = r'([+\-]?[0-9]+(?:\.[0-9]+)?(?:[eE][+\-]?[0-9]+)?)'
RX = {
    'pipeline_ms': re.compile(r'wall_clock pipeline_total_ms=' + FP),
    'symbolic_ms': re.compile(r'wall_clock symbolic_total_ms=' + FP),
    'preprocess_s': re.compile(r'the preprocess time is\s+' + FP + r'\s+s'),
    'numerical_s': re.compile(r'the numerical time is\s+' + FP + r'\s+s'),
    'residual': re.compile(r'error is\s+([+\-0-9.eE]+|inf|nan)', re.I),
}
FIELDS = ['matrix','nrows','nnz','method','status','returncode','process_wall_s',
          'pipeline_ms','symbolic_ms','preprocess_ms','numerical_ms','residual',
          'matrix_path','binary','binary_sha256','log_path','finished_at_utc']

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def dims(path):
    with path.open(errors='replace') as f:
        banner = f.readline().strip()
        if not banner.startswith('%%MatrixMarket matrix coordinate'):
            raise ValueError(f'unsupported Matrix Market file: {path}')
        line = f.readline()
        while line.startswith('%'):
            line = f.readline()
        nrows, _, nnz = map(int, line.split())
    return nrows, nnz

def parse(text, key, scale=1.0):
    match = RX[key].search(text)
    return float(match.group(1)) * scale if match else ''

def write_rows(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader(); writer.writerows(rows)
    os.replace(tmp, path)

def run_one(matrix, method, binary, extra_env):
    env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = ':'.join([
        '/usr/local/cuda-12.1/lib64', '/usr/local/cuda-12.1/targets/x86_64-linux/lib',
        '/openbayes/home/mpich-install/lib', '/usr/local/nvidia/lib', '/usr/local/nvidia/lib64'])
    env.update(extra_env)
    started = time.monotonic()
    try:
        proc = subprocess.run([str(binary), '-F', str(matrix)], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors='replace', timeout=1800)
        text, rc = proc.stdout, proc.returncode
    except subprocess.TimeoutExpired as exc:
        text = exc.stdout or ''
        if isinstance(text, bytes): text = text.decode(errors='replace')
        rc = 124
    wall = time.monotonic() - started
    log = OUT / 'logs' / matrix.stem / f'{method}.log'
    log.parent.mkdir(parents=True, exist_ok=True); log.write_text(text)
    pipeline = parse(text, 'pipeline_ms')
    numerical = parse(text, 'numerical_s', 1000)
    residuals = RX['residual'].findall(text)
    nrows, nnz = dims(matrix)
    return {
        'matrix': matrix.stem, 'nrows': nrows, 'nnz': nnz, 'method': method,
        'status': 'OK' if rc == 0 and pipeline != '' and numerical != '' else ('TIMEOUT' if rc == 124 else 'FAILED'),
        'returncode': rc, 'process_wall_s': wall, 'pipeline_ms': pipeline,
        'symbolic_ms': parse(text, 'symbolic_ms'), 'preprocess_ms': parse(text, 'preprocess_s', 1000),
        'numerical_ms': numerical, 'residual': residuals[0] if residuals else '',
        'matrix_path': str(matrix), 'binary': str(binary), 'binary_sha256': sha(binary),
        'log_path': str(log), 'finished_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    status = OUT / 'run_status.csv'
    rows = list(csv.DictReader(status.open())) if status.exists() else []
    done = {(r['matrix'], r['method']) for r in rows if r['status'] == 'OK'}
    greedy_env = {
        'PANGULU_PARTITION_MODEL_MODE':'exact',
        'PANGULU_PARTITION_ALGORITHM':'greedy_backward_cached',
        'PANGULU_PARTITION_BACKWARD_MODEL':'v4_2',
        'PANGULU_PARTITION_CPU_THREADS':'8',
        'PANGULU_PARTITION_VERBOSE':'0',
        'PANGULU_PARTITION_V42_FAST_FEATURES':'1',
        'PANGULU_PARTITION_V42_BATCH':'1',
        'PANGULU_PARTITION_SORTED_PANEL_FAST':'1',
        'PANGULU_PARTITION_V42_PANEL_BATCH':'0',
        'PANGULU_PARTITION_SYMMETRY_REUSE':'1',
        'PANGULU_PARTITION_SORTED_PANEL_CURSOR':'1',
        'PANGULU_PARTITION_SUFFIX_STATE_REUSE':'1'}
    configs = [('main_native', NATIVE, {}), ('structure_aware', STRUCT, {}),
               ('greedy_backward_cached', DYNAMIC, greedy_env)]
    config = {'schema':'nist_independent_h100_cuda12_1_v1', 'platform':'NVIDIA H100 80GB HBM3',
              'cuda':'12.1', 'end_to_end_metric':'wall_clock pipeline_total_ms', 'repeats':1,
              'model_frozen':True, 'matrix_source':str(MATRIX_DIR),
              'binaries':{name:{'path':str(binary),'sha256':sha(binary)} for name,binary,_ in configs}}
    (OUT / 'run_config.json').write_text(json.dumps(config, indent=2) + '\n')
    matrices = sorted(MATRIX_DIR.glob('*.mtx'))
    for index, matrix in enumerate(matrices):
        order = configs[index % 3:] + configs[:index % 3]
        for method, binary, env in order:
            if (matrix.stem, method) in done: continue
            print(f'[{len(done)+1}/{len(matrices)*3}] {matrix.stem} {method}', flush=True)
            row = run_one(matrix, method, binary, env)
            rows.append(row); write_rows(status, rows)
            if row['status'] == 'OK': done.add((matrix.stem, method))
            print(row['status'], f'pipeline_ms={row["pipeline_ms"]}', f'wall_s={row["process_wall_s"]:.2f}', flush=True)
    print(f'DONE successful={len(done)}/{len(matrices)*3}', flush=True)

if __name__ == '__main__':
    main()
