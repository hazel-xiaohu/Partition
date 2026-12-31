#!/usr/bin/env python3
"""Ready-first GPU consumer for the generality856 persistent prefetch queue."""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import time
from pathlib import Path

import pandas as pd

from run_generality856_greedy_backward_exact import parse_log


FIELDS = [
    'run_index','matrix','group','nrows','ncols','nnz','kind','matrix_path',
    'path_source','status','returncode','elapsed_s','algorithm','cost_model','p',
    'max_num','base_blocks','selected_blocks','candidates','build_ms','search_ms',
    'predicted_ms','numerical_ms','pipeline_ms','symbolic_total_ms',
    'partition_decision_total_ms','preprocessing_total_ms','residual',
    'failure_hint','log_path'
]


def atomic_status(path: Path, by_name: dict[str, dict]) -> None:
    tmp = path.with_suffix('.tmp')
    rows = sorted(by_name.values(), key=lambda r: int(r['run_index']))
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--experiment', default='/openbayes/home/Partition/artifacts/generality856_greedy_backward_exact_abcd_h100_20260812')
    ap.add_argument('--exe', default='/openbayes/home/Partition/test/PanguLU_output_matrices')
    ap.add_argument('--timeout', type=int, default=1800)
    ap.add_argument('--poll-seconds', type=float, default=2.0)
    ap.add_argument('--warmup-once', action='store_true',
                    help='Run one unrecorded warmup before the first measured matrix in this batch.')
    ap.add_argument('--ready-snapshot-once', action='store_true',
                    help='Only consume matrices that are ready at startup, then exit.')
    ap.add_argument('--delete-matrix-after-run', action='store_true',
                    help='Delete the consumed matrices/<name>.mtx after recording a terminal run status.')
    args = ap.parse_args()
    exp = Path(args.experiment)
    cache, logs = exp/'matrices', exp/'logs'
    logs.mkdir(exist_ok=True)
    manifest = pd.read_csv(exp/'run_manifest_with_catalog.csv')
    status_path = exp/'run_status.csv'
    old = list(csv.DictReader(status_path.open())) if status_path.exists() else []
    by_name = {r['matrix']: r for r in old}
    terminal = {'OK', 'FAILED', 'TIMEOUT'}
    done = {name for name, r in by_name.items() if r.get('status') in terminal}
    pending = {str(r.matrix): r._asdict() for r in manifest.itertuples(index=False) if str(r.matrix) not in done}
    env = os.environ.copy()
    env['PANGULU_PARTITION_MODEL_MODE'] = 'exact'
    env['PANGULU_PARTITION_ALGORITHM'] = 'greedy_backward'
    env.pop('PANGULU_PARTITION_JOINT_SHADOW', None)
    last_wait = 0.0
    warmup_done = False
    print(f'ready-first pending={len(pending)} terminal={len(done)}', flush=True)
    if args.ready_snapshot_once:
        snapshot = {}
        for name, meta in pending.items():
            p = cache/f'{name}.mtx'
            if p.exists() and p.stat().st_size > 0:
                snapshot[name] = meta
        pending = snapshot
        print(f'ready-snapshot-once ready_at_start={len(pending)}', flush=True)

    while pending:
        ready = []
        for name, meta in pending.items():
            p = cache/f'{name}.mtx'
            if p.exists() and p.stat().st_size > 0:
                ready.append((int(meta['run_index']), name, meta, p))
        if not ready:
            now = time.time()
            if now-last_wait >= 30:
                print(f'WAIT ready_queue=0 pending={len(pending)}', flush=True)
                last_wait = now
            time.sleep(args.poll_seconds)
            continue
        # Reproducible tie-breaking among all currently ready matrices.
        idx, name, meta, matrix_path = min(ready, key=lambda x: x[0])
        row = {k: '' for k in FIELDS}
        for k in ('run_index','matrix','group','nrows','ncols','nnz','kind'):
            row[k] = meta.get(k, '')
        row['matrix_path'] = str(matrix_path)
        row['path_source'] = 'persistent_prefetch_cache'
        log_path = logs/f'{idx:04d}_{name}.log'
        print(f'[{idx}/856] RUN_READY {name} ready_queue={len(ready)}', flush=True)
        if args.warmup_once and not warmup_done:
            try:
                subprocess.run([args.exe, '-F', str(matrix_path)], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, env=env, timeout=args.timeout)
            except subprocess.TimeoutExpired:
                print(f'[{idx}/856] WARMUP_TIMEOUT {name}', flush=True)
            warmup_done = True
        t0 = time.time()
        try:
            proc = subprocess.run([args.exe, '-F', str(matrix_path)], stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', env=env,
                                  timeout=args.timeout)
            elapsed = time.time()-t0
            log_path.write_text(proc.stdout, errors='ignore')
            parsed = parse_log(proc.stdout)
            row.update(parsed)
            row['returncode'] = proc.returncode
            row['elapsed_s'] = elapsed
            row['status'] = 'OK' if proc.returncode == 0 and 'numerical_ms' in parsed else 'FAILED'
            if row['status'] == 'FAILED' and not row.get('failure_hint'):
                row['failure_hint'] = 'nonzero_return_or_missing_numerical_time'
        except subprocess.TimeoutExpired as e:
            elapsed = time.time()-t0
            text = e.stdout or ''
            if isinstance(text, bytes):
                text = text.decode(errors='replace')
            log_path.write_text(text+'\nTIMEOUT\n', errors='ignore')
            row.update(parse_log(text))
            row.update(returncode='TIMEOUT', elapsed_s=elapsed, status='TIMEOUT', failure_hint='timeout')
        row['log_path'] = str(log_path)
        by_name[name] = row       # replaces historical DOWNLOAD_FAILED in place
        atomic_status(status_path, by_name)
        if args.delete_matrix_after_run and row.get('status') in terminal:
            try:
                resolved = matrix_path.resolve(strict=True)
                if resolved.parent != cache.resolve() or resolved.suffix != '.mtx':
                    raise RuntimeError(f'unsafe delete target: {resolved}')
                resolved.unlink()
                print(f'[{idx}/856] DELETE_MATRIX {name}', flush=True)
            except FileNotFoundError:
                pass
        pending.pop(name)
        print(f'[{idx}/856] {row["status"]} {name} numerical_ms={row.get("numerical_ms","")} '
              f'pipeline_ms={row.get("pipeline_ms","")} elapsed={row.get("elapsed_s",0):.1f}s', flush=True)


if __name__ == '__main__':
    main()
