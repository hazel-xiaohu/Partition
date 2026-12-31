#!/usr/bin/env python3
import csv, math, os, re, statistics, subprocess
from pathlib import Path

ROOT = Path('/output/Partition')
ART = ROOT / 'artifacts/large_matrix_greedy_quality_h100_v1'
OUT = ROOT / 'artifacts/h100_epb3_thermomech_top10_interleaved5_v1'
EXE = ROOT / 'artifacts/a2nnsnsl_backward_greedy_strict_proof_h100_v1/bin/PanguLU_output_matrices.h100_cuda12_1_sm90_bound_diag'
NAMES = ('epb3', 'thermomech_TC')
REPEATS = 5
NUM = re.compile(r'the numerical time is\s+(\S+)\s+s')
PIPE = re.compile(r'wall_clock pipeline_total_ms=(\S+)')
SYM = re.compile(r'wall_clock symbolic_total_ms=(\S+)')
RES = re.compile(r'error is\s+(\S+)')


def value(rx, text, scale=1.0):
    match = rx.search(text)
    if not match:
        return ''
    try:
        return float(match.group(1)) * scale
    except ValueError:
        return ''


def run_one(matrix, candidate, log):
    ptr = candidate['ptr'].split(';')
    env = os.environ.copy()
    env.update(PANGULU_PARTITION_ALGORITHM='no_merge',
               PANGULU_PARTITION_VERBOSE='0',
               PANGULU_PARTITION_CPU_THREADS='8')
    proc = subprocess.run(
        [str(EXE), '-F', str(matrix), '-N', str(len(ptr) - 2), '-P', ','.join(ptr)],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, timeout=1800)
    log.write_text(proc.stdout)
    numerical_ms = value(NUM, proc.stdout, 1000.0)
    return {
        'returncode': proc.returncode,
        'status': 'OK' if proc.returncode == 0 and numerical_ms != '' else 'FAILED',
        'numerical_ms': numerical_ms,
        'pipeline_ms': value(PIPE, proc.stdout),
        'symbolic_ms': value(SYM, proc.stdout),
        'residual': value(RES, proc.stdout),
        'log': str(log),
    }


def main():
    inventory = {row['matrix']: row for row in csv.DictReader((ART / 'inventory.csv').open())}
    all_summary = []
    for name in NAMES:
        matrix = Path(inventory[name]['matrix_path'])
        screen_path = ART / name / 'gpu_screen/screen.csv'
        screen = [row for row in csv.DictReader(screen_path.open())
                  if row['status'] == 'OK' and row['residual']
                  and math.isfinite(float(row['residual'])) and float(row['residual']) < 1e-8]
        greedy = next(row for row in screen if row['source'] == 'greedy')
        top10 = sorted((row for row in screen if row['source'] == 'beam512'),
                       key=lambda row: int(row['model_rank']))[:10]
        pool = [greedy] + top10
        dest = OUT / name
        (dest / 'logs').mkdir(parents=True, exist_ok=True)
        runs_path = dest / 'repeats.csv'
        rows = list(csv.DictReader(runs_path.open())) if runs_path.exists() else []
        done = {(int(row['repeat']), int(row['candidate_id'])) for row in rows
                if row['status'] == 'OK'}
        if not (dest / 'warmup.done').exists():
            warmup = run_one(matrix, greedy, dest / 'logs/warmup.log')
            if warmup['status'] != 'OK':
                raise SystemExit(f'{name}: warmup failed')
            (dest / 'warmup.done').write_text('OK\n')
        for repeat in range(REPEATS):
            order = pool if repeat % 2 == 0 else list(reversed(pool))
            for candidate in order:
                cid = int(candidate['candidate_id'])
                if (repeat, cid) in done:
                    continue
                print(name, f'repeat={repeat + 1}/{REPEATS}', f'candidate={cid}', flush=True)
                result = run_one(matrix, candidate,
                                 dest / f'logs/repeat_{repeat:02d}_candidate_{cid:03d}.log')
                rows.append({
                    'matrix': name, 'repeat': repeat, 'order_position': order.index(candidate),
                    'candidate_id': cid, 'source': candidate['source'],
                    'model_rank': candidate['model_rank'], 'groups': candidate['groups'],
                    'predicted_ms': candidate['predicted_ms'], 'ptr': candidate['ptr'], **result})
                with runs_path.open('w', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
                    writer.writeheader(); writer.writerows(rows)
        summary = []
        for candidate in pool:
            cid = int(candidate['candidate_id'])
            valid = [row for row in rows if int(row['candidate_id']) == cid and row['status'] == 'OK']
            record = {
                'matrix': name, 'candidate_id': cid, 'source': candidate['source'],
                'model_rank': candidate['model_rank'], 'groups': candidate['groups'],
                'predicted_ms': candidate['predicted_ms'], 'repeats': len(valid),
                'numerical_median_ms': statistics.median(float(row['numerical_ms']) for row in valid),
                'numerical_min_ms': min(float(row['numerical_ms']) for row in valid),
                'numerical_max_ms': max(float(row['numerical_ms']) for row in valid),
                'pipeline_median_ms': statistics.median(float(row['pipeline_ms']) for row in valid),
                'symbolic_median_ms': statistics.median(float(row['symbolic_ms']) for row in valid),
                'residual_max': max(float(row['residual']) for row in valid), 'ptr': candidate['ptr']}
            summary.append(record); all_summary.append(record)
        oracle = min(row['numerical_median_ms'] for row in summary)
        for row in summary:
            row['regret_pct'] = (row['numerical_median_ms'] / oracle - 1.0) * 100.0
        with (dest / 'summary.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=summary[0].keys())
            writer.writeheader(); writer.writerows(summary)
    oracle_by_matrix = {name: min(row['numerical_median_ms'] for row in all_summary if row['matrix'] == name)
                        for name in NAMES}
    for row in all_summary:
        row['regret_pct'] = (row['numerical_median_ms'] / oracle_by_matrix[row['matrix']] - 1.0) * 100.0
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=all_summary[0].keys())
        writer.writeheader(); writer.writerows(all_summary)


if __name__ == '__main__':
    main()
