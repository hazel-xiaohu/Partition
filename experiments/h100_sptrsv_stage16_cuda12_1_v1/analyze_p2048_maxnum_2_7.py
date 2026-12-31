#!/usr/bin/env python3
"""Summarize the H100 P=2048/MAX_NUM=2..7 ablation against MAX_NUM=8."""
import csv
import math
from collections import Counter
from pathlib import Path

ROOT = Path('/output/Partition')
OUT = ROOT / 'artifacts/h100_p2048_maxnum_2_7_stage16_cuda12_1_v1'
MEASURE = OUT / 'measurements.csv'
BASE = ROOT / 'artifacts/h100_sptrsv_stage16_cuda12_1_v1/main_structure_greedy_sptrsv_stage_times.csv'
TIMES = ['partition_decision_ms','symbolic_exclusive_ms','symbolic_cumulative_ms',
         'preprocess_ms','numerical_ms','solve_ms','unattributed_overhead_ms','total_ms']


def gm(values):
    values = [float(x) for x in values if x not in ('', None) and float(x) > 0]
    return math.exp(sum(math.log(x) for x in values) / len(values)) if values else ''


def write(path, rows, fields=None):
    fields = fields or list(rows[0])
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


rows = list(csv.DictReader(MEASURE.open()))
baseline = [r for r in csv.DictReader(BASE.open())
            if r['method'] == 'backward greedy exact' and r['status'] == 'OK']
base_by_name = {r['matrix']: r for r in baseline}

combined = list(rows)
for old in baseline:
    combined.append({**old, 'P': '2048', 'MAX_NUM': '8', 'max_block_size': '16384'})
fields = list(rows[0])
write(OUT / 'measurements_with_max_num8_baseline.csv', combined, fields)

speedups = []
for row in rows:
    base = base_by_name[row['matrix']]
    speedups.append({
        'matrix': row['matrix'], 'P': 2048, 'MAX_NUM': row['MAX_NUM'],
        'max_block_size': row['max_block_size'],
        'numerical_ms': row['numerical_ms'], 'baseline_max_num8_numerical_ms': base['numerical_ms'],
        'numerical_speedup_max_num8_over_variant': float(base['numerical_ms']) / float(row['numerical_ms']),
        'total_ms': row['total_ms'], 'baseline_max_num8_total_ms': base['total_ms'],
        'total_speedup_max_num8_over_variant': float(base['total_ms']) / float(row['total_ms']),
        'correctness_status': row['correctness_status'],
    })
write(OUT / 'per_matrix_speedup_vs_max_num8.csv', speedups)

summary = []
for max_num in range(2, 9):
    group = baseline if max_num == 8 else [r for r in rows if int(r['MAX_NUM']) == max_num]
    pass_group = [r for r in group if r['correctness_status'] == 'PASS_LE_1E-5']
    item = {'P': 2048, 'MAX_NUM': max_num, 'max_block_size': 2048*max_num,
            'matrix_count_all': len(group), 'matrix_count_pass': len(pass_group)}
    for key in TIMES:
        item[f'geomean_{key}_all16'] = gm([r[key] for r in group])
        item[f'geomean_{key}_pass11'] = gm([r[key] for r in pass_group])
    base_total = gm([r['total_ms'] for r in baseline])
    base_num = gm([r['numerical_ms'] for r in baseline])
    base_total_pass = gm([r['total_ms'] for r in baseline if r['correctness_status']=='PASS_LE_1E-5'])
    base_num_pass = gm([r['numerical_ms'] for r in baseline if r['correctness_status']=='PASS_LE_1E-5'])
    item['total_speedup_max_num8_over_variant_all16'] = base_total / item['geomean_total_ms_all16']
    item['numerical_speedup_max_num8_over_variant_all16'] = base_num / item['geomean_numerical_ms_all16']
    item['total_speedup_max_num8_over_variant_pass11'] = base_total_pass / item['geomean_total_ms_pass11']
    item['numerical_speedup_max_num8_over_variant_pass11'] = base_num_pass / item['geomean_numerical_ms_pass11']
    counts = Counter(r['correctness_status'] for r in group)
    item.update(correctness_pass=counts['PASS_LE_1E-5'],
                correctness_large_finite=counts['LARGE_FINITE'], correctness_nonfinite=counts['NONFINITE'])
    summary.append(item)
write(OUT / 'geomean_by_max_num.csv', summary)

best = []
for matrix in base_by_name:
    candidates = [r for r in combined if r['matrix'] == matrix]
    bn = min(candidates, key=lambda r: float(r['numerical_ms']))
    bt = min(candidates, key=lambda r: float(r['total_ms']))
    best.append({'matrix': matrix, 'best_MAX_NUM_numerical': bn['MAX_NUM'],
                 'best_numerical_ms': bn['numerical_ms'], 'best_MAX_NUM_total': bt['MAX_NUM'],
                 'best_total_ms': bt['total_ms'], 'correctness_status': bn['correctness_status']})
write(OUT / 'best_max_num_by_matrix.csv', best)
print('rows=', len(rows), 'combined=', len(combined))
for item in summary:
    print(item['MAX_NUM'], item['geomean_numerical_ms_all16'],
          item['numerical_speedup_max_num8_over_variant_all16'], item['geomean_total_ms_all16'],
          item['total_speedup_max_num8_over_variant_all16'])
