#!/usr/bin/env python3
"""Finalize P=4096/MAX_NUM=4 results and compare with P=2048/MAX_NUM=8."""
import csv
import json
import math
import re
from pathlib import Path

ROOT = Path('/output/Partition')
OUT = ROOT / 'artifacts/pro6000_p4096_max_num4_stage16_cuda12_8_v1'
SRC = OUT / 'main_structure_greedy_sptrsv_stage_times.csv'
BASE = ROOT / 'artifacts/pro6000_sptrsv_stage16_cuda12_8_v1/main_structure_greedy_sptrsv_stage_times.csv'
FIELDS = ['matrix','method','status','correctness_status','total_ms','partition_decision_ms',
          'symbolic_exclusive_ms','symbolic_cumulative_ms','preprocess_ms','numerical_ms',
          'solve_ms','unattributed_overhead_ms','residual_factorization','residual_solve',
          'returncode','process_wall_s','matrix_path','log']
NUM = r'([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)'


def value(pattern, text, scale=1.0, default=''):
    match = re.search(pattern, text, re.I | re.M)
    return float(match.group(1)) * scale if match else default


def correctness(raw):
    try:
        number = float(raw)
    except Exception:
        return 'MISSING'
    if not math.isfinite(number):
        return 'NONFINITE'
    return 'PASS_LE_1E-5' if abs(number) <= 1e-5 else 'LARGE_FINITE'


rows = []
for old in csv.DictReader(SRC.open()):
    text = Path(old['log']).read_text(errors='replace')
    config = re.search(r'partition greedy v1:.*\bP=4096\s+max_num=4\b', text)
    sym = value(r'wall_clock symbolic_total_ms=' + NUM, text)
    prep = value(r'the preprocess time is\s+' + NUM + r'\s+s', text, 1000.0)
    numerical = value(r'the numerical time is\s+' + NUM + r'\s+s', text, 1000.0)
    pipeline = value(r'wall_clock pipeline_total_ms=' + NUM, text)
    solve = value(r'the sptrsv time is\s+' + NUM + r'\s+s', text, 1000.0)
    decision = value(r'wall_clock partition_decision_total_ms=' + NUM, text, default=0.0)
    residuals = re.findall(r'error is\s+([^\s]+)', text, re.I)
    complete = (config is not None and old['returncode'] == '0' and len(residuals) >= 2
                and all(x != '' for x in (sym, prep, numerical, pipeline, solve)))
    total = pipeline + solve if complete else ''
    overhead = total - sym - prep - numerical - solve if complete else ''
    rows.append({**old, 'status': 'OK' if complete else 'FAILED_CONFIG_OR_PARSE',
                 'correctness_status': correctness(residuals[-1] if residuals else ''),
                 'total_ms': total, 'partition_decision_ms': decision,
                 'symbolic_exclusive_ms': sym - decision if sym != '' else '',
                 'symbolic_cumulative_ms': sym, 'preprocess_ms': prep,
                 'numerical_ms': numerical, 'solve_ms': solve,
                 'unattributed_overhead_ms': overhead,
                 'residual_factorization': residuals[0] if residuals else '',
                 'residual_solve': residuals[-1] if residuals else ''})

tmp = SRC.with_suffix('.csv.tmp')
with tmp.open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(rows)
tmp.replace(SRC)

baseline = {r['matrix']: r for r in csv.DictReader(BASE.open())
            if r['method'] == 'backward greedy exact' and r['status'] == 'OK'}
comparison = []
for variant in rows:
    base = baseline[variant['matrix']]
    bt, vt = float(base['total_ms']), float(variant['total_ms'])
    bn, vn = float(base['numerical_ms']), float(variant['numerical_ms'])
    comparison.append({
        'matrix': variant['matrix'],
        'baseline_P': 2048, 'baseline_MAX_NUM': 8,
        'variant_P': 4096, 'variant_MAX_NUM': 4,
        'baseline_numerical_ms': bn, 'variant_numerical_ms': vn,
        'numerical_speedup_baseline_over_variant': bn / vn,
        'baseline_total_ms': bt, 'variant_total_ms': vt,
        'total_speedup_baseline_over_variant': bt / vt,
        'variant_correctness_status': variant['correctness_status'],
    })

compare_path = OUT / 'comparison_vs_p2048_max_num8.csv'
with compare_path.open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(comparison[0]))
    writer.writeheader()
    writer.writerows(comparison)

def geomean(values):
    return math.exp(sum(math.log(x) for x in values) / len(values))

summary = {
    'platform': 'NVIDIA RTX PRO 6000 Blackwell Server Edition',
    'cuda': '12.8',
    'matrix_count': len(comparison),
    'baseline': {'P': 2048, 'MAX_NUM': 8},
    'variant': {'P': 4096, 'MAX_NUM': 4},
    'numerical_geomean_speedup_baseline_over_variant': geomean(
        [r['numerical_speedup_baseline_over_variant'] for r in comparison]),
    'total_geomean_speedup_baseline_over_variant': geomean(
        [r['total_speedup_baseline_over_variant'] for r in comparison]),
    'variant_correctness_counts': {key: sum(r['variant_correctness_status'] == key for r in comparison)
                                   for key in sorted({r['variant_correctness_status'] for r in comparison})},
}
(OUT / 'summary_vs_p2048_max_num8.json').write_text(json.dumps(summary, indent=2) + '\n')

geomean_row = {
    'matrix': 'Geomean',
    'baseline_P': 2048,
    'baseline_MAX_NUM': 8,
    'variant_P': 4096,
    'variant_MAX_NUM': 4,
    'baseline_numerical_ms': geomean([r['baseline_numerical_ms'] for r in comparison]),
    'variant_numerical_ms': geomean([r['variant_numerical_ms'] for r in comparison]),
    'numerical_speedup_baseline_over_variant': summary['numerical_geomean_speedup_baseline_over_variant'],
    'baseline_total_ms': geomean([r['baseline_total_ms'] for r in comparison]),
    'variant_total_ms': geomean([r['variant_total_ms'] for r in comparison]),
    'total_speedup_baseline_over_variant': summary['total_geomean_speedup_baseline_over_variant'],
    'variant_correctness_status': 'SUMMARY',
}
with compare_path.open('a', newline='') as handle:
    csv.DictWriter(handle, fieldnames=list(comparison[0])).writerow(geomean_row)

summary_csv = OUT / 'geomean_summary_vs_p2048_max_num8.csv'
with summary_csv.open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(geomean_row))
    writer.writeheader()
    writer.writerow(geomean_row)
print(json.dumps(summary, indent=2))
