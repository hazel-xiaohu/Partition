#!/usr/bin/env python3
"""Break-even analysis using historical P=2048/MAX_NUM=8 PRO6000 greedy data."""
import csv
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path('/output/Partition')
BASE = ROOT / 'artifacts/generality835_main_structure_pro6000_cuda12_8_v1'
BASELINES = BASE / 'run_status.csv'
HISTORICAL = (ROOT / 'artifacts/generality840_backward_exact_rtx_pro6000_cuda12_8_v1'
              / 'run_status.csv')
COHORT = (ROOT / 'artifacts/generality835_main_structure_h100_cuda12_1_v1'
          / 'cohort835.csv')
PREFIX = 'amortization_historical_p2048_m8_835'


def main():
    cohort = [row['matrix'] for row in csv.DictReader(COHORT.open())]
    baselines = {}
    for row in csv.DictReader(BASELINES.open()):
        if (row['status'] == 'OK' and row['method'] in ('main_native', 'structure_aware')
                and row.get('pipeline_ms') and row.get('numerical_ms')):
            baselines[(row['matrix'], row['method'])] = row
    historical = {
        row['matrix']: row for row in csv.DictReader(HISTORICAL.open())
        if row['status'] == 'OK' and row.get('pipeline_ms') and row.get('numerical_ms')
    }
    incomplete = [name for name in cohort
                  if name not in historical or
                  not all((name, method) in baselines
                          for method in ('main_native', 'structure_aware'))]
    if incomplete:
        raise SystemExit(f'incomplete matrices: {incomplete}')

    rows = []
    for name in cohort:
        greedy = historical[name]
        baseline = min(('main_native', 'structure_aware'),
                       key=lambda method: float(baselines[name, method]['pipeline_ms']))
        base = baselines[name, baseline]
        gp, bp = float(greedy['pipeline_ms']), float(base['pipeline_ms'])
        gn, bn = float(greedy['numerical_ms']), float(base['numerical_ms'])
        if gp <= bp:
            count, reason = 0, 'greedy_single_run_best'
        elif gn >= bn:
            count, reason = None, 'not_amortizable'
        else:
            count = math.ceil((gp - bp) / (bn - gn) - 1e-12)
            reason = 'amortizable'
        rows.append({
            'matrix': name, 'baseline': baseline,
            'greedy_pipeline_ms': gp, 'baseline_pipeline_ms': bp,
            'greedy_numerical_ms': gn, 'baseline_numerical_ms': bn,
            'extra_repeats_to_break_even': 'never' if count is None else count,
            'reason': reason,
            'greedy_source': 'historical_pro6000_p2048_max_num8',
        })

    detail = BASE / f'{PREFIX}_detail.csv'
    with detail.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

    exact = Counter(row['extra_repeats_to_break_even'] for row in rows)
    exact_order = sorted((int(key), value) for key, value in exact.items() if key != 'never')
    exact_rows = [{'extra_repeats': key, 'matrices': value,
                   'percent': 100 * value / len(rows)} for key, value in exact_order]
    if exact.get('never'):
        exact_rows.append({'extra_repeats': 'never', 'matrices': exact['never'],
                           'percent': 100 * exact['never'] / len(rows)})
    exact_path = BASE / f'{PREFIX}_exact.csv'
    with exact_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream,
                                fieldnames=['extra_repeats', 'matrices', 'percent'])
        writer.writeheader(); writer.writerows(exact_rows)

    bins = Counter()
    for row in rows:
        count = row['extra_repeats_to_break_even']
        if count == 'never': label = 'never'
        elif count == 0: label = '0'
        elif count == 1: label = '1'
        elif count <= 3: label = '2-3'
        elif count <= 5: label = '4-5'
        elif count <= 10: label = '6-10'
        elif count <= 20: label = '11-20'
        else: label = '>20'
        bins[label] += 1
    bin_order = ('0', '1', '2-3', '4-5', '6-10', '11-20', '>20', 'never')
    binned_rows = [{'extra_repeats': label, 'matrices': bins.get(label, 0),
                    'percent': 100 * bins.get(label, 0) / len(rows)}
                   for label in bin_order]
    binned_path = BASE / f'{PREFIX}_binned.csv'
    with binned_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream,
                                fieldnames=['extra_repeats', 'matrices', 'percent'])
        writer.writeheader(); writer.writerows(binned_rows)

    numerical_wins = sum(
        float(row['greedy_numerical_ms']) <= float(row['baseline_numerical_ms'])
        for row in rows)
    baseline_counts = Counter(row['baseline'] for row in rows)
    summary = {
        'platform': 'NVIDIA RTX PRO 6000 Blackwell Server Edition',
        'cohort_size': len(rows),
        'greedy_configuration': {'P': 2048, 'MAX_NUM': 8,
                                 'binary_sha256': historical[cohort[0]]['binary_sha256']},
        'greedy_source': str(HISTORICAL),
        'baseline_source': str(BASELINES),
        'mixed_batch_historical_reuse': True,
        'definition': ('additional numerical factorizations after first run; '
                       'greedy single-run best = 0'),
        'baseline_selection': 'lower pipeline_ms of main_native and structure_aware',
        'baseline_counts': dict(baseline_counts),
        'greedy_numerical_le_selected_baseline': numerical_wins,
        'greedy_numerical_le_selected_baseline_percent': 100 * numerical_wins / len(rows),
        'exact_distribution': {
            str(key): value for key, value in sorted(
                exact.items(), key=lambda item: (item[0] == 'never',
                                                 999999 if item[0] == 'never'
                                                 else int(item[0])))
        },
        'binned_distribution': {label: bins.get(label, 0) for label in bin_order},
        'eventually_amortizable_or_already_best': len(rows) - exact.get('never', 0),
        'not_amortizable': exact.get('never', 0),
        'detail_csv': str(detail), 'exact_csv': str(exact_path),
        'binned_csv': str(binned_path),
    }
    summary_path = BASE / f'{PREFIX}_summary.json'
    summary_path.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
