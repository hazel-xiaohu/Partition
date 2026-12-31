#!/usr/bin/env python3
import csv
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path('/output/Partition')
BASE = ROOT / 'artifacts/generality835_main_structure_pro6000_cuda12_8_v1'
COHORT_SOURCE = (ROOT / 'artifacts/generality835_main_structure_h100_cuda12_1_v1'
                 / 'cohort835.csv')
METHODS = ('main_native', 'structure_aware', 'greedy_backward_cached')


def main():
    cohort = [row['matrix'] for row in csv.DictReader(COHORT_SOURCE.open())]
    latest = {}
    for row in csv.DictReader((BASE / 'run_status.csv').open()):
        if row['status'] == 'OK' and row.get('pipeline_ms') and row.get('numerical_ms'):
            latest[(row['matrix'], row['method'])] = row
    measured_matrices = {name for name, _ in latest}
    if measured_matrices != set(cohort):
        missing = sorted(set(cohort) - measured_matrices)
        extra = sorted(measured_matrices - set(cohort))
        raise SystemExit(f'PRO6000/frozen-cohort mismatch: missing={missing} extra={extra}')

    rows = []
    incomplete = []
    for name in cohort:
        if not all((name, method) in latest for method in METHODS):
            incomplete.append(name)
            continue
        methods = {method: latest[(name, method)] for method in METHODS}
        greedy = methods['greedy_backward_cached']
        baseline = min(('main_native', 'structure_aware'),
                       key=lambda method: float(methods[method]['pipeline_ms']))
        greedy_pipeline = float(greedy['pipeline_ms'])
        baseline_pipeline = float(methods[baseline]['pipeline_ms'])
        greedy_numerical = float(greedy['numerical_ms'])
        baseline_numerical = float(methods[baseline]['numerical_ms'])

        if greedy_pipeline <= baseline_pipeline:
            count = 0
            reason = 'greedy_single_run_best'
        elif greedy_numerical >= baseline_numerical:
            count = None
            reason = 'not_amortizable'
        else:
            count = math.ceil((greedy_pipeline - baseline_pipeline) /
                              (baseline_numerical - greedy_numerical) - 1e-12)
            reason = 'amortizable'
        rows.append({
            'matrix': name,
            'baseline': baseline,
            'greedy_pipeline_ms': greedy_pipeline,
            'baseline_pipeline_ms': baseline_pipeline,
            'greedy_numerical_ms': greedy_numerical,
            'baseline_numerical_ms': baseline_numerical,
            'extra_repeats_to_break_even': 'never' if count is None else count,
            'reason': reason,
        })

    detail_path = BASE / 'amortization_distribution_835.csv'
    with detail_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    exact = Counter(row['extra_repeats_to_break_even'] for row in rows)
    finite = sorted((int(count), matrices) for count, matrices in exact.items()
                    if count != 'never')
    exact_rows = [
        {'extra_repeats': count, 'matrices': matrices,
         'percent': 100 * matrices / len(rows)}
        for count, matrices in finite
    ]
    if exact.get('never'):
        exact_rows.append({'extra_repeats': 'never', 'matrices': exact['never'],
                           'percent': 100 * exact['never'] / len(rows)})
    exact_path = BASE / 'amortization_exact_distribution_835.csv'
    with exact_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream,
                                fieldnames=['extra_repeats', 'matrices', 'percent'])
        writer.writeheader()
        writer.writerows(exact_rows)

    bins = Counter()
    for row in rows:
        count = row['extra_repeats_to_break_even']
        if count == 'never':
            label = 'never'
        elif count == 0:
            label = '0'
        elif count == 1:
            label = '1'
        elif count <= 3:
            label = '2-3'
        elif count <= 5:
            label = '4-5'
        elif count <= 10:
            label = '6-10'
        elif count <= 20:
            label = '11-20'
        else:
            label = '>20'
        bins[label] += 1

    bin_order = ('0', '1', '2-3', '4-5', '6-10', '11-20', '>20', 'never')
    binned_path = BASE / 'amortization_binned_distribution_835.csv'
    binned_rows = [
        {'extra_repeats': label, 'matrices': bins.get(label, 0),
         'percent': 100 * bins.get(label, 0) / len(rows)}
        for label in bin_order
    ]
    with binned_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream,
                                fieldnames=['extra_repeats', 'matrices', 'percent'])
        writer.writeheader()
        writer.writerows(binned_rows)

    baseline_counts = Counter(row['baseline'] for row in rows)
    summary = {
        'platform': 'NVIDIA RTX PRO 6000 Blackwell Server Edition',
        'cohort_size': len(cohort),
        'complete_threeway': len(rows),
        'incomplete_count': len(incomplete),
        'incomplete': incomplete,
        'definition': ('additional numerical factorizations after first run; '
                       'greedy single-run best = 0; baseline is lower-pipeline '
                       'method of main_native and structure_aware'),
        'formula': ('ceil((greedy_pipeline_ms - baseline_pipeline_ms) / '
                    '(baseline_numerical_ms - greedy_numerical_ms))'),
        'baseline_counts': dict(baseline_counts),
        'exact_distribution': {
            str(count): matrices for count, matrices in sorted(
                exact.items(),
                key=lambda item: (item[0] == 'never',
                                  999999 if item[0] == 'never' else int(item[0])))
        },
        'binned_distribution': {label: bins.get(label, 0) for label in bin_order},
        'not_amortizable': exact.get('never', 0),
        'detail_csv': str(detail_path),
        'exact_distribution_csv': str(exact_path),
        'binned_distribution_csv': str(binned_path),
    }
    summary_path = BASE / 'amortization_summary_835.json'
    summary_path.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
