#!/usr/bin/env python3
"""Finalize an already completed interleaved VNS confirmation."""

import csv
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path('/output/Partition')
OUT = ROOT / 'artifacts/htc336_multistart_vns_h100_v1'
REFINE = OUT / 'refine_measurements.csv'


def atomic_csv(path, rows, fields):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main():
    all_search = list(csv.DictReader((OUT / 'measurements.csv').open()))
    completed_search = [row for row in all_search if int(row['candidate_id']) <= 294]
    atomic_csv(OUT / 'completed_search_measurements.csv', completed_search,
               list(completed_search[0]))

    search_by_start = defaultdict(list)
    search_by_id = {row['candidate_id']: row for row in completed_search}
    for row in completed_search:
        search_by_start[row['start']].append(row)
    start_summary = []
    for start, members in search_by_start.items():
        members.sort(key=lambda row: int(row['candidate_id']))
        initial = next((row for row in members if row['neighborhood'] == 'initial'),
                       members[0])
        parents = {int(row['iteration']): row['parent_candidate_id'] for row in members
                   if row['parent_candidate_id']}
        incumbent_id = parents[max(parents)] if parents else initial['candidate_id']
        incumbent = search_by_id[incumbent_id]
        accepted = []
        previous = initial['candidate_id']
        for iteration in sorted(parents):
            current = parents[iteration]
            if current != previous:
                accepted.append(current)
                previous = current
        initial_ms = float(initial['numerical_ms'])
        incumbent_ms = float(incumbent['numerical_ms'])
        start_summary.append({
            'start': start,
            'evaluations': len(members),
            'initial_candidate_id': initial['candidate_id'],
            'initial_groups': initial['groups'],
            'initial_numerical_ms': initial_ms,
            'accepted_candidate_ids': ';'.join(accepted),
            'incumbent_candidate_id': incumbent_id,
            'incumbent_groups': incumbent['groups'],
            'incumbent_single_run_ms': incumbent_ms,
            'single_run_time_reduction_percent':
                (initial_ms - incumbent_ms) / initial_ms * 100,
            'gpu_process_seconds': sum(float(row['elapsed_s']) for row in members),
        })
    atomic_csv(OUT / 'start_summary.csv', start_summary, list(start_summary[0]))

    rows = [row for row in csv.DictReader(REFINE.open()) if row['status'] == 'OK']
    grouped = defaultdict(list)
    metadata = {}
    for row in rows:
        key = str(row['candidate_id'])
        grouped[key].append(float(row['numerical_ms']))
        metadata[key] = row
    if not grouped or any(len(values) != 3 for values in grouped.values()):
        raise RuntimeError({key: len(values) for key, values in grouped.items()})

    summary = []
    for key, values in grouped.items():
        values.sort()
        item = metadata[key]
        summary.append({
            'candidate_id': key,
            'source': item['source'],
            'groups': item['groups'],
            'median_numerical_ms': values[1],
            'min_numerical_ms': values[0],
            'max_numerical_ms': values[2],
            'repeats': len(values),
            'widths': item['widths'],
            'ptr': item['ptr'],
        })
    summary.sort(key=lambda row: row['median_numerical_ms'])
    atomic_csv(OUT / 'refine_summary.csv', summary, list(summary[0]))

    best = summary[0]
    greedy = next(row for row in summary if row['source'] == 'greedy_comparator')
    best_vns = min((row for row in summary if row['source'] != 'greedy_comparator'),
                   key=lambda row: row['median_numerical_ms'])
    result = {
        'matrix': 'HTC_336_4438',
        'unique_search_candidates_measured_in_completed_run': 295,
        'local_search_candidates_excluding_greedy_comparator': 294,
        'starts': 5,
        'confirmed_finalists': len(summary),
        'confirmation_repeats': 3,
        'search_gpu_process_seconds':
            sum(float(row['elapsed_s']) for row in completed_search),
        'confirmation_gpu_process_seconds':
            sum(float(row['elapsed_s']) for row in rows),
        'best_overall_source': best['source'],
        'best_overall_median_ms': best['median_numerical_ms'],
        'best_vns_source': best_vns['source'],
        'best_vns_median_ms': best_vns['median_numerical_ms'],
        'greedy_median_ms': greedy['median_numerical_ms'],
        'greedy_regret_vs_vns_union_percent':
            (greedy['median_numerical_ms'] / best['median_numerical_ms'] - 1) * 100,
        'vns_regret_vs_greedy_percent':
            (best_vns['median_numerical_ms'] / greedy['median_numerical_ms'] - 1) * 100,
        'uses_xgboost_or_learned_predictor': False,
        'note': ('Candidate IDs 295--298 were created by a stopped post-completion '
                 'resume attempt and are excluded from this completed-run summary.'),
    }
    (OUT / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
