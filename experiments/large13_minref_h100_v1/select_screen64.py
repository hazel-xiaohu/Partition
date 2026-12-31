#!/usr/bin/env python3
"""Select exactly 64 candidates per source for direct GPU screening."""
import csv
import hashlib
import json
import os
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path('/output/Partition')
NAME = os.environ['TARGET_MATRIX']
OUT = ROOT / 'artifacts/large13_minref_h100_v1' / NAME
BUDGET = 64


def stable_key(source, row):
    return hashlib.sha256((NAME + '|' + source + '|' + row['ptr']).encode()).hexdigest()


def balanced_by_k(rows, source):
    groups = defaultdict(list)
    for row in rows:
        if source in row['sources'].split('|'):
            groups[int(row['groups'])].append(row)
    for values in groups.values():
        values.sort(key=lambda row: stable_key(source, row))
    selected = []
    keys = sorted(groups)
    while len(selected) < BUDGET:
        progressed = False
        for key in keys:
            if groups[key]:
                selected.append(groups[key].pop(0)); progressed = True
                if len(selected) == BUDGET:
                    break
        if not progressed:
            raise RuntimeError(f'{source}: fewer than {BUDGET} candidates')
    return selected


def main():
    rows = list(csv.DictReader((OUT / 'candidate_pool.csv').open()))
    beam = []
    for row in rows:
        if 'beam512' not in row['sources'].split('|'):
            continue
        ranks = [int(x) for x in re.findall(r'model_rank=(\d+)', row['details'])]
        if ranks and min(ranks) <= BUDGET:
            beam.append(row)
    beam.sort(key=lambda row: min(int(x) for x in re.findall(r'model_rank=(\d+)', row['details'])))
    if len(beam) != BUDGET:
        raise RuntimeError(f'beam top-64 produced {len(beam)} unique candidates')
    selections = {
        'beam512': beam,
        'stratified_random': balanced_by_k(rows, 'stratified_random'),
        'sobol_dirichlet': balanced_by_k(rows, 'sobol_dirichlet'),
    }
    greedy = next(row for row in rows if 'greedy' in row['sources'].split('|'))

    merged = {}
    for source, values in selections.items():
        for row in values:
            item = merged.setdefault(row['ptr'], {'row': row, 'selected_sources': []})
            item['selected_sources'].append(source)
    item = merged.setdefault(greedy['ptr'], {'row': greedy, 'selected_sources': []})
    item['selected_sources'].append('greedy')

    output = []
    for candidate_id, item in enumerate(sorted(merged.values(), key=lambda x: stable_key('screen64', x['row']))):
        row = item['row']; sources = item['selected_sources']
        output.append({'candidate_id': candidate_id, 'primary_source': sources[0],
                       'sources': '|'.join(sources), 'details': row['details'],
                       'groups': row['groups'], 'ptr': row['ptr']})
    fields = ['candidate_id', 'primary_source', 'sources', 'details', 'groups', 'ptr']
    with (OUT / 'screen_pool64.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(output)
    membership = {source: sum(source in row['sources'].split('|') for row in output)
                  for source in (*selections, 'greedy')}
    config = {'matrix': NAME, 'per_source_budget': BUDGET,
              'selection': {'beam512': 'model ranks 1-64',
                            'stratified_random': 'K-balanced deterministic subset of independent pool',
                            'sobol_dirichlet': 'K-balanced deterministic subset of independent pool'},
              'source_membership': membership, 'unique_gpu_candidates_including_greedy': len(output)}
    (OUT / 'screen64_selection_config.json').write_text(json.dumps(config, indent=2) + '\n')
    print(json.dumps(config, indent=2), flush=True)


if __name__ == '__main__':
    main()
