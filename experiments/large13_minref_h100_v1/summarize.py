#!/usr/bin/env python3
import csv
import json
from pathlib import Path

ROOT = Path('/output/Partition')
ART = ROOT / 'artifacts/large13_minref_h100_v1'
status = list(csv.DictReader((ART / 'queue_status.csv').open()))
rows = []
for item in status:
    path = ART / item['matrix'] / 'interleaved_refine64/result.json'
    if not path.exists():
        continue
    result = json.loads(path.read_text())
    rows.append({'matrix': item['matrix'], 'unique_candidates': result['screened_unique_candidates'],
                 'beam512_best_ms': result['source_best_median_ms']['beam512'],
                 'stratified_random_best_ms': result['source_best_median_ms']['stratified_random'],
                 'sobol_dirichlet_best_ms': result['source_best_median_ms']['sobol_dirichlet'],
                 'ref_best_source': result['best_sources'], 'ref_best_ms': result['best_median_ms'],
                 'greedy_ms': result['greedy_median_ms'],
                 'greedy_regret_percent': result['greedy_empirical_regret_percent']})
if rows:
    with (ART / 'large13_minref_summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
print(json.dumps({'complete': len(rows), 'total': len(status), 'rows': rows}, indent=2))
