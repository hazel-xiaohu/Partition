#!/usr/bin/env python3
import csv
import json
from pathlib import Path

ROOT = Path('/output/Partition')
ART = ROOT / 'artifacts/large13_minref_pro6000_cuda12_8_v1'
TARGETS = ['HTC_336_4438', 'a2nnsnsl', 'Ga3As3H12', 'a0nsdsil', 'rajat21', 'c-55',
           'webbase-1M', 'delaunay_n17', 'tmt_sym', 'va2010', 'epb3', 'thermal2',
           'thermomech_TC']
rows = []
status = []
for name in TARGETS:
    screen = ART / name / 'gpu_screen64/screen.csv'
    screen_rows = list(csv.DictReader(screen.open())) if screen.exists() else []
    result_path = ART / name / 'interleaved_refine64/result.json'
    status.append({'matrix': name, 'screen_ok': sum(row['status'] == 'OK' for row in screen_rows),
                   'screen_rows': len(screen_rows), 'complete': int(result_path.exists())})
    if not result_path.exists():
        continue
    result = json.loads(result_path.read_text())
    rows.append({
        'matrix': name, 'gpu_index': result['gpu_index'],
        'unique_screened_candidates': result['unique_screened_candidates'],
        'beam512_best_ms': result['source_best_median_ms']['beam512'],
        'stratified_random_best_ms': result['source_best_median_ms']['stratified_random'],
        'sobol_dirichlet_best_ms': result['source_best_median_ms']['sobol_dirichlet'],
        'ref_best_source': result['best_sources'], 'ref_best_ms': result['best_median_ms'],
        'greedy_ms': result['greedy_median_ms'],
        'greedy_regret_percent': result['greedy_empirical_regret_percent'],
    })
ART.mkdir(parents=True, exist_ok=True)
for path, data in ((ART / 'queue_status.csv', status),
                   (ART / 'large13_minref_pro6000_summary.csv', rows)):
    if not data:
        continue
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader(); writer.writerows(data)
print(json.dumps({'complete': len(rows), 'total': len(TARGETS), 'status': status,
                  'rows': rows}, indent=2))
