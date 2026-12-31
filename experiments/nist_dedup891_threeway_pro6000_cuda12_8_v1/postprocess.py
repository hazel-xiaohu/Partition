#!/usr/bin/env python3
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path("/output/Partition")
ART = ROOT / "artifacts/nist_dedup891_threeway_pro6000_cuda12_8_v1"
SOURCE = ART / "run_status.csv"
OUT_CSV = ART / "threeway_end_to_end_summary.csv"
OUT_JSON = ART / "aggregate_summary.json"
METHODS = ("main_native", "greedy_backward_cached", "structure_aware")


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def geomean(values):
    values = [v for v in values if math.isfinite(v) and v > 0]
    return math.exp(sum(math.log(v) for v in values) / len(values))


with SOURCE.open(newline="") as stream:
    records = list(csv.DictReader(stream))

by_matrix = defaultdict(dict)
for record in records:
    by_matrix[record["matrix"]][record["method"]] = record

missing = {
    matrix: sorted(set(METHODS) - set(methods))
    for matrix, methods in by_matrix.items()
    if set(methods) != set(METHODS)
}
if missing or len(by_matrix) != 341:
    raise SystemExit(f"incomplete cohort: matrices={len(by_matrix)} missing={missing}")

rows = []
winner_counts = Counter()
for matrix in sorted(by_matrix):
    methods = by_matrix[matrix]
    times = {method: number(methods[method]["pipeline_ms"]) for method in METHODS}
    winner = min(times, key=times.get)
    winner_counts[winner] += 1
    base = methods["main_native"]
    rows.append({
        "matrix": matrix,
        "nrows": base["nrows"],
        "nnz": base["nnz"],
        "main_native_e2e_ms": times["main_native"],
        "greedy_cached_e2e_ms": times["greedy_backward_cached"],
        "structure_aware_e2e_ms": times["structure_aware"],
        "main_native_numerical_ms": number(methods["main_native"]["numerical_ms"]),
        "greedy_cached_numerical_ms": number(methods["greedy_backward_cached"]["numerical_ms"]),
        "structure_aware_numerical_ms": number(methods["structure_aware"]["numerical_ms"]),
        "greedy_speedup_vs_main": times["main_native"] / times["greedy_backward_cached"],
        "greedy_speedup_vs_structure": times["structure_aware"] / times["greedy_backward_cached"],
        "winner": winner,
        "main_native_residual": methods["main_native"]["residual"],
        "greedy_cached_residual": methods["greedy_backward_cached"]["residual"],
        "structure_aware_residual": methods["structure_aware"]["residual"],
    })

with OUT_CSV.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

pipeline = {
    method: [number(by_matrix[matrix][method]["pipeline_ms"]) for matrix in by_matrix]
    for method in METHODS
}
finite_residual = {
    method: sum(math.isfinite(number(by_matrix[matrix][method]["residual"])) for matrix in by_matrix)
    for method in METHODS
}
summary = {
    "platform": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
    "metric": "wall_clock pipeline_total_ms",
    "matrices": len(by_matrix),
    "runs": len(records),
    "status_counts": dict(Counter(record["status"] for record in records)),
    "winner_counts": dict(winner_counts),
    "pipeline_ms_geomean": {method: geomean(values) for method, values in pipeline.items()},
    "pipeline_ms_median": {
        method: sorted(values)[len(values) // 2] for method, values in pipeline.items()
    },
    "greedy_geomean_speedup_vs_main": geomean([
        main / greedy
        for main, greedy in zip(pipeline["main_native"], pipeline["greedy_backward_cached"])
    ]),
    "greedy_geomean_speedup_vs_structure": geomean([
        structure / greedy
        for structure, greedy in zip(pipeline["structure_aware"], pipeline["greedy_backward_cached"])
    ]),
    "finite_residual_counts": finite_residual,
    "source": str(SOURCE),
    "per_matrix_summary": str(OUT_CSV),
}
OUT_JSON.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps(summary, indent=2, sort_keys=True))
