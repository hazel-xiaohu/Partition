#!/usr/bin/env python3
"""Extended analysis for the completed fresh H100 three-way measurements."""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path("/output/Partition/artifacts/greedy_ge1p2_structural30_e2e_optimized_h100_v1")


def rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def gmean(values):
    values = [float(value) for value in values]
    return math.exp(statistics.fmean(math.log(value) for value in values))


def main():
    data = rows(ROOT / "comparison_by_matrix.csv")
    complete = [row for row in data if row["complete"] == "1"]
    if len(complete) != 30:
        raise SystemExit(f"expected 30 complete matrices, found {len(complete)}")
    projection_path = ROOT / "cpu_only_projection/comparison_projection_by_matrix.csv"
    historical = {row["matrix"]: row for row in rows(projection_path)}

    for row in complete:
        row["fresh_numerical_speedup_fixed_over_greedy"] = (
            float(row["fixed_nb_oracle_numerical_ms"]) /
            float(row["greedy_v42_optimized_numerical_ms"]))
        row["fresh_numerical_speedup_main_over_greedy"] = (
            float(row["main_native_numerical_ms"]) /
            float(row["greedy_v42_optimized_numerical_ms"]))
        row["greedy_decision_fraction"] = (
            float(row["greedy_decision_ms"]) /
            float(row["greedy_v42_optimized_pipeline_ms"]))
        old = historical[row["matrix"]]
        row["historical_old_greedy_pipeline_ms"] = old["old_greedy_pipeline_ms"]
        row["cross_run_pipeline_speedup_old_over_fresh_optimized"] = (
            float(old["old_greedy_pipeline_ms"]) /
            float(row["greedy_v42_optimized_pipeline_ms"]))

    main_ratio = [float(row["pipeline_speedup_main_over_greedy"]) for row in complete]
    fixed_ratio = [float(row["pipeline_speedup_fixed_oracle_over_greedy"]) for row in complete]
    old_ratio = [float(row["cross_run_pipeline_speedup_old_over_fresh_optimized"]) for row in complete]
    main_pipeline = [float(row["main_native_pipeline_ms"]) for row in complete]
    fixed_pipeline = [float(row["fixed_nb_oracle_pipeline_ms"]) for row in complete]
    greedy_pipeline = [float(row["greedy_v42_optimized_pipeline_ms"]) for row in complete]
    fixed_num_ratio = [float(row["fresh_numerical_speedup_fixed_over_greedy"]) for row in complete]
    main_num_ratio = [float(row["fresh_numerical_speedup_main_over_greedy"]) for row in complete]
    decision_fraction = [float(row["greedy_decision_fraction"]) for row in complete]
    decision = [float(row["greedy_decision_ms"]) for row in complete]

    summary = {
        "result_kind": "fresh_h100_one_shot_end_to_end_measurement",
        "complete_matrices": len(complete),
        "successful_runs": 90,
        "warmups": 0,
        "repeats_per_configuration": 1,
        "main_native": {
            "greedy_wins": sum(value > 1 for value in main_ratio),
            "greedy_losses": sum(value < 1 for value in main_ratio),
            "pipeline_speedup_geomean_main_over_greedy": gmean(main_ratio),
            "pipeline_time_reduction_from_geomean_speedup_percent": (1 - 1 / gmean(main_ratio)) * 100,
            "pipeline_ratio_of_sums_main_over_greedy": sum(main_pipeline) / sum(greedy_pipeline),
            "main_pipeline_geomean_ms": gmean(main_pipeline),
            "greedy_pipeline_geomean_ms": gmean(greedy_pipeline),
            "numerical_greedy_wins": sum(value > 1 for value in main_num_ratio),
            "numerical_speedup_geomean_main_over_greedy": gmean(main_num_ratio),
        },
        "frozen_fixed_numerical_oracle_nb": {
            "greedy_wins": sum(value > 1 for value in fixed_ratio),
            "greedy_losses": sum(value < 1 for value in fixed_ratio),
            "pipeline_speedup_geomean_fixed_over_greedy": gmean(fixed_ratio),
            "greedy_pipeline_slowdown_from_geomean_ratio_percent": (1 / gmean(fixed_ratio) - 1) * 100,
            "pipeline_ratio_of_sums_fixed_over_greedy": sum(fixed_pipeline) / sum(greedy_pipeline),
            "fixed_pipeline_geomean_ms": gmean(fixed_pipeline),
            "greedy_pipeline_geomean_ms": gmean(greedy_pipeline),
            "numerical_greedy_wins": sum(value > 1 for value in fixed_num_ratio),
            "numerical_speedup_geomean_fixed_over_greedy": gmean(fixed_num_ratio),
        },
        "decision_overhead": {
            "decision_geomean_ms": gmean(decision),
            "decision_median_ms": statistics.median(decision),
            "decision_fraction_median_percent": statistics.median(decision_fraction) * 100,
            "decision_fraction_ratio_of_sums_percent": sum(decision) / sum(greedy_pipeline) * 100,
            "decision_total_ms": sum(decision),
        },
        "cross_run_old_greedy_comparison": {
            "fresh_optimized_faster_count": sum(value > 1 for value in old_ratio),
            "speedup_geomean_old_over_fresh_optimized": gmean(old_ratio),
            "caveat": "historical and fresh runs are not paired repeats",
        },
    }

    by_nb = defaultdict(list)
    for row in complete:
        by_nb[int(row["oracle_nb"])].append(row)
    bucket_rows = []
    for nb, subset in sorted(by_nb.items()):
        ratios_main = [float(row["pipeline_speedup_main_over_greedy"]) for row in subset]
        ratios_fixed = [float(row["pipeline_speedup_fixed_oracle_over_greedy"]) for row in subset]
        bucket_rows.append({
            "oracle_nb": nb, "matrices": len(subset),
            "greedy_wins_vs_main": sum(value > 1 for value in ratios_main),
            "pipeline_geomean_speedup_main_over_greedy": gmean(ratios_main),
            "greedy_wins_vs_fixed_oracle": sum(value > 1 for value in ratios_fixed),
            "pipeline_geomean_speedup_fixed_over_greedy": gmean(ratios_fixed),
        })

    detailed_fields = list(complete[0])
    with (ROOT / "comparison_by_matrix_extended.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=detailed_fields)
        writer.writeheader()
        writer.writerows(complete)
    with (ROOT / "summary_by_oracle_nb.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(bucket_rows[0]))
        writer.writeheader()
        writer.writerows(bucket_rows)
    (ROOT / "summary_extended.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
