#!/usr/bin/env python3
"""Compare profile29 greedy-backward-exact with the uniform fixed-NB oracle."""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path("/output/Partition")
SELECTED = ROOT / "artifacts/fixed_nb_oracle_balanced40_h100_v1/selected_balanced40.csv"
GREEDY = ROOT / "artifacts/balanced39_greedy_backward_cached_exact_profile29_h100_v1/summary.csv"
OUT = ROOT / "artifacts/balanced39_greedy_vs_fixed_nb_oracle_h100_v1"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def geometric_mean(values: list[float]) -> float:
    return math.exp(sum(math.log(value) for value in values) / len(values))


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    speedups = [float(row["numerical_speedup_fixed_over_greedy"]) for row in rows]
    regrets = [float(row["numerical_regret_percent"]) for row in rows]
    fixed_sum = sum(float(row["fixed_oracle_numerical_ms"]) for row in rows)
    greedy_sum = sum(float(row["greedy_numerical_ms"]) for row in rows)
    return {
        "matrix_count": len(rows),
        "greedy_wins": sum(float(row["greedy_numerical_ms"]) < float(row["fixed_oracle_numerical_ms"]) for row in rows),
        "ties": sum(math.isclose(float(row["greedy_numerical_ms"]), float(row["fixed_oracle_numerical_ms"]), rel_tol=0.0, abs_tol=1e-12) for row in rows),
        "greedy_losses": sum(float(row["greedy_numerical_ms"]) > float(row["fixed_oracle_numerical_ms"]) for row in rows),
        "geometric_mean_speedup": geometric_mean(speedups),
        "median_regret_percent": statistics.median(regrets),
        "mean_regret_percent": statistics.fmean(regrets),
        "fixed_oracle_numerical_sum_ms": fixed_sum,
        "greedy_numerical_sum_ms": greedy_sum,
        "ratio_of_sums_speedup": fixed_sum / greedy_sum,
    }


def main() -> None:
    selected = read_csv(SELECTED)
    greedy = read_csv(GREEDY)
    if len(selected) != 39:
        raise RuntimeError(f"expected 39 selected matrices, found {len(selected)}")
    by_matrix = {row["matrix"]: row for row in greedy}
    if len(by_matrix) != len(greedy):
        raise RuntimeError("duplicate matrix in greedy summary")

    comparison: list[dict[str, object]] = []
    for fixed in selected:
        matrix = fixed["matrix"]
        if matrix not in by_matrix:
            raise RuntimeError(f"missing greedy result: {matrix}")
        run = by_matrix[matrix]
        if run["status"] != "OK":
            raise RuntimeError(f"non-OK greedy result: {matrix}: {run['status']}")
        if int(fixed["oracle_nb"]) != int(run["oracle_nb"]):
            raise RuntimeError(f"oracle NB mismatch: {matrix}")
        if run["algorithm"] != "greedy_backward_cached" or run["cost_model"] != "v4_2_abcd_direct_log_mixed_suffix_interval_cached":
            raise RuntimeError(f"unexpected greedy configuration: {matrix}")
        fixed_ms = float(fixed["oracle_numerical_ms"])
        greedy_ms = float(run["numerical_ms"])
        speedup = fixed_ms / greedy_ms
        regret = (greedy_ms - fixed_ms) / fixed_ms * 100.0
        comparison.append({
            "selection_index": int(fixed["selection_index"]),
            "matrix": matrix,
            "group": fixed["group"],
            "fixed_oracle_nb": int(fixed["oracle_nb"]),
            "fixed_oracle_numerical_ms": fixed_ms,
            "greedy_numerical_ms": greedy_ms,
            "greedy_pipeline_ms": float(run["pipeline_ms"]),
            "greedy_predicted_ms": float(run["predicted_ms"]),
            "greedy_search_ms": float(run["search_ms"]),
            "numerical_speedup_fixed_over_greedy": speedup,
            "numerical_regret_percent": regret,
            "winner": "greedy" if greedy_ms < fixed_ms else ("fixed_oracle" if greedy_ms > fixed_ms else "tie"),
            "greedy_data_origin": run["data_origin"],
        })
    comparison.sort(key=lambda row: int(row["selection_index"]))

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "comparison_by_matrix.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)

    buckets: dict[int, list[dict[str, object]]] = defaultdict(list)
    for row in comparison:
        buckets[int(row["fixed_oracle_nb"])].append(row)
    bucket_rows = []
    for nb, rows in sorted(buckets.items()):
        stats = summarize(rows)
        bucket_rows.append({"fixed_oracle_nb": nb, **stats})
    with (OUT / "summary_by_oracle_nb.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(bucket_rows[0]))
        writer.writeheader()
        writer.writerows(bucket_rows)

    overall = summarize(comparison)
    metadata = {
        "comparison_scope": "numerical time only",
        "fixed_baseline": "minimum measured numerical time among uniform NB candidates 2048..16384 step 2048",
        "greedy": "profile29 v4.2 A+B+C+D direct-log exact backward cached, P=2048, MAX_NUM=8, threshold=5%",
        "speedup_definition": "fixed_oracle_numerical_ms / greedy_numerical_ms",
        "regret_definition_percent": "100 * (greedy_numerical_ms - fixed_oracle_numerical_ms) / fixed_oracle_numerical_ms",
        "note": "negative regret means mixed-size greedy is faster than the uniform fixed-NB oracle",
        "overall": overall,
    }
    (OUT / "summary.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    best = sorted(comparison, key=lambda row: float(row["numerical_regret_percent"]))[:5]
    worst = sorted(comparison, key=lambda row: float(row["numerical_regret_percent"]), reverse=True)[:5]
    report = [
        "# Greedy backward exact vs. uniform fixed-NB oracle",
        "",
        "## Scope and definitions",
        "",
        "The comparison is numerical-time only. The fixed baseline is the best measured uniform NB among 2048, 4096, ..., 16384. The greedy result uses profile29 v4.2 A+B+C+D direct-log exact backward search with P=2048, MAX_NUM=8, and a 5% merge threshold.",
        "",
        "Speedup is `T_fixed_oracle / T_greedy`; regret is `(T_greedy - T_fixed_oracle) / T_fixed_oracle`. Negative regret therefore means that mixed-size greedy beats every tested uniform NB.",
        "",
        "## Overall",
        "",
        f"- Matrices: {overall['matrix_count']}",
        f"- Greedy wins / ties / losses: {overall['greedy_wins']} / {overall['ties']} / {overall['greedy_losses']}",
        f"- Geometric-mean numerical speedup: {overall['geometric_mean_speedup']:.4f}x",
        f"- Median regret: {overall['median_regret_percent']:.3f}%",
        f"- Ratio of summed times: {overall['ratio_of_sums_speedup']:.4f}x",
        "",
        "## Largest greedy improvements",
        "",
        "| Matrix | Fixed oracle NB | Fixed ms | Greedy ms | Speedup | Regret |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in best:
        report.append(f"| {row['matrix']} | {row['fixed_oracle_nb']} | {row['fixed_oracle_numerical_ms']:.3f} | {row['greedy_numerical_ms']:.3f} | {row['numerical_speedup_fixed_over_greedy']:.3f}x | {row['numerical_regret_percent']:.2f}% |")
    report += [
        "",
        "## Largest greedy regressions",
        "",
        "| Matrix | Fixed oracle NB | Fixed ms | Greedy ms | Speedup | Regret |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in worst:
        report.append(f"| {row['matrix']} | {row['fixed_oracle_nb']} | {row['fixed_oracle_numerical_ms']:.3f} | {row['greedy_numerical_ms']:.3f} | {row['numerical_speedup_fixed_over_greedy']:.3f}x | {row['numerical_regret_percent']:.2f}% |")
    report += [
        "",
        "## Interpretation caveats",
        "",
        "- This is not regret against a global mixed-size oracle. A greedy win is possible because the fixed oracle searches only uniform block sizes.",
        "- Each timing is a single run without warmup; very short cases are sensitive to noise and should be repeated before publication.",
        "- A uniform fixed-NB pipeline oracle is not available for every matrix, so no end-to-end oracle comparison is claimed here.",
        "- The ratio of summed times is dominated by the longest matrices; use geometric-mean speedup and per-matrix regret as the balanced summaries.",
        "",
    ]
    (OUT / "SUMMARY.md").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()
