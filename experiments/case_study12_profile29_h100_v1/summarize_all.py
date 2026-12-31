#!/usr/bin/env python3
"""Combine Main native/fixed-NB/DP and profile29 v4.2 backward results."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path


BASE = Path("/output/Partition/artifacts/case_study12_profile29_native_fixed_dp_h100_v1")
BACKWARD = Path("/output/Partition/artifacts/case_study12_profile29_backward_exact_h100_v1")
OUT = Path("/output/Partition/artifacts/case_study12_profile29_four_way_h100_v1")
FIXED_NBS = (2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384)


def read_ok(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    bad = [row for row in rows if row["status"] != "OK"]
    if bad:
        raise RuntimeError(f"{path}: {len(bad)} non-OK rows")
    return rows


def f(row: dict[str, str], name: str) -> float:
    return float(row[name])


def speedup(reference_ms: float, method_ms: float) -> float:
    return reference_ms / method_ms


def regret(method_ms: float, oracle_ms: float) -> float:
    return method_ms / oracle_ms - 1.0


def geomean(values: list[float]) -> float:
    return math.exp(sum(math.log(value) for value in values) / len(values))


def main() -> None:
    base_rows = read_ok(BASE / "runs.csv")
    backward_rows = read_ok(BACKWARD / "runs.csv")
    matrices = sorted({row["matrix"] for row in base_rows})
    if len(base_rows) != len(matrices) * 10:
        raise RuntimeError("base experiment is not exactly 10 configurations per matrix")
    if len(backward_rows) != len(matrices):
        raise RuntimeError("backward experiment is not exactly one configuration per matrix")

    combined: list[dict[str, object]] = []
    for matrix in matrices:
        br = [row for row in base_rows if row["matrix"] == matrix]
        native = next(row for row in br if row["configuration"] == "main_native")
        dp = next(row for row in br if row["configuration"] == "partition_dp")
        fixed = [row for row in br if row["configuration"].startswith("main_fixed_")]
        got_nbs = {int(row["fixed_nb"]) for row in fixed}
        if got_nbs != set(FIXED_NBS):
            raise RuntimeError(f"{matrix}: fixed-NB set mismatch: {sorted(got_nbs)}")
        fixed_num = min(fixed, key=lambda row: f(row, "numerical_ms"))
        fixed_pipe = min(fixed, key=lambda row: f(row, "pipeline_ms"))
        bw = next(row for row in backward_rows if row["matrix"] == matrix)
        if bw["algorithm"] != "greedy_backward_cached":
            raise RuntimeError(f"{matrix}: unexpected backward algorithm {bw['algorithm']}")
        if bw["cost_model"] != "v4_2_abcd_direct_log_mixed_suffix_interval_cached":
            raise RuntimeError(f"{matrix}: unexpected backward cost model {bw['cost_model']}")

        native_num, native_pipe = f(native, "numerical_ms"), f(native, "pipeline_ms")
        fixed_num_ms, fixed_num_pipe = f(fixed_num, "numerical_ms"), f(fixed_num, "pipeline_ms")
        fixed_pipe_ms, fixed_pipe_num = f(fixed_pipe, "pipeline_ms"), f(fixed_pipe, "numerical_ms")
        dp_num, dp_pipe = f(dp, "numerical_ms"), f(dp, "pipeline_ms")
        bw_num, bw_pipe = f(bw, "numerical_ms"), f(bw, "pipeline_ms")
        combined.append({
            "matrix": matrix,
            "group": native["group"],
            "n": int(native["n"]),
            "nnz": int(native["nnz"]),
            "native_reported_nb": native["reported_nb"],
            "native_numerical_ms": native_num,
            "native_pipeline_ms": native_pipe,
            "fixed_num_oracle_nb": int(fixed_num["fixed_nb"]),
            "fixed_num_oracle_numerical_ms": fixed_num_ms,
            "fixed_num_oracle_pipeline_ms": fixed_num_pipe,
            "fixed_pipeline_oracle_nb": int(fixed_pipe["fixed_nb"]),
            "fixed_pipeline_oracle_numerical_ms": fixed_pipe_num,
            "fixed_pipeline_oracle_pipeline_ms": fixed_pipe_ms,
            "dp_selected_blocks": int(dp["selected_blocks"]),
            "dp_predicted_ms": f(dp, "predicted_ms"),
            "dp_decision_ms": f(dp, "build_ms") + f(dp, "search_ms"),
            "dp_numerical_ms": dp_num,
            "dp_pipeline_ms": dp_pipe,
            "backward_selected_blocks": int(bw["selected_blocks"]),
            "backward_predicted_ms": f(bw, "predicted_ms"),
            "backward_decision_ms": f(bw, "build_ms") + f(bw, "search_ms"),
            "backward_numerical_ms": bw_num,
            "backward_pipeline_ms": bw_pipe,
            "fixed_num_speedup_vs_native": speedup(native_num, fixed_num_ms),
            "dp_num_speedup_vs_native": speedup(native_num, dp_num),
            "backward_num_speedup_vs_native": speedup(native_num, bw_num),
            "fixed_num_config_pipeline_speedup_vs_native": speedup(native_pipe, fixed_num_pipe),
            "dp_pipeline_speedup_vs_native": speedup(native_pipe, dp_pipe),
            "backward_pipeline_speedup_vs_native": speedup(native_pipe, bw_pipe),
            "dp_num_regret_vs_fixed_num_oracle": regret(dp_num, fixed_num_ms),
            "backward_num_regret_vs_fixed_num_oracle": regret(bw_num, fixed_num_ms),
            "dp_pipeline_regret_vs_fixed_pipeline_oracle": regret(dp_pipe, fixed_pipe_ms),
            "backward_pipeline_regret_vs_fixed_pipeline_oracle": regret(bw_pipe, fixed_pipe_ms),
        })

    OUT.mkdir(parents=True, exist_ok=True)
    fieldnames = list(combined[0])
    with (OUT / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(combined)

    metric_names = [
        "fixed_num_speedup_vs_native",
        "dp_num_speedup_vs_native",
        "backward_num_speedup_vs_native",
        "fixed_num_config_pipeline_speedup_vs_native",
        "dp_pipeline_speedup_vs_native",
        "backward_pipeline_speedup_vs_native",
    ]
    stats = {
        "matrix_count": len(combined),
        "fixed_nb_candidates": list(FIXED_NBS),
        "geomean": {name: geomean([float(row[name]) for row in combined]) for name in metric_names},
        "wins": {
            "fixed_num_beats_native": sum(float(row["fixed_num_speedup_vs_native"]) > 1.0 for row in combined),
            "dp_num_beats_native": sum(float(row["dp_num_speedup_vs_native"]) > 1.0 for row in combined),
            "backward_num_beats_native": sum(float(row["backward_num_speedup_vs_native"]) > 1.0 for row in combined),
            "dp_num_beats_fixed_num_oracle": sum(float(row["dp_num_regret_vs_fixed_num_oracle"]) < 0.0 for row in combined),
            "backward_num_beats_fixed_num_oracle": sum(float(row["backward_num_regret_vs_fixed_num_oracle"]) < 0.0 for row in combined),
            "dp_pipeline_beats_native": sum(float(row["dp_pipeline_speedup_vs_native"]) > 1.0 for row in combined),
            "backward_pipeline_beats_native": sum(float(row["backward_pipeline_speedup_vs_native"]) > 1.0 for row in combined),
        },
        "mean_regret": {
            name: sum(float(row[name]) for row in combined) / len(combined)
            for name in (
                "dp_num_regret_vs_fixed_num_oracle",
                "backward_num_regret_vs_fixed_num_oracle",
                "dp_pipeline_regret_vs_fixed_pipeline_oracle",
                "backward_pipeline_regret_vs_fixed_pipeline_oracle",
            )
        },
        "best_numerical_method_counts": dict(Counter(
            min(
                ("native", float(row["native_numerical_ms"])),
                ("fixed", float(row["fixed_num_oracle_numerical_ms"])),
                ("dp", float(row["dp_numerical_ms"])),
                ("backward", float(row["backward_numerical_ms"])),
                key=lambda item: item[1],
            )[0]
            for row in combined
        )),
    }
    (OUT / "aggregate.json").write_text(json.dumps(stats, indent=2) + "\n")

    lines = [
        "# Profile29 H100 four-way case-study result",
        "",
        "Protocol: one formal run, no warmup, H100, fixed NB candidates "
        + "/".join(map(str, FIXED_NBS))
        + ". DP uses aggregate-light; backward uses profile29 v4.2 ABCD direct-log exact cached evaluation.",
        "",
        "| Matrix | Native num (s) | Fixed numerical oracle NB / num (s) | DP num (s) | Backward num (s) | Backward decision (s) | Native pipeline (s) | Fixed-num config pipeline (s) | DP pipeline (s) | Backward pipeline (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in combined:
        lines.append(
            f"| {row['matrix']} | {float(row['native_numerical_ms'])/1000:.3f} | "
            f"{row['fixed_num_oracle_nb']} / {float(row['fixed_num_oracle_numerical_ms'])/1000:.3f} | "
            f"{float(row['dp_numerical_ms'])/1000:.3f} | {float(row['backward_numerical_ms'])/1000:.3f} | "
            f"{float(row['backward_decision_ms'])/1000:.3f} | {float(row['native_pipeline_ms'])/1000:.3f} | "
            f"{float(row['fixed_num_oracle_pipeline_ms'])/1000:.3f} | {float(row['dp_pipeline_ms'])/1000:.3f} | "
            f"{float(row['backward_pipeline_ms'])/1000:.3f} |"
        )
    lines += ["", "## Aggregate", "", "```json", json.dumps(stats, indent=2), "```", ""]
    (OUT / "REPORT.md").write_text("\n".join(lines))

    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
