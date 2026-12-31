#!/usr/bin/env python3
"""Build an explicitly labelled counterfactual end-to-end estimate.

Only the measured old partition-decision term is replaced with the newly
measured CPU-only decision term.  All GPU and non-decision terms remain from
the original successful run whose numerical label defined the frozen cohort.
"""

from __future__ import annotations

import csv
import glob
import json
import math
import os
import re
import statistics
from pathlib import Path

import run as common


BASE = common.REPO / "artifacts/greedy_speedup_ge1p4_by_fixed_nb_h100_v1"
PROJ = common.OUT / "cpu_only_projection"
OLD_SOURCES = [
    BASE / "screening_results_structural_audit.csv",
    BASE / "screening_results.csv",
    BASE / "expansion/greedy_precheck.csv",
    BASE / "expansion/results.csv",
    BASE / "threshold_1p2_completion/candidate_state.csv",
    common.REPO / "artifacts/balanced39_greedy_backward_cached_exact_profile29_h100_v1/summary.csv",
]
DECISION = re.compile(r"wall_clock partition_decision_total_ms=" + common.FLOAT)
PREDICTED = re.compile(r"partition greedy v1:.*?predicted=" + common.FLOAT + r"\s+ms")
SELECTED = re.compile(r"partition greedy v1:.*?selected_blocks=([0-9]+)")


def f(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def csv_rows(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        return list(csv.DictReader(handle))


def parse_old_log(path):
    result = {}
    if not path or not Path(path).is_file():
        return result
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    for key, pattern in (("decision_ms", DECISION), ("predicted_ms", PREDICTED),
                         ("selected_blocks", SELECTED)):
        match = pattern.search(text)
        if match:
            result[key] = float(match.group(1))
    return result


def old_greedy(cohort):
    pool = []
    for path in OLD_SOURCES:
        for row in csv_rows(path):
            row["_source_csv"] = str(path)
            pool.append(row)
    out = {}
    for source in cohort:
        matrix = source["matrix"]
        target = float(source["Greedy_ms"])
        candidates = []
        for row in pool:
            if row.get("matrix") != matrix:
                continue
            numerical = f(row.get("greedy_numerical_ms") or row.get("numerical_ms"))
            pipeline = f(row.get("greedy_pipeline_ms") or row.get("pipeline_ms"))
            if numerical is None or pipeline is None:
                continue
            log = row.get("log_path") or row.get("greedy_log")
            parsed = parse_old_log(log)
            decision = f(row.get("partition_decision_total_ms")) or parsed.get("decision_ms")
            predicted = f(row.get("greedy_predicted_ms") or row.get("predicted_ms")) or parsed.get("predicted_ms")
            selected = f(row.get("selected_blocks")) or parsed.get("selected_blocks")
            if decision is None:
                continue
            candidates.append((abs(numerical - target), {
                "numerical_ms": numerical, "pipeline_ms": pipeline,
                "decision_ms": decision, "predicted_ms": predicted,
                "selected_blocks": selected, "log": log or "",
                "source_csv": row["_source_csv"],
            }))
        if not candidates:
            raise RuntimeError(f"no old Greedy record: {matrix}")
        candidates.sort(key=lambda item: item[0])
        if candidates[0][0] > 1e-8:
            raise RuntimeError(f"old Greedy numerical mismatch: {matrix}")
        out[matrix] = candidates[0][1]
    return out


def fixed_measurements(names):
    """Index successful fixed runs from all preserved experiment CSVs."""
    result = {name: [] for name in names}
    for filename in glob.iglob(str(common.REPO / "artifacts/**/*.csv"), recursive=True):
        path = Path(filename)
        try:
            rows = csv_rows(path)
        except Exception:
            continue
        if not rows or "matrix" not in rows[0]:
            continue
        fields = set(rows[0])
        if "pipeline_ms" not in fields:
            continue
        for row in rows:
            matrix = row.get("matrix")
            if matrix not in result or not row.get("pipeline_ms"):
                continue
            nb = row.get("nb") or row.get("fixed_nb")
            configuration = row.get("configuration", "")
            if not nb and configuration.startswith("main_fixed_"):
                nb = configuration.rsplit("_", 1)[-1]
            try:
                nb = int(nb)
            except (TypeError, ValueError):
                continue
            status = row.get("status", "OK")
            returncode = row.get("returncode", "0")
            if status not in ("", "OK") or str(returncode) not in ("", "0"):
                continue
            numerical = None
            if row.get("numerical_ms") not in (None, ""):
                numerical = f(row["numerical_ms"])
            elif row.get("numerical_s") not in (None, ""):
                value = f(row["numerical_s"])
                numerical = value * 1000.0 if value is not None else None
            if numerical is None:
                continue
            result[matrix].append({
                "nb": nb, "numerical_ms": numerical,
                "pipeline_ms": float(row["pipeline_ms"]), "source_csv": str(path),
            })
    return result


def fixed_oracles(cohort):
    pool = fixed_measurements({row["matrix"] for row in cohort})
    out = {}
    for source in cohort:
        matrix = source["matrix"]
        nb = int(source["oracle_nb"])
        target = float(source[f"NB_{nb}_ms"])
        candidates = [row for row in pool[matrix] if row["nb"] == nb]
        if not candidates:
            raise RuntimeError(f"no fixed pipeline: {matrix}, NB={nb}")
        candidates.sort(key=lambda row: abs(row["numerical_ms"] - target))
        if abs(candidates[0]["numerical_ms"] - target) > 1e-6:
            raise RuntimeError(
                f"fixed label mismatch: {matrix}, NB={nb}, target={target}, "
                f"closest={candidates[0]['numerical_ms']}")
        out[matrix] = candidates[0]
    return out


def main_native_history(names):
    out = {}
    for filename in glob.iglob(str(common.REPO / "artifacts/**/*.csv"), recursive=True):
        path = Path(filename)
        try:
            rows = csv_rows(path)
        except Exception:
            continue
        for row in rows:
            matrix = row.get("matrix")
            if matrix not in names:
                continue
            pipeline = None
            numerical = None
            if row.get("configuration") == "main_native":
                pipeline = f(row.get("pipeline_ms"))
                numerical = f(row.get("numerical_ms"))
            elif row.get("main_native_pipeline_ms") not in (None, ""):
                pipeline = f(row.get("main_native_pipeline_ms"))
                numerical = f(row.get("main_native_numerical_ms"))
            elif "native_exact/runs.csv" in str(path):
                pipeline = f(row.get("pipeline_ms"))
                value = f(row.get("numerical_s"))
                numerical = value * 1000.0 if value is not None else None
            if pipeline is not None:
                # Prefer explicit main_native rows over summaries and older
                # generic native-exact sources.
                priority = 0 if row.get("configuration") == "main_native" else 1
                candidate = {
                    "pipeline_ms": pipeline, "numerical_ms": numerical,
                    "source_csv": str(path), "priority": priority,
                }
                if matrix not in out or priority < out[matrix]["priority"]:
                    out[matrix] = candidate
    return out


def geomean(values):
    values = [value for value in values if value > 0]
    return math.exp(statistics.fmean(math.log(value) for value in values))


def main():
    cohort = common.read_csv(common.SOURCE)
    new = {row["matrix"]: row for row in csv_rows(PROJ / "runs.csv")
           if row.get("decision_ms")}
    if len(new) != len(cohort):
        raise RuntimeError(f"need {len(cohort)} CPU timings, found {len(new)}")
    old = old_greedy(cohort)
    fixed = fixed_oracles(cohort)
    native = main_native_history({row["matrix"] for row in cohort})
    rows = []
    for source in cohort:
        matrix = source["matrix"]
        before = old[matrix]
        after = new[matrix]
        oracle = fixed[matrix]
        new_decision = float(after["decision_ms"])
        projected = before["pipeline_ms"] - before["decision_ms"] + new_decision
        predicted_rel = (abs(float(after["predicted_ms"]) - before["predicted_ms"]) /
                         max(1.0, abs(before["predicted_ms"])))
        selected_equal = int(float(after["selected_blocks"]) == before["selected_blocks"])
        row = {
            "matrix": matrix, "group": source["group"], "oracle_nb": source["oracle_nb"],
            "old_greedy_pipeline_ms": before["pipeline_ms"],
            "old_decision_ms": before["decision_ms"], "optimized_decision_ms": new_decision,
            "decision_speedup": before["decision_ms"] / new_decision,
            "projected_optimized_greedy_pipeline_ms": projected,
            "projected_pipeline_speedup_vs_old_greedy": before["pipeline_ms"] / projected,
            "fixed_numerical_oracle_pipeline_ms": oracle["pipeline_ms"],
            "projected_pipeline_speedup_fixed_oracle_over_greedy": oracle["pipeline_ms"] / projected,
            "projected_greedy_beats_fixed_oracle": int(projected < oracle["pipeline_ms"]),
            "predicted_relative_difference": predicted_rel,
            "selected_blocks_equal": selected_equal,
            "old_greedy_log": before["log"], "fixed_source_csv": oracle["source_csv"],
        }
        if matrix in native:
            row["main_native_pipeline_ms"] = native[matrix]["pipeline_ms"]
            row["projected_pipeline_speedup_main_over_greedy"] = native[matrix]["pipeline_ms"] / projected
            row["projected_greedy_beats_main"] = int(projected < native[matrix]["pipeline_ms"])
            row["main_source_csv"] = native[matrix]["source_csv"]
        else:
            row["main_native_pipeline_ms"] = ""
            row["projected_pipeline_speedup_main_over_greedy"] = ""
            row["projected_greedy_beats_main"] = ""
            row["main_source_csv"] = ""
        rows.append(row)
    common.atomic_csv(PROJ / "comparison_projection_by_matrix.csv", rows, list(rows[0]))
    main_rows = [row for row in rows if row["main_native_pipeline_ms"] != ""]
    summary = {
        "result_kind": "counterfactual_projection_not_fresh_gpu_end_to_end_measurement",
        "formula": "old_greedy_pipeline_ms - old_decision_ms + optimized_decision_ms",
        "cohort_size": len(rows),
        "partition_selected_blocks_equal_count": sum(row["selected_blocks_equal"] for row in rows),
        "max_predicted_relative_difference": max(row["predicted_relative_difference"] for row in rows),
        "decision_geomean_speedup": geomean([row["decision_speedup"] for row in rows]),
        "old_greedy_pipeline_geomean_ms": geomean([row["old_greedy_pipeline_ms"] for row in rows]),
        "projected_optimized_greedy_pipeline_geomean_ms": geomean([
            row["projected_optimized_greedy_pipeline_ms"] for row in rows]),
        "projected_pipeline_geomean_speedup_vs_old_greedy": geomean([
            row["projected_pipeline_speedup_vs_old_greedy"] for row in rows]),
        "projected_greedy_beats_fixed_oracle_count": sum(
            row["projected_greedy_beats_fixed_oracle"] for row in rows),
        "projected_pipeline_geomean_speedup_fixed_oracle_over_greedy": geomean([
            row["projected_pipeline_speedup_fixed_oracle_over_greedy"] for row in rows]),
        "projected_pipeline_ratio_of_sums_fixed_oracle_over_greedy": (
            sum(row["fixed_numerical_oracle_pipeline_ms"] for row in rows) /
            sum(row["projected_optimized_greedy_pipeline_ms"] for row in rows)),
        "main_native_historical_coverage": len(main_rows),
        "projected_greedy_beats_main_count_on_covered_subset": sum(
            row["projected_greedy_beats_main"] for row in main_rows),
        "projected_pipeline_geomean_speedup_main_over_greedy_on_covered_subset": (
            geomean([row["projected_pipeline_speedup_main_over_greedy"] for row in main_rows])
            if main_rows else None),
    }
    (PROJ / "summary_projection.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
