#!/usr/bin/env python3
"""Greedy-first exact threshold screening with safe fixed-NB early rejection."""

from __future__ import annotations

import csv
import importlib.util
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path("/output/Partition")
SCRIPT = REPO / "experiments/greedy_speedup_ge1p4_by_fixed_nb_h100_v1/search_new_candidates.py"
spec = importlib.util.spec_from_file_location("base_search", SCRIPT)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

PRECHECK_FIELDS = [
    "matrix", "group", "target_hint_nb", "status", "returncode", "elapsed_s",
    "greedy_numerical_ms", "greedy_pipeline_ms", "algorithm", "cost_model",
    "p", "max_num", "matrix_path", "path_source", "log_path", "finished_at_utc",
]


def run_one_fixed(matrix, group, target_hint, matrix_path, nb, fixed_rows):
    log = base.EXP / "fixed_logs" / matrix / f"nb_{nb}.log"
    returncode, timed_out, elapsed, text = base.fixed_runner.execute(
        [str(base.FIXED_EXE), "-F", str(matrix_path), "-O", str(nb)], log, 1800)
    if returncode == 0 and any(token in text for token in (
            "Segmentation fault", "cuda malloc error", "restore the matrix error")):
        returncode = 125
    record = {
        "matrix": matrix, "group": group, "target_hint_nb": target_hint,
        "nb": nb, "returncode": returncode, "timed_out": int(timed_out),
        "process_wall_s": elapsed, "log": str(log),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    for key in base.fixed_runner.PATS:
        record[key] = base.fixed_runner.extract(text, key)
    fixed_rows.append(record)
    base.atomic_csv(base.EXP / "fixed_runs.csv", fixed_rows, [
        "matrix", "group", "target_hint_nb", "nb", "returncode", "timed_out",
        "process_wall_s", "numerical_s", "pipeline_ms", "symbolic_ms",
        "preprocess_s", "residual", "log", "finished_at_utc",
    ])
    return record


def main():
    base.EXP.mkdir(parents=True, exist_ok=True)
    cache = base.EXP / "matrices"
    cache.mkdir(exist_ok=True)
    if base.sha256(base.FIXED_EXE) != base.FIXED_SHA or base.sha256(base.GREEDY_EXE) != base.GREEDY_SHA:
        raise SystemExit("frozen binary SHA mismatch")
    results = base.read_csv(base.EXP / "results.csv")
    fixed_rows = base.read_csv(base.EXP / "fixed_runs.csv")
    candidates = base.read_csv(base.EXP / "candidate_state.csv")
    if not candidates:
        candidates = base.build_candidates()
    prechecks = base.read_csv(base.EXP / "greedy_precheck.csv")
    precheck_by_matrix = {row["matrix"]: row for row in prechecks if row.get("status") == "OK"}
    local = base.index_local_mtx([str(cache), str(REPO / "artifacts")])
    catalog = base.read_ssstats(
        REPO / "artifacts/generality856_greedy_backward_exact_abcd_h100_20260812/ssstats.csv")

    while True:
        progress = base.write_progress(results, candidates, fixed_rows)
        deficits = {int(row["oracle_nb"]): int(row["remaining"])
                    for row in progress if int(row["remaining"]) > 0}
        if not deficits:
            print("[TARGET-REACHED] 8 buckets x 3 eligible matrices", flush=True)
            return
        chosen = base.choose_candidate(candidates, deficits)
        if chosen is None:
            print(f"[CANDIDATE-POOL-EXHAUSTED] deficits={deficits}", flush=True)
            return
        candidate, target_hint, score = chosen
        candidate["target_hint_nb"] = target_hint
        candidate["screen_score"] = score
        matrix, group = candidate["matrix"], candidate["group"]
        print(f"[candidate] {matrix} target_hint={target_hint} score={score:.6f} deficits={deficits}", flush=True)
        try:
            matrix_path, path_source = base.ensure_matrix(
                matrix, catalog.get(matrix, {"group": group}), cache, local,
                "http://sparse-files.engr.tamu.edu/MM", 3)
        except Exception as error:
            candidate.update(status="DOWNLOAD_FAILED", failure_hint=str(error))
            base.write_progress(results, candidates, fixed_rows)
            print(f"[DOWNLOAD_FAILED] {matrix}: {error}", flush=True)
            continue
        audit = base.structure_audit.inspect(Path(matrix_path))
        if audit.get("structure_eligible") != 1:
            candidate.update(status="STRUCTURE_INELIGIBLE",
                             failure_hint=f"field={audit.get('matrix_market_field')} empty_rows={audit.get('empty_rows')}")
            base.write_progress(results, candidates, fixed_rows)
            print(f"[STRUCTURE_INELIGIBLE] {matrix} {candidate['failure_hint']}", flush=True)
            continue

        precheck = precheck_by_matrix.get(matrix)
        if precheck is None:
            status, returncode, elapsed, parsed, log = base.run_greedy(matrix, matrix_path, 1800)
            precheck = {
                "matrix": matrix, "group": group, "target_hint_nb": target_hint,
                "status": status, "returncode": returncode, "elapsed_s": elapsed,
                "greedy_numerical_ms": parsed.get("numerical_ms", ""),
                "greedy_pipeline_ms": parsed.get("pipeline_ms", ""),
                "algorithm": parsed.get("algorithm", ""), "cost_model": parsed.get("cost_model", ""),
                "p": parsed.get("p", ""), "max_num": parsed.get("max_num", ""),
                "matrix_path": matrix_path, "path_source": path_source,
                "log_path": str(log), "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            prechecks.append(precheck)
            base.atomic_csv(base.EXP / "greedy_precheck.csv", prechecks, PRECHECK_FIELDS)
            if status == "OK":
                precheck_by_matrix[matrix] = precheck
        if precheck.get("status") != "OK":
            candidate.update(status="GREEDY_FAILED", failure_hint=precheck.get("status", ""))
            base.write_progress(results, candidates, fixed_rows)
            print(f"[GREEDY_FAILED] {matrix}", flush=True)
            continue
        greedy_ms = float(precheck["greedy_numerical_ms"])

        measured = {}
        failed = False
        for row in fixed_rows:
            if row["matrix"] != matrix:
                continue
            if int(row.get("returncode", 1)) != 0 or not row.get("numerical_s"):
                failed = True
                continue
            measured[int(row["nb"])] = float(row["numerical_s"]) * 1000.0

        # Try the predicted oracle first, then nearby NBs. Any one timing below
        # 1.4*T_greedy proves that the final minimum fixed-NB time also fails.
        order = sorted(base.NBS, key=lambda nb: (abs(nb - target_hint), nb))
        rejected_by = None
        for nb in order:
            if nb in measured:
                if measured[nb] / greedy_ms < base.MIN_SPEEDUP:
                    rejected_by = nb
                    break
                continue
            record = run_one_fixed(matrix, group, target_hint, matrix_path, nb, fixed_rows)
            if int(record["returncode"]) != 0 or record.get("numerical_s") in (None, ""):
                failed = True
                break
            measured[nb] = float(record["numerical_s"]) * 1000.0
            upper = measured[nb] / greedy_ms
            print(f"[fixed-bound] {matrix} NB={nb} fixed_ms={measured[nb]:.6f} "
                  f"greedy_ms={greedy_ms:.6f} upper_speedup={upper:.6f}", flush=True)
            if upper < base.MIN_SPEEDUP:
                rejected_by = nb
                break
        if failed:
            candidate.update(status="FIXED_NB_FAILED", failure_hint="fixed NB failed")
            base.write_progress(results, candidates, fixed_rows)
            continue
        if rejected_by is not None:
            upper = measured[rejected_by] / greedy_ms
            candidate.update(status="EARLY_REJECTED",
                             failure_hint=f"NB={rejected_by};speedup_upper_bound={upper}")
            results.append({
                "matrix": matrix, "group": group, "target_hint_nb": target_hint,
                "status": "EARLY_REJECTED", "oracle_nb": "",
                "fixed_oracle_numerical_ms": "", "greedy_numerical_ms": greedy_ms,
                "greedy_pipeline_ms": precheck.get("greedy_pipeline_ms", ""),
                "speedup_fixed_over_greedy": "", "eligible_qualified_ge_1p4": 0,
                "matrix_market_field": audit.get("matrix_market_field", ""),
                "matrix_market_symmetry": audit.get("matrix_market_symmetry", ""),
                "empty_rows": audit.get("empty_rows", ""), "structure_eligible": 1,
                "algorithm": precheck.get("algorithm", ""), "cost_model": precheck.get("cost_model", ""),
                "p": precheck.get("p", ""), "max_num": precheck.get("max_num", ""),
                "matrix_path": matrix_path, "path_source": path_source,
                "fixed_log_dir": str(base.EXP / "fixed_logs" / matrix),
                "greedy_log": precheck.get("log_path", ""), "elapsed_s": precheck.get("elapsed_s", ""),
                "failure_hint": candidate["failure_hint"],
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            })
            base.write_progress(results, candidates, fixed_rows)
            print(f"[EARLY_REJECTED] {matrix} {candidate['failure_hint']}", flush=True)
            continue

        if set(measured) != set(base.NBS):
            raise RuntimeError(f"internal incomplete fixed set for {matrix}")
        oracle_nb = min(base.NBS, key=lambda nb: (measured[nb], nb))
        oracle_ms = measured[oracle_nb]
        speedup = oracle_ms / greedy_ms
        if speedup < base.MIN_SPEEDUP:
            raise RuntimeError("early-prune invariant violated")
        result = {
            "matrix": matrix, "group": group, "target_hint_nb": target_hint,
            "status": "OK", "oracle_nb": oracle_nb,
            "fixed_oracle_numerical_ms": oracle_ms,
            "greedy_numerical_ms": greedy_ms,
            "greedy_pipeline_ms": precheck.get("greedy_pipeline_ms", ""),
            "speedup_fixed_over_greedy": speedup, "eligible_qualified_ge_1p4": 1,
            "matrix_market_field": audit.get("matrix_market_field", ""),
            "matrix_market_symmetry": audit.get("matrix_market_symmetry", ""),
            "empty_rows": audit.get("empty_rows", ""), "structure_eligible": 1,
            "algorithm": precheck.get("algorithm", ""), "cost_model": precheck.get("cost_model", ""),
            "p": precheck.get("p", ""), "max_num": precheck.get("max_num", ""),
            "matrix_path": matrix_path, "path_source": path_source,
            "fixed_log_dir": str(base.EXP / "fixed_logs" / matrix),
            "greedy_log": precheck.get("log_path", ""), "elapsed_s": precheck.get("elapsed_s", ""),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        results.append(result)
        candidate.update(status="QUALIFIED", failure_hint=f"oracle_nb={oracle_nb};speedup={speedup}")
        base.write_progress(results, candidates, fixed_rows)
        print(f"[QUALIFIED] {matrix} oracle_nb={oracle_nb} speedup={speedup:.6f}", flush=True)


if __name__ == "__main__":
    main()
