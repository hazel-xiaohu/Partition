#!/usr/bin/env python3
"""Expand fixed-NB/greedy screening until every eligible bucket has 3 cases."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO = Path("/output/Partition")
ART = REPO / "artifacts/greedy_speedup_ge1p4_by_fixed_nb_h100_v1"
EXP = ART / "expansion"
NBS = tuple(range(2048, 16385, 2048))
TARGET = 3
MIN_SPEEDUP = 1.4
FIXED_EXE = Path("/output/PanguLU-main/test/PanguLU")
FIXED_SHA = "8317217462a59562d65d166eb2b1c1f12c4fad58e2ec2c885a814142ffe6a39d"
GREEDY_EXE = REPO / "artifacts/model_deployment_profile29_plain_20260816/PanguLU_output_matrices.profile29_h100_sm90_cuda12.1"
GREEDY_SHA = "5156b94d61e2eba242a088a1acdecc0392e1fb3f429accf39a1ea2210605b632"
EXPECTED_COST = "v4_2_abcd_direct_log_mixed_suffix_interval_cached"

sys.path.insert(0, str(REPO / "script"))
from run_generality856_greedy_backward_exact import (  # noqa: E402
    ensure_matrix, index_local_mtx, parse_log, read_ssstats,
)

spec = importlib.util.spec_from_file_location(
    "fixed_runner", REPO / "experiments/fixed_nb_oracle_v1/run_fixed_nb_oracle.py")
fixed_runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixed_runner)

spec = importlib.util.spec_from_file_location(
    "structure_audit", REPO / "experiments/greedy_speedup_ge1p4_by_fixed_nb_h100_v1/audit_structure.py")
structure_audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(structure_audit)


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def atomic_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def current_eligible(expansion_results):
    base = [row for row in read_csv(ART / "screening_results_structural_audit.csv")
            if row.get("eligible_qualified_ge_1p4") == "1"]
    extra = [row for row in expansion_results
             if row.get("eligible_qualified_ge_1p4") == "1"]
    by_bucket = defaultdict(list)
    seen = set()
    for row in base + extra:
        if row["matrix"] in seen:
            continue
        seen.add(row["matrix"])
        by_bucket[int(row["oracle_nb"])].append(row)
    return by_bucket


def write_progress(results, candidates, fixed_rows):
    by_bucket = current_eligible(results)
    progress = []
    selected = []
    for nb in NBS:
        rows = sorted(by_bucket[nb], key=lambda row: (
            -float(row["speedup_fixed_over_greedy"]), row["matrix"]))
        for rank, row in enumerate(rows[:TARGET], 1):
            selected.append({"rank_in_bucket": rank, **row})
        progress.append({
            "oracle_nb": nb, "eligible_qualified": len(rows),
            "selected": min(TARGET, len(rows)), "target": TARGET,
            "remaining": max(0, TARGET - len(rows)),
            "new_candidates_attempted": sum(row.get("status") not in ("", "PENDING") for row in candidates),
            "fixed_nb_measurements": len(fixed_rows),
        })
    result_fields = [
        "matrix", "group", "target_hint_nb", "status", "oracle_nb",
        "fixed_oracle_numerical_ms", "greedy_numerical_ms", "greedy_pipeline_ms",
        "speedup_fixed_over_greedy", "eligible_qualified_ge_1p4",
        "matrix_market_field", "matrix_market_symmetry", "empty_rows",
        "structure_eligible", "algorithm", "cost_model", "p", "max_num",
        "matrix_path", "path_source", "fixed_log_dir", "greedy_log",
        "elapsed_s", "failure_hint", "finished_at_utc",
    ]
    atomic_csv(EXP / "results.csv", results, result_fields)
    atomic_csv(EXP / "candidate_state.csv", candidates, list(candidates[0]) if candidates else ["matrix"])
    atomic_csv(EXP / "fixed_runs.csv", fixed_rows, [
        "matrix", "group", "target_hint_nb", "nb", "returncode", "timed_out",
        "process_wall_s", "numerical_s", "pipeline_ms", "symbolic_ms",
        "preprocess_s", "residual", "log", "finished_at_utc",
    ])
    atomic_csv(ART / "final_eligible_bucket_progress.csv", progress, list(progress[0]))
    selected_fields = ["rank_in_bucket"] + result_fields
    # Base rows have more columns; extrasaction ignores them deliberately.
    atomic_csv(ART / "final_selected_3_per_nb.csv", selected, selected_fields)
    state = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "complete": all(row["remaining"] == 0 for row in progress),
        "criteria": {"minimum_speedup": MIN_SPEEDUP,
                     "matrix_market_fields": ["real", "integer"],
                     "empty_rows": 0},
        "progress": progress,
    }
    (ART / "final_progress.json").write_text(
        json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return progress


def build_candidates():
    status_path = REPO / "artifacts/generality856_greedy_backward_exact_abcd_h100_20260812/run_status.csv"
    excluded = {row["matrix"] for row in read_csv(
        REPO / "artifacts/fixed_nb_oracle_balanced40_h100_v1/screened_oracles.csv")}
    excluded.update(row["matrix"] for row in read_csv(ART / "screening_results.csv"))
    profile = REPO / "artifacts/profile29_matrix_folds_frozen_20260816.csv"
    for row in read_csv(profile):
        excluded.add(row.get("matrix", row.get("matrix_id", "")))
    rows = []
    for row in read_csv(status_path):
        try:
            nrows, ncols = int(row["nrows"]), int(row["ncols"])
            selected_blocks = int(float(row["selected_blocks"]))
            pipeline_ms = float(row["pipeline_ms"])
        except (KeyError, TypeError, ValueError):
            continue
        if (row.get("status") != "OK" or row["matrix"] in excluded
                or nrows != ncols or nrows > 1_000_000 or selected_blocks <= 0):
            continue
        rows.append({
            "matrix": row["matrix"], "group": row.get("group", ""),
            "nrows": nrows, "ncols": ncols, "nnz": row.get("nnz", ""),
            "kind": row.get("kind", ""), "avg_selected_width": nrows / selected_blocks,
            "prior_pipeline_ms": pipeline_ms, "target_hint_nb": "",
            "screen_score": "", "status": "PENDING", "failure_hint": "",
        })
    return rows


def choose_candidate(candidates, deficits):
    pending = [row for row in candidates if row["status"] == "PENDING"]
    best = None
    for target, remaining in deficits.items():
        for row in pending:
            if int(row["nrows"]) <= target:
                continue
            score = abs(math.log(max(float(row["avg_selected_width"]), 1.0) / target))
            # Favor target accuracy, then moderate runtime. The deficit term
            # keeps all underfilled oracle buckets active.
            key = (score / max(remaining, 1), score,
                   float(row["prior_pipeline_ms"]), row["matrix"])
            if best is None or key < best[0]:
                best = (key, row, target, score)
    return None if best is None else best[1:]


def fixed_oracle(matrix, group, target_hint, matrix_path, fixed_rows, timeout):
    by_nb = {}
    for row in fixed_rows:
        if row["matrix"] == matrix and int(row["returncode"]) == 0 and row.get("numerical_s"):
            by_nb[int(row["nb"])] = float(row["numerical_s"]) * 1000.0
    order = list(NBS)
    random.Random(20260817 + sum(map(ord, matrix))).shuffle(order)
    for nb in order:
        if nb in by_nb:
            continue
        log = EXP / "fixed_logs" / matrix / f"nb_{nb}.log"
        returncode, timed_out, elapsed, text = fixed_runner.execute(
            [str(FIXED_EXE), "-F", str(matrix_path), "-O", str(nb)], log, timeout)
        if returncode == 0 and any(token in text for token in (
                "Segmentation fault", "cuda malloc error", "restore the matrix error")):
            returncode = 125
        record = {
            "matrix": matrix, "group": group, "target_hint_nb": target_hint,
            "nb": nb, "returncode": returncode, "timed_out": int(timed_out),
            "process_wall_s": elapsed, "log": str(log),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        for key in fixed_runner.PATS:
            record[key] = fixed_runner.extract(text, key)
        fixed_rows.append(record)
        atomic_csv(EXP / "fixed_runs.csv", fixed_rows, [
            "matrix", "group", "target_hint_nb", "nb", "returncode", "timed_out",
            "process_wall_s", "numerical_s", "pipeline_ms", "symbolic_ms",
            "preprocess_s", "residual", "log", "finished_at_utc",
        ])
        if returncode != 0 or record.get("numerical_s") in (None, ""):
            return None
        by_nb[nb] = float(record["numerical_s"]) * 1000.0
    if set(by_nb) != set(NBS):
        return None
    oracle_nb = min(NBS, key=lambda nb: (by_nb[nb], nb))
    return oracle_nb, by_nb[oracle_nb]


def run_greedy(matrix, matrix_path, timeout):
    env = os.environ.copy()
    env.update(PANGULU_PARTITION_MODEL_MODE="exact",
               PANGULU_PARTITION_ALGORITHM="greedy_backward_cached",
               PANGULU_PARTITION_BACKWARD_MODEL="v4_2",
               PANGULU_PARTITION_CPU_THREADS="8",
               PANGULU_PARTITION_VERBOSE="0")
    env.pop("PANGULU_PARTITION_JOINT_SHADOW", None)
    log = EXP / "greedy_logs" / f"{matrix}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    try:
        process = subprocess.run([str(GREEDY_EXE), "-F", str(matrix_path)],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, errors="replace", env=env, timeout=timeout)
        text, returncode, status = process.stdout, process.returncode, "FAILED"
    except subprocess.TimeoutExpired as error:
        text = error.stdout or ""
        if isinstance(text, bytes):
            text = text.decode(errors="replace")
        returncode, status = 124, "TIMEOUT"
    elapsed = time.monotonic() - started
    log.write_text(text, encoding="utf-8")
    parsed = parse_log(text)
    if (returncode == 0 and parsed.get("algorithm") == "greedy_backward_cached"
            and parsed.get("cost_model") == EXPECTED_COST
            and parsed.get("numerical_ms") is not None):
        status = "OK"
    elif returncode == 0:
        status = "CONFIG_MISMATCH"
    return status, returncode, elapsed, parsed, log


def main():
    EXP.mkdir(parents=True, exist_ok=True)
    cache = EXP / "matrices"
    cache.mkdir(exist_ok=True)
    if sha256(FIXED_EXE) != FIXED_SHA or sha256(GREEDY_EXE) != GREEDY_SHA:
        raise SystemExit("frozen binary SHA mismatch")
    results = read_csv(EXP / "results.csv")
    fixed_rows = read_csv(EXP / "fixed_runs.csv")
    candidates = read_csv(EXP / "candidate_state.csv")
    if not candidates:
        candidates = build_candidates()
    local = index_local_mtx([str(cache), str(REPO / "artifacts")])
    catalog = read_ssstats(REPO / "artifacts/generality856_greedy_backward_exact_abcd_h100_20260812/ssstats.csv")

    while True:
        progress = write_progress(results, candidates, fixed_rows)
        deficits = {int(row["oracle_nb"]): int(row["remaining"])
                    for row in progress if int(row["remaining"]) > 0}
        if not deficits:
            print("[TARGET-REACHED] 8 buckets x 3 eligible matrices", flush=True)
            return
        chosen = choose_candidate(candidates, deficits)
        if chosen is None:
            print(f"[CANDIDATE-POOL-EXHAUSTED] deficits={deficits}", flush=True)
            return
        candidate, target_hint, score = chosen
        candidate["target_hint_nb"] = target_hint
        candidate["screen_score"] = score
        matrix, group = candidate["matrix"], candidate["group"]
        print(f"[candidate] {matrix} target_hint={target_hint} score={score:.6f} deficits={deficits}", flush=True)
        try:
            matrix_path, path_source = ensure_matrix(
                matrix, catalog.get(matrix, {"group": group}), cache, local,
                "http://sparse-files.engr.tamu.edu/MM", 3)
        except Exception as error:
            candidate.update(status="DOWNLOAD_FAILED", failure_hint=str(error))
            write_progress(results, candidates, fixed_rows)
            print(f"[DOWNLOAD_FAILED] {matrix}: {error}", flush=True)
            continue
        audit = structure_audit.inspect(Path(matrix_path))
        if audit.get("structure_eligible") != 1:
            candidate.update(status="STRUCTURE_INELIGIBLE",
                             failure_hint=f"field={audit.get('matrix_market_field')} empty_rows={audit.get('empty_rows')}")
            write_progress(results, candidates, fixed_rows)
            print(f"[STRUCTURE_INELIGIBLE] {matrix} {candidate['failure_hint']}", flush=True)
            continue
        oracle = fixed_oracle(matrix, group, target_hint, matrix_path, fixed_rows, 1800)
        if oracle is None:
            candidate.update(status="FIXED_NB_FAILED", failure_hint="incomplete fixed-NB measurements")
            write_progress(results, candidates, fixed_rows)
            print(f"[FIXED_NB_FAILED] {matrix}", flush=True)
            continue
        oracle_nb, oracle_ms = oracle
        progress = write_progress(results, candidates, fixed_rows)
        remaining = next(int(row["remaining"]) for row in progress if int(row["oracle_nb"]) == oracle_nb)
        if remaining == 0:
            candidate.update(status="ORACLE_BUCKET_ALREADY_FULL",
                             failure_hint=f"oracle_nb={oracle_nb}")
            write_progress(results, candidates, fixed_rows)
            print(f"[SKIP_GREEDY] {matrix} oracle_nb={oracle_nb} bucket already full", flush=True)
            continue
        status, returncode, elapsed, parsed, log = run_greedy(matrix, matrix_path, 1800)
        greedy_ms = parsed.get("numerical_ms", "")
        speedup = oracle_ms / float(greedy_ms) if status == "OK" else ""
        qualified = int(status == "OK" and speedup >= MIN_SPEEDUP)
        result = {
            "matrix": matrix, "group": group, "target_hint_nb": target_hint,
            "status": status, "oracle_nb": oracle_nb,
            "fixed_oracle_numerical_ms": oracle_ms,
            "greedy_numerical_ms": greedy_ms,
            "greedy_pipeline_ms": parsed.get("pipeline_ms", ""),
            "speedup_fixed_over_greedy": speedup,
            "eligible_qualified_ge_1p4": qualified,
            "matrix_market_field": audit.get("matrix_market_field", ""),
            "matrix_market_symmetry": audit.get("matrix_market_symmetry", ""),
            "empty_rows": audit.get("empty_rows", ""), "structure_eligible": 1,
            "algorithm": parsed.get("algorithm", ""), "cost_model": parsed.get("cost_model", ""),
            "p": parsed.get("p", ""), "max_num": parsed.get("max_num", ""),
            "matrix_path": matrix_path, "path_source": path_source,
            "fixed_log_dir": str(EXP / "fixed_logs" / matrix),
            "greedy_log": str(log), "elapsed_s": elapsed,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        results.append(result)
        candidate.update(status="QUALIFIED" if qualified else "NOT_QUALIFIED",
                         failure_hint=f"oracle_nb={oracle_nb};speedup={speedup}")
        local[matrix] = matrix_path
        write_progress(results, candidates, fixed_rows)
        print(f"[{candidate['status']}] {matrix} oracle_nb={oracle_nb} "
              f"fixed_ms={oracle_ms:.6f} greedy_ms={greedy_ms} speedup={speedup}", flush=True)


if __name__ == "__main__":
    main()
