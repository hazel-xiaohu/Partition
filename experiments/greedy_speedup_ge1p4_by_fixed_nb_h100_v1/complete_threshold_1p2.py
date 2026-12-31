#!/usr/bin/env python3
"""Complete only missing fixed-NB measurements for the saved 1.2x candidates.

This runner never downloads matrices and never reruns Greedy.  It reuses the
saved Greedy labels and the shared fixed-NB catalog, applies a strict 1.2x
upper-bound prune, and stops once every oracle-NB bucket has three cases.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


REPO = Path("/output/Partition")
ART = REPO / "artifacts/greedy_speedup_ge1p4_by_fixed_nb_h100_v1"
EXP = ART / "expansion"
OUT = ART / "threshold_1p2_completion"
NBS = tuple(range(2048, 16385, 2048))
MIN_SPEEDUP = 1.2
TARGET = 3
TIMEOUT_S = 1800
FIXED_EXE = Path("/output/PanguLU-main/test/PanguLU")
FIXED_SHA = "8317217462a59562d65d166eb2b1c1f12c4fad58e2ec2c885a814142ffe6a39d"
CASE12 = {
    "Ga3As3H12", "Si5H12", "Trefethen_20000b", "appu", "av41092",
    "bayer01", "conf5_4-8x8-10", "human_gene2", "nd24k", "para-8",
    "ss1", "uni_chimera_i5",
}
FIXED_FIELDS = [
    "matrix", "group", "target_hint_nb", "nb", "returncode", "timed_out",
    "process_wall_s", "numerical_s", "pipeline_ms", "symbolic_ms",
    "preprocess_s", "residual", "log", "finished_at_utc",
]
CANDIDATE_FIELDS = [
    "matrix", "group", "target_hint_nb", "saved_upper_bound", "status",
    "completed_fixed_nbs", "oracle_nb", "fixed_oracle_numerical_ms",
    "greedy_numerical_ms", "greedy_pipeline_ms",
    "speedup_fixed_over_greedy", "matrix_path", "failure_hint",
    "updated_at_utc",
]


spec = importlib.util.spec_from_file_location(
    "fixed_runner", REPO / "experiments/fixed_nb_oracle_v1/run_fixed_nb_oracle.py")
fixed_runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixed_runner)


def read_csv(path: Path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def atomic_csv(path: Path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def as_float(value, default=None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def successful_fixed(fixed_rows):
    """Return the latest successful fixed label for each (matrix, NB)."""
    out = {}
    for row in fixed_rows:
        ms = as_float(row.get("numerical_s"))
        try:
            key = (row["matrix"], int(row["nb"]))
            ok = int(row.get("returncode", 1)) == 0
        except (KeyError, TypeError, ValueError):
            continue
        if ok and ms is not None:
            out[key] = ms * 1000.0
    return out


def saved_greedy():
    out = {}
    for row in read_csv(EXP / "greedy_precheck.csv"):
        ms = as_float(row.get("greedy_numerical_ms"))
        if row.get("status") == "OK" and ms is not None and ms > 0:
            out[row["matrix"]] = row
    return out


def build_candidates(greedy):
    latest = {}
    pattern = re.compile(r"speedup_upper_bound=([0-9.eE+-]+)")
    for row in read_csv(EXP / "results.csv"):
        matrix = row.get("matrix", "")
        if row.get("status") != "EARLY_REJECTED" or matrix in CASE12:
            continue
        match = pattern.search(row.get("failure_hint", ""))
        if not match or float(match.group(1)) < MIN_SPEEDUP:
            continue
        grow = greedy.get(matrix)
        if not grow:
            continue
        matrix_path = grow.get("matrix_path", "")
        if not matrix_path or not Path(matrix_path).is_file():
            continue
        latest[matrix] = {
            "matrix": matrix,
            "group": row.get("group", grow.get("group", "")),
            "target_hint_nb": row.get("target_hint_nb", grow.get("target_hint_nb", "")),
            "saved_upper_bound": float(match.group(1)),
            "status": "PENDING",
            "completed_fixed_nbs": "",
            "oracle_nb": "",
            "fixed_oracle_numerical_ms": "",
            "greedy_numerical_ms": grow["greedy_numerical_ms"],
            "greedy_pipeline_ms": grow.get("greedy_pipeline_ms", ""),
            "speedup_fixed_over_greedy": "",
            "matrix_path": matrix_path,
            "failure_hint": "",
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    if len(latest) != 66:
        raise SystemExit(f"expected 66 cached candidates, found {len(latest)}")
    return list(latest.values())


def existing_completion_state(candidates):
    saved = {r["matrix"]: r for r in read_csv(OUT / "candidate_state.csv")}
    terminal = {"REJECTED_1P2", "QUALIFIED_1P2", "FIXED_NB_FAILED", "MISSING_CACHE"}
    for row in candidates:
        old = saved.get(row["matrix"])
        if old and old.get("status") in terminal:
            row.update(old)


def exact_catalog(fixed_rows, greedy):
    """Combine frozen base records and dynamically completed expansion rows."""
    exact = {}
    for row in read_csv(ART / "screening_results_structural_audit.csv"):
        matrix = row.get("matrix", "")
        speedup = as_float(row.get("speedup_fixed_over_greedy"))
        try:
            oracle_nb = int(row.get("oracle_nb", ""))
        except ValueError:
            continue
        if (matrix not in CASE12 and row.get("greedy_status") == "OK"
                and row.get("structure_eligible") == "1"
                and speedup is not None and speedup >= MIN_SPEEDUP):
            exact[matrix] = {
                "matrix": matrix, "group": row.get("group", ""),
                "oracle_nb": oracle_nb,
                "fixed_oracle_numerical_ms": row.get("fixed_oracle_numerical_ms", ""),
                "greedy_numerical_ms": row.get("greedy_numerical_ms", ""),
                "speedup_fixed_over_greedy": speedup, "source": "base_audit",
            }

    fixed = successful_fixed(fixed_rows)
    eligibility = {}
    for row in read_csv(EXP / "results.csv"):
        eligibility[row.get("matrix", "")] = row.get("structure_eligible") == "1"
    for matrix, grow in greedy.items():
        if matrix in CASE12 or not eligibility.get(matrix, False):
            continue
        if not all((matrix, nb) in fixed for nb in NBS):
            continue
        oracle_nb = min(NBS, key=lambda nb: (fixed[(matrix, nb)], nb))
        oracle_ms = fixed[(matrix, oracle_nb)]
        greedy_ms = float(grow["greedy_numerical_ms"])
        speedup = oracle_ms / greedy_ms
        if speedup >= MIN_SPEEDUP:
            exact[matrix] = {
                "matrix": matrix, "group": grow.get("group", ""),
                "oracle_nb": oracle_nb, "fixed_oracle_numerical_ms": oracle_ms,
                "greedy_numerical_ms": greedy_ms,
                "speedup_fixed_over_greedy": speedup, "source": "expansion_exact",
            }
    return exact


def write_outputs(candidates, fixed_rows, greedy):
    exact = exact_catalog(fixed_rows, greedy)
    by_bucket = defaultdict(list)
    for row in exact.values():
        by_bucket[int(row["oracle_nb"])].append(row)
    progress, selected = [], []
    for nb in NBS:
        rows = sorted(by_bucket[nb], key=lambda r: (-float(r["speedup_fixed_over_greedy"]), r["matrix"]))
        remaining = max(0, TARGET - len(rows))
        progress.append({
            "oracle_nb": nb, "eligible_qualified_ge_1p2": len(rows),
            "selected": min(TARGET, len(rows)), "target": TARGET,
            "remaining": remaining,
        })
        for rank, row in enumerate(rows[:TARGET], 1):
            selected.append({"rank_in_bucket": rank, **row})
    atomic_csv(OUT / "candidate_state.csv", candidates, CANDIDATE_FIELDS)
    atomic_csv(OUT / "bucket_progress.csv", progress, list(progress[0]))
    atomic_csv(OUT / "selected_3_per_nb.csv", selected, [
        "rank_in_bucket", "matrix", "group", "oracle_nb",
        "fixed_oracle_numerical_ms", "greedy_numerical_ms",
        "speedup_fixed_over_greedy", "source",
    ])
    state = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "complete": all(row["remaining"] == 0 for row in progress),
        "criteria": {
            "minimum_speedup": MIN_SPEEDUP, "target_per_oracle_nb": TARGET,
            "nbs": list(NBS), "reuse_greedy": True, "download": False,
            "warmups": 0, "repeats": 1, "timeout_s": TIMEOUT_S,
        },
        "candidate_count": len(candidates), "progress": progress,
    }
    (OUT / "progress.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return progress


def persist_fixed(fixed_rows):
    atomic_csv(EXP / "fixed_runs.csv", fixed_rows, FIXED_FIELDS)


def run_one_fixed(candidate, nb, fixed_rows):
    matrix = candidate["matrix"]
    log = EXP / "fixed_logs" / matrix / f"nb_{nb}.log"
    print(f"[fixed] {matrix} NB={nb}", flush=True)
    returncode, timed_out, elapsed, text = fixed_runner.execute(
        [str(FIXED_EXE), "-F", candidate["matrix_path"], "-O", str(nb)],
        log, TIMEOUT_S)
    if returncode == 0 and any(token in text for token in (
            "Segmentation fault", "cuda malloc error", "restore the matrix error")):
        returncode = 125
    record = {
        "matrix": matrix, "group": candidate["group"],
        "target_hint_nb": candidate["target_hint_nb"], "nb": nb,
        "returncode": returncode, "timed_out": int(timed_out),
        "process_wall_s": elapsed, "log": str(log),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    for key in fixed_runner.PATS:
        record[key] = fixed_runner.extract(text, key)
    fixed_rows.append(record)
    persist_fixed(fixed_rows)
    return record


def update_candidate(candidate, fixed_rows):
    matrix = candidate["matrix"]
    greedy_ms = float(candidate["greedy_numerical_ms"])
    fixed = successful_fixed(fixed_rows)
    measured = {nb: fixed[(matrix, nb)] for nb in NBS if (matrix, nb) in fixed}
    candidate["completed_fixed_nbs"] = ";".join(map(str, sorted(measured)))
    if measured:
        upper = min(measured.values()) / greedy_ms
        if upper < MIN_SPEEDUP:
            candidate.update(
                status="REJECTED_1P2", speedup_fixed_over_greedy=upper,
                failure_hint=f"strict_upper_bound={upper:.9f}",
                updated_at_utc=datetime.now(timezone.utc).isoformat())
            return "terminal"
    if len(measured) == len(NBS):
        oracle_nb = min(NBS, key=lambda nb: (measured[nb], nb))
        oracle_ms = measured[oracle_nb]
        speedup = oracle_ms / greedy_ms
        candidate.update(
            status="QUALIFIED_1P2", oracle_nb=oracle_nb,
            fixed_oracle_numerical_ms=oracle_ms,
            speedup_fixed_over_greedy=speedup,
            failure_hint="", updated_at_utc=datetime.now(timezone.utc).isoformat())
        return "terminal"
    return "continue"


def deficits(progress):
    return {int(r["oracle_nb"]): int(r["remaining"])
            for r in progress if int(r["remaining"]) > 0}


def choose_candidate(candidates, deficit):
    pending = [r for r in candidates if r.get("status") == "PENDING"]
    if not pending:
        return None
    def key(row):
        hint = int(row["target_hint_nb"])
        # First work on underfilled hinted buckets; within them, prefer the
        # strongest saved upper bound and candidates nearest completion.
        hinted_need = deficit.get(hint, 0)
        completed = len([x for x in row.get("completed_fixed_nbs", "").split(";") if x])
        return (0 if hinted_need else 1, -hinted_need,
                -float(row["saved_upper_bound"]), -completed, row["matrix"])
    return min(pending, key=key)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if sha256(FIXED_EXE) != FIXED_SHA:
        raise SystemExit("frozen fixed-NB binary SHA mismatch")
    greedy = saved_greedy()
    candidates = build_candidates(greedy)
    existing_completion_state(candidates)
    fixed_rows = read_csv(EXP / "fixed_runs.csv")

    # Re-evaluate nonterminal candidates using already available labels before
    # launching any GPU work.
    for candidate in candidates:
        if candidate["status"] == "PENDING":
            update_candidate(candidate, fixed_rows)
    progress = write_outputs(candidates, fixed_rows, greedy)
    print(f"[resume] cached_candidates={len(candidates)} fixed_records={len(fixed_rows)} "
          f"deficits={deficits(progress)}", flush=True)

    while True:
        progress = write_outputs(candidates, fixed_rows, greedy)
        need = deficits(progress)
        if not need:
            print("[TARGET_REACHED] every oracle-NB bucket has >=3 cases", flush=True)
            return
        candidate = choose_candidate(candidates, need)
        if candidate is None:
            print(f"[POOL_EXHAUSTED] deficits={need}", flush=True)
            return
        matrix = candidate["matrix"]
        if not Path(candidate["matrix_path"]).is_file():
            candidate.update(status="MISSING_CACHE", failure_hint="matrix cache disappeared")
            write_outputs(candidates, fixed_rows, greedy)
            continue
        fixed = successful_fixed(fixed_rows)
        done = {nb for nb in NBS if (matrix, nb) in fixed}
        hint = int(candidate["target_hint_nb"])
        remaining = sorted((nb for nb in NBS if nb not in done),
                           key=lambda nb: (abs(nb - hint), nb))
        print(f"[candidate] {matrix} hint={hint} saved_upper={candidate['saved_upper_bound']} "
              f"done={sorted(done)} missing={remaining} deficits={need}", flush=True)
        failed = False
        for nb in remaining:
            record = run_one_fixed(candidate, nb, fixed_rows)
            if int(record["returncode"]) != 0 or record.get("numerical_s") in (None, ""):
                candidate.update(
                    status="FIXED_NB_FAILED",
                    failure_hint=f"NB={nb};returncode={record['returncode']};timed_out={record['timed_out']}",
                    updated_at_utc=datetime.now(timezone.utc).isoformat())
                failed = True
                print(f"[FIXED_NB_FAILED] {matrix} {candidate['failure_hint']}", flush=True)
                break
            state = update_candidate(candidate, fixed_rows)
            write_outputs(candidates, fixed_rows, greedy)
            bound = float(candidate.get("speedup_fixed_over_greedy") or 0.0)
            print(f"[fixed-bound] {matrix} NB={nb} upper={bound:.9f} state={candidate['status']}", flush=True)
            if state == "terminal":
                break
        if not failed:
            update_candidate(candidate, fixed_rows)
        write_outputs(candidates, fixed_rows, greedy)
        print(f"[{candidate['status']}] {matrix} oracle_nb={candidate.get('oracle_nb','')} "
              f"speedup={candidate.get('speedup_fixed_over_greedy','')}", flush=True)


if __name__ == "__main__":
    main()
