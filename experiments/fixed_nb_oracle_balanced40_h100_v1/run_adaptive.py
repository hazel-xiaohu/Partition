#!/usr/bin/env python3
"""Adaptively screen fixed NBs until every oracle-NB bucket has TARGET matrices.

One matrix is the atomic screening unit: all eight NBs are measured (or resumed),
then its numerical-time oracle is assigned.  Measurements whose oracle bucket is
already full remain in screened_oracles.csv but are not added to balanced40.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


NBS = (2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--target", type=int, default=5)
    p.add_argument("--timeout", type=float, default=1800)
    p.add_argument("--seed", type=int, default=20260817)
    p.add_argument("--round", choices=("round2", "round3"), default="round2")
    return p.parse_args()


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def atomic_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def load_base_runner(repo):
    path = repo / "experiments/fixed_nb_oracle_v1/run_fixed_nb_oracle.py"
    spec = importlib.util.spec_from_file_location("fixed_nb_base", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def oracle_from_rows(rows):
    vals = {}
    for r in rows:
        try:
            if int(r["returncode"]) == 0 and r.get("numerical_s") not in (None, ""):
                vals[int(r["nb"])] = float(r["numerical_s"]) * 1000.0
        except (KeyError, TypeError, ValueError):
            pass
    if set(vals) != set(NBS):
        return None
    ordered = sorted(vals, key=lambda nb: (vals[nb], nb))
    best, second = ordered[:2]
    return {
        "oracle_nb": best,
        "oracle_numerical_ms": vals[best],
        "second_best_nb": second,
        "second_best_gap_percent": 100.0 * (vals[second] - vals[best]) / vals[best],
        "times": vals,
    }


def candidate_metadata(root):
    result = {}
    for name in ("screening_candidates_round1.csv", "screening_candidates_round2.csv",
                 "screening_candidates_round3.csv"):
        for r in read_csv(root / name):
            result[r["matrix"]] = r
    return result


def historical_oracles(root, metadata):
    records = []
    for r in read_csv(root / "existing_canonical_oracles.csv"):
        records.append({
            "matrix": r["matrix"], "group": r.get("group", ""),
            "oracle_nb": int(r["oracle_nb"]),
            "oracle_numerical_ms": float(r["oracle_numerical_ms"]),
            "second_best_nb": "", "second_best_gap_percent": "",
            "stage": "existing_canonical", "completed_at_utc": "",
        })
    p = root / "round1_measurements/analysis_8nb/oracle_by_matrix.csv"
    for r in read_csv(p):
        if r.get("complete") != "1":
            continue
        md = metadata.get(r["matrix"], {})
        records.append({
            "matrix": r["matrix"], "group": md.get("group", ""),
            "oracle_nb": int(r["oracle_nb"]),
            "oracle_numerical_ms": float(r["oracle_numerical_ms"]),
            "second_best_nb": int(r["second_best_nb"]),
            "second_best_gap_percent": float(r["second_best_gap_percent"]),
            "stage": "round1", "completed_at_utc": "",
        })
    return records


def complete_oracles(run_rows, metadata, stage):
    by_matrix = defaultdict(list)
    for r in run_rows:
        by_matrix[r["matrix"]].append(r)
    records = []
    for matrix, rows in by_matrix.items():
        o = oracle_from_rows(rows)
        if o is None:
            continue
        md = metadata.get(matrix, {})
        stamps = [r.get("finished_at_utc", "") for r in rows]
        records.append({
            "matrix": matrix, "group": md.get("group", ""),
            "oracle_nb": o["oracle_nb"],
            "oracle_numerical_ms": o["oracle_numerical_ms"],
            "second_best_nb": o["second_best_nb"],
            "second_best_gap_percent": o["second_best_gap_percent"],
            "stage": stage, "completed_at_utc": max(stamps),
            **{f"nb_{nb}_numerical_ms": o["times"][nb] for nb in NBS},
        })
    records.sort(key=lambda r: (r["completed_at_utc"], r["matrix"]))
    return records


def select_balanced(records, target):
    selected, counts = [], {nb: 0 for nb in NBS}
    seen = set()
    for r in records:
        key = (r["stage"], r["matrix"])
        if key in seen:
            continue
        seen.add(key)
        nb = int(r["oracle_nb"])
        if nb in counts and counts[nb] < target:
            rr = dict(r)
            rr["selection_index"] = len(selected) + 1
            selected.append(rr)
            counts[nb] += 1
    return selected, counts


def write_state(root, historical, measured_records, target):
    screened = historical + measured_records
    selected, counts = select_balanced(screened, target)
    common = ["matrix", "group", "oracle_nb", "oracle_numerical_ms",
              "second_best_nb", "second_best_gap_percent", "stage",
              "completed_at_utc"]
    oracle_fields = common + [f"nb_{nb}_numerical_ms" for nb in NBS]
    atomic_csv(root / "screened_oracles.csv", screened, oracle_fields)
    atomic_csv(root / "selected_balanced40.csv", selected,
               ["selection_index"] + oracle_fields)
    progress = [{"oracle_nb": nb, "selected": counts[nb],
                 "target": target, "remaining": max(0, target-counts[nb])}
                for nb in NBS]
    atomic_csv(root / "bucket_progress.csv", progress,
               ["oracle_nb", "selected", "target", "remaining"])
    state = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_total": len(selected), "target_total": target * len(NBS),
        "counts": {str(k): v for k, v in counts.items()},
        "complete": all(v >= target for v in counts.values()),
    }
    tmp = root / "adaptive_progress.json.tmp"
    tmp.write_text(json.dumps(state, indent=2) + "\n")
    tmp.replace(root / "adaptive_progress.json")
    return selected, counts


def main():
    a = parse_args()
    root = a.root.resolve()
    repo = Path(__file__).resolve().parents[2]
    binary = a.binary.resolve()
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise SystemExit(f"bad binary: {binary}")
    base = load_base_runner(repo)
    metadata = candidate_metadata(root)
    historical = historical_oracles(root, metadata)
    round_name = a.round
    run_dir = root / f"{round_name}_measurements"
    run_csv = run_dir / "runs.csv"
    run_rows = read_csv(run_csv)

    prior_records = complete_oracles(
        read_csv(root / "round2_measurements/runs.csv"), metadata, "round2")
    current_records = complete_oracles(run_rows, metadata, round_name)
    measured_records = prior_records if round_name == "round2" else prior_records + current_records
    selected, counts = write_state(root, historical, measured_records, a.target)
    print("[initial]", " ".join(f"{nb}:{counts[nb]}/{a.target}" for nb in NBS),
          f"total={len(selected)}/{a.target*len(NBS)}", flush=True)
    if all(v >= a.target for v in counts.values()):
        return

    candidates = read_csv(root / f"screening_candidates_{round_name}.csv")
    matrix_dir = (root / "round2_download/matrices" if round_name == "round2"
                  else root / f"{round_name}_matrices")
    completed = {r["matrix"] for r in current_records}

    while True:
        deficits = {nb: a.target-counts[nb] for nb in NBS if counts[nb] < a.target}
        remaining = [r for r in candidates if r["matrix"] not in completed]
        if not remaining:
            print("[need-more-candidates]", deficits, flush=True)
            break
        remaining.sort(key=lambda r: (
            0 if int(r["priority_target_nb"]) in deficits else 1,
            -deficits.get(int(r["priority_target_nb"]), 0),
            int(r["priority_target_nb"]), r["matrix"]))
        c = remaining[0]
        matrix = c["matrix"]
        mtx = matrix_dir / f"{matrix}.mtx"
        existing = {(r["matrix"], int(r["nb"]), int(r["repeat"])) for r in run_rows}
        order = list(NBS)
        random.Random(a.seed + sum(map(ord, matrix))).shuffle(order)
        print(f"[matrix-start] {matrix} priority={c['priority_target_nb']} deficits={deficits}",
              flush=True)
        for nb in order:
            key = (matrix, nb, 1)
            if key in existing:
                continue
            log = run_dir / "logs" / matrix / f"nb_{nb}" / "repeat_001.log"
            print(f"[measure] {matrix} NB={nb}", flush=True)
            rc, timed, elapsed, text = base.execute(
                [str(binary), "-F", str(mtx), "-O", str(nb)], log, a.timeout)
            if rc == 0 and any(x in text for x in
                               ("Segmentation fault", "cuda malloc error",
                                "restore the matrix error")):
                rc = 125
            row = {
                "matrix": matrix, "matrix_path": str(mtx), "nb": nb,
                "repeat": 1, "returncode": rc, "timed_out": int(timed),
                "process_wall_s": elapsed, "log": str(log),
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            for k in base.PATS:
                row[k] = base.extract(text, k)
            run_rows.append(row)
            existing.add(key)
            base.atomic_csv(run_csv, run_rows)
        completed.add(matrix)
        current_records = complete_oracles(run_rows, metadata, round_name)
        o = next((r for r in current_records if r["matrix"] == matrix), None)
        if o is None:
            print(f"[matrix-incomplete] {matrix}; retained for diagnosis", flush=True)
        else:
            before = dict(counts)
            measured_records = (current_records if round_name == "round2"
                                else prior_records + current_records)
            selected, counts = write_state(root, historical, measured_records, a.target)
            accepted = counts[o["oracle_nb"]] > before[o["oracle_nb"]]
            print(f"[matrix-done] {matrix} oracle={o['oracle_nb']} "
                  f"accepted={int(accepted)} total={len(selected)}/{a.target*len(NBS)} "
                  + " ".join(f"{nb}:{counts[nb]}/{a.target}" for nb in NBS),
                  flush=True)
        if all(v >= a.target for v in counts.values()):
            print("[TARGET-REACHED] balanced40 complete; stopping immediately", flush=True)
            break


if __name__ == "__main__":
    main()
