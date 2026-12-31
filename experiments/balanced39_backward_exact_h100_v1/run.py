#!/usr/bin/env python3
"""Build the balanced-39 greedy_backward exact result, reusing compatible history."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "script"))
from run_generality856_greedy_backward_exact import parse_log  # noqa: E402

FIELDS = [
    "selection_index", "matrix", "oracle_nb", "group", "status", "returncode",
    "elapsed_s", "algorithm", "cost_model", "p", "max_num", "base_blocks",
    "selected_blocks", "candidates", "build_ms", "search_ms", "predicted_ms",
    "numerical_ms", "pipeline_ms", "symbolic_total_ms",
    "partition_decision_total_ms", "preprocessing_total_ms", "residual",
    "matrix_path", "log_path", "data_origin", "source_record",
]


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--selected", type=Path, default=Path(
        "/output/Partition/artifacts/fixed_nb_oracle_balanced40_h100_v1/selected_balanced40.csv"))
    p.add_argument("--history", type=Path, default=Path(
        "/output/Partition/artifacts/generality856_greedy_backward_exact_abcd_h100_20260812/run_status.csv"))
    p.add_argument("--output", type=Path, default=Path(
        "/output/Partition/artifacts/balanced39_greedy_backward_exact_h100_v1"))
    p.add_argument("--exe", type=Path, default=REPO / "test/PanguLU_output_matrices")
    p.add_argument("--timeout", type=int, default=1800)
    return p.parse_args()


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def atomic_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def compatible(r):
    return (r.get("status") == "OK" and r.get("algorithm") == "greedy_backward"
            and r.get("cost_model") == "v4_2_direct_log_mixed_suffix"
            and int(r.get("p", 0)) == 2048 and int(r.get("max_num", 0)) == 8
            and r.get("numerical_ms") not in (None, "")
            and r.get("pipeline_ms") not in (None, ""))


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def matrix_path(matrix, selected_root):
    for p in selected_root.rglob(f"{matrix}.mtx"):
        if p.is_file():
            return p
    special = {"ss1": Path("/output/Profiliing/matrix/MM/VLSI/ss1/ss1.mtx")}
    p = special.get(matrix)
    if p and p.is_file():
        return p
    raise FileNotFoundError(matrix)


def main():
    a = args()
    a.output.mkdir(parents=True, exist_ok=True)
    logs = a.output / "logs"
    logs.mkdir(exist_ok=True)
    selected = read_csv(a.selected)
    if len(selected) != 39:
        raise SystemExit(f"expected current selected set of 39, got {len(selected)}")
    history = {r["matrix"]: r for r in read_csv(a.history)}
    old = {r["matrix"]: r for r in read_csv(a.output / "summary.csv")} if (a.output / "summary.csv").exists() else {}
    rows = []
    reused = fresh = 0
    env = os.environ.copy()
    env.update(PANGULU_PARTITION_MODEL_MODE="exact",
               PANGULU_PARTITION_ALGORITHM="greedy_backward")
    env.pop("PANGULU_PARTITION_JOINT_SHADOW", None)
    selected_root = a.selected.parent
    for s in selected:
        matrix = s["matrix"]
        base = {"selection_index": s["selection_index"], "matrix": matrix,
                "oracle_nb": s["oracle_nb"], "group": s.get("group", "")}
        if matrix in old and old[matrix].get("status") == "OK":
            rows.append(old[matrix])
            continue
        h = history.get(matrix)
        if h and compatible(h):
            row = dict(base)
            row.update(h)
            row.update(base)
            row["data_origin"] = "reused_history"
            row["source_record"] = str(a.history)
            rows.append(row)
            reused += 1
            print(f"[reuse {len(rows)}/39] {matrix}", flush=True)
            atomic_csv(a.output / "summary.csv", rows)
            continue
        mtx = matrix_path(matrix, selected_root)
        log = logs / f"{matrix}.log"
        print(f"[run {len(rows)+1}/39] {matrix} path={mtx}", flush=True)
        started = time.monotonic()
        try:
            p = subprocess.run([str(a.exe), "-F", str(mtx)], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, errors="replace",
                               env=env, timeout=a.timeout)
            text = p.stdout
            rc = p.returncode
            timed_out = False
        except subprocess.TimeoutExpired as e:
            text = e.stdout or ""
            if isinstance(text, bytes):
                text = text.decode(errors="replace")
            text += "\nTIMEOUT\n"
            rc = 124
            timed_out = True
        elapsed = time.monotonic() - started
        log.write_text(text)
        parsed = parse_log(text)
        row = dict(base)
        row.update(parsed)
        row.update(returncode=rc, elapsed_s=elapsed, matrix_path=str(mtx),
                   log_path=str(log), data_origin="fresh_run", source_record="")
        row["status"] = ("TIMEOUT" if timed_out else
                         "OK" if rc == 0 and "numerical_ms" in parsed else "FAILED")
        if row["status"] == "OK" and not compatible(row):
            raise RuntimeError(f"fresh configuration mismatch for {matrix}: {parsed}")
        rows.append(row)
        fresh += 1
        atomic_csv(a.output / "summary.csv", rows)
        print(f"[{row['status']}] {matrix} numerical_ms={row.get('numerical_ms','')} "
              f"pipeline_ms={row.get('pipeline_ms','')} elapsed_s={elapsed:.3f}", flush=True)
    manifest = {
        "schema": "balanced39_greedy_backward_exact_h100_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_csv": str(a.selected), "history_csv": str(a.history),
        "rows": len(rows), "reused_history": reused, "fresh_runs": fresh,
        "protocol": {"gpu": "NVIDIA H100 80GB HBM3", "P": 2048,
                     "MAX_NUM": 8, "model_mode": "exact",
                     "algorithm": "greedy_backward", "warmup": 0,
                     "repeats": 1, "timeout_seconds": a.timeout},
        "binary": str(a.exe.resolve()), "binary_sha256": sha256(a.exe),
    }
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if len(rows) != 39 or any(r.get("status") != "OK" for r in rows):
        raise SystemExit("result is not 39/39 OK")
    print(f"[complete] rows=39 reused={reused} fresh={fresh}", flush=True)


if __name__ == "__main__":
    main()
