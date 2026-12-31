#!/usr/bin/env python3
"""Run balanced-39 with one frozen profile29 v4.2 backward-exact protocol."""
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

EXPECTED_BINARY_SHA256 = "5156b94d61e2eba242a088a1acdecc0392e1fb3f429accf39a1ea2210605b632"
EXPECTED_COST_MODEL = "v4_2_abcd_direct_log_mixed_suffix_interval_cached"
FIELDS = [
    "selection_index", "matrix", "oracle_nb", "group", "status", "returncode",
    "elapsed_s", "algorithm", "cost_model", "p", "max_num", "base_blocks",
    "selected_blocks", "candidates", "build_ms", "search_ms", "predicted_ms",
    "numerical_ms", "pipeline_ms", "symbolic_total_ms",
    "partition_decision_total_ms", "preprocessing_total_ms", "residual",
    "matrix_path", "log_path", "data_origin", "source_record",
]


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--selected", type=Path, default=Path(
        "/output/Partition/artifacts/fixed_nb_oracle_balanced40_h100_v1/selected_balanced40.csv"))
    p.add_argument("--history", type=Path, default=Path(
        "/output/Partition/artifacts/case_study12_profile29_backward_exact_h100_v1/runs.csv"))
    p.add_argument("--output", type=Path, default=Path(
        "/output/Partition/artifacts/balanced39_greedy_backward_cached_exact_profile29_h100_v1"))
    p.add_argument("--exe", type=Path, default=Path(
        "/output/Partition/artifacts/model_deployment_profile29_plain_20260816/"
        "PanguLU_output_matrices.profile29_h100_sm90_cuda12.1"))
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


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def compatible(r):
    return (r.get("status") == "OK"
            and r.get("algorithm") == "greedy_backward_cached"
            and r.get("cost_model") == EXPECTED_COST_MODEL
            and int(r.get("p", 0)) == 2048 and int(r.get("max_num", 0)) == 8
            and r.get("numerical_ms") not in (None, "")
            and r.get("pipeline_ms") not in (None, ""))


def matrix_index(selected_root):
    roots = [
        selected_root,
        Path("/output/Partition/artifacts/case_study16_candidate_download_20260814/matrices"),
        Path("/output/Partition/test/exhaustic"),
        Path("/output/LBLU-main/matrix"),
        Path("/output/PanguLU-main/matrix"),
        Path("/output/Profiliing/matrix"),
    ]
    idx = {}
    for root in roots:
        if root.exists():
            for p in root.rglob("*.mtx"):
                if p.is_file():
                    idx.setdefault(p.stem, p)
    return idx


def main():
    a = arguments()
    if sha256(a.exe) != EXPECTED_BINARY_SHA256:
        raise SystemExit("frozen profile29 binary SHA-256 mismatch")
    a.output.mkdir(parents=True, exist_ok=True)
    logs = a.output / "logs"
    logs.mkdir(exist_ok=True)
    selected = read_csv(a.selected)
    if len(selected) != 39:
        raise SystemExit(f"expected 39 selected matrices, got {len(selected)}")
    history = {r["matrix"]: r for r in read_csv(a.history) if compatible(r)}
    paths = matrix_index(a.selected.parent)
    missing_paths = [r["matrix"] for r in selected if r["matrix"] not in paths]
    if missing_paths:
        raise SystemExit(f"missing matrix files: {missing_paths}")
    summary_path = a.output / "summary.csv"
    completed = {r["matrix"]: r for r in read_csv(summary_path)} if summary_path.exists() else {}
    rows = []
    reused = fresh = resumed = 0
    env = os.environ.copy()
    env.update(PANGULU_PARTITION_MODEL_MODE="exact",
               PANGULU_PARTITION_ALGORITHM="greedy_backward_cached",
               PANGULU_PARTITION_BACKWARD_MODEL="v4_2",
               PANGULU_PARTITION_CPU_THREADS="8",
               PANGULU_PARTITION_VERBOSE="0")
    env.pop("PANGULU_PARTITION_JOINT_SHADOW", None)
    for s in selected:
        matrix = s["matrix"]
        base = {"selection_index": s["selection_index"], "matrix": matrix,
                "oracle_nb": s["oracle_nb"], "group": s.get("group", "")}
        if matrix in completed and compatible(completed[matrix]):
            rows.append(completed[matrix])
            resumed += 1
            print(f"[resume {len(rows)}/39] {matrix}", flush=True)
            continue
        if matrix in history:
            row = dict(history[matrix])
            row.update(base, data_origin="reused_profile29_history",
                       source_record=str(a.history))
            rows.append(row)
            reused += 1
            atomic_csv(summary_path, rows)
            print(f"[reuse {len(rows)}/39] {matrix}", flush=True)
            continue
        mtx = paths[matrix]
        log = logs / f"{matrix}.log"
        print(f"[run {len(rows)+1}/39] {matrix} path={mtx}", flush=True)
        started = time.monotonic()
        try:
            proc = subprocess.run([str(a.exe), "-F", str(mtx)],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors="replace", env=env, timeout=a.timeout)
            text, rc, timed_out = proc.stdout, proc.returncode, False
        except subprocess.TimeoutExpired as e:
            text = e.stdout or ""
            if isinstance(text, bytes):
                text = text.decode(errors="replace")
            text += "\nTIMEOUT\n"
            rc, timed_out = 124, True
        elapsed = time.monotonic() - started
        log.write_text(text)
        parsed = parse_log(text)
        row = dict(base)
        row.update(parsed)
        row.update(returncode=rc, elapsed_s=elapsed, matrix_path=str(mtx),
                   log_path=str(log), data_origin="fresh_profile29_run", source_record="")
        row["status"] = ("TIMEOUT" if timed_out else
                         "OK" if rc == 0 and "numerical_ms" in parsed else "FAILED")
        if row["status"] == "OK" and not compatible(row):
            row["status"] = "CONFIG_MISMATCH"
        rows.append(row)
        fresh += 1
        atomic_csv(summary_path, rows)
        print(f"[{row['status']}] {matrix} numerical_ms={row.get('numerical_ms','')} "
              f"pipeline_ms={row.get('pipeline_ms','')} elapsed_s={elapsed:.3f}", flush=True)
        if row["status"] != "OK":
            raise SystemExit(f"stopped after {row['status']}: {matrix}")
    manifest = {
        "schema": "balanced39_greedy_backward_cached_exact_profile29_h100_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_csv": str(a.selected), "history_csv": str(a.history),
        "rows": len(rows), "reused_profile29_history": reused,
        "fresh_runs": fresh, "resumed_rows": resumed,
        "protocol": {"gpu": "NVIDIA H100 80GB HBM3", "P": 2048,
                     "MAX_NUM": 8, "model": "profile29 v4.2 A+B+C+D direct-log",
                     "model_mode": "exact", "algorithm": "greedy_backward_cached",
                     "backward_model": "v4_2", "benefit_threshold": 0.05,
                     "cpu_threads": 8, "warmup": 0, "repeats": 1,
                     "timeout_seconds": a.timeout},
        "binary": str(a.exe), "binary_sha256": EXPECTED_BINARY_SHA256,
    }
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if len(rows) != 39 or any(not compatible(r) for r in rows):
        raise SystemExit("final result is not 39/39 compatible OK")
    print(f"[complete] rows=39 reused={reused} fresh={fresh} resumed={resumed}", flush=True)


if __name__ == "__main__":
    main()
