#!/usr/bin/env python3
"""Collect strict boundary-level keep/merge labels for greedy partitioning.

Protocol:
1. Run the selected greedy algorithm once with its audit CSV enabled.
2. For each audited boundary, run two real GPU numerical factorizations:
   one with that boundary forced to keep, and one with it forced to merge.
3. Compare predicted keep/merge costs from the audit with measured complete-run
   numerical/pipeline times under the forced decision.

The forced measurement is a real executable partition, not a local synthetic
kernel sum.  All other boundaries are still decided by the same algorithm.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import statistics
import subprocess
import time
from pathlib import Path

import pandas as pd

FLOAT = r"([+\-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-]?\d+)?)"
PAT = {
    "symbolic_ms": re.compile(r"wall_clock symbolic_total_ms=" + FLOAT),
    "partition_decision_ms": re.compile(r"wall_clock partition_decision_total_ms=" + FLOAT),
    "pipeline_ms": re.compile(r"wall_clock pipeline_total_ms=" + FLOAT),
    "preprocess_s": re.compile(r"the preprocess time is " + FLOAT + r" s"),
    "numerical_s": re.compile(r"the numerical time is " + FLOAT + r" s"),
    "residual": re.compile(r"error is\s+" + FLOAT),
    "partition": re.compile(r"partition greedy v1: algorithm=(\S+) cost_model=(\S+) P=(\d+) max_num=(\d+) base_blocks=(\d+) selected_blocks=(\d+) candidates=(\d+) build=" + FLOAT + r" ms search=" + FLOAT + r" ms predicted=" + FLOAT + r" ms"),
}


def parse_float(text: str, key: str):
    m = PAT[key].search(text)
    if not m:
        return None
    try:
        return float(m.group(1))
    except Exception:
        return None


def parse_run(text: str, rc: int, elapsed: float | None, log: Path) -> dict:
    row = {"returncode": rc, "process_wall_s": elapsed, "log": str(log)}
    for k in ("symbolic_ms", "partition_decision_ms", "pipeline_ms", "preprocess_s", "numerical_s", "residual"):
        row[k] = parse_float(text, k)
    m = PAT["partition"].search(text)
    if m:
        row.update({
            "algorithm": m.group(1), "cost_model": m.group(2), "p": int(m.group(3)),
            "max_num": int(m.group(4)), "base_blocks": int(m.group(5)),
            "selected_blocks": int(m.group(6)), "candidates": int(m.group(7)),
            "build_ms": float(m.group(8)), "search_ms": float(m.group(9)),
            "predicted_ms": float(m.group(10)),
        })
    if rc == 0 and any(x in text for x in ("cuda malloc error", "Segmentation fault", "restore the matrix error")):
        row["returncode"] = 125
    return row


def run_cmd(cmd: list[str], env: dict, log: Path, timeout: float, resume: bool) -> dict:
    if resume and log.exists():
        text = log.read_text(errors="replace")
        return parse_run(text, 0, None, log)
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    try:
        z = subprocess.run(cmd, env=env, text=True, encoding="utf-8", errors="replace",
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
        text = z.stdout
        rc = z.returncode
    except subprocess.TimeoutExpired as e:
        text = e.stdout or ""
        if isinstance(text, bytes):
            text = text.decode(errors="replace")
        rc = 124
    elapsed = time.monotonic() - t0
    log.write_text(text)
    return parse_run(text, rc, elapsed, log)


def median_or_none(xs):
    vals = [float(x) for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return statistics.median(vals) if vals else None


def action_from_delta(delta: float) -> str:
    return "merge" if delta < 0 else "keep"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", required=True, help="Matrix .mtx path")
    ap.add_argument("--binary", default="/openbayes/home/Partition/test/PanguLU_output_matrices")
    ap.add_argument("--output", required=True)
    ap.add_argument("--algorithm", choices=["greedy_backward", "greedy_forward_exact"], default="greedy_backward")
    ap.add_argument("--threshold", type=float, default=0.05, help="Decision threshold used by partition, default 5%%")
    ap.add_argument("--max-boundaries", type=int, default=0, help="0 means all audited boundaries")
    ap.add_argument("--boundary-stride", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--cpu-threads", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    matrix = Path(args.matrix)
    cmd = [args.binary, str(matrix)]

    audit = out / "normal_audit.csv"
    env = os.environ.copy()
    env["PANGULU_PARTITION_ALGORITHM"] = args.algorithm
    if args.cpu_threads > 0:
        env["PANGULU_PARTITION_CPU_THREADS"] = str(args.cpu_threads)
    if args.algorithm == "greedy_backward":
        env["PANGULU_PARTITION_BACKWARD_AUDIT"] = str(audit)
    else:
        env["PANGULU_PARTITION_FORWARD_EXACT_AUDIT"] = str(audit)

    print(f"[normal] {matrix.name} algorithm={args.algorithm}", flush=True)
    normal = run_cmd(cmd, env, out / "logs" / "normal.log", args.timeout, args.resume)
    normal["matrix"] = matrix.stem
    normal["mode"] = "normal"

    if not audit.exists():
        raise SystemExit(f"audit CSV not produced: {audit}")
    aud = pd.read_csv(audit)
    if args.algorithm == "greedy_backward":
        aud["boundary_block"] = aud["base_block"].astype(int)
        aud["pred_keep_ms"] = pd.to_numeric(aud["split_affected_ms"], errors="coerce")
        aud["pred_merge_ms"] = pd.to_numeric(aud["merged_layer_ms"], errors="coerce")
    else:
        aud["boundary_block"] = aud["begin"].astype(int)
        aud["pred_keep_ms"] = pd.to_numeric(aud["split_affected_ms"], errors="coerce")
        aud["pred_merge_ms"] = pd.to_numeric(aud["merged_layer_ms"], errors="coerce")
    aud["model_action"] = aud["action"].astype(str)
    aud = aud.iloc[::max(1, args.boundary_stride)].copy()
    if args.max_boundaries and len(aud) > args.max_boundaries:
        # Deterministic spread across the full boundary list.
        idx = sorted(set(round(i * (len(aud) - 1) / (args.max_boundaries - 1)) for i in range(args.max_boundaries))) if args.max_boundaries > 1 else [len(aud)//2]
        aud = aud.iloc[idx].copy()

    rows = []
    forced_runs = []
    for pos, r in enumerate(aud.to_dict("records"), 1):
        b = int(r["boundary_block"])
        measured = {}
        for action in ("keep", "merge"):
            vals = {"numerical_ms": [], "pipeline_ms": [], "symbolic_ms": [], "partition_decision_ms": []}
            rcs = []
            logs = []
            for rep in range(1, args.repeats + 1):
                fenv = os.environ.copy()
                fenv["PANGULU_PARTITION_ALGORITHM"] = args.algorithm
                fenv["PANGULU_PARTITION_GREEDY_FORCE_BLOCK"] = str(b)
                fenv["PANGULU_PARTITION_GREEDY_FORCE_ACTION"] = action
                if args.cpu_threads > 0:
                    fenv["PANGULU_PARTITION_CPU_THREADS"] = str(args.cpu_threads)
                force_audit = out / "audits" / f"boundary_{b:06d}_{action}_r{rep:03d}.csv"
                if args.algorithm == "greedy_backward":
                    fenv["PANGULU_PARTITION_BACKWARD_AUDIT"] = str(force_audit)
                else:
                    fenv["PANGULU_PARTITION_FORWARD_EXACT_AUDIT"] = str(force_audit)
                log = out / "logs" / f"boundary_{b:06d}_{action}_r{rep:03d}.log"
                print(f"[{pos}/{len(aud)}] boundary={b} force={action} repeat={rep}", flush=True)
                rr = run_cmd(cmd, fenv, log, args.timeout, args.resume)
                rr.update({"boundary_block": b, "forced_action": action, "repeat": rep})
                forced_runs.append(rr)
                rcs.append(rr.get("returncode"))
                logs.append(str(log))
                if rr.get("numerical_s") is not None:
                    vals["numerical_ms"].append(float(rr["numerical_s"]) * 1000.0)
                for key in ("pipeline_ms", "symbolic_ms", "partition_decision_ms"):
                    if rr.get(key) is not None:
                        vals[key].append(float(rr[key]))
            measured[action] = {
                "returncode_ok": int(any(x == 0 for x in rcs)),
                "numerical_ms": median_or_none(vals["numerical_ms"]),
                "pipeline_ms": median_or_none(vals["pipeline_ms"]),
                "symbolic_ms": median_or_none(vals["symbolic_ms"]),
                "partition_decision_ms": median_or_none(vals["partition_decision_ms"]),
                "logs": ";".join(logs),
            }
        pred_delta = float(r["pred_merge_ms"]) - float(r["pred_keep_ms"])
        pred_benefit_ratio = (float(r["pred_keep_ms"]) - float(r["pred_merge_ms"])) / float(r["pred_keep_ms"]) if float(r["pred_keep_ms"]) > 0 else math.nan
        pred_sign_action = action_from_delta(pred_delta)
        pred_threshold_action = "merge" if pred_benefit_ratio >= args.threshold else "keep"
        ak = measured["keep"]["numerical_ms"]
        am = measured["merge"]["numerical_ms"]
        actual_delta = None if ak is None or am is None else am - ak
        actual_sign_action = None if actual_delta is None else action_from_delta(actual_delta)
        actual_benefit_ratio = None if ak in (None, 0) or am is None else (ak - am) / ak
        actual_threshold_action = None if actual_benefit_ratio is None else ("merge" if actual_benefit_ratio >= args.threshold else "keep")
        model_actual = measured[pred_threshold_action]["numerical_ms"] if pred_threshold_action in measured else None
        oracle_actual = None if ak is None or am is None else min(ak, am)
        regret = None if model_actual is None or oracle_actual in (None, 0) else (model_actual - oracle_actual) / oracle_actual * 100.0
        outrow = dict(r)
        outrow.update({
            "pred_sign_action": pred_sign_action,
            "pred_threshold_action": pred_threshold_action,
            "pred_delta_ms": pred_delta,
            "pred_benefit_ratio": pred_benefit_ratio,
            "actual_keep_numerical_ms": ak,
            "actual_merge_numerical_ms": am,
            "actual_keep_pipeline_ms": measured["keep"]["pipeline_ms"],
            "actual_merge_pipeline_ms": measured["merge"]["pipeline_ms"],
            "actual_delta_ms": actual_delta,
            "actual_benefit_ratio": actual_benefit_ratio,
            "actual_sign_action": actual_sign_action,
            "actual_threshold_action": actual_threshold_action,
            "sign_correct": int(pred_sign_action == actual_sign_action) if actual_sign_action else None,
            "threshold_correct": int(pred_threshold_action == actual_threshold_action) if actual_threshold_action else None,
            "model_action_correct": int(str(r["model_action"]) == actual_threshold_action) if actual_threshold_action else None,
            "boundary_regret_percent": regret,
            "keep_logs": measured["keep"]["logs"],
            "merge_logs": measured["merge"]["logs"],
        })
        rows.append(outrow)
        pd.DataFrame(rows).to_csv(out / "boundary_keep_merge_labels.csv", index=False)
        pd.DataFrame(forced_runs).to_csv(out / "forced_runs.csv", index=False)

    labels = pd.DataFrame(rows)
    ok = labels.dropna(subset=["actual_keep_numerical_ms", "actual_merge_numerical_ms"])
    summary = {
        "schema": "strict_boundary_keep_merge_v1",
        "matrix": matrix.stem,
        "matrix_path": str(matrix),
        "algorithm": args.algorithm,
        "threshold": args.threshold,
        "normal_run": normal,
        "audited_boundaries": int(len(aud)),
        "measured_boundaries": int(len(ok)),
    }
    if len(ok):
        weights = (ok["actual_merge_numerical_ms"] - ok["actual_keep_numerical_ms"]).abs()
        summary.update({
            "sign_accuracy": float(ok["sign_correct"].mean()),
            "threshold_accuracy": float(ok["threshold_correct"].mean()),
            "model_action_accuracy": float(ok["model_action_correct"].mean()),
            "weighted_sign_accuracy": float((ok["sign_correct"] * weights).sum() / weights.sum()) if float(weights.sum()) > 0 else None,
            "weighted_threshold_accuracy": float((ok["threshold_correct"] * weights).sum() / weights.sum()) if float(weights.sum()) > 0 else None,
            "mean_boundary_regret_percent": float(ok["boundary_regret_percent"].mean()),
            "median_boundary_regret_percent": float(ok["boundary_regret_percent"].median()),
            "p95_boundary_regret_percent": float(ok["boundary_regret_percent"].quantile(0.95)),
            "mean_actual_benefit_ratio_percent": float(ok["actual_benefit_ratio"].mean() * 100.0),
            "merge_win_rate": float((ok["actual_merge_numerical_ms"] < ok["actual_keep_numerical_ms"]).mean()),
        })
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
