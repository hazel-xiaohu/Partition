#!/usr/bin/env python3
"""Extend case-study12 profile29 with optimized greedy_backward using frozen H100 v4.2."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/output/Partition")
BASE_DIR = ROOT / "artifacts/case_study12_profile29_native_fixed_dp_h100_v1"
BASE_RUNNER = ROOT / "experiments/case_study12_profile29_h100_v1/run_native_fixed_dp.py"
CONFIG = "partition_backward_exact_profile29_cached_v4_2"


def load_base_module():
    spec = importlib.util.spec_from_file_location("case_study16_base", BASE_RUNNER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {BASE_RUNNER}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_csv(path: Path, fields, rows) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def clean_env(cpu_threads: int) -> dict[str, str]:
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("PANGULU_PARTITION_"):
            del env[key]
    env.update(
        CUDA_VISIBLE_DEVICES="0",
        OMP_NUM_THREADS=str(cpu_threads),
        PANGULU_PARTITION_ALGORITHM="greedy_backward_cached",
        PANGULU_PARTITION_BACKWARD_MODEL="v4_2",
        PANGULU_PARTITION_MODEL_MODE="exact",
        PANGULU_PARTITION_CPU_THREADS=str(cpu_threads),
        PANGULU_PARTITION_VERBOSE="0",
        PANGULU_PARTITION_DECISION_VERBOSE="0",
    )
    return env


def median(rows, key):
    values = [float(row[key]) for row in rows if row.get(key) not in (None, "")]
    return statistics.median(values) if values else math.nan


def ratio(old, new):
    return old / new if old and new and math.isfinite(old) and math.isfinite(new) else math.nan


def regret(value, oracle):
    return (value / oracle - 1.0) * 100.0 if value and oracle and math.isfinite(value) and math.isfinite(oracle) else math.nan


def write_outputs(output: Path, cases, rows) -> None:
    base_summary = {r["matrix"]: r for r in csv.DictReader((BASE_DIR / "summary.csv").open())}
    fields = [
        "matrix", "group", "n", "nnz",
        "fixed_numerical_oracle_nb", "fixed_numerical_oracle_numerical_ms",
        "fixed_pipeline_oracle_nb", "fixed_pipeline_oracle_pipeline_ms",
        "dp_cost_model", "dp_selected_blocks", "dp_predicted_ms", "dp_numerical_ms", "dp_pipeline_ms",
        "backward_cost_model", "backward_selected_blocks", "backward_predicted_ms",
        "backward_build_ms", "backward_search_ms", "backward_decision_ms",
        "backward_numerical_ms", "backward_pipeline_ms",
        "backward_vs_fixed_num_oracle_speedup", "backward_regret_vs_fixed_num_oracle_percent",
        "backward_vs_dp_numerical_speedup", "backward_vs_dp_pipeline_speedup",
        "backward_pipeline_regret_vs_fixed_pipeline_oracle_percent",
    ]
    summary = []
    for case in cases:
        name = case["matrix"]
        base = base_summary[name]
        good = [r for r in rows if r["matrix"] == name and r["status"] == "OK"]
        out = {key: "" for key in fields}
        out.update(matrix=name, group=case["group"], n=case["n"], nnz=case["nnz"])
        for key in (
            "fixed_numerical_oracle_nb", "fixed_numerical_oracle_numerical_ms",
            "fixed_pipeline_oracle_nb", "fixed_pipeline_oracle_pipeline_ms",
            "dp_selected_blocks", "dp_predicted_ms", "dp_numerical_ms", "dp_pipeline_ms",
        ):
            out[key] = base.get(key, "")
        out["dp_cost_model"] = "aggregate_light_additive"
        if good:
            latest = good[-1]
            out.update(
                backward_cost_model=latest.get("cost_model", ""),
                backward_selected_blocks=median(good, "selected_blocks"),
                backward_predicted_ms=median(good, "predicted_ms"),
                backward_build_ms=median(good, "build_ms"),
                backward_search_ms=median(good, "search_ms"),
                backward_numerical_ms=median(good, "numerical_ms"),
                backward_pipeline_ms=median(good, "pipeline_ms"),
            )
            out["backward_decision_ms"] = out["backward_build_ms"] + out["backward_search_ms"]
            fixed_num = float(base["fixed_numerical_oracle_numerical_ms"])
            fixed_pipe = float(base["fixed_pipeline_oracle_pipeline_ms"])
            dp_num = float(base["dp_numerical_ms"])
            dp_pipe = float(base["dp_pipeline_ms"])
            out["backward_vs_fixed_num_oracle_speedup"] = ratio(fixed_num, out["backward_numerical_ms"])
            out["backward_regret_vs_fixed_num_oracle_percent"] = regret(out["backward_numerical_ms"], fixed_num)
            out["backward_vs_dp_numerical_speedup"] = ratio(dp_num, out["backward_numerical_ms"])
            out["backward_vs_dp_pipeline_speedup"] = ratio(dp_pipe, out["backward_pipeline_ms"])
            out["backward_pipeline_regret_vs_fixed_pipeline_oracle_percent"] = regret(out["backward_pipeline_ms"], fixed_pipe)
        summary.append(out)
    atomic_csv(output / "summary.csv", fields, summary)

    valid = [r for r in summary if r["backward_numerical_ms"] != ""]
    def gmean(key):
        vals = [float(r[key]) for r in valid if float(r[key]) > 0]
        return math.exp(sum(math.log(v) for v in vals) / len(vals)) if vals else math.nan
    aggregate = {
        "matrices_complete": len(valid),
        "backward_wins_vs_fixed_num_oracle": sum(float(r["backward_regret_vs_fixed_num_oracle_percent"]) < 0 for r in valid),
        "backward_geomean_speedup_vs_fixed_num_oracle": gmean("backward_vs_fixed_num_oracle_speedup"),
        "backward_wins_vs_dp_numerical": sum(float(r["backward_vs_dp_numerical_speedup"]) > 1 for r in valid),
        "backward_geomean_speedup_vs_dp_numerical": gmean("backward_vs_dp_numerical_speedup"),
        "backward_wins_vs_dp_pipeline": sum(float(r["backward_vs_dp_pipeline_speedup"]) > 1 for r in valid),
        "backward_geomean_speedup_vs_dp_pipeline": gmean("backward_vs_dp_pipeline_speedup"),
        "median_backward_decision_ms": statistics.median(float(r["backward_decision_ms"]) for r in valid) if valid else math.nan,
    }
    (output / "aggregate.json").write_text(json.dumps(aggregate, indent=2) + "\n")
    lines = [
        "# Case-study12 profile29: optimized greedy_backward v4.2",
        "",
        "`greedy_backward_cached` uses the frozen H100 v4.2 A+B+C+D direct-log XGBoost task model, the true finalized mixed suffix, interval-summary caching, and reusable workspaces. The historical `dp` comparator remains the global optimum only under its additive aggregate-light objective; it is not a v4.2 or GPU oracle.",
        "",
        "| Matrix | Fixed-num oracle | DP numerical | Backward numerical | Backward pipeline | Decision | Regret vs fixed |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        def f(key):
            try: return f"{float(r[key]):.3f}"
            except (TypeError, ValueError): return ""
        lines.append(f"| {r['matrix']} | {f('fixed_numerical_oracle_numerical_ms')} | {f('dp_numerical_ms')} | {f('backward_numerical_ms')} | {f('backward_pipeline_ms')} | {f('backward_decision_ms')} | {f('backward_regret_vs_fixed_num_oracle_percent')}% |")
    lines.extend(["", "```json", json.dumps(aggregate, indent=2), "```", ""])
    (output / "REPORT.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(ROOT / "artifacts/case_study12_profile29_backward_exact_h100_v1"))
    parser.add_argument("--partition-bin", default=str(ROOT / "test/PanguLU_output_matrices"))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--benefit-threshold", type=float, default=0.05,
                        help="threshold compiled into --partition-bin; used for manifest/log validation")
    parser.add_argument("--configuration", default=CONFIG)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if not 0.0 <= args.benefit_threshold < 1.0:
        raise ValueError("--benefit-threshold must be in [0, 1)")
    config = args.configuration

    base = load_base_module()
    old_manifest = json.loads((BASE_DIR / "manifest.json").read_text())
    cases = old_manifest["cases"]
    if args.limit:
        cases = cases[:args.limit]
    binary = Path(args.partition_bin).resolve()
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise RuntimeError(f"invalid binary: {binary}")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    runs_path = output / "runs.csv"
    rows = list(csv.DictReader(runs_path.open())) if args.resume and runs_path.is_file() else []
    done = {(r["matrix"], int(r["repeat"])) for r in rows if r["status"] == "OK"}
    manifest = {
        "schema": "case_study12_profile29_backward_exact_h100_v1",
        "platform": "NVIDIA H100 80GB HBM3", "warmups": 0, "repeats": args.repeats,
        "configuration": config, "algorithm": "greedy_backward_cached",
        "model": "v4_2_abcd_direct_log", "P": 2048, "MAX_NUM": 8,
        "benefit_threshold": args.benefit_threshold, "cpu_threads": args.cpu_threads,
        "binary": str(binary), "binary_sha256": sha256(binary),
        "base_experiment": str(BASE_DIR), "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "cases": cases,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    total = len(cases) * args.repeats
    for case in cases:
        for repeat in range(1, args.repeats + 1):
            if (case["matrix"], repeat) in done:
                continue
            log = output / "logs" / case["matrix"] / f"{config}.repeat_{repeat:03d}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            print(f"[{len(rows)+1}/{total}] {case['matrix']} {config} repeat={repeat}", flush=True)
            started = time.monotonic(); timed_out = False
            try:
                proc = subprocess.run([str(binary), case["path"]], env=clean_env(args.cpu_threads), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", timeout=args.timeout)
                text, rc = proc.stdout, proc.returncode
            except subprocess.TimeoutExpired as exc:
                text = exc.stdout or ""
                if isinstance(text, bytes): text = text.decode(errors="replace")
                rc, timed_out = 124, True
            elapsed = time.monotonic() - started
            log.write_text(text)
            parsed = base.parse_log(text)
            status = "TIMEOUT" if timed_out else "FAILED_RETURN" if rc else "OK"
            if parsed.get("failure_hint"): status = "FAILED_LOG"
            required = ("algorithm", "cost_model", "selected_blocks", "build_ms", "search_ms", "numerical_ms", "pipeline_ms")
            if status == "OK" and any(k not in parsed for k in required):
                status, parsed["failure_hint"] = "INCOMPLETE", "missing_terminal_metric"
            if status == "OK" and (parsed["algorithm"] != "greedy_backward_cached" or "v4_2" not in parsed["cost_model"] or "cached" not in parsed["cost_model"]):
                status, parsed["failure_hint"] = "INVALID_MODE", "binary_did_not_enter_cached_v4_2"
            threshold_token = f"threshold={100.0 * args.benefit_threshold:.3f}%"
            if status == "OK" and threshold_token not in text:
                status, parsed["failure_hint"] = "INVALID_MODE", "binary_threshold_mismatch"
            row = {field: "" for field in base.FIELDS}
            row.update(matrix=case["matrix"], group=case["group"], n=case["n"], nnz=case["nnz"], configuration=config, repeat=repeat, status=status, returncode=rc, timed_out=int(timed_out), process_wall_s=f"{elapsed:.9f}", log_path=str(log), finished_at_utc=datetime.now(timezone.utc).isoformat())
            row.update(parsed); rows.append(row)
            atomic_csv(runs_path, base.FIELDS, rows)
            write_outputs(output, cases, rows)
            print(f"  {status} numerical_ms={row.get('numerical_ms','')} pipeline_ms={row.get('pipeline_ms','')} decision_ms={float(row.get('build_ms') or 0)+float(row.get('search_ms') or 0):.3f}", flush=True)
    manifest.update(finished_at_utc=datetime.now(timezone.utc).isoformat(), rows=len(rows), ok_rows=sum(r["status"] == "OK" for r in rows))
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"complete rows={len(rows)} ok={manifest['ok_rows']}", flush=True)


if __name__ == "__main__":
    main()
