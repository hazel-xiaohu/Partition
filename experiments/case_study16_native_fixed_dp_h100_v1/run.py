#!/usr/bin/env python3
"""Measure Main native, fixed-NB oracle candidates, and model-DP on case-study16."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

EXPECTED = {
    "LF10000", "ted_A", "rajat30", "venkat01", "af_shell9", "a2nnsnsl",
    "smt", "Zd_Jac6_db", "torso1", "windtunnel_evap3d", "uni_chimera_i5",
    "c-73", "Ga3As3H12", "shermanACb", "bundle_adj", "human_gene2",
}
DEFAULT_NBS = (2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384)
NUM = r"[-+]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|nan|inf)"
PATTERNS = {
    "symbolic_ms": re.compile(r"wall_clock symbolic_total_ms=(" + NUM + r")", re.I),
    "pipeline_ms": re.compile(r"wall_clock pipeline_total_ms=(" + NUM + r")", re.I),
    "preprocess_s": re.compile(r"the preprocess time is\s+(" + NUM + r")\s+s", re.I),
    "numerical_s": re.compile(r"the numerical time is\s+(" + NUM + r")\s+s", re.I),
    "residual": re.compile(r"error is\s+(" + NUM + r")", re.I),
    "reported_nb": re.compile(r"\bnb=(\d+)"),
    "device": re.compile(r"^Device\s+(.+)$", re.M),
}
PARTITION = re.compile(
    r"partition greedy v1: algorithm=(\S+) cost_model=(\S+) P=(\d+) "
    r"max_num=(\d+) base_blocks=(\d+) selected_blocks=(\d+) "
    r"candidates=(\d+) build=(" + NUM + r") ms search=(" + NUM
    + r") ms predicted=(" + NUM + r") ms", re.I,
)
FAILURES = (
    ("cuda malloc error", "cuda_malloc_error"),
    ("cudaerrormemoryallocation", "cuda_memory_allocation"),
    ("cublas_status_alloc_failed", "cublas_allocation"),
    ("out of memory", "out_of_memory"),
    ("segmentation fault", "segmentation_fault"),
    ("restore the matrix error", "matrix_restore_error"),
)
FIELDS = (
    "matrix", "group", "n", "nnz", "configuration", "fixed_nb", "repeat",
    "status", "returncode", "timed_out", "failure_hint", "process_wall_s",
    "device", "reported_nb", "algorithm", "cost_model", "p", "max_num",
    "base_blocks", "selected_blocks", "candidates", "build_ms", "search_ms",
    "predicted_ms", "symbolic_ms", "preprocess_ms", "numerical_ms",
    "pipeline_ms", "residual", "log_path", "finished_at_utc",
)
SUMMARY_FIELDS = (
    "matrix", "group", "n", "nnz",
    "main_native_nb", "main_native_numerical_ms", "main_native_pipeline_ms",
    "fixed_numerical_oracle_nb", "fixed_numerical_oracle_numerical_ms",
    "fixed_numerical_oracle_pipeline_ms", "fixed_pipeline_oracle_nb",
    "fixed_pipeline_oracle_numerical_ms", "fixed_pipeline_oracle_pipeline_ms",
    "dp_selected_blocks", "dp_predicted_ms", "dp_numerical_ms", "dp_pipeline_ms",
    "fixed_num_oracle_vs_native_numerical_speedup",
    "fixed_num_oracle_vs_native_pipeline_speedup",
    "dp_vs_native_numerical_speedup", "dp_vs_native_pipeline_speedup",
    "dp_numerical_regret_vs_fixed_num_oracle_percent",
    "dp_pipeline_regret_vs_fixed_pipeline_oracle_percent",
)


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


def matrix_dimension(path: Path) -> int:
    with path.open(errors="replace") as handle:
        for line in handle:
            if line.startswith("%") or not line.strip():
                continue
            fields = line.split()
            if len(fields) < 3 or fields[0] != fields[1]:
                raise RuntimeError(f"not square: {path}")
            return int(fields[0])
    raise RuntimeError(f"missing Matrix Market dimensions: {path}")


def load_cases(csv_path: Path, matrix_root: Path):
    with csv_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    names = {row["matrix"] for row in rows}
    if names != EXPECTED:
        raise RuntimeError(f"case set differs: missing={sorted(EXPECTED-names)} extra={sorted(names-EXPECTED)}")
    cases = []
    for row in rows:
        path = (matrix_root / f"{row['matrix']}.mtx").resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        n = matrix_dimension(path)
        if n != int(row["nrows"]):
            raise RuntimeError(f"dimension mismatch for {row['matrix']}: {n} vs {row['nrows']}")
        cases.append({
            "matrix": row["matrix"], "group": row["group"], "n": n,
            "nnz": int(row["nnz"]), "path": path,
        })
    return cases


def clean_env(dp: bool) -> dict[str, str]:
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("PANGULU_PARTITION_"):
            del env[key]
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["OMP_NUM_THREADS"] = "8"
    if dp:
        env.update(
            PANGULU_PARTITION_ALGORITHM="dp",
            PANGULU_PARTITION_CPU_THREADS="8",
            PANGULU_PARTITION_VERBOSE="0",
            PANGULU_PARTITION_DECISION_VERBOSE="0",
        )
    return env


def parse_log(text: str) -> dict[str, object]:
    parsed: dict[str, object] = {}
    for key, pattern in PATTERNS.items():
        match = pattern.search(text)
        if match:
            parsed[key] = match.group(1)
    for source, target in (("numerical_s", "numerical_ms"), ("preprocess_s", "preprocess_ms")):
        if source in parsed:
            parsed[target] = float(parsed.pop(source)) * 1000.0
    match = PARTITION.search(text)
    if match:
        names = (
            "algorithm", "cost_model", "p", "max_num", "base_blocks",
            "selected_blocks", "candidates", "build_ms", "search_ms", "predicted_ms",
        )
        for key, value in zip(names, match.groups()):
            parsed[key] = int(value) if key in {
                "p", "max_num", "base_blocks", "selected_blocks", "candidates"
            } else value
    lowered = text.lower()
    for marker, hint in FAILURES:
        if marker in lowered:
            parsed["failure_hint"] = hint
            break
    return parsed


def median(rows, key):
    values = [float(row[key]) for row in rows if row.get(key) not in ("", None)]
    return statistics.median(values) if values else math.nan


def ratio(old, new):
    return old / new if math.isfinite(old) and math.isfinite(new) and new else math.nan


def regret(value, oracle):
    return (value / oracle - 1.0) * 100.0 if math.isfinite(value) and math.isfinite(oracle) and oracle else math.nan


def aggregate(rows, matrix, configuration):
    selected = [row for row in rows if row["matrix"] == matrix and row["configuration"] == configuration and row["status"] == "OK"]
    if not selected:
        return None
    out = dict(selected[-1])
    for key in ("reported_nb", "selected_blocks", "predicted_ms", "numerical_ms", "pipeline_ms"):
        out[key] = median(selected, key)
    return out


def write_summary(path: Path, report: Path, cases, rows, nbs) -> None:
    summary = []
    for case in cases:
        name = case["matrix"]
        native = aggregate(rows, name, "main_native")
        dp = aggregate(rows, name, "partition_dp")
        fixed = [aggregate(rows, name, f"main_fixed_{nb}") for nb in nbs if nb <= case["n"]]
        fixed = [row for row in fixed if row is not None]
        out = {field: "" for field in SUMMARY_FIELDS}
        out.update(matrix=name, group=case["group"], n=case["n"], nnz=case["nnz"])
        if native:
            out.update(
                main_native_nb=int(native["reported_nb"]),
                main_native_numerical_ms=native["numerical_ms"],
                main_native_pipeline_ms=native["pipeline_ms"],
            )
        num_best = min(fixed, key=lambda row: row["numerical_ms"]) if fixed else None
        pipe_best = min(fixed, key=lambda row: row["pipeline_ms"]) if fixed else None
        if num_best:
            out.update(
                fixed_numerical_oracle_nb=int(num_best["fixed_nb"]),
                fixed_numerical_oracle_numerical_ms=num_best["numerical_ms"],
                fixed_numerical_oracle_pipeline_ms=num_best["pipeline_ms"],
            )
        if pipe_best:
            out.update(
                fixed_pipeline_oracle_nb=int(pipe_best["fixed_nb"]),
                fixed_pipeline_oracle_numerical_ms=pipe_best["numerical_ms"],
                fixed_pipeline_oracle_pipeline_ms=pipe_best["pipeline_ms"],
            )
        if dp:
            out.update(
                dp_selected_blocks=int(dp["selected_blocks"]),
                dp_predicted_ms=dp["predicted_ms"],
                dp_numerical_ms=dp["numerical_ms"],
                dp_pipeline_ms=dp["pipeline_ms"],
            )
        if native and num_best:
            out["fixed_num_oracle_vs_native_numerical_speedup"] = ratio(native["numerical_ms"], num_best["numerical_ms"])
            out["fixed_num_oracle_vs_native_pipeline_speedup"] = ratio(native["pipeline_ms"], num_best["pipeline_ms"])
        if native and dp:
            out["dp_vs_native_numerical_speedup"] = ratio(native["numerical_ms"], dp["numerical_ms"])
            out["dp_vs_native_pipeline_speedup"] = ratio(native["pipeline_ms"], dp["pipeline_ms"])
        if dp and num_best:
            out["dp_numerical_regret_vs_fixed_num_oracle_percent"] = regret(dp["numerical_ms"], num_best["numerical_ms"])
        if dp and pipe_best:
            out["dp_pipeline_regret_vs_fixed_pipeline_oracle_percent"] = regret(dp["pipeline_ms"], pipe_best["pipeline_ms"])
        summary.append(out)
    atomic_csv(path, SUMMARY_FIELDS, summary)

    def fmt(value):
        if value in ("", None):
            return ""
        try:
            value = float(value)
            return "" if not math.isfinite(value) else f"{value:.3f}"
        except (TypeError, ValueError):
            return str(value)

    lines = [
        "# Case-study16: Main native, fixed-NB oracle, and model-DP",
        "",
        "All reported times are milliseconds. Fixed numerical oracle chooses the NB with minimum measured numerical time and reports pipeline time from that same run. The separate pipeline-oracle NB is retained in CSV. DP is the global optimum under the current additive aggregate model, not a GPU exhaustive oracle.",
        "",
        "| Matrix | Native NB | Native numerical | Native pipeline | Fixed oracle NB | Fixed numerical | Pipeline at fixed-num NB | DP blocks | DP numerical | DP pipeline |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['matrix']} | {fmt(row['main_native_nb'])} | {fmt(row['main_native_numerical_ms'])} | "
            f"{fmt(row['main_native_pipeline_ms'])} | {fmt(row['fixed_numerical_oracle_nb'])} | "
            f"{fmt(row['fixed_numerical_oracle_numerical_ms'])} | {fmt(row['fixed_numerical_oracle_pipeline_ms'])} | "
            f"{fmt(row['dp_selected_blocks'])} | {fmt(row['dp_numerical_ms'])} | {fmt(row['dp_pipeline_ms'])} |"
        )
    report.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-csv", default="/output/Partition/artifacts/generality856_greedy_backward_exact_abcd_h100_20260812/case_study16_selection_20260814/recommended_case_study16.csv")
    parser.add_argument("--matrix-root", default="/output/Partition/artifacts/case_study16_candidate_download_20260814/matrices")
    parser.add_argument("--main-bin", default="/output/PanguLU-main/test/PanguLU")
    parser.add_argument("--partition-bin", default="/output/Partition/test/PanguLU_output_matrices")
    parser.add_argument("--output", default="/output/Partition/artifacts/case_study16_native_fixed_dp_h100_v1")
    parser.add_argument("--nbs", type=int, nargs="+", default=list(DEFAULT_NBS))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    main_bin, partition_bin = Path(args.main_bin).resolve(), Path(args.partition_bin).resolve()
    for binary in (main_bin, partition_bin):
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise RuntimeError(f"invalid binary: {binary}")
    cases = load_cases(Path(args.case_csv), Path(args.matrix_root))
    if args.limit:
        cases = cases[:args.limit]
    nbs = sorted(set(args.nbs))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    runs_path = output / "runs.csv"
    rows = list(csv.DictReader(runs_path.open())) if args.resume and runs_path.is_file() else []
    done = {
        (row["matrix"], row["configuration"], int(row["repeat"]))
        for row in rows if row.get("status") == "OK" or not args.retry_failed
    }
    manifest = {
        "schema": "case_study16_native_fixed_dp_h100_v1",
        "platform": "NVIDIA H100 80GB HBM3", "warmups": 0, "repeats": args.repeats,
        "fixed_nb_candidates": nbs, "fixed_candidate_rule": "NB <= N",
        "dp_definition": "global optimum under current additive aggregate model; P=2048 MAX_NUM=8",
        "main_binary": str(main_bin), "main_binary_sha256": sha256(main_bin),
        "partition_binary": str(partition_bin), "partition_binary_sha256": sha256(partition_bin),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "cases": [{**{k: case[k] for k in ("matrix", "group", "n", "nnz")}, "path": str(case["path"])} for case in cases],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    total = sum(2 + sum(nb <= case["n"] for nb in nbs) for case in cases) * args.repeats
    print(f"cases={len(cases)} expected_runs={total} existing_rows={len(rows)}", flush=True)
    completed_now = 0
    for case_index, case in enumerate(cases):
        for repeat in range(1, args.repeats + 1):
            configs = [
                ("main_native", "", [str(main_bin), "-F", str(case["path"])], False),
                *[(f"main_fixed_{nb}", nb, [str(main_bin), "-F", str(case["path"]), "-O", str(nb)], False)
                  for nb in nbs if nb <= case["n"]],
                ("partition_dp", "", [str(partition_bin), str(case["path"])], True),
            ]
            random.Random(args.seed + repeat + case_index * 1009).shuffle(configs)
            for configuration, fixed_nb, command, is_dp in configs:
                key = (case["matrix"], configuration, repeat)
                if key in done:
                    continue
                log_path = output / "logs" / case["matrix"] / f"{configuration}.repeat_{repeat:03d}.log"
                log_path.parent.mkdir(parents=True, exist_ok=True)
                print(f"[{len(rows)+1}/{total}] {case['matrix']} {configuration} repeat={repeat}", flush=True)
                started = time.monotonic()
                timed_out = False
                try:
                    proc = subprocess.run(
                        command, env=clean_env(is_dp), stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, errors="replace", timeout=args.timeout,
                    )
                    text, returncode = proc.stdout, proc.returncode
                except subprocess.TimeoutExpired as exc:
                    text = exc.stdout or ""
                    if isinstance(text, bytes):
                        text = text.decode(errors="replace")
                    returncode, timed_out = 124, True
                elapsed = time.monotonic() - started
                log_path.write_text(text)
                parsed = parse_log(text)
                status = "TIMEOUT" if timed_out else "FAILED_RETURN" if returncode else "OK"
                if parsed.get("failure_hint"):
                    status = "FAILED_LOG"
                if status == "OK" and any(key not in parsed for key in ("numerical_ms", "pipeline_ms", "reported_nb" if not is_dp else "selected_blocks")):
                    status, parsed["failure_hint"] = "INCOMPLETE", "missing_terminal_metric"
                row = {field: "" for field in FIELDS}
                row.update(
                    matrix=case["matrix"], group=case["group"], n=case["n"], nnz=case["nnz"],
                    configuration=configuration, fixed_nb=fixed_nb, repeat=repeat,
                    status=status, returncode=returncode, timed_out=int(timed_out),
                    process_wall_s=f"{elapsed:.9f}", log_path=str(log_path),
                    finished_at_utc=datetime.now(timezone.utc).isoformat(),
                )
                row.update(parsed)
                rows.append(row)
                atomic_csv(runs_path, FIELDS, rows)
                write_summary(output / "summary.csv", output / "REPORT.md", cases, rows, nbs)
                done.add(key)
                completed_now += 1
                print(
                    f"  {status} numerical_ms={row.get('numerical_ms', '')} "
                    f"pipeline_ms={row.get('pipeline_ms', '')} elapsed_s={elapsed:.2f}",
                    flush=True,
                )
    manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["rows"] = len(rows)
    manifest["ok_rows"] = sum(row.get("status") == "OK" for row in rows)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"complete new_runs={completed_now}", flush=True)


if __name__ == "__main__":
    main()
