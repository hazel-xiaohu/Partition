#!/usr/bin/env python3
"""Interleaved confirmation of two historical 'never amortizable' cases."""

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

ROOT = Path("/output/Partition")
OUT = ROOT / os.getenv(
    "AMORTIZATION_CONFIRM_OUT",
    "artifacts/amortization_confirm_ml_laplace_mip1_h100_v1",
)
BINARIES = {
    "greedy_backward_cached": ROOT / "experiments/h100_sptrsv_stage16_cuda12_1_v1/build_dynamic/test/PanguLU_output_matrices",
    "structure_aware": ROOT / "experiments/h100_sptrsv_stage16_cuda12_1_v1/build_structure/test/PanguLU_output_matrices",
}
MATRICES = {
    "ML_Laplace": Path("/output/PanguLU-main/matrix/225/225/ML_Laplace.mtx"),
    "case39": Path("/output/PanguLU-main/matrix/matrix_10e5/matrix/case39.mtx"),
    "gupta3": Path("/output/PanguLU-main/matrix/matrix_10e5/matrix/gupta3.mtx"),
    "mip1": Path("/output/PanguLU-main/matrix/matrix_10e5/matrix/mip1.mtx"),
}
GREEDY_ENV = {
    "PANGULU_PARTITION_MODEL_MODE": "exact",
    "PANGULU_PARTITION_ALGORITHM": "greedy_backward_cached",
    "PANGULU_PARTITION_BACKWARD_MODEL": "v4_2",
    "PANGULU_PARTITION_CPU_THREADS": "8",
    "PANGULU_PARTITION_VERBOSE": "0",
    "PANGULU_PARTITION_V42_FAST_FEATURES": "1",
    "PANGULU_PARTITION_V42_BATCH": "1",
    "PANGULU_PARTITION_SORTED_PANEL_FAST": "1",
    "PANGULU_PARTITION_V42_PANEL_BATCH": "0",
    "PANGULU_PARTITION_SYMMETRY_REUSE": "1",
    "PANGULU_PARTITION_SORTED_PANEL_CURSOR": "1",
    "PANGULU_PARTITION_SUFFIX_STATE_REUSE": "1",
}
REPEATS = 5
FP = r"([+\-]?[0-9]+(?:\.[0-9]+)?(?:[eE][+\-]?[0-9]+)?)"
RX = {
    "pipeline_ms": re.compile(r"wall_clock pipeline_total_ms=" + FP),
    "symbolic_ms": re.compile(r"wall_clock symbolic_total_ms=" + FP),
    "preprocess_s": re.compile(r"the preprocess time is\s+" + FP + r"\s+s"),
    "numerical_s": re.compile(r"the numerical time is\s+" + FP + r"\s+s"),
    "decision_ms": re.compile(r"wall_clock partition_decision_total_ms=" + FP),
    "residual": re.compile(r"error is\s+(\S+)", re.I),
}
FIELDS = [
    "matrix", "repeat", "order", "method", "status", "returncode", "process_wall_s",
    "pipeline_ms", "symbolic_ms", "preprocess_ms", "numerical_ms", "decision_ms",
    "residual", "residual_valid", "gpu", "log",
]


def parsed(regex, text, scale=1.0):
    match = regex.search(text)
    return float(match.group(1)) * scale if match else ""


def run_one(name, method, repeat, order, gpu, warmup=False):
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=str(gpu),
        LD_LIBRARY_PATH=":".join([
            "/usr/local/cuda-12.1/lib64",
            "/usr/local/cuda-12.1/targets/x86_64-linux/lib",
            "/openbayes/home/mpich-install/lib",
            "/usr/local/nvidia/lib",
            "/usr/local/nvidia/lib64",
        ]),
    )
    if method == "greedy_backward_cached":
        env.update(GREEDY_ENV)
    label = "warmup" if warmup else f"repeat_{repeat:02d}_order_{order}"
    log = OUT / name / "logs" / f"{label}_{method}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    process = subprocess.run(
        [str(BINARIES[method]), "-F", str(MATRICES[name])], env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        errors="replace", timeout=1800,
    )
    wall = time.monotonic() - started
    log.write_text(process.stdout)
    residual_match = RX["residual"].search(process.stdout)
    residual_token = residual_match.group(1) if residual_match else ""
    try:
        residual_value = float(residual_token)
        residual_valid = math.isfinite(residual_value) and abs(residual_value) < 1e-8
    except ValueError:
        residual_valid = False
    pipeline = parsed(RX["pipeline_ms"], process.stdout)
    numerical = parsed(RX["numerical_s"], process.stdout, 1000.0)
    status = "OK" if process.returncode == 0 and pipeline != "" and numerical != "" else "FAILED"
    return {
        "matrix": name, "repeat": repeat, "order": order, "method": method,
        "status": status, "returncode": process.returncode, "process_wall_s": wall,
        "pipeline_ms": pipeline, "symbolic_ms": parsed(RX["symbolic_ms"], process.stdout),
        "preprocess_ms": parsed(RX["preprocess_s"], process.stdout, 1000.0),
        "numerical_ms": numerical, "decision_ms": parsed(RX["decision_ms"], process.stdout),
        "residual": residual_token, "residual_valid": int(residual_valid),
        "gpu": gpu, "log": str(log),
    }


def write_rows(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def summarize(name, rows):
    result = {"matrix": name, "repeats_requested": REPEATS}
    method_rows = {}
    for method in BINARIES:
        subset = [row for row in rows if row["method"] == method and row["status"] == "OK"]
        valid = [row for row in subset if str(row["residual_valid"]) == "1"]
        method_rows[method] = valid
        prefix = method + "_"
        result[prefix + "timed_runs"] = len(subset)
        result[prefix + "valid_runs"] = len(valid)
        result[prefix + "all_residuals_valid"] = int(len(valid) == REPEATS)
        for metric in ("pipeline_ms", "numerical_ms", "preprocess_ms"):
            values = [float(row[metric]) for row in valid if row[metric] != ""]
            result[prefix + metric.replace("_ms", "_median_ms")] = statistics.median(values) if values else ""
    greedy = method_rows["greedy_backward_cached"]
    baseline = method_rows["structure_aware"]
    if len(greedy) == REPEATS and len(baseline) == REPEATS:
        gp = float(result["greedy_backward_cached_pipeline_median_ms"])
        gn = float(result["greedy_backward_cached_numerical_median_ms"])
        bp = float(result["structure_aware_pipeline_median_ms"])
        bn = float(result["structure_aware_numerical_median_ms"])
        if gp <= bp:
            result.update(classification="already_best", extra_repeats_to_break_even=0)
        elif gn >= bn:
            result.update(classification="not_amortizable", extra_repeats_to_break_even="never")
        else:
            result.update(
                classification="amortizable",
                extra_repeats_to_break_even=math.ceil((gp - bp) / (bn - gn) - 1e-12),
            )
    else:
        result.update(classification="numerically_invalid", extra_repeats_to_break_even="NA")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("matrix", choices=sorted(MATRICES))
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    name = args.matrix
    for path in [MATRICES[name], *BINARIES.values()]:
        if not path.is_file():
            raise FileNotFoundError(path)
    OUT.mkdir(parents=True, exist_ok=True)
    runs_path = OUT / name / "runs.csv"
    rows = list(csv.DictReader(runs_path.open())) if runs_path.exists() else []
    done = {(int(row["repeat"]), row["method"]) for row in rows if row["status"] == "OK"}
    if not (OUT / name / "warmup.done").exists():
        for order, method in enumerate(BINARIES):
            print(name, "warmup", method, flush=True)
            warmup = run_one(name, method, -1, order, args.gpu, warmup=True)
            if warmup["status"] != "OK":
                raise RuntimeError(warmup)
        (OUT / name / "warmup.done").write_text("OK\n")
    methods = list(BINARIES)
    for repeat in range(REPEATS):
        order = methods if repeat % 2 == 0 else list(reversed(methods))
        for position, method in enumerate(order):
            if (repeat, method) in done:
                continue
            print(name, f"repeat={repeat + 1}/{REPEATS}", method, flush=True)
            row = run_one(name, method, repeat, position, args.gpu)
            rows.append(row)
            write_rows(runs_path, rows)
            print(row["status"], "numerical_ms=", row["numerical_ms"],
                  "residual=", row["residual"], flush=True)
    summary = summarize(name, rows)
    (OUT / name / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
