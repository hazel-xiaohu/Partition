#!/usr/bin/env python3
"""Strict three-way end-to-end comparison for the frozen 835 cohort on RTX PRO 6000."""

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path


ROOT = Path("/output/Partition")
SOURCE = ROOT / "artifacts/generality835_main_structure_h100_cuda12_1_v1"
OUT = ROOT / "artifacts/generality835_main_structure_pro6000_cuda12_8_v1"
NATIVE = ROOT / "experiments/pro6000_sptrsv_stage16_cuda12_8_v1/build_native/test/PanguLU"
STRUCTURE = ROOT / "experiments/pro6000_sptrsv_stage16_cuda12_8_v1/build_structure/test/PanguLU_output_matrices"
GREEDY = ROOT / "experiments/pro6000_sptrsv_stage16_cuda12_8_v1/build_dynamic/test/PanguLU_output_matrices"
METHODS = [
    ("main_native", NATIVE, {}),
    ("structure_aware", STRUCTURE, {}),
    ("greedy_backward_cached", GREEDY, {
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
    }),
]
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
    "run_index", "matrix", "group", "nrows", "nnz", "method", "status",
    "returncode", "timed_out", "process_wall_s", "pipeline_ms", "symbolic_ms",
    "preprocess_ms", "numerical_ms", "partition_decision_ms", "residual",
    "matrix_path", "matrix_size_bytes", "binary", "binary_sha256", "gpu_index",
    "log_path", "finished_at_utc",
]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parsed(regex, text, scale=1.0):
    match = regex.search(text)
    if not match:
        return ""
    try:
        return float(match.group(1)) * scale
    except ValueError:
        return ""


def atomic_csv(path, rows, fields):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def build_matrix_index(cohort):
    # Prefer the exact paths used in the frozen H100 three-way run.
    h100_rows = list(csv.DictReader((SOURCE / "run_status.csv").open()))
    index = {}
    for row in h100_rows:
        path = Path(row["matrix_path"])
        if path.is_file():
            index.setdefault(row["matrix"], path)
    # Deterministic fallbacks for files whose former main-tree copies were cleaned.
    roots = [Path("/output/PanguLU-main/matrix"), SOURCE / "matrix_cache"]
    for root in roots:
        if root.exists():
            for path in sorted(root.rglob("*.mtx")):
                index.setdefault(path.stem, path)
    missing = [row["matrix"] for row in cohort if row["matrix"] not in index]
    if missing:
        raise RuntimeError(f"missing {len(missing)} cohort matrices: {missing}")
    return index


def run_one(item, method, binary, matrix, log, extra_env, gpu):
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=str(gpu),
        LD_LIBRARY_PATH=":".join([
            "/output/toolchains/cuda-12.8/lib64",
            "/output/toolchains/cuda-12.8/targets/x86_64-linux/lib",
            "/openbayes/home/mpich-install/lib",
            "/usr/local/nvidia/lib",
            "/usr/local/nvidia/lib64",
        ]),
    )
    env.update(extra_env)
    started = time.monotonic()
    timed_out = False
    try:
        process = subprocess.run(
            [str(binary), "-F", str(matrix)], env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace", timeout=1800,
        )
        text = process.stdout
        returncode = process.returncode
    except subprocess.TimeoutExpired as exc:
        text = exc.stdout or ""
        if isinstance(text, bytes):
            text = text.decode(errors="replace")
        returncode = 124
        timed_out = True
    wall = time.monotonic() - started
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(text)
    pipeline = parsed(RX["pipeline_ms"], text)
    numerical = parsed(RX["numerical_s"], text, 1000.0)
    residuals = RX["residual"].findall(text)
    status = (
        "OK" if returncode == 0 and pipeline != "" and numerical != ""
        else ("TIMEOUT" if timed_out else "FAILED")
    )
    return {
        "run_index": item["run_index"], "matrix": item["matrix"],
        "group": item["group"], "nrows": item["nrows"], "nnz": item["nnz"],
        "method": method, "status": status, "returncode": returncode,
        "timed_out": int(timed_out), "process_wall_s": wall,
        "pipeline_ms": pipeline, "symbolic_ms": parsed(RX["symbolic_ms"], text),
        "preprocess_ms": parsed(RX["preprocess_s"], text, 1000.0),
        "numerical_ms": numerical,
        "partition_decision_ms": parsed(RX["decision_ms"], text),
        "residual": residuals[0] if residuals else "",
        "matrix_path": str(matrix), "matrix_size_bytes": matrix.stat().st_size,
        "binary": str(binary), "binary_sha256": sha256(binary), "gpu_index": gpu,
        "log_path": str(log),
        "finished_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--max-matrices", type=int, default=0,
                        help="0 means the complete cohort; useful for a resumable smoke run")
    args = parser.parse_args()
    for _, binary, _ in METHODS:
        if not binary.is_file():
            raise FileNotFoundError(binary)
    cohort = list(csv.DictReader((SOURCE / "cohort835.csv").open()))
    if len(cohort) != 835:
        raise RuntimeError(f"expected frozen cohort of 835, got {len(cohort)}")
    index = build_matrix_index(cohort)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    manifest = [{"run_index": row["run_index"], "matrix": row["matrix"],
                 "matrix_path": str(index[row["matrix"]]),
                 "matrix_size_bytes": index[row["matrix"]].stat().st_size}
                for row in cohort]
    atomic_csv(OUT / "matrix_manifest.csv", manifest, list(manifest[0]))
    config = {
        "schema": "generality835_main_structure_pro6000_cuda12_8_v1",
        "cohort_source": str(SOURCE / "cohort835.csv"), "cohort_size": len(cohort),
        "platform": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "cuda": "12.8", "gpu_arch": "sm_120", "physical_gpu_index": args.gpu,
        "end_to_end_metric": "wall_clock pipeline_total_ms", "repeats": 1,
        "timeout_seconds": 1800, "concurrency": 1, "warmups": 0,
        "method_order": "forward on even cohort ordinal, reverse on odd ordinal",
        "binaries": {method: {"path": str(binary), "sha256": sha256(binary)}
                     for method, binary, _ in METHODS},
        "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (OUT / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    status_path = OUT / "run_status.csv"
    rows = list(csv.DictReader(status_path.open())) if status_path.exists() else []
    done = {(row["matrix"], row["method"]) for row in rows if row["status"] == "OK"}
    selected = cohort[:args.max_matrices] if args.max_matrices else cohort
    target = len(cohort) * len(METHODS)
    for ordinal, item in enumerate(selected):
        methods = METHODS if ordinal % 2 == 0 else list(reversed(METHODS))
        for method, binary, extra_env in methods:
            key = (item["matrix"], method)
            if key in done:
                continue
            print(f"[{len(done)+1}/{target}] {item['matrix']} {method}", flush=True)
            log = OUT / "logs" / item["matrix"] / f"{method}.log"
            row = run_one(item, method, binary, index[item["matrix"]], log,
                          extra_env, args.gpu)
            rows.append(row)
            atomic_csv(status_path, rows, FIELDS)
            if row["status"] == "OK":
                done.add(key)
            print(row["status"], f"pipeline_ms={row['pipeline_ms']}",
                  f"numerical_ms={row['numerical_ms']}",
                  f"wall_s={row['process_wall_s']:.3f}", flush=True)
    print(f"QUEUE_EXIT successful={len(done)}/{target}", flush=True)


if __name__ == "__main__":
    main()
