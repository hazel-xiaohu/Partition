#!/usr/bin/env python3
"""Measure model ranks 65--512 from the archived W=512 beam pools on H100.

One process is intended per physical GPU.  Results are resumable and are written
atomically after every candidate.
"""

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
SOURCE = ROOT / "artifacts/large_matrix_greedy_quality_h100_v1"
MATRIX_CACHE = ROOT / "artifacts/generality835_main_structure_h100_cuda12_1_v1/matrix_cache"
OUT = ROOT / "artifacts/beam_w512_tail_h100_v1"
EXE = ROOT / "artifacts/a2nnsnsl_backward_greedy_strict_proof_h100_v1/bin/PanguLU_output_matrices.h100_cuda12_1_sm90_bound_diag"

# Ga3As3H12 dominates the runtime, so it occupies one GPU by itself.  The other
# queue is ordered from short to long so useful partial summaries appear early.
QUEUES = {
    0: ["Ga3As3H12"],
    1: [
        "a0nsdsil", "cz40948", "c-55", "epb3", "thermomech_TC",
        "delaunay_n17", "va2010", "rajat21", "webbase-1M", "tmt_sym", "thermal2",
    ],
}

NUM = re.compile(r"the numerical time is\s+(\S+)\s+s")
PIPE = re.compile(r"wall_clock pipeline_total_ms=(\S+)")
SYM = re.compile(r"wall_clock symbolic_total_ms=(\S+)")
RES = re.compile(r"error is\s+(\S+)")
FIELDS = [
    "matrix", "rank", "groups", "predicted_ms", "ptr", "returncode", "status",
    "numerical_ms", "pipeline_ms", "symbolic_ms", "residual", "elapsed_s",
    "attempt", "gpu_index", "log", "finished_at_utc",
]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def value(regex, text, scale=1.0):
    match = regex.search(text)
    if not match:
        return ""
    try:
        return float(match.group(1)) * scale
    except ValueError:
        return ""


def atomic_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def atomic_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, path)


def run_candidate(matrix, candidate, log, gpu_index, attempt):
    ptr = candidate["ptr"].split(";")
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=str(gpu_index),
        PANGULU_PARTITION_ALGORITHM="no_merge",
        PANGULU_PARTITION_VERBOSE="0",
        PANGULU_PARTITION_CPU_THREADS="8",
        LD_LIBRARY_PATH=":".join([
            "/usr/local/cuda-12.1/lib64",
            "/usr/local/cuda-12.1/targets/x86_64-linux/lib",
            "/openbayes/home/mpich-install/lib",
            "/usr/local/nvidia/lib",
            "/usr/local/nvidia/lib64",
        ]),
    )
    started = time.time()
    try:
        process = subprocess.run(
            [str(EXE), "-F", str(matrix), "-N", str(len(ptr) - 2), "-P", ",".join(ptr)],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace", timeout=1800,
        )
        text = process.stdout
        returncode = process.returncode
    except subprocess.TimeoutExpired as exc:
        text = exc.stdout or ""
        if isinstance(text, bytes):
            text = text.decode(errors="replace")
        returncode = 124
    log.write_text(text)
    numerical_ms = value(NUM, text, 1000.0)
    status = "OK" if returncode == 0 and numerical_ms != "" else ("TIMEOUT" if returncode == 124 else "FAILED")
    return {
        "matrix": candidate["matrix"], "rank": candidate["rank"],
        "groups": candidate["groups"], "predicted_ms": candidate["predicted_ms"],
        "ptr": candidate["ptr"], "returncode": returncode, "status": status,
        "numerical_ms": numerical_ms, "pipeline_ms": value(PIPE, text),
        "symbolic_ms": value(SYM, text), "residual": value(RES, text),
        "elapsed_s": time.time() - started, "attempt": attempt,
        "gpu_index": gpu_index, "log": str(log),
        "finished_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def load_candidates(name):
    source = SOURCE / name / "beam_w512.csv"
    rows = list(csv.DictReader(source.open()))
    ranks = [int(row["rank"]) for row in rows]
    if len(rows) != 512 or ranks != list(range(1, 513)):
        raise RuntimeError(f"{name}: expected exactly ranks 1..512, got {len(rows)} rows")
    return [dict(row, matrix=name) for row in rows if 65 <= int(row["rank"]) <= 512]


def measure_matrix(name, gpu_index):
    matrix = MATRIX_CACHE / f"{name}.mtx"
    if not matrix.is_file():
        raise FileNotFoundError(matrix)
    candidates = load_candidates(name)
    directory = OUT / name
    logs = directory / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    output = directory / "screen_rank65_512.csv"
    existing = list(csv.DictReader(output.open())) if output.exists() else []
    latest = {int(row["rank"]): row for row in existing}
    done = {rank for rank, row in latest.items() if row.get("status") == "OK"}

    config = {
        "matrix": str(matrix), "matrix_sha256": sha256(matrix),
        "beam_pool": str(SOURCE / name / "beam_w512.csv"),
        "beam_pool_sha256": sha256(SOURCE / name / "beam_w512.csv"),
        "binary": str(EXE), "binary_sha256": sha256(EXE),
        "platform": "NVIDIA H100 80GB HBM3", "cuda": "12.1",
        "physical_gpu_index": gpu_index, "metric": "single-run numerical_ms",
        "beam_width": 512, "measured_model_ranks": "65-512",
        "selection": "all archived W=512 candidates at ranks 65-512; no additional model filtering",
        "candidate_count": len(candidates),
    }
    atomic_json(directory / "run_config.json", config)

    if not (directory / "warmup.done").exists():
        warmup = run_candidate(matrix, candidates[0], logs / "warmup_rank065.log", gpu_index, 0)
        if warmup["status"] != "OK":
            raise RuntimeError(f"{name}: warmup failed: {warmup}")
        (directory / "warmup.done").write_text("OK\n")

    for offset, candidate in enumerate(candidates, start=1):
        rank = int(candidate["rank"])
        if rank in done:
            continue
        attempt = int(latest.get(rank, {}).get("attempt") or 0) + 1
        print(f"[{name} {offset}/448] rank={rank} gpu={gpu_index}", flush=True)
        result = run_candidate(
            matrix, candidate, logs / f"rank_{rank:03d}_attempt_{attempt:02d}.log",
            gpu_index, attempt,
        )
        latest[rank] = result
        atomic_csv(output, [latest[key] for key in sorted(latest)])
        if result["status"] == "OK":
            done.add(rank)
        atomic_json(directory / "progress.json", {
            "matrix": name, "completed_ok": len(done), "target": 448,
            "last_rank": rank, "last_status": result["status"],
            "updated_at_utc": result["finished_at_utc"],
        })
        print(f"{result['status']} numerical_ms={result['numerical_ms']} elapsed_s={result['elapsed_s']:.3f}", flush=True)
    print(f"DONE {name} successful={len(done)}/448", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, required=True, choices=sorted(QUEUES))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not EXE.is_file():
        raise FileNotFoundError(EXE)
    for name in QUEUES[args.gpu]:
        measure_matrix(name, args.gpu)


if __name__ == "__main__":
    main()
