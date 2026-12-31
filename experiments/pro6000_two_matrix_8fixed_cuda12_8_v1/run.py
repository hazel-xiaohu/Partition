#!/usr/bin/env python3
"""Supplement: eight fixed-NB labels for two matrices on RTX PRO 6000/CUDA 12.8."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/output/Partition")
SOURCE_EXPERIMENT = ROOT / "artifacts/greedy_ge1p2_structural30_main_8nb_backward_exact_rtx_pro6000_cuda12_8_v1"
OUT = ROOT / "artifacts/pro6000_two_matrix_8fixed_cuda12_8_v1"
BINARY = SOURCE_EXPERIMENT / "binaries/PanguLU_main_sm120_cuda12_8"
MATRICES = {
    "Ga3As3H12": ROOT / "artifacts/case_study16_candidate_download_20260814/matrices/Ga3As3H12.mtx",
    "Trefethen_20000b": ROOT / "artifacts/case_study16_candidate_download_20260814/matrices/Trefethen_20000b.mtx",
}
GROUPS = {"Ga3As3H12": "PARSEC", "Trefethen_20000b": "JGD_Trefethen"}
NBS = (2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384)
TIMEOUT = 1800
FLOAT = r"([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"
PATTERNS = {
    "numerical_s": re.compile(r"the numerical time is\s+" + FLOAT + r"\s+s"),
    "pipeline_ms": re.compile(r"wall_clock pipeline_total_ms=" + FLOAT),
    "symbolic_ms": re.compile(r"wall_clock symbolic_total_ms=" + FLOAT),
    "preprocess_s": re.compile(r"the preprocess time is\s+" + FLOAT + r"\s+s"),
    "residual": re.compile(r"error is\s+([+\-0-9.eE]+|inf|nan)", re.I),
}
FIELDS = ["matrix", "group", "config", "nb", "status", "returncode", "timed_out",
          "process_wall_s", "numerical_s", "pipeline_ms", "symbolic_ms", "preprocess_s",
          "residual", "matrix_path", "log", "finished_at_utc"]


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def write_csv(path, rows, fields):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def load_rows(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def parse(output, key):
    match = PATTERNS[key].search(output)
    if not match:
        return ""
    try:
        return float(match.group(1))
    except ValueError:
        return match.group(1)


def summarize(rows):
    successful = [row for row in rows if row["status"] == "OK"]
    minimum = {}
    for matrix in MATRICES:
        times = [float(row["numerical_s"]) for row in successful if row["matrix"] == matrix]
        if times:
            minimum[matrix] = min(times)
    normalized = []
    for row in successful:
        normalized.append({
            "matrix": row["matrix"], "nb": row["nb"],
            "numerical_ms": float(row["numerical_s"]) * 1000.0,
            "normalized_to_best_fixed": float(row["numerical_s"]) / minimum[row["matrix"]],
            "pipeline_ms": row["pipeline_ms"], "residual": row["residual"],
        })
    write_csv(OUT / "normalized_fixed_nb.csv", normalized,
              ["matrix", "nb", "numerical_ms", "normalized_to_best_fixed", "pipeline_ms", "residual"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    if "RTX PRO 6000" not in gpu:
        raise SystemExit(f"wrong GPU: {gpu}")
    if not BINARY.is_file() or any(not path.is_file() for path in MATRICES.values()):
        raise SystemExit("missing binary or matrix")
    env = os.environ.copy()
    env["PATH"] = "/output/toolchains/cuda-12.8/bin:/openbayes/home/mpich-install/bin:" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join([
        "/output/toolchains/cuda-12.8/lib64", "/output/toolchains/cuda-12.8/targets/x86_64-linux/lib",
        "/openbayes/home/mpich-install/lib", "/usr/local/nvidia/lib", "/usr/local/nvidia/lib64",
    ])
    manifest = {
        "schema": "pro6000_two_matrix_8fixed_cuda12_8_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "gpu_name": gpu,
        "cuda_release": "12.8", "gpu_arch": "sm_120", "warmups": 0, "repeats": 1,
        "timeout_s": TIMEOUT, "fixed_nbs": list(NBS), "source_experiment": str(SOURCE_EXPERIMENT),
        "binary": {"path": str(BINARY), "sha256": digest(BINARY)},
        "matrices": {name: {"path": str(path), "sha256": digest(path)} for name, path in MATRICES.items()},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    runs_path = OUT / "runs.csv"
    rows = load_rows(runs_path)
    done = {(row["matrix"], int(row["nb"])) for row in rows if row["status"] == "OK"}
    completed = len(done)
    for matrix, path in MATRICES.items():
        for nb in NBS:
            if (matrix, nb) in done:
                continue
            completed += 1
            print(f"[{completed}/16] {matrix} fixed_nb_{nb}", flush=True)
            log = OUT / "logs" / f"{matrix}_fixed_nb_{nb}.log"
            started = time.monotonic()
            timed_out = False
            try:
                process = subprocess.run([str(BINARY), "-F", str(path), "-O", str(nb)], env=env,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                         errors="replace", timeout=TIMEOUT)
                output, code = process.stdout, process.returncode
            except subprocess.TimeoutExpired as error:
                output = error.stdout or ""
                if isinstance(output, bytes):
                    output = output.decode(errors="replace")
                output += "\nTIMEOUT\n"
                code, timed_out = 124, True
            wall = time.monotonic() - started
            log.write_text(output, encoding="utf-8")
            parsed = {key: parse(output, key) for key in PATTERNS}
            status = "OK" if code == 0 and parsed["numerical_s"] != "" and parsed["pipeline_ms"] != "" else ("TIMEOUT" if timed_out else "FAILED")
            rows.append({"matrix": matrix, "group": GROUPS[matrix], "config": f"fixed_nb_{nb}", "nb": nb,
                         "status": status, "returncode": code, "timed_out": int(timed_out),
                         "process_wall_s": wall, **parsed, "matrix_path": str(path), "log": str(log),
                         "finished_at_utc": datetime.now(timezone.utc).isoformat()})
            write_csv(runs_path, rows, FIELDS)
            summarize(rows)
            print(f"  {status} numerical_s={parsed['numerical_s']} pipeline_ms={parsed['pipeline_ms']} wall_s={wall:.2f}", flush=True)
    summarize(rows)


if __name__ == "__main__":
    main()
