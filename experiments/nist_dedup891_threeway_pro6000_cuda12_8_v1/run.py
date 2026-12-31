#!/usr/bin/env python3
"""Strict PRO6000 three-way end-to-end run for the frozen eligible NIST cohort."""

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

ROOT = Path("/output/Partition")
SOURCE = ROOT / "artifacts/nist_dedup891_threeway_h100_v1"
OUT = ROOT / "artifacts/nist_dedup891_threeway_pro6000_cuda12_8_v1"
NATIVE = ROOT / "experiments/pro6000_sptrsv_stage16_cuda12_8_v1/build_native/test/PanguLU"
STRUCTURE = ROOT / "experiments/pro6000_sptrsv_stage16_cuda12_8_v1/build_structure/test/PanguLU_output_matrices"
GREEDY = ROOT / "experiments/pro6000_sptrsv_stage16_cuda12_8_v1/build_dynamic/test/PanguLU_output_matrices"
GREEDY_ENV = {
    "PANGULU_PARTITION_MODEL_MODE": "exact",
    "PANGULU_PARTITION_ALGORITHM": "greedy_backward_cached",
    "PANGULU_PARTITION_BACKWARD_MODEL": "v4_2",
    "PANGULU_PARTITION_CPU_THREADS": "8", "PANGULU_PARTITION_VERBOSE": "0",
    "PANGULU_PARTITION_V42_FAST_FEATURES": "1", "PANGULU_PARTITION_V42_BATCH": "1",
    "PANGULU_PARTITION_SORTED_PANEL_FAST": "1", "PANGULU_PARTITION_V42_PANEL_BATCH": "0",
    "PANGULU_PARTITION_SYMMETRY_REUSE": "1", "PANGULU_PARTITION_SORTED_PANEL_CURSOR": "1",
    "PANGULU_PARTITION_SUFFIX_STATE_REUSE": "1",
}
METHODS = [("main_native", NATIVE, {}), ("structure_aware", STRUCTURE, {}),
           ("greedy_backward_cached", GREEDY, GREEDY_ENV)]
FP = r"([+\-]?[0-9]+(?:\.[0-9]+)?(?:[eE][+\-]?[0-9]+)?)"
RX = {
    "pipeline": re.compile(r"wall_clock pipeline_total_ms=" + FP),
    "symbolic": re.compile(r"wall_clock symbolic_total_ms=" + FP),
    "preprocess": re.compile(r"the preprocess time is\s+" + FP + r"\s+s"),
    "numerical": re.compile(r"the numerical time is\s+" + FP + r"\s+s"),
    "decision": re.compile(r"wall_clock partition_decision_total_ms=" + FP),
    "residual": re.compile(r"error is\s+(\S+)", re.I),
}
FIELDS = ["matrix", "nrows", "nnz", "method", "status", "returncode", "timed_out",
          "process_wall_s", "pipeline_ms", "symbolic_ms", "preprocess_ms", "numerical_ms",
          "partition_decision_ms", "residual", "matrix_path", "binary", "binary_sha256",
          "gpu_index", "log_path", "finished_at_utc"]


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


def atomic(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader(); writer.writerows(rows)
    os.replace(temporary, path)


def run_one(item, method, binary, extra_env, gpu):
    matrix = Path(item.get("audited_cache_path") or item["cache_path"])
    env = os.environ.copy()
    env.update(extra_env)
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), LD_LIBRARY_PATH=":".join([
        "/output/toolchains/cuda-12.8/lib64",
        "/output/toolchains/cuda-12.8/targets/x86_64-linux/lib",
        "/openbayes/home/mpich-install/lib", "/usr/local/nvidia/lib", "/usr/local/nvidia/lib64",
    ]))
    log = OUT / "logs" / item["nist_name"] / f"{method}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic(); timed_out = False
    try:
        process = subprocess.run([str(binary), "-F", str(matrix)], env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, errors="replace", timeout=1800)
        text = process.stdout; returncode = process.returncode
    except subprocess.TimeoutExpired as exc:
        text = exc.stdout or ""
        if isinstance(text, bytes): text = text.decode(errors="replace")
        returncode = 124; timed_out = True
    wall = time.monotonic() - started; log.write_text(text)
    pipeline = value(RX["pipeline"], text); numerical = value(RX["numerical"], text, 1000.0)
    residuals = RX["residual"].findall(text)
    status = "OK" if returncode == 0 and pipeline != "" and numerical != "" else ("TIMEOUT" if timed_out else "FAILED")
    return {"matrix": item["nist_name"], "nrows": item["nrows"], "nnz": item["stored_nnz"],
            "method": method, "status": status, "returncode": returncode,
            "timed_out": int(timed_out), "process_wall_s": wall, "pipeline_ms": pipeline,
            "symbolic_ms": value(RX["symbolic"], text),
            "preprocess_ms": value(RX["preprocess"], text, 1000.0), "numerical_ms": numerical,
            "partition_decision_ms": value(RX["decision"], text),
            "residual": residuals[0] if residuals else "", "matrix_path": str(matrix),
            "binary": str(binary), "binary_sha256": sha256(binary), "gpu_index": gpu,
            "log_path": str(log), "finished_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--max-matrices", type=int, default=0)
    args = parser.parse_args()
    for _, binary, _ in METHODS:
        if not binary.is_file(): raise FileNotFoundError(binary)
    catalog = list(csv.DictReader((SOURCE / "download_manifest_pattern_audited.csv").open()))
    items = list(csv.DictReader((SOURCE / "independent_cohort_pattern_audited.csv").open()))
    if len(catalog) != 498 or len(items) != 341:
        raise RuntimeError(f"expected catalog=498 and eligible=341, got {len(catalog)}, {len(items)}")
    missing = [item["nist_name"] for item in items
               if not Path(item.get("audited_cache_path") or item["cache_path"]).is_file()]
    if missing: raise RuntimeError(f"missing eligible NIST files: {missing}")
    OUT.mkdir(parents=True, exist_ok=True)
    config = {"schema": "nist_dedup891_threeway_pro6000_cuda12_8_v1",
              "catalog_source": str(SOURCE / "download_manifest_pattern_audited.csv"),
              "cohort_source": str(SOURCE / "independent_cohort_pattern_audited.csv"),
              "catalog_entries": len(catalog), "catalog_status": dict(Counter(r["status"] for r in catalog)),
              "eligible_matrices": len(items), "platform": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
              "cuda": "12.8", "gpu_arch": "sm_120", "physical_gpu_index": args.gpu,
              "metric": "wall_clock pipeline_total_ms", "repeats": 1, "warmups": 0,
              "concurrency": 1, "method_order": "three-way cyclic rotation by matrix index",
              "timeout_seconds": 1800,
              "binaries": {m: {"path": str(b), "sha256": sha256(b)} for m, b, _ in METHODS}}
    (OUT / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    status_path = OUT / "run_status.csv"
    rows = list(csv.DictReader(status_path.open())) if status_path.exists() else []
    done = {(r["matrix"], r["method"]) for r in rows if r["status"] == "OK"}
    selected = items[:args.max_matrices] if args.max_matrices else items
    total = len(items) * len(METHODS)
    for index, item in enumerate(selected):
        methods = METHODS[index % 3:] + METHODS[:index % 3]
        for method, binary, extra_env in methods:
            if (item["nist_name"], method) in done: continue
            print(f"[{len(done)+1}/{total}] {item['nist_name']} {method}", flush=True)
            row = run_one(item, method, binary, extra_env, args.gpu)
            rows.append(row); atomic(status_path, rows)
            if row["status"] == "OK": done.add((item["nist_name"], method))
            print(row["status"], f"pipeline_ms={row['pipeline_ms']}",
                  f"numerical_ms={row['numerical_ms']}", flush=True)
    print(f"QUEUE_EXIT successful={len(done)}/{total}", flush=True)


if __name__ == "__main__":
    main()
