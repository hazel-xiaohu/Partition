#!/usr/bin/env python3
"""RTX PRO 6000 one-shot Main, eight-fixed-NB, and backward-exact study."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


REPO = Path("/output/Partition")
SOURCE = REPO / "artifacts/greedy_speedup_ge1p4_by_fixed_nb_h100_v1/threshold_1p2_completion/ge1p2_structural_eligible_nine_way_raw_numerical_ms.csv"
OUT = REPO / "artifacts/greedy_ge1p2_structural30_main_8nb_backward_exact_rtx_pro6000_cuda12_8_v1"
BIN = OUT / "binaries"
PARTITION = BIN / "PanguLU_partition_sm120_cuda12_8_profile29_plain_direct_log_abcd"
MAIN = BIN / "PanguLU_main_sm120_cuda12_8"
MODEL_HEADER = BIN / "pangulu_partition_xgb_v4_2_ABCD_plain_profile29_pro6000.h"
NBS = (2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384)
TIMEOUT = 1800
SEED = 20260818
CUDA = Path("/output/toolchains/cuda-12.8")
MPI = Path("/openbayes/home/mpich-install")

FLOAT = r"([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"
PATS = {
    "numerical_s": re.compile(r"the numerical time is\s+" + FLOAT + r"\s+s"),
    "pipeline_ms": re.compile(r"wall_clock pipeline_total_ms=" + FLOAT),
    "symbolic_ms": re.compile(r"wall_clock symbolic_total_ms=" + FLOAT),
    "preprocess_s": re.compile(r"the preprocess time is\s+" + FLOAT + r"\s+s"),
    "residual": re.compile(r"error is\s+([+\-0-9.eE]+|inf|nan)", re.I),
    "build_ms": re.compile(r"partition greedy v1:.*?build=" + FLOAT + r"\s+ms"),
    "search_ms": re.compile(r"partition greedy v1:.*?search=" + FLOAT + r"\s+ms"),
    "predicted_ms": re.compile(r"partition greedy v1:.*?predicted=" + FLOAT + r"\s+ms"),
    "selected_blocks": re.compile(r"partition greedy v1:.*?selected_blocks=([0-9]+)"),
    "base_blocks": re.compile(r"partition greedy v1:.*?base_blocks=([0-9]+)"),
}
RUN_FIELDS = [
    "matrix", "group", "config", "nb", "matrix_path", "status", "returncode",
    "timed_out", "process_wall_s", "numerical_s", "pipeline_ms", "symbolic_ms",
    "preprocess_s", "residual", "build_ms", "search_ms", "predicted_ms",
    "base_blocks", "selected_blocks", "log", "finished_at_utc",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def atomic_csv(path: Path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def matrix_index(names):
    roots = [
        REPO / "artifacts/greedy_speedup_ge1p4_by_fixed_nb_h100_v1",
        REPO / "artifacts/fixed_nb_oracle_balanced40_h100_v1",
        REPO / "artifacts/case_study16_candidate_download_20260814/matrices",
        REPO / "artifacts/v4_1_exact_vs_expanded_oracle_h100_20260804/matrices",
        REPO / "artifacts/p0_calibration_v1",
        REPO / "test/exhaustic",
    ]
    found = {}
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*.mtx"):
            if path.stem in names and path.is_file() and path.stat().st_size:
                found.setdefault(path.stem, path.resolve())
    return found


def extract(text, key):
    match = PATS[key].search(text)
    if not match:
        return ""
    token = match.group(1)
    try:
        return float(token)
    except ValueError:
        return token


def execute(command, env, log):
    started = time.monotonic()
    timed_out = False
    try:
        process = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace", env=env, timeout=TIMEOUT,
        )
        output, returncode = process.stdout, process.returncode
    except subprocess.TimeoutExpired as error:
        output = error.stdout or ""
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        output += "\nTIMEOUT\n"
        returncode, timed_out = 124, True
    wall = time.monotonic() - started
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(output, encoding="utf-8")
    if returncode == 0 and any(token in output for token in (
        "Segmentation fault", "cuda malloc error", "restore the matrix error",
    )):
        returncode = 125
    return returncode, timed_out, wall, output


def geometric_mean(values):
    clean = [value for value in values if value > 0 and math.isfinite(value)]
    return math.exp(sum(map(math.log, clean)) / len(clean)) if clean else math.nan


def analyze(cohort, rows):
    good = {
        (row["matrix"], row["config"]): row for row in rows
        if row.get("status") == "OK" and row.get("numerical_s") and row.get("pipeline_ms")
    }
    detail = []
    wide = []
    for source in cohort:
        matrix = source["matrix"]
        native = good.get((matrix, "main_native"))
        greedy = good.get((matrix, "greedy_backward_exact"))
        fixed = {nb: good.get((matrix, f"fixed_nb_{nb}")) for nb in NBS}
        complete_fixed = all(fixed.values())
        numerical_oracle_nb = min(NBS, key=lambda nb: float(fixed[nb]["numerical_s"])) if complete_fixed else None
        pipeline_oracle_nb = min(NBS, key=lambda nb: float(fixed[nb]["pipeline_ms"])) if complete_fixed else None
        row = {
            "matrix": matrix, "group": source["group"],
            "complete_main": int(native is not None),
            "complete_greedy": int(greedy is not None),
            "complete_all_8_fixed": int(complete_fixed),
            "complete_all_10": int(native is not None and greedy is not None and complete_fixed),
            "fixed_numerical_oracle_nb": numerical_oracle_nb or "",
            "fixed_pipeline_oracle_nb": pipeline_oracle_nb or "",
        }
        configurations = [("main_native", native), ("greedy_backward_exact", greedy)]
        configurations += [(f"fixed_nb_{nb}", fixed[nb]) for nb in NBS]
        for config, record in configurations:
            row[f"{config}_numerical_ms"] = float(record["numerical_s"]) * 1000.0 if record else ""
            row[f"{config}_pipeline_ms"] = float(record["pipeline_ms"]) if record else ""
        if greedy:
            row["greedy_build_ms"] = greedy.get("build_ms", "")
            row["greedy_search_ms"] = greedy.get("search_ms", "")
            row["greedy_decision_ms"] = sum(float(greedy.get(key) or 0.0) for key in ("build_ms", "search_ms"))
        if native and greedy:
            row["numerical_speedup_main_over_greedy"] = float(native["numerical_s"]) / float(greedy["numerical_s"])
            row["pipeline_speedup_main_over_greedy"] = float(native["pipeline_ms"]) / float(greedy["pipeline_ms"])
        if greedy and complete_fixed:
            numerical_oracle = fixed[numerical_oracle_nb]
            pipeline_oracle = fixed[pipeline_oracle_nb]
            row["fixed_numerical_oracle_ms"] = float(numerical_oracle["numerical_s"]) * 1000.0
            row["fixed_numerical_oracle_pipeline_ms"] = float(numerical_oracle["pipeline_ms"])
            row["fixed_pipeline_oracle_ms"] = float(pipeline_oracle["pipeline_ms"])
            row["numerical_speedup_fixed_oracle_over_greedy"] = float(numerical_oracle["numerical_s"]) / float(greedy["numerical_s"])
            row["pipeline_speedup_fixed_numerical_oracle_over_greedy"] = float(numerical_oracle["pipeline_ms"]) / float(greedy["pipeline_ms"])
            row["pipeline_speedup_fixed_pipeline_oracle_over_greedy"] = float(pipeline_oracle["pipeline_ms"]) / float(greedy["pipeline_ms"])
            row["greedy_numerical_regret_vs_fixed_oracle_pct"] = (float(greedy["numerical_s"]) / float(numerical_oracle["numerical_s"]) - 1.0) * 100.0
        detail.append(row)
        for config, record in configurations:
            wide.append({
                "matrix": matrix, "group": source["group"], "config": config,
                "nb": record.get("nb", "") if record else "",
                "status": record.get("status", "MISSING") if record else "MISSING",
                "numerical_ms": float(record["numerical_s"]) * 1000.0 if record and record.get("numerical_s") else "",
                "pipeline_ms": float(record["pipeline_ms"]) if record and record.get("pipeline_ms") else "",
            })
    fields = []
    for row in detail:
        for key in row:
            if key not in fields:
                fields.append(key)
    atomic_csv(OUT / "comparison_by_matrix.csv", detail, fields)
    atomic_csv(OUT / "measurements_long.csv", wide, ["matrix", "group", "config", "nb", "status", "numerical_ms", "pipeline_ms"])
    complete = [row for row in detail if row["complete_all_10"]]
    summary = {
        "cohort_size": len(cohort), "complete_all_10": len(complete),
        "successful_measurements": sum(row.get("status") == "OK" for row in rows),
        "expected_measurements": len(cohort) * 10,
    }
    for metric in (
        "numerical_speedup_main_over_greedy",
        "pipeline_speedup_main_over_greedy",
        "numerical_speedup_fixed_oracle_over_greedy",
        "pipeline_speedup_fixed_numerical_oracle_over_greedy",
        "pipeline_speedup_fixed_pipeline_oracle_over_greedy",
    ):
        summary[f"geomean_{metric}"] = geometric_mean([float(row[metric]) for row in complete])
    summary["greedy_beats_fixed_numerical_oracle_count"] = sum(float(row["numerical_speedup_fixed_oracle_over_greedy"]) > 1 for row in complete)
    summary["greedy_beats_main_numerical_count"] = sum(float(row["numerical_speedup_main_over_greedy"]) > 1 for row in complete)
    summary["greedy_beats_main_pipeline_count"] = sum(float(row["pipeline_speedup_main_over_greedy"]) > 1 for row in complete)
    summary["total_greedy_decision_ms"] = sum(float(row.get("greedy_decision_ms") or 0.0) for row in complete)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def binary_contract(path: Path):
    cuobjdump = Path("/output/toolchains/cuda-12.8/bin/cuobjdump")
    result = subprocess.run([str(cuobjdump), "--dump-ptx", str(path)], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    targets = sorted(set(re.findall(r"^\.target\s+(sm_\d+)", result.stdout, re.M)))
    versions = sorted(set(re.findall(r"^\.version\s+(\S+)", result.stdout, re.M)))
    if result.returncode or "sm_120" not in targets or "8.7" not in versions:
        raise SystemExit(f"invalid CUDA 12.8/sm_120 binary contract for {path}: targets={targets}, PTX={versions}")
    return {"path": str(path), "sha256": sha256(path), "targets": targets, "ptx_versions": versions}


def cuda12_8_runtime_env():
    env = os.environ.copy()
    env["PATH"] = f"{CUDA / 'bin'}:{MPI / 'bin'}:{env.get('PATH', '')}"
    runtime_paths = [CUDA / "lib64", CUDA / "targets/x86_64-linux/lib", MPI / "lib"]
    old = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join([*(str(path) for path in runtime_paths), old]).rstrip(":")
    return env


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cohort = read_csv(SOURCE)
    if len(cohort) != 30:
        raise SystemExit(f"expected frozen 30-matrix cohort, got {len(cohort)}")
    if not all(path.is_file() for path in (PARTITION, MAIN, MODEL_HEADER)):
        raise SystemExit("experiment binaries/model header have not been staged")
    index = matrix_index({row["matrix"] for row in cohort})
    missing = sorted({row["matrix"] for row in cohort} - set(index))
    if missing:
        raise SystemExit(f"missing local matrices: {missing}")
    gpu_name = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True,
    ).strip()
    if "RTX PRO 6000" not in gpu_name:
        raise SystemExit(f"wrong GPU: {gpu_name}")
    runtime_env = cuda12_8_runtime_env()

    greedy_env = {
        "PANGULU_PARTITION_MODEL_MODE": "exact",
        "PANGULU_PARTITION_ALGORITHM": "greedy_backward_cached",
        "PANGULU_PARTITION_BACKWARD_MODEL": "v4_2",
        "PANGULU_PARTITION_CPU_THREADS": "8",
        "PANGULU_PARTITION_VERBOSE": "0",
        "PANGULU_PARTITION_V42_FAST_FEATURES": "1",
        "PANGULU_PARTITION_V42_BATCH": "1",
        "PANGULU_PARTITION_SORTED_PANEL_FAST": "1",
        "PANGULU_PARTITION_V42_PANEL_BATCH": "0",
    }
    manifest = {
        "schema": "structural30_main_8fixed_backward_exact_rtx_pro6000_cuda12_8_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware_id": "RTX_PRO_6000_BLACKWELL", "gpu_name": gpu_name,
        "cuda_toolkit": "/output/toolchains/cuda-12.8", "cuda_release": "12.8",
        "gpu_arch": "sm_120", "ptx_version": "8.7",
        "runtime_ld_library_path": runtime_env["LD_LIBRARY_PATH"],
        "source_cohort": str(SOURCE), "cohort_size": len(cohort),
        "selection_frozen_before_pro6000_measurement": True,
        "fixed_nbs": list(NBS), "oracle_selection": "post-measurement minimum among all eight fresh Pro6000 labels",
        "warmups": 0, "repeats": 1, "timeout_s": TIMEOUT, "config_order_seed": SEED,
        "partition_binary": binary_contract(PARTITION), "main_binary": binary_contract(MAIN),
        "model_header": {"path": str(MODEL_HEADER), "sha256": sha256(MODEL_HEADER)},
        "model": "profile29 plain direct log-time XGBoost v4.2 A+B+C+D",
        "greedy_env": greedy_env,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    runs_path = OUT / "runs.csv"
    rows = read_csv(runs_path) if runs_path.exists() else []
    done = {(row["matrix"], row["config"]) for row in rows if row.get("status") == "OK"}
    total = len(cohort) * 10
    completed = len(done)
    for source in cohort:
        matrix = source["matrix"]
        configs = ["main_native", "greedy_backward_exact", *(f"fixed_nb_{nb}" for nb in NBS)]
        random.Random(SEED + sum(map(ord, matrix))).shuffle(configs)
        for config in configs:
            if (matrix, config) in done:
                continue
            nb = int(config.rsplit("_", 1)[1]) if config.startswith("fixed_nb_") else ""
            if config == "main_native":
                command, env = [str(MAIN), "-F", str(index[matrix])], runtime_env.copy()
            elif config.startswith("fixed_nb_"):
                command, env = [str(MAIN), "-F", str(index[matrix]), "-O", str(nb)], runtime_env.copy()
            else:
                command, env = [str(PARTITION), "-F", str(index[matrix])], runtime_env.copy()
                env.update(greedy_env)
                for key in ("PANGULU_PARTITION_JOINT_SHADOW", "PANGULU_PARTITION_INTERVAL_CACHE_SHADOW"):
                    env.pop(key, None)
            completed += 1
            log = OUT / "logs" / matrix / f"{config}.log"
            print(f"[{completed}/{total}] {matrix} {config}", flush=True)
            code, timed_out, wall, output = execute(command, env, log)
            parsed = {key: extract(output, key) for key in PATS}
            status = "OK" if code == 0 and parsed["numerical_s"] != "" and parsed["pipeline_ms"] != "" else ("TIMEOUT" if timed_out else "FAILED")
            record = {
                "matrix": matrix, "group": source["group"], "config": config, "nb": nb,
                "matrix_path": str(index[matrix]), "status": status, "returncode": code,
                "timed_out": int(timed_out), "process_wall_s": wall,
                **parsed, "log": str(log), "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            rows.append(record)
            atomic_csv(runs_path, rows, RUN_FIELDS)
            done.add((matrix, config))
            analyze(cohort, rows)
            print(f"  {status} numerical_s={parsed['numerical_s']} pipeline_ms={parsed['pipeline_ms']} wall_s={wall:.2f}", flush=True)
    print(json.dumps(analyze(cohort, rows), indent=2), flush=True)


if __name__ == "__main__":
    main()
