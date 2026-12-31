#!/usr/bin/env python3
"""Fresh one-shot end-to-end comparison for the frozen >=1.2x cohort.

The cohort and each fixed oracle NB are read from the already frozen 30-row
table.  No matrix is selected using the measurements produced by this script.
"""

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
OUT = REPO / "artifacts/greedy_ge1p2_structural30_e2e_optimized_h100_v1"
PARTITION = REPO / "test/PanguLU_output_matrices"
MAIN = Path("/output/PanguLU-main/test/PanguLU")
TIMEOUT = 1800
SEED = 20260818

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
    "matrix", "group", "config", "oracle_nb", "matrix_path", "returncode",
    "timed_out", "process_wall_s", "numerical_s", "pipeline_ms", "symbolic_ms",
    "preprocess_s", "residual", "build_ms", "search_ms", "predicted_ms",
    "base_blocks", "selected_blocks", "log", "finished_at_utc",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def atomic_csv(path: Path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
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
    result = {}
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*.mtx"):
            if path.stem in names and path.is_file() and path.stat().st_size > 0:
                result.setdefault(path.stem, path.resolve())
    return result


def extract(text, key):
    match = PATS[key].search(text)
    if not match:
        return ""
    value = match.group(1)
    try:
        return float(value)
    except ValueError:
        return value


def execute(command, env, log):
    started = time.monotonic()
    timed_out = False
    try:
        process = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace", env=env, timeout=TIMEOUT)
        text = process.stdout
        returncode = process.returncode
    except subprocess.TimeoutExpired as error:
        text = error.stdout or ""
        if isinstance(text, bytes):
            text = text.decode(errors="replace")
        text += "\nTIMEOUT\n"
        returncode = 124
        timed_out = True
    elapsed = time.monotonic() - started
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(text, encoding="utf-8")
    if returncode == 0 and any(token in text for token in (
            "Segmentation fault", "cuda malloc error", "restore the matrix error")):
        returncode = 125
    return returncode, timed_out, elapsed, text


def geometric_mean(values):
    values = [x for x in values if x > 0 and math.isfinite(x)]
    return math.exp(sum(math.log(x) for x in values) / len(values)) if values else math.nan


def analyze(cohort, rows):
    latest = {(row["matrix"], row["config"]): row for row in rows
              if int(row["returncode"]) == 0 and row.get("pipeline_ms")}
    detail = []
    for source in cohort:
        matrix = source["matrix"]
        records = {config: latest.get((matrix, config))
                   for config in ("main_native", "fixed_nb_oracle", "greedy_v42_optimized")}
        out = {
            "matrix": matrix, "group": source["group"],
            "oracle_nb": source["oracle_nb"],
            "historical_numerical_speedup": source["speedup_fixed_oracle_over_greedy"],
            "complete": int(all(records.values())),
        }
        for config, record in records.items():
            out[f"{config}_numerical_ms"] = (float(record["numerical_s"]) * 1000.0
                                                    if record and record.get("numerical_s") else "")
            out[f"{config}_pipeline_ms"] = (float(record["pipeline_ms"])
                                                  if record else "")
        greedy = records["greedy_v42_optimized"]
        if greedy:
            out["greedy_build_ms"] = greedy.get("build_ms", "")
            out["greedy_search_ms"] = greedy.get("search_ms", "")
            out["greedy_decision_ms"] = sum(float(greedy.get(k) or 0.0)
                                              for k in ("build_ms", "search_ms"))
        if all(records.values()):
            gp = float(records["greedy_v42_optimized"]["pipeline_ms"])
            mp = float(records["main_native"]["pipeline_ms"])
            fp = float(records["fixed_nb_oracle"]["pipeline_ms"])
            out["pipeline_speedup_main_over_greedy"] = mp / gp
            out["pipeline_speedup_fixed_oracle_over_greedy"] = fp / gp
            out["greedy_beats_main_pipeline"] = int(gp < mp)
            out["greedy_beats_fixed_oracle_pipeline"] = int(gp < fp)
        detail.append(out)
    fields = list(detail[0])
    atomic_csv(OUT / "comparison_by_matrix.csv", detail, fields)
    complete = [row for row in detail if row["complete"]]
    summary = {
        "cohort_size": len(cohort),
        "complete_matrices": len(complete),
        "greedy_beats_main_count": sum(int(row["greedy_beats_main_pipeline"]) for row in complete),
        "greedy_beats_fixed_oracle_count": sum(int(row["greedy_beats_fixed_oracle_pipeline"]) for row in complete),
        "geomean_pipeline_speedup_main_over_greedy": geometric_mean(
            [float(row["pipeline_speedup_main_over_greedy"]) for row in complete]),
        "geomean_pipeline_speedup_fixed_oracle_over_greedy": geometric_mean(
            [float(row["pipeline_speedup_fixed_oracle_over_greedy"]) for row in complete]),
        "ratio_of_sums_pipeline_speedup_main_over_greedy": (
            sum(float(row["main_native_pipeline_ms"]) for row in complete) /
            sum(float(row["greedy_v42_optimized_pipeline_ms"]) for row in complete)
            if complete else math.nan),
        "ratio_of_sums_pipeline_speedup_fixed_oracle_over_greedy": (
            sum(float(row["fixed_nb_oracle_pipeline_ms"]) for row in complete) /
            sum(float(row["greedy_v42_optimized_pipeline_ms"]) for row in complete)
            if complete else math.nan),
        "geomean_fresh_numerical_speedup_fixed_oracle_over_greedy": geometric_mean([
            float(row["fixed_nb_oracle_numerical_ms"]) /
            float(row["greedy_v42_optimized_numerical_ms"]) for row in complete]),
        "total_greedy_decision_ms": sum(float(row.get("greedy_decision_ms") or 0.0)
                                          for row in complete),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cohort = read_csv(SOURCE)
    if len(cohort) != 30:
        raise SystemExit(f"expected frozen cohort of 30, found {len(cohort)}")
    if not PARTITION.is_file() or not MAIN.is_file():
        raise SystemExit("missing experiment binary")
    index = matrix_index({row["matrix"] for row in cohort})
    missing = sorted({row["matrix"] for row in cohort} - set(index))
    if missing:
        raise SystemExit(f"missing local matrices: {missing}")

    manifest = {
        "schema": "greedy_ge1p2_structural30_e2e_optimized_h100_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_cohort": str(SOURCE), "cohort_size": len(cohort),
        "selection_frozen_before_this_measurement": True,
        "partition_binary": str(PARTITION), "partition_sha256": sha256(PARTITION),
        "main_binary": str(MAIN), "main_sha256": sha256(MAIN),
        "warmups": 0, "repeats": 1, "timeout_s": TIMEOUT,
        "config_order_seed": SEED,
        "greedy_env": {
            "PANGULU_PARTITION_MODEL_MODE": "exact",
            "PANGULU_PARTITION_ALGORITHM": "greedy_backward_cached",
            "PANGULU_PARTITION_BACKWARD_MODEL": "v4_2",
            "PANGULU_PARTITION_CPU_THREADS": "8",
            "PANGULU_PARTITION_VERBOSE": "0",
            "PANGULU_PARTITION_V42_FAST_FEATURES": "1",
            "PANGULU_PARTITION_V42_BATCH": "1",
            "PANGULU_PARTITION_SORTED_PANEL_FAST": "1",
            "PANGULU_PARTITION_V42_PANEL_BATCH": "0",
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    runs_path = OUT / "runs.csv"
    rows = read_csv(runs_path) if runs_path.exists() else []
    done = {(row["matrix"], row["config"]) for row in rows
            if int(row["returncode"]) == 0 and row.get("pipeline_ms")}

    greedy_env = os.environ.copy()
    greedy_env.update(manifest["greedy_env"])
    greedy_env.pop("PANGULU_PARTITION_JOINT_SHADOW", None)
    greedy_env.pop("PANGULU_PARTITION_INTERVAL_CACHE_SHADOW", None)

    total = len(cohort) * 3
    completed = len(done)
    for source in cohort:
        matrix = source["matrix"]
        oracle_nb = int(source["oracle_nb"])
        configurations = ["main_native", "fixed_nb_oracle", "greedy_v42_optimized"]
        random.Random(SEED + sum(map(ord, matrix))).shuffle(configurations)
        for config in configurations:
            key = (matrix, config)
            if key in done:
                continue
            if config == "main_native":
                command = [str(MAIN), "-F", str(index[matrix])]
                env = os.environ.copy()
            elif config == "fixed_nb_oracle":
                command = [str(MAIN), "-F", str(index[matrix]), "-O", str(oracle_nb)]
                env = os.environ.copy()
            else:
                command = [str(PARTITION), "-F", str(index[matrix])]
                env = greedy_env
            print(f"[{completed + 1}/{total}] {matrix} {config}", flush=True)
            log = OUT / "logs" / matrix / f"{config}.log"
            rc, timed_out, elapsed, text = execute(command, env, log)
            record = {
                "matrix": matrix, "group": source["group"], "config": config,
                "oracle_nb": oracle_nb, "matrix_path": str(index[matrix]),
                "returncode": rc, "timed_out": int(timed_out),
                "process_wall_s": elapsed, "log": str(log),
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            for field in PATS:
                record[field] = extract(text, field)
            rows.append(record)
            atomic_csv(runs_path, rows, RUN_FIELDS)
            if rc != 0 or not record["pipeline_ms"] or not record["numerical_s"]:
                print(f"[FAILED] {matrix} {config} rc={rc} timeout={int(timed_out)}", flush=True)
            else:
                completed += 1
                done.add(key)
                print(f"[OK] pipeline={record['pipeline_ms']} ms numerical={float(record['numerical_s'])*1000:.3f} ms", flush=True)
            print("[summary]", json.dumps(analyze(cohort, rows), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
