#!/usr/bin/env python3
"""Paired, interleaved fixed-vs-Greedy repeat experiment for bodyy5."""

from __future__ import annotations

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


ROOT = Path("/output/Partition")
OUT = ROOT / "artifacts/bodyy5_fixed_vs_greedy_repeat20_h100_v1"
MATRIX = ROOT / "artifacts/fixed_nb_oracle_balanced40_h100_v1/matrices/bodyy5.mtx"
FIXED_EXE = Path("/output/PanguLU-main/test/PanguLU")
GREEDY_EXE = ROOT / "test/PanguLU_output_matrices"
ORACLE_NB = 10240
REPEATS = 20
TIMEOUT = 300
BOOTSTRAP_SAMPLES = 100000
SEED = 20260818
FLOAT = r"([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"
PATS = {
    "numerical_s": re.compile(r"the numerical time is\s+" + FLOAT + r"\s+s"),
    "pipeline_ms": re.compile(r"wall_clock pipeline_total_ms=" + FLOAT),
    "decision_ms": re.compile(r"wall_clock partition_decision_total_ms=" + FLOAT),
    "predicted_ms": re.compile(r"partition greedy v1:.*?predicted=" + FLOAT + r"\s+ms"),
    "selected_blocks": re.compile(r"partition greedy v1:.*?selected_blocks=([0-9]+)"),
    "residual": re.compile(r"error is\s+([^\s]+)", re.I),
}
FIELDS = [
    "repeat", "order", "configuration", "returncode", "timed_out",
    "process_wall_s", "numerical_ms", "pipeline_ms", "decision_ms",
    "predicted_ms", "selected_blocks", "residual", "log", "finished_at_utc",
]


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_csv(path: Path, records):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    temp.replace(path)


def parse(text, key):
    match = PATS[key].search(text)
    if not match:
        return ""
    value = match.group(1)
    try:
        return float(value)
    except ValueError:
        return value


def command(configuration):
    if configuration == "fixed":
        return [str(FIXED_EXE), "-F", str(MATRIX), "-O", str(ORACLE_NB)]
    return [str(GREEDY_EXE), "-F", str(MATRIX)]


def environment(configuration):
    env = os.environ.copy()
    if configuration == "greedy":
        env.update(
            PANGULU_PARTITION_MODEL_MODE="exact",
            PANGULU_PARTITION_ALGORITHM="greedy_backward_cached",
            PANGULU_PARTITION_BACKWARD_MODEL="v4_2",
            PANGULU_PARTITION_CPU_THREADS="8",
            PANGULU_PARTITION_VERBOSE="0",
            PANGULU_PARTITION_V42_FAST_FEATURES="1",
            PANGULU_PARTITION_V42_BATCH="1",
            PANGULU_PARTITION_SORTED_PANEL_FAST="1",
            PANGULU_PARTITION_V42_PANEL_BATCH="0",
        )
    for key in ("PANGULU_PARTITION_UNIFORM_AUDIT_ONLY",
                "PANGULU_PARTITION_JOINT_SHADOW",
                "PANGULU_PARTITION_INTERVAL_CACHE_SHADOW"):
        env.pop(key, None)
    return env


def execute(configuration, log=None):
    started = time.monotonic()
    timed_out = False
    try:
        process = subprocess.run(
            command(configuration), stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, errors="replace",
            env=environment(configuration), timeout=TIMEOUT)
        text = process.stdout
        returncode = process.returncode
    except subprocess.TimeoutExpired as error:
        text = error.stdout or ""
        if isinstance(text, bytes):
            text = text.decode(errors="replace")
        returncode = 124
        timed_out = True
    elapsed = time.monotonic() - started
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(text, encoding="utf-8")
    return returncode, timed_out, elapsed, text


def quantile(sorted_values, probability):
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    return (sorted_values[lower] * (upper - position) +
            sorted_values[upper] * (position - lower))


def bootstrap_median_ci(values, rng):
    n = len(values)
    samples = []
    for _ in range(BOOTSTRAP_SAMPLES):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        samples.append(statistics.median(sample))
    samples.sort()
    return [quantile(samples, 0.025), quantile(samples, 0.975)]


def summarize(records):
    by_repeat = {}
    for record in records:
        if int(record["returncode"]) == 0 and record.get("numerical_ms"):
            by_repeat.setdefault(int(record["repeat"]), {})[record["configuration"]] = record
    if len(by_repeat) != REPEATS or any(set(pair) != {"fixed", "greedy"} for pair in by_repeat.values()):
        return {"complete_pairs": sum(set(pair) == {"fixed", "greedy"} for pair in by_repeat.values())}
    fixed = [float(by_repeat[index]["fixed"]["numerical_ms"]) for index in range(1, REPEATS + 1)]
    greedy = [float(by_repeat[index]["greedy"]["numerical_ms"]) for index in range(1, REPEATS + 1)]
    paired = [a / b for a, b in zip(fixed, greedy)]
    rng = random.Random(SEED)
    fixed_ci = bootstrap_median_ci(fixed, rng)
    greedy_ci = bootstrap_median_ci(greedy, rng)
    speedup_ci = bootstrap_median_ci(paired, rng)
    fixed_first = [paired[index - 1] for index in range(1, REPEATS + 1) if index % 2 == 1]
    greedy_first = [paired[index - 1] for index in range(1, REPEATS + 1) if index % 2 == 0]
    summary = {
        "schema": "bodyy5_fixed_vs_greedy_repeat20_h100_v1",
        "matrix": "bodyy5", "oracle_nb": ORACLE_NB,
        "warmups_per_configuration": 1, "complete_pairs": REPEATS,
        "interleaving": "odd=fixed_then_greedy; even=greedy_then_fixed",
        "primary_speedup_definition": "paired fixed_numerical_ms / greedy_numerical_ms",
        "fixed_numerical_median_ms": statistics.median(fixed),
        "fixed_numerical_bootstrap_95ci_ms": fixed_ci,
        "fixed_numerical_cv_percent": statistics.stdev(fixed) / statistics.fmean(fixed) * 100,
        "greedy_numerical_median_ms": statistics.median(greedy),
        "greedy_numerical_bootstrap_95ci_ms": greedy_ci,
        "greedy_numerical_cv_percent": statistics.stdev(greedy) / statistics.fmean(greedy) * 100,
        "ratio_of_medians_fixed_over_greedy": statistics.median(fixed) / statistics.median(greedy),
        "paired_speedup_median": statistics.median(paired),
        "paired_speedup_bootstrap_95ci": speedup_ci,
        "pairs_speedup_ge_1p2": sum(value >= 1.2 for value in paired),
        "fixed_first_paired_speedup_median": statistics.median(fixed_first),
        "greedy_first_paired_speedup_median": statistics.median(greedy_first),
        "stable_ge_1p2": bool(speedup_ci[0] >= 1.2),
        "decision_rule": "stable iff lower endpoint of paired median-speedup bootstrap 95% CI >= 1.2",
        "bootstrap_samples": BOOTSTRAP_SAMPLES, "seed": SEED,
    }
    return summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not MATRIX.is_file() or not FIXED_EXE.is_file() or not GREEDY_EXE.is_file():
        raise SystemExit("missing input or binary")
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": "H100", "matrix": str(MATRIX), "oracle_nb": ORACLE_NB,
        "fixed_binary": str(FIXED_EXE), "fixed_sha256": sha256(FIXED_EXE),
        "greedy_binary": str(GREEDY_EXE), "greedy_sha256": sha256(GREEDY_EXE),
        "warmups_per_configuration": 1, "repeats_per_configuration": REPEATS,
        "interleaving": "odd=fixed_then_greedy; even=greedy_then_fixed",
        "timeout_s": TIMEOUT, "bootstrap_samples": BOOTSTRAP_SAMPLES, "seed": SEED,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    warmup_status = OUT / "warmup_status.json"
    if not warmup_status.exists():
        status = {}
        for configuration in ("fixed", "greedy"):
            print(f"[warmup] {configuration}", flush=True)
            rc, timed_out, elapsed, text = execute(configuration)
            status[configuration] = {"returncode": rc, "timed_out": int(timed_out), "elapsed_s": elapsed}
            if rc != 0 or not parse(text, "numerical_s"):
                raise SystemExit(f"warmup failed: {configuration}, rc={rc}")
        warmup_status.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")

    runs_path = OUT / "runs.csv"
    records = []
    if runs_path.exists():
        with runs_path.open(newline="", encoding="utf-8") as handle:
            records = list(csv.DictReader(handle))
    done = {(int(row["repeat"]), row["configuration"]) for row in records
            if int(row["returncode"]) == 0 and row.get("numerical_ms")}
    for repeat in range(1, REPEATS + 1):
        order = ["fixed", "greedy"] if repeat % 2 == 1 else ["greedy", "fixed"]
        order_name = "fixed_then_greedy" if repeat % 2 == 1 else "greedy_then_fixed"
        for configuration in order:
            if (repeat, configuration) in done:
                continue
            print(f"[repeat {repeat:02d}/{REPEATS}] {configuration}", flush=True)
            log = OUT / "logs" / f"repeat_{repeat:02d}.{configuration}.log"
            rc, timed_out, elapsed, text = execute(configuration, log)
            numerical_s = parse(text, "numerical_s")
            record = {
                "repeat": repeat, "order": order_name, "configuration": configuration,
                "returncode": rc, "timed_out": int(timed_out),
                "process_wall_s": elapsed,
                "numerical_ms": float(numerical_s) * 1000.0 if numerical_s != "" else "",
                "pipeline_ms": parse(text, "pipeline_ms"),
                "decision_ms": parse(text, "decision_ms"),
                "predicted_ms": parse(text, "predicted_ms"),
                "selected_blocks": parse(text, "selected_blocks"),
                "residual": parse(text, "residual"), "log": str(log),
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            records.append(record)
            atomic_csv(runs_path, records)
            if rc != 0 or record["numerical_ms"] == "":
                raise SystemExit(f"measurement failed: repeat={repeat}, config={configuration}, rc={rc}")
            print(f"[OK] numerical={record['numerical_ms']:.3f} ms pipeline={record['pipeline_ms']} ms", flush=True)
    summary = summarize(records)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
