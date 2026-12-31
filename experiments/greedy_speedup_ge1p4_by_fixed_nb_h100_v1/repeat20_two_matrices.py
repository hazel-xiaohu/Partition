#!/usr/bin/env python3
"""Repeat 8 fixed NBs and greedy_backward_exact for two tiny cases."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


OUT = Path("/output/Partition/artifacts/t3dl_e_bcsstm25_repeat20_h100_v1")
FIXED = Path("/output/PanguLU-main/test/PanguLU")
GREEDY = Path("/output/Partition/artifacts/model_deployment_profile29_plain_20260816/PanguLU_output_matrices.profile29_h100_sm90_cuda12.1")
FIXED_SHA = "8317217462a59562d65d166eb2b1c1f12c4fad58e2ec2c885a814142ffe6a39d"
GREEDY_SHA = "5156b94d61e2eba242a088a1acdecc0392e1fb3f429accf39a1ea2210605b632"
MATRICES = {
    "t3dl_e": Path("/output/Partition/artifacts/fixed_nb_oracle_balanced40_h100_v1/matrices/t3dl_e.mtx"),
    "bcsstm25": Path("/output/Partition/artifacts/greedy_speedup_ge1p4_by_fixed_nb_h100_v1/expansion/matrices/bcsstm25.mtx"),
}
NBS = tuple(range(2048, 16385, 2048))
CONFIGS = tuple(f"fixed_{nb}" for nb in NBS) + ("greedy",)
REPEATS = 20
TIMEOUT = 1800
SEED = 20260818
BOOTSTRAPS = 20000
NUM_RE = re.compile(r"the numerical time is\s+([0-9.eE+-]+)\s+s")
PIPE_RE = re.compile(r"wall_clock pipeline_total_ms=([0-9.eE+-]+)")
FIELDS = [
    "matrix", "configuration", "nb", "repeat", "status", "returncode",
    "timed_out", "process_wall_s", "numerical_ms", "pipeline_ms", "log",
    "finished_at_utc",
]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def atomic_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def command(matrix_path, config):
    env = os.environ.copy()
    env.pop("PANGULU_PARTITION_JOINT_SHADOW", None)
    if config == "greedy":
        env.update(
            PANGULU_PARTITION_MODEL_MODE="exact",
            PANGULU_PARTITION_ALGORITHM="greedy_backward_cached",
            PANGULU_PARTITION_BACKWARD_MODEL="v4_2",
            PANGULU_PARTITION_CPU_THREADS="8",
            PANGULU_PARTITION_VERBOSE="0",
        )
        return [str(GREEDY), "-F", str(matrix_path)], env, ""
    nb = int(config.split("_", 1)[1])
    return [str(FIXED), "-F", str(matrix_path), "-O", str(nb)], env, nb


def execute(matrix, matrix_path, config, repeat, log):
    cmd, env, nb = command(matrix_path, config)
    started = time.monotonic()
    timed_out = False
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, errors="replace", env=env, timeout=TIMEOUT)
        text, rc = p.stdout, p.returncode
    except subprocess.TimeoutExpired as exc:
        text = exc.stdout or ""
        if isinstance(text, bytes):
            text = text.decode(errors="replace")
        rc, timed_out = 124, True
    elapsed = time.monotonic() - started
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(text, encoding="utf-8")
    nmatch, pmatch = NUM_RE.search(text), PIPE_RE.search(text)
    numerical_ms = float(nmatch.group(1)) * 1000.0 if nmatch else ""
    pipeline_ms = float(pmatch.group(1)) if pmatch else ""
    status = "OK" if rc == 0 and numerical_ms != "" else ("TIMEOUT" if timed_out else "FAILED")
    return {
        "matrix": matrix, "configuration": config, "nb": nb,
        "repeat": repeat, "status": status, "returncode": rc,
        "timed_out": int(timed_out), "process_wall_s": elapsed,
        "numerical_ms": numerical_ms, "pipeline_ms": pipeline_ms,
        "log": str(log), "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def percentile(values, p):
    values = sorted(values)
    x = (len(values) - 1) * p
    lo, hi = int(x), min(int(x) + 1, len(values) - 1)
    frac = x - lo
    return values[lo] * (1.0 - frac) + values[hi] * frac


def analyze(rows):
    summary = []
    medians = []
    for matrix in MATRICES:
        samples = {}
        for config in CONFIGS:
            x = [float(r["numerical_ms"]) for r in rows
                 if r["matrix"] == matrix and r["configuration"] == config
                 and r["status"] == "OK"]
            if len(x) != REPEATS:
                raise RuntimeError(f"{matrix} {config}: expected {REPEATS}, got {len(x)}")
            samples[config] = x
            medians.append({
                "matrix": matrix, "configuration": config,
                "nb": "" if config == "greedy" else int(config.split("_")[1]),
                "n": len(x), "median_numerical_ms": statistics.median(x),
                "mean_numerical_ms": statistics.mean(x),
                "stdev_numerical_ms": statistics.stdev(x),
                "min_numerical_ms": min(x), "max_numerical_ms": max(x),
            })
        fixed_medians = {nb: statistics.median(samples[f"fixed_{nb}"]) for nb in NBS}
        oracle_nb = min(NBS, key=lambda nb: (fixed_medians[nb], nb))
        oracle_median = fixed_medians[oracle_nb]
        greedy_median = statistics.median(samples["greedy"])
        speedup = oracle_median / greedy_median

        rng = random.Random(SEED + sum(map(ord, matrix)))
        ratios = []
        frozen_ratios = []
        for _ in range(BOOTSTRAPS):
            boot_fixed = {}
            for nb in NBS:
                x = samples[f"fixed_{nb}"]
                boot_fixed[nb] = statistics.median(rng.choices(x, k=len(x)))
            gx = samples["greedy"]
            gmed = statistics.median(rng.choices(gx, k=len(gx)))
            ratios.append(min(boot_fixed.values()) / gmed)
            frozen_ratios.append(boot_fixed[oracle_nb] / gmed)
        summary.append({
            "matrix": matrix, "repeats_per_configuration": REPEATS,
            "oracle_nb_by_median": oracle_nb,
            "oracle_median_numerical_ms": oracle_median,
            "greedy_median_numerical_ms": greedy_median,
            "absolute_median_saving_ms": oracle_median - greedy_median,
            "speedup_ratio_of_medians": speedup,
            "selection_aware_bootstrap_ci95_low": percentile(ratios, 0.025),
            "selection_aware_bootstrap_ci95_high": percentile(ratios, 0.975),
            "frozen_oracle_bootstrap_ci95_low": percentile(frozen_ratios, 0.025),
            "frozen_oracle_bootstrap_ci95_high": percentile(frozen_ratios, 0.975),
            "selection_aware_probability_speedup_gt_1": sum(x > 1.0 for x in ratios) / len(ratios),
            "stable_gt_2": int(percentile(ratios, 0.025) > 2.0),
        })
    atomic_csv(OUT / "configuration_medians.csv", medians, list(medians[0]))
    atomic_csv(OUT / "summary.csv", summary, list(summary[0]))
    return summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if sha256(FIXED) != FIXED_SHA or sha256(GREEDY) != GREEDY_SHA:
        raise SystemExit("frozen binary SHA mismatch")
    for matrix, path in MATRICES.items():
        if not path.is_file():
            raise SystemExit(f"missing matrix: {matrix}: {path}")
    manifest = {
        "schema": "tiny_speedup_repeat20_h100_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "matrices": {m: str(p) for m, p in MATRICES.items()},
        "fixed_binary": str(FIXED), "fixed_sha256": FIXED_SHA,
        "greedy_binary": str(GREEDY), "greedy_sha256": GREEDY_SHA,
        "fixed_nbs": list(NBS), "greedy_algorithm": "greedy_backward_cached",
        "greedy_cost_model": "v4_2_abcd_direct_log_mixed_suffix_interval_cached",
        "warmups_per_configuration": 1, "repeats_per_configuration": REPEATS,
        "randomized_interleaved_order": True, "random_seed": SEED,
        "bootstrap_resamples": BOOTSTRAPS, "timeout_s": TIMEOUT,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    warm_path, run_path = OUT / "warmups.csv", OUT / "runs.csv"
    warmups, rows = read_csv(warm_path), read_csv(run_path)
    warm_done = {(r["matrix"], r["configuration"]) for r in warmups if r["status"] == "OK"}
    run_done = {(r["matrix"], r["configuration"], int(r["repeat"]))
                for r in rows if r["status"] == "OK"}

    for matrix, path in MATRICES.items():
        order = list(CONFIGS)
        random.Random(SEED + sum(map(ord, matrix))).shuffle(order)
        for config in order:
            if (matrix, config) in warm_done:
                continue
            print(f"[warmup] {matrix} {config}", flush=True)
            rec = execute(matrix, path, config, 0, OUT / "logs" / matrix / config / "warmup.log")
            warmups.append(rec)
            atomic_csv(warm_path, warmups, FIELDS)
            if rec["status"] != "OK":
                raise RuntimeError(f"warmup failed: {matrix} {config}")

    for rep in range(1, REPEATS + 1):
        jobs = [(m, c) for m in MATRICES for c in CONFIGS]
        random.Random(SEED + rep).shuffle(jobs)
        for matrix, config in jobs:
            if (matrix, config, rep) in run_done:
                continue
            print(f"[measure {rep:02d}/{REPEATS}] {matrix} {config}", flush=True)
            rec = execute(matrix, MATRICES[matrix], config, rep,
                          OUT / "logs" / matrix / config / f"repeat_{rep:02d}.log")
            rows.append(rec)
            atomic_csv(run_path, rows, FIELDS)
            if rec["status"] != "OK":
                raise RuntimeError(f"measurement failed: {matrix} {config} repeat={rep}")

    summary = analyze(rows)
    for row in summary:
        print("[RESULT] {matrix} oracle_nb={oracle_nb_by_median} "
              "fixed_median={oracle_median_numerical_ms:.6f}ms "
              "greedy_median={greedy_median_numerical_ms:.6f}ms "
              "speedup={speedup_ratio_of_medians:.6f}x "
              "CI95=[{selection_aware_bootstrap_ci95_low:.6f},"
              "{selection_aware_bootstrap_ci95_high:.6f}]".format(**row), flush=True)


if __name__ == "__main__":
    main()
