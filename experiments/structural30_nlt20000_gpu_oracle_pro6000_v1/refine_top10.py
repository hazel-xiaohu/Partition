#!/usr/bin/env python3
"""Stabilize the exhaustive Pro6000 GPU oracle with interleaved repeats.

The first stage measures every legal ptr[] once.  This stage selects the ten
fastest single-shot schemes per matrix, adds the Greedy/model-oracle schemes
when needed, performs one discarded warmup for every candidate, and then runs
20 interleaved measurements.  The stable oracle minimizes median numerical
time; percentile bootstrap intervals quantify measurement uncertainty.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import random
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("/output/Partition")
FIRST = ROOT / "artifacts/structural30_nlt20000_exhaustive_gpu_oracle_rtx_pro6000_cuda12_8_v1"
SOURCE_RUNS = ROOT / "artifacts/greedy_ge1p2_structural30_main_8nb_backward_exact_rtx_pro6000_cuda12_8_v1/runs.csv"
EXE = ROOT / "artifacts/greedy_ge1p2_structural30_main_8nb_backward_exact_rtx_pro6000_cuda12_8_v1/binaries/PanguLU_partition_sm120_cuda12_8_profile29_plain_direct_log_abcd"
TOPK = 10
REPEATS = 20
SEED = 20260820
TIMEOUT = 1800

NUM_RE = re.compile(r"the numerical time is\s+([0-9.eE+-]+)\s+s")
PIPE_RE = re.compile(r"wall_clock pipeline_total_ms=([0-9.eE+-]+)")
ERR_RE = re.compile(r"error is\s+([^\s]+)")


def atomic_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def parse_float(regex: re.Pattern, text: str):
    match = regex.search(text)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def execute(exe: Path, matrix: Path, ptr: str, log: Path, env: dict[str, str]) -> dict:
    points = [int(token) for token in ptr.split(";")]
    command = [str(exe), "-F", str(matrix), "-N", str(len(points) - 2), "-P", ",".join(map(str, points))]
    started = time.monotonic()
    timed_out = False
    try:
        proc = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace", env=env, timeout=TIMEOUT)
        output, returncode = proc.stdout, proc.returncode
    except subprocess.TimeoutExpired as error:
        output = error.stdout or ""
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        output += "\nTIMEOUT\n"
        returncode, timed_out = 124, True
    elapsed = time.monotonic() - started
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(output, encoding="utf-8")
    numerical_s = parse_float(NUM_RE, output)
    failed = any(token in output for token in (
        "Segmentation fault", "cuda malloc error", "restore the matrix error",
    ))
    if returncode == 0 and failed:
        returncode = 125
    residual_match = ERR_RE.search(output)
    return {
        "returncode": returncode,
        "timed_out": int(timed_out),
        "numerical_ms": numerical_s * 1000.0 if numerical_s is not None else None,
        "pipeline_ms": parse_float(PIPE_RE, output),
        "residual": residual_match.group(1) if residual_match else "",
        "process_wall_s": elapsed,
        "log": str(log),
    }


def bootstrap_median_ci(values: np.ndarray, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(10000, len(values)), replace=True)
    medians = np.median(draws, axis=1)
    low, high = np.percentile(medians, [2.5, 97.5])
    return float(low), float(high)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=FIRST,
                        help="first-stage exhaustive result directory")
    parser.add_argument("--exe", type=Path, default=EXE,
                        help="platform-specific PanguLU executable")
    parser.add_argument("--cuda-root", type=Path, default=Path("/output/toolchains/cuda-12.8"),
                        help="platform-specific CUDA toolkit root")
    args = parser.parse_args()
    first_root = args.root
    exe = args.exe
    cuda_root = args.cuda_root
    if not exe.is_file():
        raise SystemExit(f"missing executable: {exe}")
    summary = pd.read_csv(first_root / "gpu_oracle_regret_summary.csv")
    paths = pd.read_csv(SOURCE_RUNS).drop_duplicates("matrix").set_index("matrix")["matrix_path"].to_dict()
    env = os.environ.copy()
    cuda_lib = cuda_root / "lib64"
    cuda_target_lib = cuda_root / "targets/x86_64-linux/lib"
    env.update({
        "PATH": f"{cuda_root / 'bin'}:/openbayes/home/mpich-install/bin:{env.get('PATH', '')}",
        "LD_LIBRARY_PATH": f"{cuda_lib}:{cuda_target_lib}:/openbayes/home/mpich-install/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64",
        "PANGULU_PARTITION_MODEL_MODE": "exact",
        "PANGULU_PARTITION_BACKWARD_MODEL": "v4_2",
        "PANGULU_PARTITION_CPU_THREADS": "8",
        "PANGULU_PARTITION_VERBOSE": "0",
    })

    all_stable = []
    for matrix_row in summary.itertuples(index=False):
        name = matrix_row.matrix
        matrix = Path(paths[name])
        mdir = first_root / name
        first = pd.read_csv(mdir / "gpu_scheme_results.csv")
        first = first[(first.returncode == 0) & first.numerical_ms.notna()].sort_values("numerical_ms")
        chosen = first.head(TOPK).copy()
        forced = {str(matrix_row.greedy_backward_ptr), str(matrix_row.model_oracle_ptr)}
        chosen = pd.concat([chosen, first[first.ptr.astype(str).isin(forced)]], ignore_index=True)
        chosen = chosen.drop_duplicates("ptr").sort_values("numerical_ms").reset_index(drop=True)
        chosen["candidate_id"] = range(len(chosen))
        chosen["single_rank"] = chosen.ptr.map({ptr: rank + 1 for rank, ptr in enumerate(first.ptr.astype(str))})
        chosen["is_greedy_backward"] = chosen.ptr.astype(str).eq(str(matrix_row.greedy_backward_ptr)).astype(int)
        chosen["is_model_oracle"] = chosen.ptr.astype(str).eq(str(matrix_row.model_oracle_ptr)).astype(int)
        select_fields = ["matrix", "candidate_id", "single_rank", "ptr", "widths", "num_blocks",
                         "numerical_ms", "is_greedy_backward", "is_model_oracle"]
        selected_rows = []
        for row in chosen.to_dict("records"):
            row["matrix"] = name
            selected_rows.append(row)
        atomic_csv(mdir / "refine_candidate_selection.csv", selected_rows, select_fields)

        long_path = mdir / "refine_repeats_long.csv"
        fields = ["matrix", "candidate_id", "single_rank", "ptr", "phase", "repeat", "order",
                  "returncode", "timed_out", "numerical_ms", "pipeline_ms", "residual",
                  "process_wall_s", "log"]
        rows = []
        existing = {}
        if long_path.exists():
            with long_path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            existing = {(row["phase"], int(row["repeat"]), row["ptr"]): row for row in rows
                        if row.get("returncode") == "0" and row.get("numerical_ms")}

        schedule = [("warmup", -1, list(range(len(chosen))))]
        for repeat in range(REPEATS):
            order = list(range(len(chosen)))
            random.Random(SEED + repeat + int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)).shuffle(order)
            schedule.append(("measure", repeat, order))

        for phase, repeat, order in schedule:
            for position, candidate_id in enumerate(order):
                candidate = chosen.iloc[candidate_id]
                ptr = str(candidate.ptr)
                key = (phase, repeat, ptr)
                if key in existing:
                    continue
                log = mdir / "refine_logs" / f"{phase}_{repeat:02d}_order_{position:02d}_candidate_{candidate_id:02d}.log"
                info = execute(exe, matrix, ptr, log, env)
                row = {
                    "matrix": name, "candidate_id": candidate_id, "single_rank": int(candidate.single_rank),
                    "ptr": ptr, "phase": phase, "repeat": repeat, "order": position, **info,
                }
                rows.append(row)
                atomic_csv(long_path, rows, fields)
            print(f"[{name}] {phase} {repeat if repeat >= 0 else ''} complete ({len(chosen)} candidates)", flush=True)

        measured = pd.DataFrame(rows)
        measured["returncode"] = pd.to_numeric(measured.returncode, errors="coerce")
        measured["numerical_ms"] = pd.to_numeric(measured.numerical_ms, errors="coerce")
        measured = measured[(measured.phase == "measure") & (measured.returncode == 0) & measured.numerical_ms.notna()]
        candidate_stats = []
        for candidate in chosen.itertuples(index=False):
            values = measured[measured.ptr.astype(str) == str(candidate.ptr)].numerical_ms.to_numpy(float)
            if len(values) != REPEATS:
                continue
            low, high = bootstrap_median_ci(values, SEED + int(candidate.candidate_id))
            candidate_stats.append({
                "matrix": name, "candidate_id": int(candidate.candidate_id), "single_rank": int(candidate.single_rank),
                "ptr": str(candidate.ptr), "is_greedy_backward": int(candidate.is_greedy_backward),
                "is_model_oracle": int(candidate.is_model_oracle), "repeats": len(values),
                "median_numerical_ms": float(np.median(values)), "mean_numerical_ms": float(np.mean(values)),
                "std_numerical_ms": float(np.std(values, ddof=1)), "min_numerical_ms": float(np.min(values)),
                "max_numerical_ms": float(np.max(values)), "median_ci95_low_ms": low,
                "median_ci95_high_ms": high,
            })
        stats = pd.DataFrame(candidate_stats).sort_values("median_numerical_ms")
        stats.to_csv(mdir / "refine_candidate_stats.csv", index=False, float_format="%.6f")
        oracle = stats.iloc[0]
        greedy = stats[stats.is_greedy_backward == 1]
        model = stats[stats.is_model_oracle == 1]
        first_excluded = first[~first.ptr.astype(str).isin(chosen.ptr.astype(str))]
        all_stable.append({
            "matrix": name, "n": int(matrix_row.n), "base_blocks": int(matrix_row.base_blocks),
            "legal_schemes": int(matrix_row.scheme_count), "refined_candidates": len(chosen),
            "first_excluded_gap_pct": ((first_excluded.numerical_ms.min() / first.numerical_ms.min() - 1) * 100
                                       if len(first_excluded) else math.nan),
            "stable_gpu_oracle_ptr": oracle.ptr, "stable_gpu_oracle_median_ms": oracle.median_numerical_ms,
            "stable_gpu_oracle_ci95_low_ms": oracle.median_ci95_low_ms,
            "stable_gpu_oracle_ci95_high_ms": oracle.median_ci95_high_ms,
            "greedy_ptr": str(matrix_row.greedy_backward_ptr),
            "greedy_median_ms": greedy.iloc[0].median_numerical_ms if len(greedy) else math.nan,
            "greedy_regret_pct": ((greedy.iloc[0].median_numerical_ms / oracle.median_numerical_ms - 1) * 100
                                  if len(greedy) else math.nan),
            "model_oracle_ptr": str(matrix_row.model_oracle_ptr),
            "model_oracle_median_ms": model.iloc[0].median_numerical_ms if len(model) else math.nan,
            "model_oracle_regret_pct": ((model.iloc[0].median_numerical_ms / oracle.median_numerical_ms - 1) * 100
                                        if len(model) else math.nan),
        })
        pd.DataFrame(all_stable).to_csv(first_root / "stable_gpu_oracle_summary.csv", index=False, float_format="%.6f")
        print(f"[{name}] stable oracle median={oracle.median_numerical_ms:.6f} ms ptr={oracle.ptr}", flush=True)

    print(f"[done] {first_root / 'stable_gpu_oracle_summary.csv'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
