#!/usr/bin/env python3
"""Screen the existing fixed-NB oracle catalog with frozen profile29 greedy."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO = Path("/output/Partition")
sys.path.insert(0, str(REPO / "script"))
from run_generality856_greedy_backward_exact import ensure_matrix, parse_log  # noqa: E402

NBS = tuple(range(2048, 16385, 2048))
EXPECTED_SHA256 = "5156b94d61e2eba242a088a1acdecc0392e1fb3f429accf39a1ea2210605b632"
EXPECTED_COST_MODEL = "v4_2_abcd_direct_log_mixed_suffix_interval_cached"
FIELDS = [
    "matrix", "group", "oracle_nb", "fixed_oracle_numerical_ms",
    "greedy_status", "returncode", "elapsed_s", "greedy_numerical_ms",
    "greedy_pipeline_ms", "greedy_predicted_ms", "greedy_search_ms",
    "speedup_fixed_over_greedy", "qualified_ge_1p4", "algorithm", "cost_model",
    "p", "max_num", "matrix_path", "path_source", "log_path", "source",
    "finished_at_utc", "failure_hint",
]


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=REPO / "artifacts/greedy_speedup_ge1p4_by_fixed_nb_h100_v1")
    parser.add_argument("--oracle", type=Path, default=REPO / "artifacts/fixed_nb_oracle_balanced40_h100_v1/screened_oracles.csv")
    parser.add_argument("--seed", type=Path, default=REPO / "artifacts/balanced39_greedy_vs_fixed_nb_oracle_h100_v1/comparison_by_matrix.csv")
    parser.add_argument("--exe", type=Path, default=REPO / "artifacts/model_deployment_profile29_plain_20260816/PanguLU_output_matrices.profile29_h100_sm90_cuda12.1")
    parser.add_argument("--target", type=int, default=3)
    parser.add_argument("--min-speedup", type=float, default=1.4)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--base-url", default="http://sparse-files.engr.tamu.edu/MM")
    return parser.parse_args()


def read_csv(path: Path):
    if not path.exists():
        return []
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


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def local_index(extra: Path):
    roots = [
        extra,
        REPO / "artifacts/fixed_nb_oracle_balanced40_h100_v1",
        REPO / "artifacts/case_study16_candidate_download_20260814/matrices",
        REPO / "test/exhaustic",
        Path("/output/LBLU-main/matrix"),
        Path("/output/PanguLU-main/matrix"),
        Path("/output/Profiliing/matrix"),
    ]
    result = {}
    for root in roots:
        if root.exists():
            for path in root.rglob("*.mtx"):
                if path.is_file() and path.stat().st_size > 0:
                    result.setdefault(path.stem, str(path))
    return result


def catalog_groups():
    result = {}
    catalog = REPO / "artifacts/generality856_greedy_backward_exact_abcd_h100_20260812/run_manifest_with_catalog.csv"
    for row in read_csv(catalog):
        if row.get("group"):
            result[row["matrix"]] = row["group"]
    return result


def compatible(parsed):
    return (parsed.get("algorithm") == "greedy_backward_cached"
            and parsed.get("cost_model") == EXPECTED_COST_MODEL
            and int(parsed.get("p", 0)) == 2048
            and int(parsed.get("max_num", 0)) == 8
            and parsed.get("numerical_ms") not in (None, ""))


def write_state(out: Path, rows, target: int, minimum: float):
    rows.sort(key=lambda row: (int(row["oracle_nb"]), row["finished_at_utc"], row["matrix"]))
    atomic_csv(out / "screening_results.csv", rows, FIELDS)
    qualified = defaultdict(list)
    for row in rows:
        try:
            if row["greedy_status"] == "OK" and float(row["speedup_fixed_over_greedy"]) >= minimum:
                qualified[int(row["oracle_nb"])].append(row)
        except (TypeError, ValueError):
            pass
    selected = []
    progress = []
    for nb in NBS:
        chosen = qualified[nb][:target]
        for rank, row in enumerate(chosen, 1):
            selected.append({"oracle_nb": nb, "rank_in_bucket": rank, **row})
        progress.append({
            "oracle_nb": nb,
            "qualified": len(qualified[nb]),
            "selected": len(chosen),
            "target": target,
            "remaining": max(0, target - len(chosen)),
            "screened": sum(int(row["oracle_nb"]) == nb for row in rows),
        })
    atomic_csv(out / "selected_3_per_nb.csv", selected, ["oracle_nb", "rank_in_bucket"] + FIELDS)
    atomic_csv(out / "bucket_progress.csv", progress,
               ["oracle_nb", "qualified", "selected", "target", "remaining", "screened"])
    state = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "minimum_speedup": minimum,
        "target_per_bucket": target,
        "complete": all(row["remaining"] == 0 for row in progress),
        "progress": progress,
    }
    temp = out / "progress.json.tmp"
    temp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    temp.replace(out / "progress.json")
    return progress


def main():
    args = arguments()
    args.out.mkdir(parents=True, exist_ok=True)
    logs = args.out / "logs"
    matrices = args.out / "matrices"
    logs.mkdir(exist_ok=True)
    matrices.mkdir(exist_ok=True)
    if sha256(args.exe) != EXPECTED_SHA256:
        raise SystemExit("frozen binary SHA-256 mismatch")

    oracle_rows = read_csv(args.oracle)
    oracle_by_matrix = {}
    for row in oracle_rows:
        oracle_by_matrix.setdefault(row["matrix"], row)
    groups = catalog_groups()
    rows = read_csv(args.out / "screening_results.csv")
    done = {row["matrix"] for row in rows}

    # Seed with the already measured balanced-39 comparison.
    if not rows:
        for seed in read_csv(args.seed):
            speedup = float(seed["numerical_speedup_fixed_over_greedy"])
            rows.append({
                "matrix": seed["matrix"], "group": seed["group"],
                "oracle_nb": int(seed["fixed_oracle_nb"]),
                "fixed_oracle_numerical_ms": float(seed["fixed_oracle_numerical_ms"]),
                "greedy_status": "OK", "greedy_numerical_ms": float(seed["greedy_numerical_ms"]),
                "greedy_pipeline_ms": float(seed["greedy_pipeline_ms"]),
                "greedy_predicted_ms": float(seed["greedy_predicted_ms"]),
                "greedy_search_ms": float(seed["greedy_search_ms"]),
                "speedup_fixed_over_greedy": speedup,
                "qualified_ge_1p4": int(speedup >= args.min_speedup),
                "algorithm": "greedy_backward_cached", "cost_model": EXPECTED_COST_MODEL,
                "p": 2048, "max_num": 8, "source": "balanced39_seed",
                "finished_at_utc": "2026-08-17T00:00:00+00:00",
            })
        done = {row["matrix"] for row in rows}
        write_state(args.out, rows, args.target, args.min_speedup)

    index = local_index(matrices)
    env = os.environ.copy()
    env.update(PANGULU_PARTITION_MODEL_MODE="exact",
               PANGULU_PARTITION_ALGORITHM="greedy_backward_cached",
               PANGULU_PARTITION_BACKWARD_MODEL="v4_2",
               PANGULU_PARTITION_CPU_THREADS="8",
               PANGULU_PARTITION_VERBOSE="0")
    env.pop("PANGULU_PARTITION_JOINT_SHADOW", None)

    while True:
        progress = write_state(args.out, rows, args.target, args.min_speedup)
        deficits = {int(row["oracle_nb"]): int(row["remaining"]) for row in progress if row["remaining"]}
        if not deficits:
            print("[TARGET-REACHED] all buckets have three >=1.4x matrices", flush=True)
            return
        candidates = [row for row in oracle_by_matrix.values()
                      if row["matrix"] not in done and int(row["oracle_nb"]) in deficits]
        if not candidates:
            print(f"[EXISTING-ORACLES-EXHAUSTED] deficits={deficits}", flush=True)
            return
        # Prefer local files, then the scarcest oracle bucket and shorter oracle runs.
        available = defaultdict(int)
        for row in candidates:
            available[int(row["oracle_nb"])] += 1
        candidates.sort(key=lambda row: (
            0 if row["matrix"] in index else 1,
            available[int(row["oracle_nb"])],
            -deficits[int(row["oracle_nb"])],
            float(row["oracle_numerical_ms"]), row["matrix"],
        ))
        candidate = candidates[0]
        matrix = candidate["matrix"]
        nb = int(candidate["oracle_nb"])
        group = candidate.get("group") or groups.get(matrix, "")
        print(f"[candidate] {matrix} oracle_nb={nb} deficits={deficits}", flush=True)
        base = {
            "matrix": matrix, "group": group, "oracle_nb": nb,
            "fixed_oracle_numerical_ms": float(candidate["oracle_numerical_ms"]),
            "source": "existing_fixed_oracle_catalog",
        }
        try:
            matrix_path, path_source = ensure_matrix(
                matrix, {"group": group} if group else {}, matrices, index,
                args.base_url, 3)
        except Exception as error:
            row = {**base, "greedy_status": "DOWNLOAD_FAILED", "failure_hint": str(error),
                   "finished_at_utc": datetime.now(timezone.utc).isoformat()}
            rows.append(row)
            done.add(matrix)
            write_state(args.out, rows, args.target, args.min_speedup)
            print(f"[DOWNLOAD_FAILED] {matrix}: {error}", flush=True)
            continue
        log = logs / f"{matrix}.log"
        started = time.monotonic()
        try:
            process = subprocess.run([str(args.exe), "-F", matrix_path],
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, errors="replace", env=env,
                                     timeout=args.timeout)
            text, returncode, status = process.stdout, process.returncode, "FAILED"
        except subprocess.TimeoutExpired as error:
            text = error.stdout or ""
            if isinstance(text, bytes):
                text = text.decode(errors="replace")
            text += "\nTIMEOUT\n"
            returncode, status = 124, "TIMEOUT"
        elapsed = time.monotonic() - started
        log.write_text(text, encoding="utf-8")
        parsed = parse_log(text)
        if returncode == 0 and compatible(parsed):
            status = "OK"
        elif returncode == 0:
            status = "CONFIG_MISMATCH"
        greedy_ms = parsed.get("numerical_ms", "")
        speedup = (float(candidate["oracle_numerical_ms"]) / float(greedy_ms)
                   if status == "OK" else "")
        row = {
            **base, **parsed, "greedy_status": status, "returncode": returncode,
            "elapsed_s": elapsed, "greedy_numerical_ms": greedy_ms,
            "greedy_pipeline_ms": parsed.get("pipeline_ms", ""),
            "greedy_predicted_ms": parsed.get("predicted_ms", ""),
            "greedy_search_ms": parsed.get("search_ms", ""),
            "speedup_fixed_over_greedy": speedup,
            "qualified_ge_1p4": int(status == "OK" and speedup >= args.min_speedup),
            "matrix_path": matrix_path, "path_source": path_source,
            "log_path": str(log),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        rows.append(row)
        done.add(matrix)
        index[matrix] = matrix_path
        progress = write_state(args.out, rows, args.target, args.min_speedup)
        print(f"[{status}] {matrix} oracle_nb={nb} fixed_ms={base['fixed_oracle_numerical_ms']:.6f} "
              f"greedy_ms={greedy_ms} speedup={speedup} qualified={row['qualified_ge_1p4']}",
              flush=True)


if __name__ == "__main__":
    main()
