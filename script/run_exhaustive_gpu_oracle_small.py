#!/usr/bin/env python3
"""Enumerate small mixed-size partition schemes and measure true GPU numerical oracle regret.

For each matrix with number of legal schemes <= max-schemes, this script enumerates every
valid ptr[] under base block P and MAX_NUM, runs PanguLU numerical on each scheme via -N/-P,
and reports the GPU-measured oracle plus regrets of greedy_backward and model-oracle ptr[].
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

NUM_RE = re.compile(r"the numerical time is\s+([0-9.eE+-]+)\s+s")
PIPE_RE = re.compile(r"wall_clock pipeline_total_ms=([0-9.eE+-]+)")
PART_RE = re.compile(r"wall_clock partition_decision_total_ms=([0-9.eE+-]+)")
SYM_RE = re.compile(r"wall_clock symbolic_total_ms=([0-9.eE+-]+)")
ERR_RE = re.compile(r"error is\s+([0-9.eE+-]+)")

DEFAULT_MATRICES = [
    "/output/Partition/artifacts/external_nb_allowlist_v1/matrices/cryg10000.mtx",
    "/output/Partition/artifacts/external_nb_allowlist_v1/matrices/bundle1.mtx",
    "/output/Partition/artifacts/external_nb_allowlist_v1/matrices/cage10.mtx",
    "/output/Partition/artifacts/external_nb_allowlist_v1/matrices/vibrobox.mtx",
]


def matrix_shape(path: Path) -> Tuple[int, int, int]:
    with path.open("r", errors="ignore") as f:
        for line in f:
            if not line.strip() or line.startswith("%"):
                continue
            a = line.split()
            if len(a) >= 3:
                return int(a[0]), int(a[1]), int(a[2])
    raise RuntimeError(f"could not parse Matrix Market shape: {path}")


def scheme_count(base_blocks: int, max_width: int) -> int:
    dp = [0] * (base_blocks + 1)
    dp[0] = 1
    for i in range(1, base_blocks + 1):
        dp[i] = sum(dp[max(0, i - max_width):i])
    return dp[base_blocks]


def enumerate_group_widths(base_blocks: int, max_width: int) -> Iterable[List[int]]:
    cur: List[int] = []
    def rec(rem: int):
        if rem == 0:
            yield list(cur)
            return
        for w in range(1, min(max_width, rem) + 1):
            cur.append(w)
            yield from rec(rem - w)
            cur.pop()
    yield from rec(base_blocks)


def widths_to_ptr(widths: List[int], n: int, p: int) -> List[int]:
    ptr = [0]
    acc = 0
    for w in widths:
        acc += w
        pos = min(acc * p, n)
        if pos != ptr[-1]:
            ptr.append(pos)
    if ptr[-1] != n:
        ptr.append(n)
    return ptr


def ptr_key(ptr: List[int]) -> str:
    return ";".join(str(x) for x in ptr)


def parse_log(text: str) -> Dict[str, Optional[float]]:
    def one(rx):
        m = rx.search(text)
        if not m:
            return None
        try:
            return float(m.group(1))
        except ValueError:
            # Successful runs can print ``error is -`` when residual
            # checking is disabled. Treat that placeholder as unavailable.
            return None
    return {
        "numerical_ms": (one(NUM_RE) * 1000.0 if one(NUM_RE) is not None else None),
        "pipeline_ms": one(PIPE_RE),
        "partition_ms": one(PART_RE),
        "symbolic_ms": one(SYM_RE),
        "residual": one(ERR_RE),
    }


def run_cmd(exe: Path, matrix: Path, out_log: Path, env: Dict[str, str], ptr: Optional[List[int]] = None, timeout: int = 1800) -> Dict[str, object]:
    cmd = [str(exe), "-F", str(matrix)]
    if ptr is not None:
        cmd += ["-N", str(len(ptr) - 2), "-P", ",".join(map(str, ptr))]
    t0 = time.time()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, timeout=timeout)
    elapsed = time.time() - t0
    out_log.write_text(proc.stdout, errors="ignore")
    parsed = parse_log(proc.stdout)
    parsed.update({"returncode": proc.returncode, "wall_elapsed_s": elapsed, "log": str(out_log)})
    return parsed


def read_ptr_audit(path: Path) -> Optional[List[int]]:
    if not path.exists():
        return None
    ptr: List[int] = []
    with path.open() as f:
        r = csv.DictReader(f)
        for row in r:
            ptr.append(int(row["ptr"]))
    return ptr if ptr else None


def read_model_oracle_ptr(audit_csv: Path) -> Optional[List[int]]:
    if not audit_csv.exists():
        return None
    best = None
    with audit_csv.open() as f:
        r = csv.DictReader(f)
        for row in r:
            pred = float(row.get("predicted_ms", "inf"))
            ptr_s = row.get("ptr", "")
            if not ptr_s:
                continue
            ptr = [int(x) for x in ptr_s.split(";") if x != ""]
            if best is None or pred < best[0]:
                best = (pred, ptr)
    return best[1] if best else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default="/openbayes/home/Partition/test/PanguLU_output_matrices")
    ap.add_argument("--out", default="/openbayes/home/Partition/artifacts/exhaustive_gpu_oracle_20260812/schemes_le_64")
    ap.add_argument("--p", type=int, default=2048)
    ap.add_argument("--max-num", type=int, default=8)
    ap.add_argument("--max-schemes", type=int, default=64)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--matrix", action="append", default=[])
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    exe = Path(args.exe)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    matrices = [Path(x) for x in (args.matrix or DEFAULT_MATRICES)]

    summary_rows = []
    base_env = os.environ.copy()
    base_env.setdefault("PANGULU_PARTITION_ALGORITHM", "greedy_backward")
    base_env.setdefault("PANGULU_PARTITION_THRESHOLD", "0.05")

    for matrix in matrices:
        name = matrix.stem
        mdir = out / name
        logs = mdir / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        rows_path = mdir / "gpu_scheme_results.csv"
        nrows, ncols, nnz = matrix_shape(matrix)
        if nrows != ncols:
            print(f"[skip] {name}: not square {nrows}x{ncols}", flush=True)
            continue
        base_blocks = math.ceil(nrows / args.p)
        cnt = scheme_count(base_blocks, args.max_num)
        if cnt > args.max_schemes:
            print(f"[skip] {name}: base_blocks={base_blocks} schemes={cnt} > {args.max_schemes}", flush=True)
            continue
        print(f"[matrix] {name}: n={nrows} nnz={nnz} base_blocks={base_blocks} schemes={cnt}", flush=True)

        # Capture greedy_backward ptr.
        greedy_ptr_csv = mdir / "greedy_backward_ptr.csv"
        greedy_env = base_env.copy()
        greedy_env["PANGULU_PARTITION_ALGORITHM"] = "greedy_backward"
        greedy_env["PANGULU_PARTITION_PTR_AUDIT"] = str(greedy_ptr_csv)
        greedy_info = run_cmd(exe, matrix, logs / "greedy_backward.log", greedy_env, None, args.timeout)
        greedy_ptr = read_ptr_audit(greedy_ptr_csv)
        print(f"  greedy ptr={ptr_key(greedy_ptr) if greedy_ptr else 'MISSING'} num_ms={greedy_info.get('numerical_ms')}", flush=True)

        # Capture model exhaustive oracle ptr.
        exhaustive_audit = mdir / "model_exhaustive_audit.csv"
        exhaustive_ptr_csv = mdir / "model_exhaustive_ptr.csv"
        ex_env = base_env.copy()
        ex_env["PANGULU_PARTITION_ALGORITHM"] = "exhaustive_mixed_oracle"
        ex_env["PANGULU_PARTITION_EXHAUSTIVE_AUDIT"] = str(exhaustive_audit)
        ex_env["PANGULU_PARTITION_EXHAUSTIVE_MAX_SCHEMES"] = str(max(args.max_schemes, cnt))
        ex_env["PANGULU_PARTITION_PTR_AUDIT"] = str(exhaustive_ptr_csv)
        ex_info = run_cmd(exe, matrix, logs / "model_exhaustive_oracle.log", ex_env, None, args.timeout)
        model_ptr = read_model_oracle_ptr(exhaustive_audit) or read_ptr_audit(exhaustive_ptr_csv)
        print(f"  model-oracle ptr={ptr_key(model_ptr) if model_ptr else 'MISSING'} num_ms={ex_info.get('numerical_ms')}", flush=True)

        existing = {}
        if args.resume and rows_path.exists():
            with rows_path.open() as f:
                for row in csv.DictReader(f):
                    existing[row["ptr"]] = row
        fieldnames = [
            "matrix", "scheme_id", "n", "nnz", "base_blocks", "scheme_count", "widths", "ptr", "num_blocks",
            "returncode", "numerical_ms", "pipeline_ms", "symbolic_ms", "partition_ms", "residual", "wall_elapsed_s", "log",
            "is_greedy_backward", "is_model_oracle"
        ]
        def checkpoint(rows):
            temp = rows_path.with_suffix(rows_path.suffix + ".tmp")
            with temp.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(rows)
            temp.replace(rows_path)

        all_rows = []
        sid = 0
        for widths in enumerate_group_widths(base_blocks, args.max_num):
            ptr = widths_to_ptr(widths, nrows, args.p)
            key = ptr_key(ptr)
            scheme_log = logs / f"scheme_{sid:05d}.log"
            if key in existing and existing[key].get("numerical_ms"):
                row = existing[key]
            elif args.resume and scheme_log.exists():
                # Recover completed measurements even if interruption happened
                # before the per-matrix CSV checkpoint was written.
                text = scheme_log.read_text(errors="ignore")
                info = parse_log(text)
                failed = any(token in text for token in (
                    "Segmentation fault", "cuda malloc error",
                    "restore the matrix error", "TIMEOUT",
                ))
                if info.get("numerical_ms") is not None and not failed:
                    info.update({"returncode": 0, "wall_elapsed_s": "", "log": str(scheme_log)})
                else:
                    info = run_cmd(exe, matrix, scheme_log, base_env, ptr, args.timeout)
                row = {
                    "matrix": name, "scheme_id": sid, "n": nrows, "nnz": nnz, "base_blocks": base_blocks,
                    "scheme_count": cnt, "widths": ";".join(map(str, widths)), "ptr": key, "num_blocks": len(ptr) - 1,
                    **{k: info.get(k) for k in ["returncode", "numerical_ms", "pipeline_ms", "symbolic_ms", "partition_ms", "residual", "wall_elapsed_s", "log"]},
                }
            else:
                info = run_cmd(exe, matrix, scheme_log, base_env, ptr, args.timeout)
                row = {
                    "matrix": name, "scheme_id": sid, "n": nrows, "nnz": nnz, "base_blocks": base_blocks,
                    "scheme_count": cnt, "widths": ";".join(map(str, widths)), "ptr": key, "num_blocks": len(ptr) - 1,
                    **{k: info.get(k) for k in ["returncode", "numerical_ms", "pipeline_ms", "symbolic_ms", "partition_ms", "residual", "wall_elapsed_s", "log"]},
                }
            row["is_greedy_backward"] = int(greedy_ptr is not None and key == ptr_key(greedy_ptr))
            row["is_model_oracle"] = int(model_ptr is not None and key == ptr_key(model_ptr))
            all_rows.append(row)
            sid += 1
            if sid % 16 == 0 or sid == cnt:
                checkpoint(all_rows)
                print(f"  schemes {sid}/{cnt}", flush=True)
        checkpoint(all_rows)

        valid = [r for r in all_rows if str(r.get("returncode")) == "0" and r.get("numerical_ms") not in (None, "")]
        valid = [r for r in valid if math.isfinite(float(r["numerical_ms"]))]
        oracle = min(valid, key=lambda r: float(r["numerical_ms"])) if valid else None
        greedy = next((r for r in valid if str(r.get("is_greedy_backward")) == "1"), None)
        model = next((r for r in valid if str(r.get("is_model_oracle")) == "1"), None)
        def regret(r):
            if not oracle or not r:
                return None
            return (float(r["numerical_ms"]) - float(oracle["numerical_ms"])) / float(oracle["numerical_ms"]) * 100.0
        summary = {
            "matrix": name, "n": nrows, "nnz": nnz, "base_blocks": base_blocks, "scheme_count": cnt,
            "valid_schemes": len(valid),
            "gpu_oracle_ptr": oracle["ptr"] if oracle else "",
            "gpu_oracle_numerical_ms": oracle["numerical_ms"] if oracle else "",
            "greedy_backward_ptr": ptr_key(greedy_ptr) if greedy_ptr else "",
            "greedy_backward_numerical_ms": greedy["numerical_ms"] if greedy else "",
            "greedy_backward_gpu_regret_pct": regret(greedy),
            "model_oracle_ptr": ptr_key(model_ptr) if model_ptr else "",
            "model_oracle_numerical_ms": model["numerical_ms"] if model else "",
            "model_oracle_gpu_regret_pct": regret(model),
        }
        summary_rows.append(summary)
        with (mdir / "gpu_oracle_summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary.keys()))
            w.writeheader(); w.writerow(summary)
        print(f"  GPU oracle num_ms={summary['gpu_oracle_numerical_ms']} greedy_regret={summary['greedy_backward_gpu_regret_pct']} model_regret={summary['model_oracle_gpu_regret_pct']}", flush=True)

    if summary_rows:
        sp = out / "gpu_oracle_regret_summary.csv"
        with sp.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader(); w.writerows(summary_rows)
        print(f"[done] wrote {sp}", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
