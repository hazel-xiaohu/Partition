#!/usr/bin/env python3
"""Consume one snapshot of ready matrices for the frozen Pro6000 generality840 study."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

SCRIPT = Path("/output/Partition/script")
sys.path.insert(0, str(SCRIPT))
from run_generality856_greedy_backward_exact import parse_log  # noqa: E402

DEFAULT_EXP = Path("/output/Partition/artifacts/generality840_backward_exact_rtx_pro6000_cuda12_8_v1")
DEFAULT_EXE = Path("/output/Partition/artifacts/greedy_ge1p2_structural30_main_8nb_backward_exact_rtx_pro6000_cuda12_8_v1/binaries/PanguLU_partition_sm120_cuda12_8_profile29_plain_direct_log_abcd")
DEFAULT_MODEL = Path("/output/Partition/artifacts/greedy_ge1p2_structural30_main_8nb_backward_exact_rtx_pro6000_cuda12_8_v1/binaries/pangulu_partition_xgb_v4_2_ABCD_plain_profile29_pro6000.h")
CUDA = Path("/output/toolchains/cuda-12.8")
MPI = Path("/openbayes/home/mpich-install")
CUOBJDUMP = CUDA / "bin/cuobjdump"

FIELDS = [
    "run_index", "matrix", "group", "nrows", "ncols", "nnz", "kind",
    "matrix_path", "path_source", "status", "returncode", "timed_out",
    "elapsed_s", "algorithm", "cost_model", "p", "max_num", "base_blocks",
    "selected_blocks", "candidates", "build_ms", "search_ms", "predicted_ms",
    "numerical_ms", "pipeline_ms", "symbolic_total_ms",
    "partition_decision_total_ms", "preprocessing_total_ms", "residual",
    "failure_hint", "gpu_name", "binary_sha256", "model_sha256", "log_path",
    "finished_at_utc", "matrix_cache_deleted", "package_dir_deleted",
    "cleanup_reclaimed_bytes",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def atomic_csv(path: Path, rows: list[dict]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: int(row["run_index"])))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def runtime_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = f"{CUDA / 'bin'}:{MPI / 'bin'}:{env.get('PATH', '')}"
    paths = [CUDA / "lib64", CUDA / "targets/x86_64-linux/lib", MPI / "lib"]
    env["LD_LIBRARY_PATH"] = ":".join(
        [*(str(path) for path in paths), env.get("LD_LIBRARY_PATH", "")]
    ).rstrip(":")
    env.update({
        "PANGULU_PARTITION_MODEL_MODE": "exact",
        "PANGULU_PARTITION_ALGORITHM": "greedy_backward_cached",
        "PANGULU_PARTITION_BACKWARD_MODEL": "v4_2",
        "PANGULU_PARTITION_CPU_THREADS": "8",
        "PANGULU_PARTITION_VERBOSE": "0",
        "PANGULU_PARTITION_V42_FAST_FEATURES": "1",
        "PANGULU_PARTITION_V42_BATCH": "1",
        "PANGULU_PARTITION_SORTED_PANEL_FAST": "1",
        "PANGULU_PARTITION_V42_PANEL_BATCH": "0",
    })
    for key in ("PANGULU_PARTITION_JOINT_SHADOW", "PANGULU_PARTITION_INTERVAL_CACHE_SHADOW"):
        env.pop(key, None)
    return env


def check_contract(exe: Path, model: Path) -> tuple[str, str, str]:
    if not exe.is_file() or not model.is_file():
        raise SystemExit("missing frozen Pro6000 binary or model header")
    header = model.read_text(encoding="utf-8", errors="replace")
    if "RTX_PRO_6000_BLACKWELL" not in header:
        raise SystemExit("model header is not the frozen RTX Pro6000 model")
    dump = subprocess.run(
        [str(CUOBJDUMP), "--dump-ptx", str(exe)], text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    targets = set(re.findall(r"^\.target\s+(sm_\d+)", dump.stdout, re.M))
    versions = set(re.findall(r"^\.version\s+(\S+)", dump.stdout, re.M))
    if dump.returncode or "sm_120" not in targets or "8.7" not in versions:
        raise SystemExit(f"invalid binary contract: targets={targets}, PTX={versions}")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True,
    ).strip()
    if "RTX PRO 6000" not in gpu:
        raise SystemExit(f"wrong GPU: {gpu}")
    return gpu, sha256(exe), sha256(model)


def write_summary(exp: Path, manifest: list[dict], rows: list[dict]) -> dict:
    counts = Counter(row.get("status", "") for row in rows)
    terminal = {"OK", "FAILED", "TIMEOUT", "DOWNLOAD_FAILED"}
    complete = {row["matrix"] for row in rows if row.get("status") in terminal}
    summary = {
        "cohort_size": len(manifest),
        "recorded_rows": len(rows),
        "unique_recorded_matrices": len({row["matrix"] for row in rows}),
        "terminal_matrices": len(complete),
        "pending_matrices": len(manifest) - len(complete),
        "status_counts": dict(sorted(counts.items())),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (exp / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def cleanup_successful_input(exp: Path, meta: dict, matrix_path: Path) -> dict[str, int]:
    """Delete only this experiment's validated cache/package after OK is durable."""
    cache_root = (exp / "matrices").resolve()
    package_root = (exp / "prefetch_segments").resolve()
    if matrix_path.parent.resolve() != cache_root:
        raise RuntimeError(f"refusing cleanup outside matrix cache: {matrix_path}")

    reclaimed = 0
    matrix_deleted = 0
    if matrix_path.is_symlink():
        matrix_path.unlink()
        matrix_deleted = 1
    elif matrix_path.is_file():
        reclaimed += matrix_path.stat().st_size
        matrix_path.unlink()
        matrix_deleted = 1

    group_dir = meta.get("group", "").replace("/", "_")
    package_dir = package_root / group_dir / meta["matrix"]
    package_deleted = 0
    if package_dir.is_dir():
        resolved = package_dir.resolve()
        if package_root not in resolved.parents:
            raise RuntimeError(f"refusing cleanup outside package root: {package_dir}")
        reclaimed += sum(path.stat().st_size for path in package_dir.rglob("*") if path.is_file())
        shutil.rmtree(package_dir)
        package_deleted = 1
        try:
            package_dir.parent.rmdir()
        except OSError:
            pass
    return {
        "matrix_cache_deleted": matrix_deleted,
        "package_dir_deleted": package_deleted,
        "cleanup_reclaimed_bytes": reclaimed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, default=DEFAULT_EXP)
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--max-matrices", type=int, default=0)
    parser.add_argument("--delete-after-ok", action="store_true")
    args = parser.parse_args()

    exp = args.experiment
    manifest = read_csv(exp / "run_manifest_with_catalog.csv")
    if len(manifest) != 840 or len({row["matrix"] for row in manifest}) != 840:
        raise SystemExit(f"expected frozen 840-matrix manifest, got {len(manifest)}")
    gpu, binary_hash, model_hash = check_contract(args.exe, args.model)
    status_path = exp / "run_status.csv"
    rows = read_csv(status_path)
    by_name = {row["matrix"]: row for row in rows}
    terminal = {"OK", "FAILED", "TIMEOUT", "DOWNLOAD_FAILED"}
    done = {name for name, row in by_name.items() if row.get("status") in terminal}
    cache = exp / "matrices"
    logs = exp / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    ready = []
    for meta in manifest:
        name = meta["matrix"]
        matrix_path = cache / f"{name}.mtx"
        if name not in done and matrix_path.exists() and matrix_path.stat().st_size > 0:
            ready.append((int(meta["run_index"]), meta, matrix_path))
    ready.sort(key=lambda item: item[0])
    if args.max_matrices > 0:
        ready = ready[:args.max_matrices]
    print(f"ready-snapshot ready={len(ready)} terminal={len(done)} pending={840-len(done)}", flush=True)
    env = runtime_env()

    for ordinal, (index, meta, matrix_path) in enumerate(ready, 1):
        name = meta["matrix"]
        row = {key: "" for key in FIELDS}
        for key in ("run_index", "matrix", "group", "nrows", "ncols", "nnz", "kind"):
            row[key] = meta.get(key, "")
        row.update({
            "matrix_path": str(matrix_path),
            "path_source": "local_reuse_symlink" if matrix_path.is_symlink() else "validated_prefetch_cache",
            "gpu_name": gpu,
            "binary_sha256": binary_hash,
            "model_sha256": model_hash,
        })
        log_path = logs / f"{index:04d}_{name}.log"
        print(f"[{index}/840] RUN {name} snapshot={ordinal}/{len(ready)}", flush=True)
        started = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(
                [str(args.exe), "-F", str(matrix_path)], stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                env=env, timeout=args.timeout,
            )
            output, returncode = proc.stdout, proc.returncode
        except subprocess.TimeoutExpired as error:
            output = error.stdout or ""
            if isinstance(output, bytes):
                output = output.decode(errors="replace")
            output += "\nTIMEOUT\n"
            returncode, timed_out = 124, True
        elapsed = time.monotonic() - started
        log_path.write_text(output, encoding="utf-8", errors="replace")
        parsed = parse_log(output)
        row.update(parsed)
        row.update({
            "returncode": returncode,
            "timed_out": int(timed_out),
            "elapsed_s": elapsed,
            "log_path": str(log_path),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        })
        if timed_out:
            row.update(status="TIMEOUT", failure_hint="timeout")
        elif returncode == 0 and "numerical_ms" in parsed and "pipeline_ms" in parsed:
            row["status"] = "OK"
        else:
            row["status"] = "FAILED"
            if not row.get("failure_hint"):
                row["failure_hint"] = "nonzero_return_or_missing_required_time"
        by_name[name] = row
        # Persist the successful result before removing any recoverable input.
        atomic_csv(status_path, list(by_name.values()))
        if row["status"] == "OK" and args.delete_after_ok:
            try:
                row.update(cleanup_successful_input(exp, meta, matrix_path))
            except Exception as error:
                row["failure_hint"] = f"cleanup_failed:{error}"
            by_name[name] = row
            atomic_csv(status_path, list(by_name.values()))
        summary = write_summary(exp, manifest, list(by_name.values()))
        print(
            f"[{index}/840] {row['status']} {name} numerical_ms={row.get('numerical_ms','')} "
            f"pipeline_ms={row.get('pipeline_ms','')} elapsed_s={elapsed:.2f} "
            f"terminal={summary['terminal_matrices']}/840 "
            f"cache_deleted={row.get('matrix_cache_deleted','')} "
            f"reclaimed_bytes={row.get('cleanup_reclaimed_bytes','')}",
            flush=True,
        )

    print(json.dumps(write_summary(exp, manifest, list(by_name.values())), indent=2), flush=True)


if __name__ == "__main__":
    main()
