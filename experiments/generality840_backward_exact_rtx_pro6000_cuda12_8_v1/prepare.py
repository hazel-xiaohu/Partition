#!/usr/bin/env python3
"""Freeze the H100-OK 840 cohort and stage dimension-validated local matrices."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

SOURCE = Path("/output/Partition/artifacts/generality856_greedy_backward_exact_abcd_h100_20260812/run_status.csv")
OUT = Path("/output/Partition/artifacts/generality840_backward_exact_rtx_pro6000_cuda12_8_v1")
EXE = Path("/output/Partition/artifacts/greedy_ge1p2_structural30_main_8nb_backward_exact_rtx_pro6000_cuda12_8_v1/binaries/PanguLU_partition_sm120_cuda12_8_profile29_plain_direct_log_abcd")
MODEL = Path("/output/Partition/artifacts/greedy_ge1p2_structural30_main_8nb_backward_exact_rtx_pro6000_cuda12_8_v1/binaries/pangulu_partition_xgb_v4_2_ABCD_plain_profile29_pro6000.h")
ROOTS = [
    Path("/output/Partition/test/exhaustic"),
    Path("/output/LBLU-main/test/exhaustic"),
    Path("/output/Partition/artifacts"),
    Path("/output/PanguLU-main/matrix"),
    Path("/output/PanguLU-main/test"),
    Path("/output/Profiliing"),
]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dimensions(path: Path) -> tuple[int, int] | None:
    try:
        with path.open("rt", encoding="utf-8", errors="replace") as stream:
            if not stream.readline().lower().startswith("%%matrixmarket"):
                return None
            for line in stream:
                line = line.strip()
                if line and not line.startswith("%"):
                    values = line.split()
                    return int(values[0]), int(values[1])
    except Exception:
        return None
    return None


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "matrices"
    cache.mkdir(exist_ok=True)
    with SOURCE.open(newline="", encoding="utf-8") as stream:
        source_reader = csv.DictReader(stream)
        source_fields = list(source_reader.fieldnames or [])
        source_rows = list(source_reader)
    ok = sorted((row for row in source_rows if row.get("status") == "OK"), key=lambda row: int(row["run_index"]))
    timeout = sorted(row["matrix"] for row in source_rows if row.get("status") == "TIMEOUT")
    if len(ok) != 840 or len({row["matrix"] for row in ok}) != 840:
        raise SystemExit(f"expected exactly 840 unique H100 OK matrices, got {len(ok)}")
    if any(row["nrows"] != row["ncols"] for row in ok):
        raise SystemExit("non-square matrix found in frozen H100 OK cohort")

    source_copy = OUT / "source_h100_ok840.csv"
    write_csv(source_copy, ok, source_fields)
    manifest = []
    for new_index, row in enumerate(ok, 1):
        manifest.append({
            "run_index": new_index,
            "original_h100_run_index": row["run_index"],
            "matrix": row["matrix"],
            "group": row["group"],
            "nrows": row["nrows"],
            "ncols": row["ncols"],
            "nnz": row["nnz"],
            "kind": row["kind"],
        })
    manifest_fields = ["run_index", "original_h100_run_index", "matrix", "group", "nrows", "ncols", "nnz", "kind"]
    manifest_path = OUT / "run_manifest_with_catalog.csv"
    write_csv(manifest_path, manifest, manifest_fields)

    names = {row["matrix"] for row in manifest}
    candidates: dict[str, list[Path]] = defaultdict(list)
    for row in ok:
        path = Path(row.get("matrix_path", ""))
        if path.is_file():
            candidates[row["matrix"]].append(path)
    for root in ROOTS:
        if not root.exists():
            continue
        for path in root.rglob("*.mtx"):
            if path.stem in names and OUT not in path.parents:
                candidates[path.stem].append(path)

    reused = []
    for row in manifest:
        name = row["matrix"]
        expected = int(row["nrows"]), int(row["ncols"])
        valid = []
        seen = set()
        for path in candidates.get(name, []):
            try:
                resolved = path.resolve(strict=True)
            except OSError:
                continue
            if resolved in seen:
                continue
            seen.add(resolved)
            if resolved.stat().st_size > 0 and dimensions(resolved) == expected:
                valid.append(resolved)
        final = cache / f"{name}.mtx"
        if valid and not final.exists():
            final.symlink_to(valid[0])
        if final.exists() and dimensions(final) == expected:
            reused.append({
                "run_index": row["run_index"], "matrix": name,
                "matrix_path": str(final), "resolved_source": str(final.resolve()),
                "nrows": row["nrows"], "ncols": row["ncols"],
            })
    write_csv(OUT / "local_reuse.csv", reused, ["run_index", "matrix", "matrix_path", "resolved_source", "nrows", "ncols"])

    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True,
    ).strip()
    config = {
        "schema": "generality840_backward_exact_rtx_pro6000_cuda12_8_v1",
        "hardware_id": "RTX_PRO_6000_BLACKWELL",
        "gpu_name": gpu,
        "cohort_definition": "status == OK in frozen H100 generality856 terminal run_status",
        "cohort_size": 840,
        "excluded_h100_timeout_count": len(timeout),
        "excluded_h100_timeout_matrices": timeout,
        "source_h100_status": str(SOURCE),
        "source_h100_status_sha256": digest(SOURCE),
        "source_h100_ok840": str(source_copy),
        "cohort_manifest": str(manifest_path),
        "cohort_manifest_sha256": digest(manifest_path),
        "local_reuse_count": len(reused),
        "binary": str(EXE),
        "binary_sha256": digest(EXE),
        "model_header": str(MODEL),
        "model_header_sha256": digest(MODEL),
        "model": "profile29 plain direct log-time XGBoost v4.2 A+B+C+D",
        "cuda_toolkit": "/output/toolchains/cuda-12.8",
        "cuda_release": "12.8",
        "gpu_arch": "sm_120",
        "ptx_version": "8.7",
        "partition": {"P": 2048, "MAX_NUM": 8, "benefit_threshold_percent": 5.0},
        "environment": {
            "PANGULU_PARTITION_MODEL_MODE": "exact",
            "PANGULU_PARTITION_ALGORITHM": "greedy_backward_cached",
            "PANGULU_PARTITION_BACKWARD_MODEL": "v4_2",
            "PANGULU_PARTITION_CPU_THREADS": "8",
            "PANGULU_PARTITION_V42_FAST_FEATURES": "1",
            "PANGULU_PARTITION_V42_BATCH": "1",
            "PANGULU_PARTITION_SORTED_PANEL_FAST": "1",
            "PANGULU_PARTITION_V42_PANEL_BATCH": "0",
        },
        "warmups": 0,
        "repeats": 1,
        "timeout_seconds": 1800,
        "batch_size": 50,
        "download_gpu_overlap": False,
        "residual_filter": None,
    }
    (OUT / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    integrity = {
        "cohort_size": len(manifest),
        "unique_matrices": len(names),
        "all_square": True,
        "group_count": len(Counter(row["group"] for row in manifest)),
        "local_reuse_count": len(reused),
        "pending_download_count": 840 - len(reused),
        "manifest_sha256": digest(manifest_path),
        "source_ok840_sha256": digest(source_copy),
    }
    (OUT / "cohort_integrity.json").write_text(json.dumps(integrity, indent=2) + "\n")
    print(json.dumps(integrity, indent=2))


if __name__ == "__main__":
    main()
