#!/usr/bin/env python3
"""Paired GPU A/B test of the frozen v4.1 and v4.2 backward cost models."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

NUM = r"[-+]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|nan|inf)"
PARTITION = re.compile(
    r"partition greedy v1: algorithm=(\S+) cost_model=(\S+) P=(\d+) "
    r"max_num=(\d+) base_blocks=(\d+) selected_blocks=(\d+) "
    r"candidates=(\d+) build=(" + NUM + r") ms search=(" + NUM
    + r") ms predicted=(" + NUM + r") ms",
    re.I,
)
MODEL = re.compile(r"partition backward model: name=(\S+) selection=(\S+)")
SCALARS = {
    "decision_ms": re.compile(r"wall_clock partition_decision_total_ms=(" + NUM + r")", re.I),
    "symbolic_ms": re.compile(r"wall_clock symbolic_total_ms=(" + NUM + r")", re.I),
    "numerical_s": re.compile(r"the numerical time is\s+(" + NUM + r")\s+s", re.I),
    "pipeline_ms": re.compile(r"wall_clock pipeline_total_ms=(" + NUM + r")", re.I),
    "residual": re.compile(r"error is\s+(" + NUM + r")", re.I),
}
FAILURE_MARKERS = (
    ("cuda malloc error", "cuda_malloc_error"),
    ("cudaerrormemoryallocation", "cuda_memory_allocation"),
    ("cublas_status_alloc_failed", "cublas_allocation"),
    ("out of memory", "out_of_memory"),
    ("segmentation fault", "segmentation_fault"),
    ("restore the matrix error", "matrix_restore_error"),
)
MODELS = (
    ("v4_1", "v4_1_roofline_residual"),
    ("v4_2_abcd", "v4_2_abcd_direct_log"),
)
FIELDS = (
    "matrix", "matrix_path", "model_requested", "repeat", "order_position",
    "status", "returncode", "timed_out", "failure_hint", "process_wall_s",
    "algorithm", "cost_model", "model_reported", "model_selection", "p",
    "max_num", "base_blocks", "selected_blocks", "candidates", "build_ms",
    "search_ms", "predicted_ms", "decision_ms", "symbolic_ms", "numerical_ms",
    "pipeline_ms", "residual", "ptr_entries", "ptr_sha256", "ptr_max_width",
    "ptr_valid", "log_path", "ptr_path", "finished_at_utc",
)
SUMMARY_FIELDS = (
    "matrix", "repeat", "pair_complete", "ptr_identical", "boundary_jaccard",
    "v4_1_selected_blocks", "v4_2_selected_blocks", "selected_blocks_delta",
    "v4_1_predicted_ms", "v4_2_predicted_ms", "predicted_change_percent",
    "v4_1_decision_ms", "v4_2_decision_ms", "decision_change_percent",
    "v4_1_symbolic_ms", "v4_2_symbolic_ms", "symbolic_change_percent",
    "v4_1_numerical_ms", "v4_2_numerical_ms", "numerical_change_percent",
    "numerical_speedup_v4_2_over_v4_1", "v4_1_pipeline_ms", "v4_2_pipeline_ms",
    "pipeline_change_percent", "pipeline_speedup_v4_2_over_v4_1",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def atomic_csv(path: Path, fields, rows) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def matrix_dimension(path: Path) -> int:
    with path.open(errors="replace") as handle:
        for line in handle:
            if line.startswith("%") or not line.strip():
                continue
            fields = line.split()
            if len(fields) < 3 or fields[0] != fields[1]:
                raise ValueError(f"matrix must be square: {path}")
            return int(fields[0])
    raise ValueError(f"missing Matrix Market size: {path}")


def load_matrices(path: Path):
    result = []
    for row in read_rows(path):
        matrix_path = Path(row["matrix_path"]).resolve()
        if not matrix_path.is_file():
            raise FileNotFoundError(matrix_path)
        result.append((row["matrix"], matrix_path, matrix_dimension(matrix_path)))
    if len(result) != 5:
        raise RuntimeError(f"expected exactly five matrices, got {len(result)}")
    return result


def read_ptr(path: Path) -> list[int]:
    with path.open(newline="") as handle:
        return [int(row["ptr"]) for row in csv.DictReader(handle)]


def check_ptr(path: Path, n: int, selected: int, p: int, max_num: int):
    if not path.is_file():
        return [], False, "missing_ptr"
    try:
        ptr = read_ptr(path)
    except Exception as exc:
        return [], False, f"invalid_ptr_csv:{exc}"
    valid = (
        len(ptr) == selected + 1
        and len(ptr) >= 2
        and ptr[0] == 0
        and ptr[-1] == n
        and all(left < right for left, right in zip(ptr, ptr[1:]))
        and max(right - left for left, right in zip(ptr, ptr[1:])) <= p * max_num
    )
    return ptr, valid, "" if valid else "ptr_invariant_failure"


def parse_log(text: str) -> dict[str, object]:
    parsed: dict[str, object] = {}
    match = PARTITION.search(text)
    if match:
        names = (
            "algorithm", "cost_model", "p", "max_num", "base_blocks",
            "selected_blocks", "candidates", "build_ms", "search_ms", "predicted_ms",
        )
        for name, value in zip(names, match.groups()):
            parsed[name] = int(value) if name in {
                "p", "max_num", "base_blocks", "selected_blocks", "candidates"
            } else value
    match = MODEL.search(text)
    if match:
        parsed["model_reported"], parsed["model_selection"] = match.groups()
    for name, pattern in SCALARS.items():
        match = pattern.search(text)
        if match:
            parsed[name] = match.group(1)
    if "numerical_s" in parsed:
        parsed["numerical_ms"] = float(parsed.pop("numerical_s")) * 1000.0
    lowered = text.lower()
    for marker, hint in FAILURE_MARKERS:
        if marker in lowered:
            parsed["failure_hint"] = hint
            break
    return parsed


def percentage(new, old):
    new, old = float(new), float(old)
    return (new / old - 1.0) * 100.0 if old else math.nan


def speedup(old, new):
    old, new = float(old), float(new)
    return old / new if new else math.nan


def write_summary(path: Path, rows: list[dict[str, str]]) -> None:
    latest = {}
    for row in rows:
        if row.get("status") == "OK":
            latest[(row["matrix"], int(row["repeat"]), row["model_requested"])] = row
    summary = []
    pairs = sorted({(row["matrix"], int(row["repeat"])) for row in rows})
    for matrix, repeat in pairs:
        a = latest.get((matrix, repeat, "v4_1"))
        b = latest.get((matrix, repeat, "v4_2_abcd"))
        out = {field: "" for field in SUMMARY_FIELDS}
        out.update(matrix=matrix, repeat=repeat, pair_complete=int(a is not None and b is not None))
        if a is not None and b is not None:
            aptr, bptr = read_ptr(Path(a["ptr_path"])), read_ptr(Path(b["ptr_path"]))
            aset, bset = set(aptr[1:-1]), set(bptr[1:-1])
            union = aset | bset
            out.update(
                ptr_identical=int(aptr == bptr),
                boundary_jaccard=(len(aset & bset) / len(union) if union else 1.0),
                v4_1_selected_blocks=a["selected_blocks"],
                v4_2_selected_blocks=b["selected_blocks"],
                selected_blocks_delta=int(b["selected_blocks"]) - int(a["selected_blocks"]),
            )
            for field in ("predicted_ms", "decision_ms", "symbolic_ms", "numerical_ms", "pipeline_ms"):
                out[f"v4_1_{field}"] = a[field]
                out[f"v4_2_{field}"] = b[field]
                out[field.replace("_ms", "_change_percent")] = percentage(b[field], a[field])
            out["numerical_speedup_v4_2_over_v4_1"] = speedup(a["numerical_ms"], b["numerical_ms"])
            out["pipeline_speedup_v4_2_over_v4_1"] = speedup(a["pipeline_ms"], b["pipeline_ms"])
        summary.append(out)
    atomic_csv(path, SUMMARY_FIELDS, summary)


def clean_partition_environment() -> dict[str, str]:
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("PANGULU_PARTITION_"):
            del env[key]
    env.update(
        PANGULU_PARTITION_ALGORITHM="greedy_backward_cached",
        PANGULU_PARTITION_MODEL_MODE="exact",
        PANGULU_PARTITION_CPU_THREADS="8",
        PANGULU_PARTITION_VERBOSE="0",
        PANGULU_PARTITION_DECISION_VERBOSE="0",
        OMP_NUM_THREADS="8",
    )
    return env


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix-list", default=str(Path(__file__).with_name("matrices.csv")))
    parser.add_argument("--binary", default="/output/Partition/test/PanguLU_output_matrices")
    parser.add_argument("--output", default="/output/Partition/artifacts/backward_model_v4_1_v4_2_five_h100_gpu_v1")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    binary = Path(args.binary).resolve()
    if not binary.is_file():
        raise FileNotFoundError(binary)
    matrices = load_matrices(Path(args.matrix_list))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    runs_path, summary_path = output / "runs.csv", output / "paired_summary.csv"
    rows = read_rows(runs_path) if args.resume else []
    done = {
        (row["matrix"], row["model_requested"], int(row["repeat"]))
        for row in rows if row.get("status") == "OK"
    }
    headers = (
        Path("/output/Partition/src/pangulu_partition_model.h"),
        Path("/output/Partition/src/pangulu_partition_greedy_v1.h"),
        Path("/output/Partition/src/pangulu_partition_joint_shadow.h"),
        Path("/output/Partition/src/pangulu_symbolic.h"),
    )
    manifest = {
        "schema": "backward_model_v4_1_v4_2_five_h100_gpu_v1",
        "protocol": {
            "algorithm": "greedy_backward_cached", "P": 2048, "MAX_NUM": 8,
            "merge_threshold": 0.05, "warmup": 0, "repeats": args.repeats,
            "order": "paired alternating AB/BA", "cpu_threads": 8,
        },
        "binary": str(binary), "binary_sha256": sha256(binary),
        "source_sha256": {str(path): sha256(path) for path in headers if path.is_file()},
        "matrices": [{"name": name, "path": str(path), "n": n} for name, path, n in matrices],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    base_env = clean_partition_environment()
    for matrix_index, (name, matrix_path, n) in enumerate(matrices):
        for repeat in range(1, args.repeats + 1):
            order = list(MODELS)
            if (matrix_index + repeat) % 2:
                order.reverse()
            for order_position, (model, expected_reported) in enumerate(order, 1):
                key = (name, model, repeat)
                if key in done:
                    continue
                stem = f"{name}.{model}.repeat_{repeat:03d}"
                log_path = output / "logs" / f"{stem}.log"
                ptr_path = output / "ptr" / f"{stem}.csv"
                log_path.parent.mkdir(parents=True, exist_ok=True)
                ptr_path.parent.mkdir(parents=True, exist_ok=True)
                ptr_path.unlink(missing_ok=True)
                env = base_env.copy()
                env["PANGULU_PARTITION_BACKWARD_MODEL"] = model
                env["PANGULU_PARTITION_PTR_AUDIT"] = str(ptr_path)
                print(f"[{name}] repeat={repeat} position={order_position} model={model}", flush=True)
                started = time.monotonic()
                timed_out = False
                try:
                    proc = subprocess.run(
                        [str(binary), str(matrix_path)], env=env,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, errors="replace", timeout=args.timeout,
                    )
                    text, returncode = proc.stdout, proc.returncode
                except subprocess.TimeoutExpired as exc:
                    text = exc.stdout or ""
                    if isinstance(text, bytes):
                        text = text.decode(errors="replace")
                    returncode, timed_out = 124, True
                elapsed = time.monotonic() - started
                log_path.write_text(text)
                parsed = parse_log(text)
                row = {field: "" for field in FIELDS}
                row.update(
                    matrix=name, matrix_path=str(matrix_path), model_requested=model,
                    repeat=repeat, order_position=order_position, returncode=returncode,
                    timed_out=int(timed_out), process_wall_s=f"{elapsed:.9f}",
                    log_path=str(log_path), ptr_path=str(ptr_path),
                    finished_at_utc=datetime.now(timezone.utc).isoformat(),
                )
                row.update(parsed)
                status = "TIMEOUT" if timed_out else "FAILED_RETURN" if returncode else "OK"
                if parsed.get("failure_hint"):
                    status = "FAILED_LOG"
                required = (
                    "algorithm", "cost_model", "model_reported", "p", "max_num",
                    "selected_blocks", "decision_ms", "symbolic_ms", "numerical_ms", "pipeline_ms",
                )
                if status == "OK" and any(field not in parsed for field in required):
                    status, row["failure_hint"] = "INCOMPLETE", "missing_required_terminal_field"
                if status == "OK" and (
                    parsed["algorithm"] != "greedy_backward_cached"
                    or parsed["model_reported"] != expected_reported
                    or not str(parsed["cost_model"]).startswith(expected_reported)
                ):
                    status, row["failure_hint"] = "MODEL_MISMATCH", "requested_and_reported_model_differ"
                if status == "OK":
                    ptr, valid, hint = check_ptr(
                        ptr_path, n, int(parsed["selected_blocks"]),
                        int(parsed["p"]), int(parsed["max_num"]),
                    )
                    row.update(
                        ptr_entries=len(ptr), ptr_valid=int(valid),
                        ptr_max_width=max(
                            (right - left for left, right in zip(ptr, ptr[1:])), default=""
                        ),
                        ptr_sha256=sha256(ptr_path) if ptr_path.is_file() else "",
                    )
                    if not valid:
                        status, row["failure_hint"] = "PTR_INVALID", hint
                row["status"] = status
                rows.append(row)
                atomic_csv(runs_path, FIELDS, rows)
                write_summary(summary_path, rows)
                if status == "OK":
                    done.add(key)
                print(
                    f"  {status} selected={row.get('selected_blocks', '')} "
                    f"numerical_ms={row.get('numerical_ms', '')} "
                    f"pipeline_ms={row.get('pipeline_ms', '')}",
                    flush=True,
                )

    manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["ok_runs"] = sum(row.get("status") == "OK" for row in rows)
    manifest["expected_runs"] = len(matrices) * len(MODELS) * args.repeats
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
