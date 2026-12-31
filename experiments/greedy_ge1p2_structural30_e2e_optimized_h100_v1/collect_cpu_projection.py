#!/usr/bin/env python3
"""Collect optimized CPU decision timings when a CUDA device is unavailable.

The target binary reaches the end of symbolic analysis before failing at the
first GPU allocation.  This script records only pre-GPU timings.  It never
labels these runs as measured end-to-end results.
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import run as common


OUT = common.OUT / "cpu_only_projection"
FIELDS = [
    "matrix", "group", "oracle_nb", "matrix_path", "returncode",
    "process_wall_s", "build_ms", "search_ms", "decision_ms", "symbolic_ms",
    "predicted_ms", "base_blocks", "selected_blocks", "reached_gpu_allocation",
    "log", "finished_at_utc",
]
DECISION = re.compile(r"wall_clock partition_decision_total_ms=" + common.FLOAT)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cohort = common.read_csv(common.SOURCE)
    index = common.matrix_index({row["matrix"] for row in cohort})
    runs = OUT / "runs.csv"
    rows = common.read_csv(runs) if runs.exists() else []
    done = {row["matrix"] for row in rows if row.get("decision_ms") and row.get("symbolic_ms")}
    env = os.environ.copy()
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
        PANGULU_PARTITION_UNIFORM_AUDIT_ONLY="1",
    )
    env.pop("PANGULU_PARTITION_JOINT_SHADOW", None)
    env.pop("PANGULU_PARTITION_INTERVAL_CACHE_SHADOW", None)
    for position, source in enumerate(cohort, 1):
        matrix = source["matrix"]
        if matrix in done:
            continue
        print(f"[{position}/{len(cohort)}] {matrix}", flush=True)
        log = OUT / "logs" / f"{matrix}.log"
        rc, _, elapsed, text = common.execute(
            [str(common.PARTITION), "-F", str(index[matrix])], env, log)
        decision = DECISION.search(text)
        record = {
            "matrix": matrix, "group": source["group"],
            "oracle_nb": source["oracle_nb"], "matrix_path": str(index[matrix]),
            "returncode": rc, "process_wall_s": elapsed,
            "decision_ms": float(decision.group(1)) if decision else "",
            "reached_gpu_allocation": int("cuda malloc error" in text),
            "log": str(log), "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        for field in ("build_ms", "search_ms", "symbolic_ms", "predicted_ms",
                      "base_blocks", "selected_blocks"):
            record[field] = common.extract(text, field)
        rows.append(record)
        common.atomic_csv(runs, rows, FIELDS)
        if not record["decision_ms"] or not record["symbolic_ms"]:
            raise SystemExit(f"did not reach end of symbolic analysis: {matrix}, rc={rc}")
        print(json.dumps({k: record[k] for k in (
            "decision_ms", "search_ms", "symbolic_ms", "selected_blocks")}), flush=True)


if __name__ == "__main__":
    main()
