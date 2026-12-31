#!/usr/bin/env python3
"""Download one validated batch without rescanning already validated matrices."""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, "/output/Partition/script")
from prefetch_generality856_segmented import atomic_csv, download_one  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--base-url", default="http://sparse-files.engr.tamu.edu/MM")
    parser.add_argument("--matrix-workers", type=int, default=2)
    parser.add_argument("--segments", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=25)
    parser.add_argument("--retries", type=int, default=8)
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()

    exp = args.experiment
    manifest = pd.read_csv(exp / "run_manifest_with_catalog.csv")
    if len(manifest) != 840:
        raise SystemExit(f"expected 840 manifest rows, got {len(manifest)}")
    status_path = exp / "run_status.csv"
    status = pd.read_csv(status_path) if status_path.exists() else pd.DataFrame()
    terminal = {"OK", "FAILED", "TIMEOUT", "DOWNLOAD_FAILED"}
    done = set(status.loc[status["status"].isin(terminal), "matrix"].astype(str)) if len(status) else set()
    cache = exp / "matrices"
    archive_root = exp / "prefetch_segments"
    cache.mkdir(parents=True, exist_ok=True)
    archive_root.mkdir(parents=True, exist_ok=True)

    queue = manifest[~manifest["matrix"].astype(str).isin(done)].sort_values("run_index")
    queue = queue[~queue["matrix"].astype(str).map(
        lambda name: (cache / f"{name}.mtx").exists() and (cache / f"{name}.mtx").stat().st_size > 0
    )]
    if args.limit > 0:
        queue = queue.head(args.limit)
    items = queue[["run_index", "matrix", "group"]].to_dict("records")

    fields = ["run_index", "matrix", "group", "priority", "status", "matrix_path",
              "bytes", "elapsed_s", "error", "updated_at"]
    progress_path = exp / "prefetch_status.csv"
    rows = list(csv.DictReader(progress_path.open())) if progress_path.exists() else []
    by_name = {row["matrix"]: row for row in rows}
    print(
        f"prefetch-batch queue={len(items)} terminal={len(done)} "
        f"workers={args.matrix_workers} segments={args.segments}",
        flush=True,
    )

    def task(item: dict) -> dict:
        item = {**item, "priority": "ascending_missing"}
        try:
            return download_one(item, args, archive_root, cache)
        except Exception as error:
            return {**item, "status": "ERROR", "matrix_path": "", "bytes": "",
                    "elapsed_s": "", "error": repr(error), "updated_at": time.time()}

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.matrix_workers)) as pool:
        futures = {pool.submit(task, item): item for item in items}
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            by_name[result["matrix"]] = result
            atomic_csv(progress_path, sorted(by_name.values(), key=lambda row: int(row["run_index"])), fields)
            print(
                f"[{result['status']}] index={result['run_index']} matrix={result['matrix']} "
                f"elapsed={result.get('elapsed_s','')} error={result.get('error','')}",
                flush=True,
            )


if __name__ == "__main__":
    main()
