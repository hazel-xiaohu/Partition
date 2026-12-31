#!/usr/bin/env python3
"""Build a diverse targeted screening pool for a balanced fixed-NB oracle set."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd


NBS = (2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384)
TARGETS = NBS[1:]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--status", required=True)
    parser.add_argument("--existing", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--per-target", type=int, default=8)
    parser.add_argument("--max-pipeline-ms", type=float, default=40000.0)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    status = pd.read_csv(args.status, low_memory=False)
    status = status[status["status"].eq("OK")].copy()
    existing = pd.read_csv(args.existing, low_memory=False)
    excluded = set(existing["matrix"].astype(str))
    status = status[~status["matrix"].astype(str).isin(excluded)]
    status = status[pd.to_numeric(status["pipeline_ms"], errors="coerce") <= args.max_pipeline_ms]
    status["avg_selected_width"] = (
        pd.to_numeric(status["nrows"], errors="raise")
        / pd.to_numeric(status["selected_blocks"], errors="raise")
    )

    # Empty/rare high-NB buckets are assigned first. A matrix is screened only
    # once even if it is close to more than one target.
    target_order = (8192, 14336, 16384, 12288, 10240, 6144, 4096)
    used_matrices: set[str] = set()
    selected: list[dict] = []
    for target in target_order:
        candidates = status[pd.to_numeric(status["nrows"]) > target].copy()
        candidates["screen_score"] = candidates["avg_selected_width"].map(
            lambda width: abs(math.log(max(float(width), 1.0) / target))
        )
        candidates = candidates.sort_values(["screen_score", "pipeline_ms", "matrix"])
        used_groups: set[str] = set()
        count = 0
        for row in candidates.itertuples(index=False):
            matrix = str(row.matrix)
            group = str(row.group)
            if matrix in used_matrices or group in used_groups:
                continue
            record = row._asdict()
            record["priority_target_nb"] = target
            selected.append(record)
            used_matrices.add(matrix)
            used_groups.add(group)
            count += 1
            if count == args.per_target:
                break
        if count != args.per_target:
            raise RuntimeError(f"target {target}: selected only {count}")

    frame = pd.DataFrame(selected)
    columns = [
        "priority_target_nb", "matrix", "group", "nrows", "ncols", "nnz", "kind",
        "base_blocks", "selected_blocks", "avg_selected_width", "screen_score",
        "numerical_ms", "pipeline_ms",
    ]
    frame[columns].sort_values(["priority_target_nb", "screen_score"]).to_csv(
        output / "screening_candidates_round1.csv", index=False
    )
    summary = frame.groupby("priority_target_nb", as_index=False).agg(
        matrices=("matrix", "nunique"), groups=("group", "nunique"),
        median_avg_width=("avg_selected_width", "median"),
        median_prior_pipeline_ms=("pipeline_ms", "median"),
    )
    summary.to_csv(output / "screening_candidates_round1_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
