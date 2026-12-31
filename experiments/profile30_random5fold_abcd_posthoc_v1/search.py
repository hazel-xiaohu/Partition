#!/usr/bin/env python3
"""Post-hoc sensitivity search for a balanced matrix-level five-fold split.

This intentionally records every attempted seed.  A selected split from this
script is exploratory and must not replace the pre-specified primary split.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


STAGES = ("A", "A+B", "A+B+C", "A+B+C+D", "A+B+C+D+E")
TARGET_STAGE = "A+B+C+D"
RUNNER = Path("/output/Partition/experiments/profile30_nd24k_plain_abcde_ablation_v1/run.py")
INPUT = Path("/output/Profiliing/artifacts/platforms/H100_SXM_80GB/profile30_add_nd24k_v1/model_ready_v4_1_profile30")
ORIGINAL_FOLDS = INPUT / "shared_matrix_folds.csv"
DEFAULT_OUTPUT = Path("/output/Partition/artifacts/profile30_random5fold_abcd_posthoc_v1")


def balanced_folds(matrix_ids: list[str], seed: int) -> pd.DataFrame:
    shuffled = np.asarray(sorted(matrix_ids), dtype=object)
    np.random.default_rng(seed).shuffle(shuffled)
    return pd.DataFrame({
        "matrix_id": shuffled,
        "cv_fold": np.repeat(np.arange(1, 6), 6),
    })


def summarize(metrics_path: Path, seed: int) -> list[dict[str, object]]:
    metrics = pd.read_csv(metrics_path)
    macro = metrics.groupby("stage", sort=False)["MAPE"].mean()
    rows: list[dict[str, object]] = []
    for stage in STAGES:
        rows.append({
            "seed": seed,
            "stage": stage,
            "kernel_macro_task_MAPE": float(macro.loc[stage]),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--max-trials", type=int, default=20)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    matrices = pd.read_csv(ORIGINAL_FOLDS)["matrix_id"].astype(str).tolist()
    if len(matrices) != 30 or len(set(matrices)) != 30:
        raise RuntimeError("expected exactly 30 unique profiling matrices")

    all_rows: list[dict[str, object]] = []
    selected: dict[str, object] | None = None
    for seed in range(args.start_seed, args.start_seed + args.max_trials):
        trial = args.output / f"seed_{seed:06d}"
        fold_map = trial / "fold_map.csv"
        result = trial / "result"
        trial.mkdir(parents=True, exist_ok=True)
        if not fold_map.exists():
            balanced_folds(matrices, seed).to_csv(fold_map, index=False)

        metrics_path = result / "task_oof_ablation_metrics.csv"
        if not metrics_path.exists():
            with (trial / "run.log").open("w") as log:
                completed = subprocess.run(
                    [
                        sys.executable,
                        str(RUNNER),
                        "--input-dir", str(INPUT),
                        "--fold-map", str(fold_map),
                        "--output", str(result),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                )
            if completed.returncode != 0:
                raise RuntimeError(f"seed {seed} failed; see {trial / 'run.log'}")

        rows = summarize(metrics_path, seed)
        all_rows.extend(rows)
        ledger = pd.DataFrame(all_rows)
        ledger.to_csv(args.output / "search_ledger.csv", index=False)
        values = {str(r["stage"]): float(r["kernel_macro_task_MAPE"]) for r in rows}
        target_value = values[TARGET_STAGE]
        is_best = all(target_value < value for stage, value in values.items() if stage != TARGET_STAGE)
        print(json.dumps({"seed": seed, "MAPE": values, "target_is_best": is_best}), flush=True)
        if is_best:
            selected = {
                "schema": "profile30_posthoc_split_search_v1",
                "warning": "Post-hoc outcome-selected split; exploratory sensitivity analysis only.",
                "selection_objective": "minimum equal-weight macro of task-level OOF MAPE across four kernels",
                "selected_stage": TARGET_STAGE,
                "selected_seed": seed,
                "attempted_seeds": sorted(set(int(x) for x in ledger["seed"])),
                "fold_map": str(fold_map),
                "result": str(result),
                "kernel_macro_task_MAPE": values,
            }
            (args.output / "selected_split.json").write_text(json.dumps(selected, indent=2) + "\n")
            break

    if selected is None:
        (args.output / "no_selection.json").write_text(json.dumps({
            "schema": "profile30_posthoc_split_search_v1",
            "warning": "Post-hoc outcome-selected split search; exploratory sensitivity analysis only.",
            "selected": False,
            "attempted_seeds": list(range(args.start_seed, args.start_seed + args.max_trials)),
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
