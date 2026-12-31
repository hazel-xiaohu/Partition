#!/usr/bin/env python3
"""Search balanced matrix folds where ABCD has the lowest MAPE for every kernel.

Rejected seeds are screened with stages ABC, ABCD, and ABCDE only.  Once all
four kernels pass, the original full A--E experiment is run for verification.
Every attempted seed and metric is retained.  This is a post-hoc sensitivity
search and must not be presented as a pre-specified validation result.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


BASE_RUNNER = Path("/output/Partition/experiments/profile30_nd24k_plain_abcde_ablation_v1/run.py")
INPUT = Path("/output/Profiliing/artifacts/platforms/H100_SXM_80GB/profile30_add_nd24k_v1/model_ready_v4_1_profile30")
ORIGINAL_FOLDS = INPUT / "shared_matrix_folds.csv"
DEFAULT_OUTPUT = Path("/output/Partition/artifacts/profile30_random5fold_abcd_each_kernel_posthoc_v1")
SCREEN_STAGES = ("A+B+C", "A+B+C+D", "A+B+C+D+E")
TARGET_STAGE = "A+B+C+D"
TARGET_ORDER = ("GETRF", "GESSM", "TSTRF", "SSSSM_dense")


def load_base_module():
    spec = importlib.util.spec_from_file_location("profile30_ablation", BASE_RUNNER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {BASE_RUNNER}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def balanced_folds(matrix_ids: list[str], seed: int) -> pd.DataFrame:
    shuffled = np.asarray(sorted(matrix_ids), dtype=object)
    np.random.default_rng(seed).shuffle(shuffled)
    return pd.DataFrame({
        "matrix_id": shuffled,
        "cv_fold": np.repeat(np.arange(1, 6), 6),
    })


def stage_features(groups: dict[str, list[str]], stage: str) -> list[str]:
    last = stage.replace("+", "")[-1]
    return [column for key in "ABCDE"[: ord(last) - ord("A") + 1] for column in groups[key]]


def evaluate_target(base, contract, loaded, fold_lookup, target: str, target_index: int):
    data, labels, groups = loaded[target]
    folds = data["matrix_id"].astype(str).map(fold_lookup)
    if folds.isna().any() or set(folds.astype(int)) != {1, 2, 3, 4, 5}:
        raise RuntimeError(f"{target}: invalid fold coverage")
    folds = folds.to_numpy(int)
    rows = []
    for stage in SCREEN_STAGES:
        columns = stage_features(groups, stage)
        features = contract.values(data, columns)
        predictions = np.empty(len(labels), dtype=float)
        started = time.time()
        for fold in range(1, 6):
            train = folds != fold
            test = folds == fold
            model = contract.XGBRegressor(
                **contract.PARAMS,
                random_state=contract.SEED + target_index * 1000 + fold,
            )
            model.fit(features[train], np.log1p(labels[train]), verbose=False)
            predictions[test] = np.maximum(np.expm1(model.predict(features[test])), 0)
        rows.append({
            "target": target,
            "stage": stage,
            "features": len(columns),
            **contract.metric(labels, predictions),
            "wall_seconds": time.time() - started,
        })
    values = {str(row["stage"]): float(row["MAPE"]) for row in rows}
    passed = all(values[TARGET_STAGE] < value for stage, value in values.items() if stage != TARGET_STAGE)
    return rows, passed


def verify_full_result(metrics_path: Path) -> tuple[bool, dict[str, dict[str, float]]]:
    frame = pd.read_csv(metrics_path)
    values: dict[str, dict[str, float]] = {}
    passed = True
    for target in TARGET_ORDER:
        part = frame[frame["target"] == target]
        stage_values = dict(zip(part["stage"].astype(str), part["MAPE"].astype(float)))
        values[target] = stage_values
        target_value = stage_values[TARGET_STAGE]
        passed = passed and all(target_value < value for stage, value in stage_values.items() if stage != TARGET_STAGE)
    return passed, values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-seed", type=int, default=1)
    parser.add_argument("--max-trials", type=int, default=50)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    matrices = pd.read_csv(ORIGINAL_FOLDS)["matrix_id"].astype(str).tolist()
    if len(matrices) != 30 or len(set(matrices)) != 30:
        raise RuntimeError("expected exactly 30 unique profiling matrices")

    base = load_base_module()
    contract = base.load_contract()
    loaded = {target: base.load_target(INPUT, target, contract) for target in TARGET_ORDER}
    target_indices = {target: list(contract.TARGETS).index(target) for target in TARGET_ORDER}
    metric_ledger: list[dict[str, object]] = []
    seed_ledger: list[dict[str, object]] = []

    for seed in range(args.start_seed, args.start_seed + args.max_trials):
        trial = args.output / f"seed_{seed:06d}"
        trial.mkdir(parents=True, exist_ok=True)
        fold_map_path = trial / "fold_map.csv"
        if not fold_map_path.exists():
            balanced_folds(matrices, seed).to_csv(fold_map_path, index=False)
        fold_frame = pd.read_csv(fold_map_path)
        fold_lookup = dict(zip(fold_frame["matrix_id"].astype(str), fold_frame["cv_fold"].astype(int)))

        passed_targets = []
        rejected_target = None
        seed_rows = []
        seed_started = time.time()
        for target in TARGET_ORDER:
            rows, passed = evaluate_target(
                base, contract, loaded, fold_lookup, target, target_indices[target]
            )
            for row in rows:
                row = {"seed": seed, **row}
                seed_rows.append(row)
                metric_ledger.append(row)
            pd.DataFrame(seed_rows).to_csv(trial / "screen_metrics.csv", index=False)
            if not passed:
                rejected_target = target
                break
            passed_targets.append(target)

        screen_passed = rejected_target is None
        seed_summary = {
            "seed": seed,
            "screen_passed": screen_passed,
            "passed_targets": ";".join(passed_targets),
            "rejected_target": rejected_target or "",
            "screen_wall_seconds": time.time() - seed_started,
        }
        seed_ledger.append(seed_summary)
        pd.DataFrame(metric_ledger).to_csv(args.output / "screen_metric_ledger.csv", index=False)
        pd.DataFrame(seed_ledger).to_csv(args.output / "seed_ledger.csv", index=False)
        (trial / "screen_summary.json").write_text(json.dumps(seed_summary, indent=2) + "\n")
        print(json.dumps(seed_summary), flush=True)
        if not screen_passed:
            continue

        full_output = trial / "full_result"
        with (trial / "full_run.log").open("w") as log:
            completed = subprocess.run(
                [
                    sys.executable,
                    str(BASE_RUNNER),
                    "--input-dir", str(INPUT),
                    "--fold-map", str(fold_map_path),
                    "--output", str(full_output),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        if completed.returncode != 0:
            raise RuntimeError(f"full verification failed for seed {seed}; see {trial / 'full_run.log'}")
        verified, full_values = verify_full_result(full_output / "task_oof_ablation_metrics.csv")
        if not verified:
            raise RuntimeError(f"screen/full mismatch for seed {seed}")
        selected = {
            "schema": "profile30_posthoc_each_kernel_split_search_v1",
            "warning": "Post-hoc outcome-selected split; exploratory sensitivity analysis only.",
            "selection_objective": "ABCD has strictly lowest task-level OOF MAPE for each of four kernels",
            "selected_seed": seed,
            "attempted_seeds": [int(row["seed"]) for row in seed_ledger],
            "fold_map": str(fold_map_path),
            "full_result": str(full_output),
            "task_MAPE": full_values,
        }
        (args.output / "selected_split.json").write_text(json.dumps(selected, indent=2) + "\n")
        print(json.dumps({"selected_seed": seed, "verified": True}), flush=True)
        return

    (args.output / "no_selection.json").write_text(json.dumps({
        "schema": "profile30_posthoc_each_kernel_split_search_v1",
        "warning": "Post-hoc outcome-selected split search; exploratory sensitivity analysis only.",
        "selected": False,
        "attempted_seeds": [int(row["seed"]) for row in seed_ledger],
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
