#!/usr/bin/env python3
"""Validate deployed mean-task aggregation against exact task-wise prediction.

The reference is the sum of the same deployed eight-feature model evaluated on
every logical task.  The approximation mirrors pangulu_partition_greedy_kernel_cost:
one prediction per matrix/block-size/level/kernel using mean operations, bytes,
rows and columns, multiplied by the task count.  No GPU labels are re-used as
the reference, so this isolates aggregation-induced ranking error.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

TARGETS = ("GETRF", "GESSM", "TSTRF", "SSSSM_dense")
FEATURES = [
    "replay_main_dimension", "replay_block_rows", "replay_block_cols",
    "replay_operation_count_v2", "replay_base_bytes_est",
    "replay_aspect_ratio", "replay_min_dimension", "replay_max_dimension",
]
GROUP = ["matrix_id", "block_size", "level"]


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", default=(
        "/output/Profiliing/artifacts/platforms/H100_SXM_80GB/model_ready_v3"))
    p.add_argument("--model-root", default=(
        "/output/Partition/artifacts/uniform_nb_aggregate_model_v1"))
    p.add_argument("--output", default=(
        "/output/Partition/artifacts/offline_task_sum_validation_v1"))
    return p.parse_args()


def predict(bundle, x):
    x = np.asarray(x, dtype=float)
    c0, cop, cbyte = bundle["roofline"]
    base = np.maximum(1e-9, c0 + cop * x[:, 3] + cbyte * x[:, 4])
    residual = bundle["residual_model"].predict(x)
    return np.maximum(0.0, np.expm1(np.log1p(base) + residual))


def deployed_mean_feature(group):
    """Mirror the feature construction in the current C aggregate predictor."""
    rows = float(group["replay_block_rows"].mean())
    cols = float(group["replay_block_cols"].mean())
    op = float(group["replay_operation_count_v2"].mean())
    byte = float(group["replay_base_bytes_est"].mean())
    return np.array([[
        rows, rows, cols, op, byte,
        rows / cols if cols > 0 else 0.0,
        min(rows, cols), max(rows, cols),
    ]])


def percentile(values, q):
    return float(np.percentile(np.asarray(values, float), q)) if values else None


def main():
    a = arguments()
    data_root, model_root, out = map(Path, (a.data_root, a.model_root, a.output))
    out.mkdir(parents=True, exist_ok=True)
    layer_rows = []
    hardware = set()

    for target in TARGETS:
        bundle = joblib.load(model_root / f"{target}.joblib")
        if bundle["features"] != FEATURES:
            raise RuntimeError(f"{target}: unexpected model feature order")
        use = list(dict.fromkeys(GROUP + FEATURES + ["hardware_id"]))
        data = pd.read_csv(data_root / f"{target}.model_ready_v3.csv",
                           usecols=use, low_memory=False)
        hardware.update(data["hardware_id"].dropna().astype(str).unique())
        x = data[FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        valid = np.isfinite(x).all(axis=1)
        data = data.loc[valid].copy()
        data["task_prediction_ms"] = predict(bundle, x[valid])
        for key, group in data.groupby(GROUP, sort=True):
            exact = float(group["task_prediction_ms"].sum())
            approx_each = float(predict(bundle, deployed_mean_feature(group))[0])
            approx = len(group) * approx_each
            layer_rows.append({
                "matrix_id": key[0], "block_size": int(key[1]),
                "level": int(key[2]), "kernel": target, "tasks": len(group),
                "exact_task_sum_ms": exact, "mean_times_count_ms": approx,
                "signed_error_percent": 100.0 * (approx / exact - 1.0)
                if exact > 0 else 0.0,
                "ape_percent": 100.0 * abs(approx - exact) / exact
                if exact > 0 else 0.0,
            })

    layers = pd.DataFrame(layer_rows)
    layers.to_csv(out / "layer_kernel_comparison.csv", index=False)

    kernel_summary = []
    for kernel, group in layers.groupby("kernel"):
        kernel_summary.append({
            "kernel": kernel, "groups": len(group),
            "tasks": int(group["tasks"].sum()),
            "MAPE_percent": float(group["ape_percent"].mean()),
            "MdAPE_percent": float(group["ape_percent"].median()),
            "P95_APE_percent": percentile(group["ape_percent"].tolist(), 95),
            "total_bias_percent": 100.0 * (
                group["mean_times_count_ms"].sum() /
                group["exact_task_sum_ms"].sum() - 1.0),
        })
    pd.DataFrame(kernel_summary).to_csv(out / "kernel_summary.csv", index=False)

    candidate = (layers.groupby(["matrix_id", "block_size"], as_index=False)
                 [["exact_task_sum_ms", "mean_times_count_ms"]].sum())
    candidate["ape_percent"] = 100.0 * abs(
        candidate["mean_times_count_ms"] - candidate["exact_task_sum_ms"]
    ) / candidate["exact_task_sum_ms"].clip(lower=1e-12)
    candidate.to_csv(out / "candidate_scheme_comparison.csv", index=False)

    ranking = []
    for matrix, group in candidate.groupby("matrix_id", sort=True):
        group = group.sort_values("block_size").reset_index(drop=True)
        if len(group) < 2:
            continue
        exact_best = group.loc[group["exact_task_sum_ms"].idxmin()]
        approx_best = group.loc[group["mean_times_count_ms"].idxmin()]
        approx_order = group.sort_values("mean_times_count_ms")["block_size"].tolist()
        oracle_nb = int(exact_best["block_size"])
        rho = spearmanr(group["exact_task_sum_ms"],
                        group["mean_times_count_ms"]).statistic
        tau = kendalltau(group["exact_task_sum_ms"],
                         group["mean_times_count_ms"]).statistic
        ranking.append({
            "matrix_id": matrix, "candidates": len(group),
            "exact_oracle_block_size": oracle_nb,
            "approx_selected_block_size": int(approx_best["block_size"]),
            "top1_hit": int(approx_order[0] == oracle_nb),
            "top2_hit": int(oracle_nb in approx_order[:2]),
            "top4_hit": int(oracle_nb in approx_order[:4]),
            "selection_regret_percent": 100.0 * (
                float(approx_best["exact_task_sum_ms"]) /
                float(exact_best["exact_task_sum_ms"]) - 1.0),
            "spearman": float(rho), "kendall_tau": float(tau),
        })
    ranks = pd.DataFrame(ranking)
    ranks.to_csv(out / "ranking_by_matrix.csv", index=False)

    regrets = ranks["selection_regret_percent"].tolist()
    report = {
        "schema": "offline_mean_times_count_vs_task_sum_v1",
        "hardware_id": sorted(hardware),
        "targets": list(TARGETS),
        "reference": "sum of deployed model prediction over every logical task",
        "approximation": ("one deployed-model prediction per "
                          "matrix/block_size/level/kernel on mean rows/cols/ops/bytes, "
                          "multiplied by task count"),
        "matrices": int(len(ranks)), "candidate_rows": int(len(candidate)),
        "layer_kernel_groups": int(len(layers)),
        "top1_accuracy": float(ranks["top1_hit"].mean()),
        "top2_coverage": float(ranks["top2_hit"].mean()),
        "top4_coverage": float(ranks["top4_hit"].mean()),
        "mean_spearman": float(ranks["spearman"].mean()),
        "median_spearman": float(ranks["spearman"].median()),
        "mean_kendall_tau": float(ranks["kendall_tau"].mean()),
        "mean_selection_regret_percent": float(np.mean(regrets)),
        "median_selection_regret_percent": float(np.median(regrets)),
        "p95_selection_regret_percent": percentile(regrets, 95),
        "max_selection_regret_percent": float(np.max(regrets)),
        "scheme_MAPE_percent": float(candidate["ape_percent"].mean()),
        "scheme_MdAPE_percent": float(candidate["ape_percent"].median()),
        "scheme_P95_APE_percent": percentile(candidate["ape_percent"].tolist(), 95),
        "limitations": [
            "This validates aggregation error of the deployed model, not model error versus GPU time.",
            "Candidates are the five profiled uniform block sizes, not arbitrary mixed partitions.",
            "Only matrices present in all four dense-only model-ready data sets are ranked.",
        ],
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
