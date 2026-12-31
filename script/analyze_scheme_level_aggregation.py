#!/usr/bin/env python3
"""Evaluate scheme-level aggregation quality for partition/NB candidates.

The input is a candidate-level CSV. Each row is one complete scheme Pi, e.g.,
one uniform-NB candidate or one mixed partition candidate. The script compares

    T_hat_scheme(Pi) = sum_{kernel task q} T_hat_{kernel,q}

against measured numerical/pipeline times and reports scheme-level regression,
pairwise ranking, oracle regret, and improvement over a fixed baseline P.

This intentionally works at scheme level. Boundary-level keep/merge accuracy
requires a separate audit CSV containing paired keep/merge candidates per
boundary and their measured times.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


PRED_KERNEL_COLS = [
    "getrf_predicted_ms",
    "gessm_predicted_ms",
    "tstrf_predicted_ms",
    "ssssm_dense_predicted_ms",
]


def finite_series(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    return x.replace([np.inf, -np.inf], np.nan)


def p95(x: Iterable[float]) -> float:
    arr = np.asarray(list(x), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return math.nan
    return float(np.percentile(arr, 95))


def r2_score_np(y: np.ndarray, yhat: np.ndarray) -> float:
    mask = np.isfinite(y) & np.isfinite(yhat)
    y = y[mask]
    yhat = yhat[mask]
    if y.size < 2:
        return math.nan
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    if ss_tot <= 0:
        return math.nan
    return 1.0 - ss_res / ss_tot


def regression_metrics(df: pd.DataFrame, pred_col: str, actual_col: str) -> dict:
    y = finite_series(df[actual_col]).to_numpy(float)
    yhat = finite_series(df[pred_col]).to_numpy(float)
    mask = np.isfinite(y) & np.isfinite(yhat) & (y > 0)
    y = y[mask]
    yhat = yhat[mask]
    ape = np.abs(yhat - y) / y * 100.0
    return {
        "n": int(y.size),
        "mape_percent": float(np.mean(ape)) if ape.size else math.nan,
        "mdape_percent": float(np.median(ape)) if ape.size else math.nan,
        "p95_ape_percent": p95(ape),
        "r2_raw": r2_score_np(y, yhat),
        "r2_log": r2_score_np(np.log1p(y), np.log1p(np.maximum(yhat, 0.0))),
    }


def pairwise_metrics(df: pd.DataFrame, pred_col: str, actual_col: str, group_col: str) -> dict:
    total = correct = comparable = 0
    weighted_total = weighted_correct = 0.0
    rows = []
    for group, g in df.groupby(group_col, dropna=False):
        gg = g[[pred_col, actual_col]].copy()
        gg[pred_col] = finite_series(gg[pred_col])
        gg[actual_col] = finite_series(gg[actual_col])
        gg = gg.dropna()
        n = len(gg)
        gt = gc = 0
        gw_total = gw_correct = 0.0
        vals = gg[[pred_col, actual_col]].to_numpy(float)
        for i in range(n):
            for j in range(i + 1, n):
                dp = vals[i, 0] - vals[j, 0]
                da = vals[i, 1] - vals[j, 1]
                if da == 0:
                    continue
                gt += 1
                total += 1
                comparable += 1
                ok = (dp == 0) or (np.sign(dp) == np.sign(da))
                if ok:
                    gc += 1
                    correct += 1
                weight = abs(da)
                gw_total += weight
                weighted_total += weight
                if ok:
                    gw_correct += weight
                    weighted_correct += weight
        rows.append(
            {
                group_col: group,
                "pairs": gt,
                "pairwise_accuracy": gc / gt if gt else math.nan,
                "weighted_pairwise_accuracy": gw_correct / gw_total if gw_total else math.nan,
            }
        )
    return {
        "pairwise_pairs": int(comparable),
        "pairwise_accuracy": correct / total if total else math.nan,
        "weighted_pairwise_accuracy": weighted_correct / weighted_total if weighted_total else math.nan,
        "by_group": rows,
    }


def oracle_metrics(df: pd.DataFrame, pred_col: str, actual_col: str, group_col: str, candidate_col: str) -> tuple[pd.DataFrame, dict]:
    rows = []
    for group, g in df.groupby(group_col, dropna=False):
        gg = g.copy()
        gg[pred_col] = finite_series(gg[pred_col])
        gg[actual_col] = finite_series(gg[actual_col])
        gg = gg.dropna(subset=[pred_col, actual_col])
        gg = gg[gg[actual_col] > 0]
        if gg.empty:
            continue
        pred_idx = gg[pred_col].idxmin()
        oracle_idx = gg[actual_col].idxmin()
        selected = gg.loc[pred_idx]
        oracle = gg.loc[oracle_idx]
        regret = (float(selected[actual_col]) - float(oracle[actual_col])) / float(oracle[actual_col]) * 100.0
        rows.append(
            {
                group_col: group,
                "selected_candidate": selected.get(candidate_col, pred_idx),
                "oracle_candidate": oracle.get(candidate_col, oracle_idx),
                "selected_actual_ms": float(selected[actual_col]),
                "oracle_actual_ms": float(oracle[actual_col]),
                "selected_predicted_ms": float(selected[pred_col]),
                "oracle_predicted_ms": float(oracle[pred_col]),
                "top1_correct": int(selected.get(candidate_col, pred_idx) == oracle.get(candidate_col, oracle_idx)),
                "regret_percent": regret,
            }
        )
    out = pd.DataFrame(rows)
    summary = {
        "groups": int(len(out)),
        "top1_accuracy": float(out["top1_correct"].mean()) if len(out) else math.nan,
        "mean_regret_percent": float(out["regret_percent"].mean()) if len(out) else math.nan,
        "median_regret_percent": float(out["regret_percent"].median()) if len(out) else math.nan,
        "p95_regret_percent": p95(out["regret_percent"]) if len(out) else math.nan,
    }
    return out, summary


def baseline_metrics(
    df: pd.DataFrame,
    pred_col: str,
    actual_col: str,
    group_col: str,
    candidate_col: str,
    baseline_candidate: str,
) -> tuple[pd.DataFrame, dict]:
    rows = []
    for group, g in df.groupby(group_col, dropna=False):
        gg = g.copy()
        gg[pred_col] = finite_series(gg[pred_col])
        gg[actual_col] = finite_series(gg[actual_col])
        base_mask = gg[candidate_col].astype(str) == str(baseline_candidate)
        if not base_mask.any():
            continue
        base = gg[base_mask].iloc[0]
        if not np.isfinite(base[actual_col]) or float(base[actual_col]) <= 0:
            continue
        selected = gg.dropna(subset=[pred_col, actual_col]).sort_values(pred_col).iloc[0]
        actual_gain = (float(base[actual_col]) - float(selected[actual_col])) / float(base[actual_col]) * 100.0
        pred_gain = (float(base[pred_col]) - float(selected[pred_col])) / float(base[pred_col]) * 100.0 if float(base[pred_col]) else math.nan
        rows.append(
            {
                group_col: group,
                "baseline_candidate": base[candidate_col],
                "selected_candidate": selected[candidate_col],
                "baseline_actual_ms": float(base[actual_col]),
                "selected_actual_ms": float(selected[actual_col]),
                "baseline_predicted_ms": float(base[pred_col]),
                "selected_predicted_ms": float(selected[pred_col]),
                "actual_gain_vs_baseline_percent": actual_gain,
                "predicted_gain_vs_baseline_percent": pred_gain,
            }
        )
    out = pd.DataFrame(rows)
    summary = {
        "groups_with_baseline": int(len(out)),
        "mean_actual_gain_vs_baseline_percent": float(out["actual_gain_vs_baseline_percent"].mean()) if len(out) else math.nan,
        "median_actual_gain_vs_baseline_percent": float(out["actual_gain_vs_baseline_percent"].median()) if len(out) else math.nan,
        "win_rate_vs_baseline": float((out["actual_gain_vs_baseline_percent"] > 0).mean()) if len(out) else math.nan,
    }
    return out, summary


def decision_vs_baseline_metrics(
    df: pd.DataFrame,
    pred_col: str,
    actual_col: str,
    group_col: str,
    candidate_col: str,
    baseline_candidate: str,
) -> dict:
    """Approximate keep/merge as candidate-vs-baseline preference.

    This is not boundary-level keep/merge. It answers whether the predicted sign
    of each complete scheme's gain over NB=P matches the measured sign.
    """
    total = correct = 0
    weighted_total = weighted_correct = 0.0
    for _, g in df.groupby(group_col, dropna=False):
        gg = g.copy()
        gg[pred_col] = finite_series(gg[pred_col])
        gg[actual_col] = finite_series(gg[actual_col])
        base = gg[gg[candidate_col].astype(str) == str(baseline_candidate)]
        if base.empty:
            continue
        base = base.iloc[0]
        if not (np.isfinite(base[pred_col]) and np.isfinite(base[actual_col])):
            continue
        for _, row in gg.iterrows():
            if str(row[candidate_col]) == str(baseline_candidate):
                continue
            if not (np.isfinite(row[pred_col]) and np.isfinite(row[actual_col])):
                continue
            pred_delta = float(row[pred_col]) - float(base[pred_col])
            actual_delta = float(row[actual_col]) - float(base[actual_col])
            if actual_delta == 0:
                continue
            ok = (pred_delta == 0) or (np.sign(pred_delta) == np.sign(actual_delta))
            total += 1
            correct += int(ok)
            w = abs(actual_delta)
            weighted_total += w
            weighted_correct += w if ok else 0.0
    return {
        "baseline_decision_pairs": int(total),
        "baseline_sign_accuracy": correct / total if total else math.nan,
        "baseline_weighted_sign_accuracy": weighted_correct / weighted_total if weighted_total else math.nan,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Candidate/scheme-level CSV.")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--group-col", default="matrix")
    ap.add_argument("--candidate-col", default="candidate_p")
    ap.add_argument("--actual-col", default="measured_numerical_ms")
    ap.add_argument(
        "--prediction-col",
        action="append",
        default=[],
        help="Predicted scheme time column. Can be repeated. If omitted, uses raw_kernel_sum_ms or sums kernel prediction columns.",
    )
    ap.add_argument("--baseline-candidate", default="2048", help="Baseline candidate for gain/sign comparison, e.g. P=2048.")
    args = ap.parse_args()

    inp = Path(args.input)
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(inp)
    if "has_measurement" in df.columns:
        df = df[finite_series(df["has_measurement"]).fillna(0) > 0].copy()

    prediction_cols = list(args.prediction_col)
    if not prediction_cols:
        if "raw_kernel_sum_ms" in df.columns:
            prediction_cols = ["raw_kernel_sum_ms"]
        elif all(c in df.columns for c in PRED_KERNEL_COLS):
            df["sum_kernel_predicted_ms"] = df[PRED_KERNEL_COLS].apply(pd.to_numeric, errors="coerce").sum(axis=1)
            prediction_cols = ["sum_kernel_predicted_ms"]
        else:
            raise SystemExit("No prediction column found. Pass --prediction-col or provide raw_kernel_sum_ms/kernel prediction columns.")

    summaries = []
    for pred_col in prediction_cols:
        if pred_col not in df.columns:
            raise SystemExit(f"prediction column not found: {pred_col}")
        if args.actual_col not in df.columns:
            raise SystemExit(f"actual column not found: {args.actual_col}")
        tag = pred_col.replace("/", "_").replace(" ", "_")
        reg = regression_metrics(df, pred_col, args.actual_col)
        pair = pairwise_metrics(df, pred_col, args.actual_col, args.group_col)
        oracle_df, oracle = oracle_metrics(df, pred_col, args.actual_col, args.group_col, args.candidate_col)
        base_df, base = baseline_metrics(df, pred_col, args.actual_col, args.group_col, args.candidate_col, args.baseline_candidate)
        sign = decision_vs_baseline_metrics(df, pred_col, args.actual_col, args.group_col, args.candidate_col, args.baseline_candidate)

        oracle_df.to_csv(outdir / f"{tag}.oracle_regret_by_{args.group_col}.csv", index=False)
        base_df.to_csv(outdir / f"{tag}.gain_vs_baseline_by_{args.group_col}.csv", index=False)
        pd.DataFrame(pair["by_group"]).to_csv(outdir / f"{tag}.pairwise_by_{args.group_col}.csv", index=False)

        summary = {
            "prediction_col": pred_col,
            "actual_col": args.actual_col,
            "input": str(inp),
            "rows": int(len(df)),
            "groups": int(df[args.group_col].nunique(dropna=False)),
            "candidate_col": args.candidate_col,
            "baseline_candidate": args.baseline_candidate,
            **{f"scheme_{k}": v for k, v in reg.items()},
            **pair,
            **{f"oracle_{k}": v for k, v in oracle.items()},
            **base,
            **sign,
        }
        summary.pop("by_group", None)
        summaries.append(summary)

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(outdir / "scheme_level_summary.csv", index=False)
    (outdir / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "scheme_level_aggregation_eval_v1",
                "input": str(inp),
                "output_dir": str(outdir),
                "group_col": args.group_col,
                "candidate_col": args.candidate_col,
                "actual_col": args.actual_col,
                "prediction_cols": prediction_cols,
                "baseline_candidate": args.baseline_candidate,
            },
            indent=2,
        )
        + "\n"
    )
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
