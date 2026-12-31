#!/usr/bin/env python3
"""Matrix-grouped CV, model selection, freezing, and untouched external evaluation."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


FEATURES = (
    "raw_kernel_sum_ms",
    "getrf_predicted_ms",
    "gessm_predicted_ms",
    "tstrf_predicted_ms",
    "ssssm_dense_predicted_ms",
    "task_count",
    "block_count",
    "lu_nonzero_blocks",
    "candidate_p",
)
TARGET = "measured_pipeline_ms"


def load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def vector(row):
    return [math.log1p(max(0.0, float(row[k]))) for k in FEATURES]


def make_model(name):
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    if name == "extra_trees":
        return ExtraTreesRegressor(
            n_estimators=500, min_samples_leaf=2, max_features=0.8,
            random_state=20260731, n_jobs=-1,
        )
    if name == "hgb":
        return HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=7,
            min_samples_leaf=5, l2_regularization=1.0,
            random_state=20260731,
        )
    raise ValueError(name)


def fit(name, rows):
    model = make_model(name)
    model.fit(np.asarray([vector(r) for r in rows]),
              np.log(np.asarray([float(r[TARGET]) for r in rows])))
    return model


def predict(model, rows):
    return np.exp(model.predict(np.asarray([vector(r) for r in rows])))


def grouped_metrics(rows):
    detail = []
    correlations = []
    for matrix in sorted({r["matrix"] for r in rows}):
        rr = [r for r in rows if r["matrix"] == matrix]
        rr.sort(key=lambda r: r["prediction"])
        oracle = min(rr, key=lambda r: float(r[TARGET]))
        chosen = rr[0]
        regret = 100.0 * (float(chosen[TARGET]) / float(oracle[TARGET]) - 1.0)
        rho = spearmanr([r["prediction"] for r in rr],
                        [float(r[TARGET]) for r in rr]).statistic
        if math.isfinite(rho):
            correlations.append(float(rho))
        detail.append({
            "matrix": matrix,
            "selected_p": int(chosen["candidate_p"]),
            "oracle_p": int(oracle["candidate_p"]),
            "top1_hit": int(chosen["candidate_p"] == oracle["candidate_p"]),
            "top2_hit": int(any(r["candidate_p"] == oracle["candidate_p"] for r in rr[:2])),
            "regret_percent": regret,
            "spearman": float(rho) if math.isfinite(rho) else "",
        })
    regrets = [r["regret_percent"] for r in detail]
    return {
        "matrices": len(detail),
        "top1_accuracy": sum(r["top1_hit"] for r in detail) / len(detail),
        "top2_accuracy": sum(r["top2_hit"] for r in detail) / len(detail),
        "mean_regret_percent": float(np.mean(regrets)),
        "median_regret_percent": float(np.median(regrets)),
        "p95_regret_percent": float(np.percentile(regrets, 95)),
        "max_regret_percent": max(regrets),
        "mean_spearman": float(np.mean(correlations)) if correlations else None,
    }, detail


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def attach_external_measurements(features, runs, training_names):
    good = {}
    for r in runs:
        if (r.get("returncode") == "0" and r.get("timed_out") == "0"
                and r.get("pipeline_ms")):
            good[(r["matrix"], int(r["nb"]))] = r
    by_matrix = {}
    for r in features:
        by_matrix.setdefault(r["matrix"], []).append(r)
    accepted, excluded = [], []
    for matrix, rr in sorted(by_matrix.items()):
        reasons = []
        if matrix in training_names:
            reasons.append("training_overlap")
        if len(rr) != 5 or any((matrix, int(r["candidate_p"])) not in good for r in rr):
            reasons.append("incomplete_five_nb_measurement")
        if reasons:
            excluded.append({"matrix": matrix, "reason": "+".join(reasons)})
            continue
        for r in rr:
            x = dict(r)
            x[TARGET] = good[(matrix, int(r["candidate_p"]))]["pipeline_ms"]
            accepted.append(x)
    return accepted, excluded


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--training", required=True)
    ap.add_argument("--external-features", required=True)
    ap.add_argument("--external-runs", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    train = [r for r in load_csv(args.training) if r.get("has_measurement") == "1"]
    names = sorted({r["matrix"] for r in train})
    if len(train) != 5 * len(names):
        raise RuntimeError("training data must contain exactly five candidates per matrix")

    groups = np.asarray([r["matrix"] for r in train])
    splitter = GroupKFold(n_splits=5)
    reports = {}
    cv_details = {}
    for model_name in ("ridge", "extra_trees", "hgb"):
        oof = []
        for fold, (tr, va) in enumerate(splitter.split(train, groups=groups), 1):
            train_fold = [train[i] for i in tr]
            valid_fold = [dict(train[i]) for i in va]
            values = predict(fit(model_name, train_fold), valid_fold)
            for r, value in zip(valid_fold, values):
                r["prediction"] = float(value)
                r["fold"] = fold
                r["model"] = model_name
            oof.extend(valid_fold)
        reports[model_name], cv_details[model_name] = grouped_metrics(oof)
        write_csv(out / f"cv_{model_name}_by_matrix.csv", cv_details[model_name])

    selected_name = min(reports, key=lambda k: (
        reports[k]["mean_regret_percent"], -reports[k]["top1_accuracy"]
    ))
    final_model = fit(selected_name, train)
    bundle = {
        "model": final_model,
        "model_name": selected_name,
        "features": FEATURES,
        "candidates": (2048, 4096, 6144, 8192, 10240),
        "target": TARGET,
    }
    model_path = out / "frozen_scheme_nb_ranker.joblib"
    joblib.dump(bundle, model_path)

    external, excluded = attach_external_measurements(
        load_csv(args.external_features), load_csv(args.external_runs), set(names)
    )
    ext_pred = predict(final_model, external)
    for r, value in zip(external, ext_pred):
        r["prediction"] = float(value)
    external_report, external_detail = grouped_metrics(external)
    write_csv(out / "external_by_matrix.csv", external_detail)
    write_csv(out / "external_excluded.csv", excluded)
    write_csv(out / "external_candidate_predictions.csv", external)

    summary = {
        "schema": "scheme_nb_ranker_v2",
        "selection_protocol": "5-fold GroupKFold by matrix; select minimum OOF mean regret",
        "training_matrices": len(names),
        "training_rows": len(train),
        "features": list(FEATURES),
        "target": TARGET,
        "cv": reports,
        "selected_model": selected_name,
        "external_protocol": "exclude training-name overlap and matrices without all five successful NBs",
        "external": external_report,
        "external_excluded": excluded,
        "training_sha256": sha256(args.training),
        "external_features_sha256": sha256(args.external_features),
        "external_runs_sha256": sha256(args.external_runs),
        "frozen_model_sha256": sha256(model_path),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
