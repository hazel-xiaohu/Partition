#!/usr/bin/env python3
"""Decisive, leakage-safe audit of model-P + conditional Greedy vs rule oracle."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold


FEATURES = (
    "raw_kernel_sum_ms", "getrf_predicted_ms", "gessm_predicted_ms",
    "tstrf_predicted_ms", "ssssm_dense_predicted_ms", "task_count",
    "block_count", "lu_nonzero_blocks", "candidate_p",
)
CANDIDATES = (2048, 4096, 6144, 8192, 10240)
BASE_P = (2048, 4096)


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def vec(r):
    return [math.log1p(max(0.0, float(r[k]))) for k in FEATURES]


def model():
    return ExtraTreesRegressor(
        n_estimators=500, min_samples_leaf=2, max_features=0.8,
        random_state=20260731, n_jobs=-1,
    )


def geomean(values):
    return math.exp(statistics.mean(math.log(v) for v in values))


def percentile(values, q):
    return float(np.percentile(np.asarray(values, dtype=float), q))


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--greedy-2048", required=True)
    ap.add_argument("--greedy-4096", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--benefit-threshold", type=float, default=0.05)
    a = ap.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)

    data = [r for r in load(a.dataset) if r.get("has_measurement") == "1"]
    names = sorted({r["matrix"] for r in data})
    if len(data) != len(names) * len(CANDIDATES):
        raise RuntimeError("dataset must have exactly five measured candidates per matrix")

    # Matrix-grouped out-of-fold predictions. Restriction to two deployable base P
    # values is applied only after predictions, without looking at target time.
    groups = np.asarray([r["matrix"] for r in data])
    pred = np.empty(len(data))
    folds = np.zeros(len(data), dtype=int)
    for fold, (tr, va) in enumerate(GroupKFold(5).split(data, groups=groups), 1):
        m = model()
        m.fit(np.asarray([vec(data[i]) for i in tr]),
              np.log(np.asarray([float(data[i]["measured_pipeline_ms"]) for i in tr])))
        pred[va] = np.exp(m.predict(np.asarray([vec(data[i]) for i in va])))
        folds[va] = fold
    by = {}
    for i, r0 in enumerate(data):
        r = dict(r0)
        r["oof_prediction_ms"] = float(pred[i])
        r["fold"] = int(folds[i])
        by[(r["matrix"], int(r["candidate_p"]))] = r

    def greedy_rows(path, expected_p):
        good = {}
        for r in load(path):
            if (r.get("returncode") == "0" and r.get("timed_out", "0") == "0"
                    and int(r["p"]) == expected_p and r.get("pipeline_ms")):
                good[r["matrix"]] = r
        return good

    greedy = {2048: greedy_rows(a.greedy_2048, 2048),
              4096: greedy_rows(a.greedy_4096, 4096)}
    paired = sorted(set(greedy[2048]) & set(greedy[4096]) & set(names))
    model_p_all = []
    for matrix in names:
        five = [by[(matrix, p)] for p in CANDIDATES]
        two = [by[(matrix, p)] for p in BASE_P]
        selected = min(two, key=lambda r: r["oof_prediction_ms"])
        oracle = min(five, key=lambda r: float(r["measured_pipeline_ms"]))
        two_oracle = min(two, key=lambda r: float(r["measured_pipeline_ms"]))
        rule_ms = float(selected["measured_pipeline_ms"])
        oracle_ms = float(oracle["measured_pipeline_ms"])
        model_p_all.append({
            "matrix": matrix, "fold": selected["fold"],
            "model_selected_p": int(selected["candidate_p"]),
            "two_p_oracle": int(two_oracle["candidate_p"]),
            "five_nb_oracle": int(oracle["candidate_p"]),
            "model_rule_pipeline_ms": rule_ms,
            "five_nb_oracle_pipeline_ms": oracle_ms,
            "regret_vs_five_oracle_percent": 100.0 * (rule_ms / oracle_ms - 1.0),
        })

    details = []
    for matrix in paired:
        five = [by[(matrix, p)] for p in CANDIDATES]
        two = [by[(matrix, p)] for p in BASE_P]
        selected = min(two, key=lambda r: r["oof_prediction_ms"])
        p = int(selected["candidate_p"])
        oracle = min(five, key=lambda r: float(r["measured_pipeline_ms"]))
        rule = by[(matrix, p)]
        gr = greedy[p][matrix]
        predicted_benefit = 1.0 - float(gr["predicted_ms"]) / float(rule["raw_kernel_sum_ms"])
        apply = predicted_benefit >= a.benefit_threshold
        conditional_ms = float(gr["pipeline_ms"]) if apply else float(rule["measured_pipeline_ms"])
        rule_ms = float(rule["measured_pipeline_ms"])
        oracle_ms = float(oracle["measured_pipeline_ms"])
        details.append({
            "matrix": matrix, "fold": rule["fold"], "model_selected_p": p,
            "two_p_oracle": min(two, key=lambda r: float(r["measured_pipeline_ms"]))["candidate_p"],
            "five_nb_oracle": oracle["candidate_p"],
            "model_rule_pipeline_ms": rule_ms,
            "greedy_pipeline_ms": float(gr["pipeline_ms"]),
            "five_nb_oracle_pipeline_ms": oracle_ms,
            "predicted_greedy_benefit_percent": 100.0 * predicted_benefit,
            "conditional_applied": int(apply),
            "conditional_pipeline_ms": conditional_ms,
            "model_p_regret_vs_five_oracle_percent": 100.0 * (rule_ms / oracle_ms - 1.0),
            "greedy_change_vs_selected_rule_percent": 100.0 * (float(gr["pipeline_ms"]) / rule_ms - 1.0),
            "conditional_regret_vs_five_oracle_percent": 100.0 * (conditional_ms / oracle_ms - 1.0),
        })

    if not details:
        raise RuntimeError("no paired Greedy matrices")
    ratios_rule = [r["model_rule_pipeline_ms"] / r["five_nb_oracle_pipeline_ms"] for r in details]
    ratios_greedy_rule = [r["greedy_pipeline_ms"] / r["model_rule_pipeline_ms"] for r in details]
    ratios_cond = [r["conditional_pipeline_ms"] / r["five_nb_oracle_pipeline_ms"] for r in details]
    model_regret = [100.0 * (x - 1.0) for x in ratios_rule]
    all_model_ratios = [r["model_rule_pipeline_ms"] / r["five_nb_oracle_pipeline_ms"] for r in model_p_all]
    all_model_regret = [100.0 * (x - 1.0) for x in all_model_ratios]
    cond_regret = [100.0 * (x - 1.0) for x in ratios_cond]
    summary = {
        "schema": "decisive_model_p_conditional_greedy_v1",
        "protocol": "5-fold matrix-grouped OOF ExtraTrees; choose P from {2048,4096}; apply Greedy iff predicted kernel benefit >= frozen threshold",
        "all_rule_matrices": len(names),
        "paired_greedy_matrices": len(details),
        "candidate_rule_nb": list(CANDIDATES),
        "deployable_base_p": list(BASE_P),
        "benefit_threshold_percent": 100.0 * a.benefit_threshold,
        "model_p_all_33": {
            "two_p_top1_accuracy": statistics.mean(int(r["model_selected_p"] == r["two_p_oracle"]) for r in model_p_all),
            "median_regret_vs_five_oracle_percent": statistics.median(all_model_regret),
            "p90_regret_vs_five_oracle_percent": percentile(all_model_regret, 90),
            "max_regret_vs_five_oracle_percent": max(all_model_regret),
            "geomean_regret_vs_five_oracle_percent": 100.0 * (geomean(all_model_ratios) - 1.0),
        },
        "model_p_paired_19": {
            "two_p_top1_accuracy": statistics.mean(int(str(r["model_selected_p"]) == str(r["two_p_oracle"])) for r in details),
            "median_regret_vs_five_oracle_percent": statistics.median(model_regret),
            "p90_regret_vs_five_oracle_percent": percentile(model_regret, 90),
            "max_regret_vs_five_oracle_percent": max(model_regret),
            "geomean_regret_vs_five_oracle_percent": 100.0 * (geomean(ratios_rule) - 1.0),
        },
        "greedy_vs_selected_rule": {
            "wins": sum(x < 1.0 for x in ratios_greedy_rule),
            "ties": sum(abs(x - 1.0) <= 1e-12 for x in ratios_greedy_rule),
            "losses": sum(x > 1.0 for x in ratios_greedy_rule),
            "geomean_change_percent": 100.0 * (geomean(ratios_greedy_rule) - 1.0),
            "median_change_percent": statistics.median(100.0 * (x - 1.0) for x in ratios_greedy_rule),
        },
        "conditional": {
            "applied": sum(r["conditional_applied"] for r in details),
            "wins_vs_selected_rule": sum(r["conditional_pipeline_ms"] < r["model_rule_pipeline_ms"] for r in details),
            "losses_vs_selected_rule": sum(r["conditional_pipeline_ms"] > r["model_rule_pipeline_ms"] for r in details),
            "median_regret_vs_five_oracle_percent": statistics.median(cond_regret),
            "p90_regret_vs_five_oracle_percent": percentile(cond_regret, 90),
            "max_regret_vs_five_oracle_percent": max(cond_regret),
            "geomean_regret_vs_five_oracle_percent": 100.0 * (geomean(ratios_cond) - 1.0),
        },
        "limitations": [
            "Greedy measurements currently have one run per P/matrix.",
            "Rule-NB and Greedy measurements use separate implementations, so pipeline difference includes Partition framework overhead.",
            "The 19 paired matrices are a measured subset of the 33 rule-NB matrices.",
        ],
    }
    write_csv(out / "model_p_all_33.csv", model_p_all)
    write_csv(out / "by_matrix.csv", details)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    c = summary["conditional"]
    g = summary["greedy_vs_selected_rule"]
    m = summary["model_p_all_33"]
    verdict = ("SUPPORTED" if g["geomean_change_percent"] < -3.0 and g["wins"] > g["losses"]
               and c["p90_regret_vs_five_oracle_percent"] <= 15.0 else "NOT_SUPPORTED")
    lines = [
        "# 决定性验证：模型选 P + 条件性 Greedy",
        "", f"结论：**{verdict}**", "",
        "协议：matrix-grouped 5-fold OOF ExtraTrees 在 `{2048,4096}` 中选择基础 P；",
        f"仅当 Greedy 预测收益至少 `{100*a.benefit_threshold:.1f}%` 时执行合并；规则 oracle 来自五种实测 NB。",
        "", "## 汇总", "",
        f"- 完整规则 NB：{len(names)} 个矩阵；Greedy 严格配对：{len(details)} 个矩阵。",
        f"- 全部 33 矩阵上，模型 P 相对五-NB oracle：几何平均 regret {m['geomean_regret_vs_five_oracle_percent']:.3f}%，中位 {m['median_regret_vs_five_oracle_percent']:.3f}%，P90 {m['p90_regret_vs_five_oracle_percent']:.3f}%。",
        f"- Greedy 相对模型所选规则 P：{g['wins']} 胜/{g['losses']} 负，几何平均变化 {g['geomean_change_percent']:+.3f}%。",
        f"- 条件门控执行 {c['applied']}/{len(details)} 次，其中 {c['wins_vs_selected_rule']} 次加速、{c['losses_vs_selected_rule']} 次退化。",
        f"- 最终条件策略相对五-NB oracle：几何平均 regret {c['geomean_regret_vs_five_oracle_percent']:.3f}%，P90 {c['p90_regret_vs_five_oracle_percent']:.3f}%。",
        "", "## 解释", "",
        "如果结论为 NOT_SUPPORTED，则当前 kernel 聚合收益不能作为可靠的 Greedy 安全门控；",
        "应把论文主线收缩为规则 NB/P 排序，并在获得候选级真实收益标签前暂停声称条件性混合分块具有稳定端到端优势。",
        "", "## 限制", "",
    ] + [f"- {x}" for x in summary["limitations"]]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
