#!/usr/bin/env python3
"""Analyze Main native and v4.1 exact against constrained/expanded NB oracles."""
import argparse, csv, json, math, statistics
from pathlib import Path

CONSTRAINED = {2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384}

def load(path):
    with open(path, newline="") as f: return list(csv.DictReader(f))

def f(row, key):
    try: return float(row[key])
    except (KeyError, TypeError, ValueError): return None

def valid(row, key): return row.get("returncode") == "0" and f(row, key) is not None
def pct(x): return 100.0 * x
def gm(values): return math.exp(statistics.mean(math.log(x) for x in values))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--native-exact", required=True)
    p.add_argument("--fixed", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args(); out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    ne = load(a.native_exact); fixed = load(a.fixed)
    matrices = sorted({r["matrix"] for r in ne})
    rows = []
    for name in matrices:
        native = next((r for r in ne if r["matrix"] == name and r["configuration"] == "main_native" and r["returncode"] == "0"), None)
        exact = next((r for r in ne if r["matrix"] == name and r["configuration"] == "v4_1_exact" and r["returncode"] == "0"), None)
        candidates = [r for r in fixed if r["matrix"] == name and r["returncode"] == "0"]
        row = {"matrix": name, "main_ok": int(native is not None), "v4_1_ok": int(exact is not None), "fixed_valid": len(candidates)}
        for metric, key, scale in (("numerical", "numerical_s", 1.0), ("pipeline", "pipeline_ms", 0.001)):
            m = f(native, key) if native else None; e = f(exact, key) if exact else None
            if m is not None: m *= scale
            if e is not None: e *= scale
            constrained = [r for r in candidates if int(r["nb"]) in CONSTRAINED and valid(r, key)]
            expanded = [r for r in candidates if valid(r, key)]
            oc = min(constrained, key=lambda r: f(r, key)) if constrained else None
            oe = min(expanded, key=lambda r: f(r, key)) if expanded else None
            row[f"main_{metric}_s"] = m
            row[f"v4_1_{metric}_s"] = e
            row[f"v4_1_speedup_vs_main_{metric}"] = m/e if m and e else None
            row[f"v4_1_reduction_vs_main_{metric}_percent"] = pct(1-e/m) if m and e else None
            for tag, oracle in (("constrained", oc), ("expanded", oe)):
                ov = f(oracle, key) * scale if oracle else None
                row[f"{tag}_oracle_{metric}_nb"] = int(oracle["nb"]) if oracle else None
                row[f"{tag}_oracle_{metric}_s"] = ov
                row[f"v4_1_regret_vs_{tag}_{metric}_percent"] = pct(e/ov-1) if e and ov else None
        rows.append(row)
    fields = list(rows[0]); csv_path = out / "comparison_by_matrix.csv"
    with csv_path.open("w", newline="") as fcsv:
        w = csv.DictWriter(fcsv, fieldnames=fields); w.writeheader(); w.writerows(rows)
    complete = [r for r in rows if r["main_ok"] and r["v4_1_ok"] and r["fixed_valid"]]
    summary = {"matrices": len(rows), "complete_matrices": len(complete), "constrained_nbs": sorted(CONSTRAINED),
               "expanded_nbs": sorted({int(r["nb"]) for r in fixed})}
    for metric in ("numerical", "pipeline"):
        msum = sum(r[f"main_{metric}_s"] for r in complete); esum = sum(r[f"v4_1_{metric}_s"] for r in complete)
        csum = sum(r[f"constrained_oracle_{metric}_s"] for r in complete); xsum = sum(r[f"expanded_oracle_{metric}_s"] for r in complete)
        summary[metric] = {
            "main_total_s": msum, "v4_1_total_s": esum,
            "constrained_oracle_total_s": csum, "expanded_oracle_total_s": xsum,
            "v4_1_weighted_speedup_vs_main": msum/esum,
            "v4_1_weighted_reduction_vs_main_percent": pct(1-esum/msum),
            "v4_1_weighted_regret_vs_constrained_percent": pct(esum/csum-1),
            "v4_1_weighted_regret_vs_expanded_percent": pct(esum/xsum-1),
            "v4_1_matrix_geomean_speedup_vs_main": gm([r[f"v4_1_speedup_vs_main_{metric}"] for r in complete]),
            "v4_1_matrix_geomean_ratio_vs_constrained": gm([r[f"v4_1_{metric}_s"]/r[f"constrained_oracle_{metric}_s"] for r in complete]),
            "v4_1_matrix_geomean_ratio_vs_expanded": gm([r[f"v4_1_{metric}_s"]/r[f"expanded_oracle_{metric}_s"] for r in complete]),
            "expanded_oracle_nb_gt_16384_count": sum(r[f"expanded_oracle_{metric}_nb"] > 16384 for r in complete),
            "expanded_oracle_nb_gt_16384_fraction": sum(r[f"expanded_oracle_{metric}_nb"] > 16384 for r in complete)/len(complete),
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = ["# H100 v4.1 exact vs Main and expanded fixed-NB oracle", "",
             f"Complete matrices: {len(complete)}/{len(rows)}. Preliminary pass: no warmup, one run per configuration.", "",
             "| Matrix | Main num s | v4.1 num s | num speedup | constrained num NB/regret | expanded num NB/regret | Main pipe s | v4.1 pipe s | pipe speedup | constrained pipe NB/regret | expanded pipe NB/regret |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in complete:
        lines.append(f"| {r['matrix']} | {r['main_numerical_s']:.3f} | {r['v4_1_numerical_s']:.3f} | {r['v4_1_speedup_vs_main_numerical']:.2f}x | {r['constrained_oracle_numerical_nb']} / {r['v4_1_regret_vs_constrained_numerical_percent']:+.1f}% | {r['expanded_oracle_numerical_nb']} / {r['v4_1_regret_vs_expanded_numerical_percent']:+.1f}% | {r['main_pipeline_s']:.3f} | {r['v4_1_pipeline_s']:.3f} | {r['v4_1_speedup_vs_main_pipeline']:.2f}x | {r['constrained_oracle_pipeline_nb']} / {r['v4_1_regret_vs_constrained_pipeline_percent']:+.1f}% | {r['expanded_oracle_pipeline_nb']} / {r['v4_1_regret_vs_expanded_pipeline_percent']:+.1f}% |")
    lines += ["", "## Aggregate", ""]
    for metric in ("numerical", "pipeline"):
        s = summary[metric]
        lines += [f"### {metric}", "",
                  f"- v4.1 vs Main: {s['v4_1_weighted_speedup_vs_main']:.3f}x weighted speedup ({s['v4_1_weighted_reduction_vs_main_percent']:+.2f}% time reduction).",
                  f"- v4.1 weighted regret vs constrained oracle: {s['v4_1_weighted_regret_vs_constrained_percent']:+.2f}%.",
                  f"- v4.1 weighted regret vs expanded oracle: {s['v4_1_weighted_regret_vs_expanded_percent']:+.2f}%.",
                  f"- Expanded oracle NB > 16384: {s['expanded_oracle_nb_gt_16384_count']}/{len(complete)} ({100*s['expanded_oracle_nb_gt_16384_fraction']:.1f}%).", ""]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")

if __name__ == "__main__": main()
