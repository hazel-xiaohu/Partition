#!/usr/bin/env python3
"""Merge the 16-matrix fixed-NB runs and draw paper-ready NB/time figures."""

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


NBS = (1024, 2048, 4096, 8192, 16384)
FIELDS = (
    "matrix",
    "nb",
    "repeats",
    "numerical_median_s",
    "numerical_min_s",
    "numerical_max_s",
    "pipeline_median_s",
    "pipeline_min_s",
    "pipeline_max_s",
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base-runs", required=True)
    p.add_argument("--extra-runs", required=True, nargs="+")
    p.add_argument("--output", required=True)
    return p.parse_args()


def read_successful(paths):
    rows = []
    for path in paths:
        with Path(path).open(newline="") as f:
            for row in csv.DictReader(f):
                if row["returncode"] != "0" or row["timed_out"] != "0":
                    continue
                nb = int(row["nb"])
                if nb not in NBS:
                    continue
                row["nb"] = nb
                row["repeat"] = int(row["repeat"])
                row["numerical_s"] = float(row["numerical_s"])
                row["pipeline_s"] = float(row["pipeline_ms"]) / 1000.0
                rows.append(row)
    return rows


def aggregate(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["matrix"], row["nb"])].append(row)
    matrices = sorted({key[0] for key in grouped})
    missing = [(matrix, nb) for matrix in matrices for nb in NBS if (matrix, nb) not in grouped]
    if len(matrices) != 16 or missing:
        raise SystemExit(f"expected 16 complete matrices; got {len(matrices)}, missing={missing}")
    result = []
    for matrix in matrices:
        for nb in NBS:
            group = grouped[(matrix, nb)]
            numerical = [r["numerical_s"] for r in group]
            pipeline = [r["pipeline_s"] for r in group]
            result.append(
                {
                    "matrix": matrix,
                    "nb": nb,
                    "repeats": len(group),
                    "numerical_median_s": statistics.median(numerical),
                    "numerical_min_s": min(numerical),
                    "numerical_max_s": max(numerical),
                    "pipeline_median_s": statistics.median(pipeline),
                    "pipeline_min_s": min(pipeline),
                    "pipeline_max_s": max(pipeline),
                }
            )
    return matrices, result


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def draw(matrices, rows, metric, output):
    lookup = {(r["matrix"], r["nb"]): r for r in rows}
    fig, axes = plt.subplots(4, 4, figsize=(12.2, 9.0), constrained_layout=True)
    for ax, matrix in zip(axes.flat, matrices):
        med = [lookup[(matrix, nb)][f"{metric}_median_s"] for nb in NBS]
        low = [lookup[(matrix, nb)][f"{metric}_min_s"] for nb in NBS]
        high = [lookup[(matrix, nb)][f"{metric}_max_s"] for nb in NBS]
        yerr = [[m - lo for m, lo in zip(med, low)], [hi - m for m, hi in zip(med, high)]]
        ax.errorbar(NBS, med, yerr=yerr, marker="o", linewidth=1.35, markersize=3.5,
                    capsize=2.0, color="#1f5a99")
        best = min(range(len(med)), key=med.__getitem__)
        ax.scatter([NBS[best]], [med[best]], marker="*", s=55, color="#c43c39", zorder=4)
        ax.set_title(matrix.replace("soc-sign-Slashdot081106", "Slashdot081106"), fontsize=8.5)
        ax.set_xscale("log", base=2)
        ax.set_xticks(NBS)
        ax.set_xticklabels(["1K", "2K", "4K", "8K", "16K"], fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(True, linestyle=":", linewidth=0.55, alpha=0.7)
        if max(med) / max(min(med), 1e-12) >= 8:
            ax.set_yscale("log")
    fig.supxlabel("Uniform block size (NB)", fontsize=11)
    label = "Numerical factorization time (s)" if metric == "numerical" else "Pipeline time (s)"
    fig.supylabel(label, fontsize=11)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_normalized(matrices, rows, output):
    lookup = {(r["matrix"], r["nb"]): r for r in rows}
    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    all_values = defaultdict(list)
    for matrix in matrices:
        times = [lookup[(matrix, nb)]["numerical_median_s"] for nb in NBS]
        base = times[1]
        normalized = [value / base for value in times]
        ax.plot(NBS, normalized, marker="o", linewidth=0.8, markersize=2.8, alpha=0.42)
        for nb, value in zip(NBS, normalized):
            all_values[nb].append(value)
    geomean = [math.exp(statistics.mean(math.log(v) for v in all_values[nb])) for nb in NBS]
    ax.plot(NBS, geomean, marker="D", linewidth=2.4, markersize=5.5,
            color="black", label="Geometric mean")
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(NBS)
    ax.set_xticklabels(["1024", "2048", "4096", "8192", "16384"])
    ax.set_xlabel("Uniform block size (NB)")
    ax.set_ylabel("Numerical time normalized to NB=2048")
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
    ax.legend(frameon=False)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_successful([args.base_runs, *args.extra_runs])
    matrices, summary = aggregate(rows)
    write_csv(out / "nb_time_summary_16.csv", summary)
    draw(matrices, summary, "numerical", out / "nb_vs_numerical_time_16")
    draw(matrices, summary, "pipeline", out / "nb_vs_pipeline_time_16")
    draw_normalized(matrices, summary, out / "nb_vs_normalized_numerical_time_16")
    print(f"successful_runs={len(rows)} matrices={len(matrices)} points={len(summary)}")


if __name__ == "__main__":
    main()
