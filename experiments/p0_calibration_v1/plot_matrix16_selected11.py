#!/usr/bin/env python3
"""Plot single-run fixed-NB measurements for the selected matrix16 subset."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


NBS = (1024, 2048, 4096, 8192, 16384)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs_csv")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(args.runs_csv, newline="")))
    matrices = sorted({r["matrix"] for r in rows})
    by = {(r["matrix"], int(r["nb"])): r for r in rows}

    fields = ["matrix", "nb", "status", "returncode", "timed_out",
              "numerical_s", "pipeline_s", "symbolic_s", "preprocess_s", "residual", "log"]
    summary = []
    for matrix in matrices:
        for nb in NBS:
            r = by[(matrix, nb)]
            ok = r["returncode"] == "0" and r["timed_out"] == "0" and r["numerical_s"]
            summary.append({
                "matrix": matrix,
                "nb": nb,
                "status": "success" if ok else "failed",
                "returncode": r["returncode"],
                "timed_out": r["timed_out"],
                "numerical_s": r["numerical_s"] if ok else "",
                "pipeline_s": str(float(r["pipeline_ms"]) / 1000.0) if ok and r["pipeline_ms"] else "",
                "symbolic_s": str(float(r["symbolic_ms"]) / 1000.0) if r["symbolic_ms"] else "",
                "preprocess_s": r["preprocess_s"] or "",
                "residual": r["residual"] or "",
                "log": r["log"],
            })
    with (out / "nb_time_single_run.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary)

    for metric, ylabel, stem in (
        ("numerical_s", "Numerical factorization time (s)", "nb_vs_numerical_time"),
        ("pipeline_s", "Pipeline time (s)", "nb_vs_pipeline_time"),
    ):
        fig, axes = plt.subplots(3, 4, figsize=(12.2, 7.1), constrained_layout=True)
        for ax, matrix in zip(axes.flat, matrices):
            group = [r for r in summary if r["matrix"] == matrix]
            good = [r for r in group if r["status"] == "success" and r[metric]]
            bad = [r for r in group if r["status"] != "success"]
            xs = [int(r["nb"]) for r in good]
            ys = [float(r[metric]) for r in good]
            if good:
                ax.plot(xs, ys, marker="o", linewidth=1.4, markersize=3.8, color="#1f5a99")
                best = min(range(len(ys)), key=ys.__getitem__)
                ax.scatter([xs[best]], [ys[best]], marker="*", s=58, color="#c43c39", zorder=4)
                fail_y = max(ys) * 1.08
                if max(ys) / max(min(ys), 1e-12) >= 8:
                    ax.set_yscale("log")
            else:
                fail_y = 1.0
            if bad:
                ax.scatter([int(r["nb"]) for r in bad], [fail_y] * len(bad), marker="x",
                           s=34, linewidth=1.3, color="#c43c39", label="failed")
                ax.legend(frameon=False, fontsize=6, loc="best")
            ax.set_title(matrix, fontsize=8.5)
            ax.set_xscale("log", base=2)
            ax.set_xticks(NBS)
            ax.set_xticklabels(["1K", "2K", "4K", "8K", "16K"], fontsize=7)
            ax.tick_params(axis="y", labelsize=7)
            ax.grid(True, linestyle=":", linewidth=0.55, alpha=0.7)
        for ax in axes.flat[len(matrices):]:
            ax.axis("off")
        fig.supxlabel("Uniform block size (NB)", fontsize=11)
        fig.supylabel(ylabel, fontsize=11)
        fig.savefig(out / f"{stem}.pdf", bbox_inches="tight")
        fig.savefig(out / f"{stem}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    complete = [m for m in matrices if all(by[(m, nb)]["returncode"] == "0" and by[(m, nb)]["timed_out"] == "0" for nb in NBS)]
    print(f"matrices={len(matrices)} complete={len(complete)} rows={len(rows)}")


if __name__ == "__main__":
    main()
