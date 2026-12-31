#!/usr/bin/env python3
"""Label and merge the matrix16 fixed-NB and boundary-probe measurements."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


GPU_MODEL = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
GPU_LABEL = "RTX_PRO_6000_BLACKWELL_SERVER_EDITION"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-runs", required=True)
    ap.add_argument("--boundary-runs", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    merged = []
    for batch, path in (("matrix16_selected11", args.main_runs),
                        ("boundary_probe_24576_32768", args.boundary_runs)):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                row = dict(row)
                row.update({
                    "experiment_id": "matrix16_selected11_fixed_nb_rtx_pro6000_v1",
                    "source_batch": batch,
                    "gpu_vendor": "NVIDIA",
                    "gpu_model": GPU_MODEL,
                    "gpu_label": GPU_LABEL,
                    "gpu_count": "1",
                    "warmups": "0",
                    "measurement_repeats": "1",
                    "baseline_implementation": "PanguLU-main",
                })
                merged.append(row)
    merged.sort(key=lambda r: (r["matrix"], int(r["nb"])))
    leading = ["experiment_id", "source_batch", "gpu_vendor", "gpu_model", "gpu_label",
               "gpu_count", "warmups", "measurement_repeats", "baseline_implementation"]
    fields = leading + [k for k in merged[0] if k not in leading]
    with (out / "runs_labeled_rtx_pro6000.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(merged)

    boundary_names = ("G3_circuit", "ecology1", "inline_1")
    boundary = [r for r in merged if r["matrix"] in boundary_names and
                r["returncode"] == "0" and r["timed_out"] == "0"]
    summary_fields = ["matrix", "nb", "numerical_s", "pipeline_s", "gpu_model", "source_batch"]
    summary = []
    for r in boundary:
        summary.append({
            "matrix": r["matrix"],
            "nb": r["nb"],
            "numerical_s": r["numerical_s"],
            "pipeline_s": float(r["pipeline_ms"]) / 1000.0,
            "gpu_model": r["gpu_model"],
            "source_batch": r["source_batch"],
        })
    with (out / "boundary_probe_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary_fields)
        w.writeheader()
        w.writerows(sorted(summary, key=lambda r: (r["matrix"], int(r["nb"]))))

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2), constrained_layout=True)
    for ax, matrix in zip(axes, boundary_names):
        rows = sorted((r for r in summary if r["matrix"] == matrix), key=lambda r: int(r["nb"]))
        xs = [int(r["nb"]) for r in rows]
        ys = [float(r["numerical_s"]) for r in rows]
        ax.plot(xs, ys, marker="o", linewidth=1.5, markersize=4, color="#1f5a99")
        best = min(range(len(ys)), key=ys.__getitem__)
        ax.scatter([xs[best]], [ys[best]], marker="*", s=65, color="#c43c39", zorder=4)
        ax.axvline(16384, color="gray", linestyle="--", linewidth=0.8)
        ax.set_title(matrix)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1024, 2048, 4096, 8192, 16384, 24576, 32768])
        ax.set_xticklabels(["1K", "2K", "4K", "8K", "16K", "24K", "32K"], rotation=35, fontsize=7)
        ax.grid(True, linestyle=":", linewidth=0.55, alpha=0.7)
    fig.supxlabel("Uniform block size (NB)")
    fig.supylabel("Numerical factorization time (s)")
    fig.savefig(out / "boundary_probe_nb_vs_numerical_time.pdf", bbox_inches="tight")
    fig.savefig(out / "boundary_probe_nb_vs_numerical_time.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"merged_rows={len(merged)} boundary_success={len(summary)} gpu={GPU_MODEL}")


if __name__ == "__main__":
    main()
