#!/usr/bin/env python3
import csv
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
ROOT=Path("/output/Partition/artifacts/matrix16_selected10_main_fixed_nb_h100_v1")
OUT=ROOT/"normalized_grouped"
NBS=(1024,2048,4096,8192,16384,32768)
MATRIX_ORDER=("apache2","ASIC_680k","cage12","CoupCons3D","dielFilterV3real","ecology1","G3_circuit","inline_1","ldoor","SiO2")
def choose_font():
 names=set()
 for path in font_manager.findSystemFonts():
  try:names.add(font_manager.FontProperties(fname=path).get_name())
  except Exception:pass
 return "Times New Roman" if "Times New Roman" in names else "STIXGeneral"
OUT.mkdir(parents=True,exist_ok=True)
records=list(csv.DictReader((ROOT/"runs.csv").open()));by=defaultdict(dict)
for r in records:
 nb=int(r["nb"]);ok=r["returncode"]=="0" and r["timed_out"]=="0" and bool(r.get("numerical_s"))
 by[r["matrix"]][nb]={"status":"OK" if ok else "Failed","time":float(r["numerical_s"]) if ok else None,"returncode":r["returncode"]}
long_rows=[];normalized={}
for matrix in MATRIX_ORDER:
 successful=[by[matrix][nb]["time"] for nb in NBS if by[matrix][nb]["status"]=="OK"]
 if not successful:raise SystemExit(f"no successful configuration for {matrix}")
 best=min(successful);normalized[matrix]={}
 for nb in NBS:
  item=by[matrix][nb];value=item["time"]/best if item["status"]=="OK" else None;normalized[matrix][nb]=value
  long_rows.append({"platform":"NVIDIA H100 80GB HBM3","matrix":matrix,"nb":nb,"numerical_time_s":"" if item["time"] is None else f"{item['time']:.9f}","normalized_time":"" if value is None else f"{value:.9f}","normalization_reference_s":f"{best:.9f}","status":item["status"],"returncode":item["returncode"]})
csv_path=OUT/"matrix16_selected10_h100_main_nb_normalized.csv"
with csv_path.open("w",newline="") as f:
 fields=list(long_rows[0]);w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(long_rows)


font = choose_font()

plt.rcParams.update({
    "font.family": font,
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 10,
    "axes.linewidth": 0.8,
})

# 适当放大画布，保证矩阵名称水平显示时不拥挤
fig, ax = plt.subplots(
    figsize=(18, 7),
    constrained_layout=True
)

x = np.arange(len(MATRIX_ORDER))
group_width = 0.86
bar_width = group_width / len(NBS)
colors = plt.get_cmap("tab10").colors[:len(NBS)]

successful_values = [
    value
    for matrix in MATRIX_ORDER
    for value in normalized[matrix].values()
    if value is not None
]

ymax = max(successful_values) * 1.18

for j, nb in enumerate(NBS):
    positions = (
        x - group_width / 2
        + (j + 0.5) * bar_width
    )

    heights = [
        normalized[matrix][nb]
        if normalized[matrix][nb] is not None
        else 0
        for matrix in MATRIX_ORDER
    ]

    bars = ax.bar(
        positions,
        heights,
        width=bar_width * 0.90,
        label=str(nb),
        color=colors[j],
        edgecolor="black",
        linewidth=0.65,
        zorder=3,
    )

    # 对失败配置进行特殊标记
    for i, matrix in enumerate(MATRIX_ORDER):
        if normalized[matrix][nb] is None:
            bars[i].set_height(1.0)
            bars[i].set_facecolor("white")
            bars[i].set_edgecolor("crimson")
            bars[i].set_linewidth(0.9)
            bars[i].set_hatch("//")
            bars[i].set_zorder(4)

            ax.text(
                positions[i],
                1.04,
                "Failed",
                rotation=90,
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="crimson",
                fontweight="bold",
                zorder=5,
            )

# 每个矩阵的最佳归一化时间参考线
ax.axhline(
    1,
    color="black",
    linestyle="--",
    linewidth=0.9,
    alpha=0.8,
    zorder=2,
)

ax.set_xticks(x)

# 横坐标矩阵名称保持水平，不旋转
ax.set_xticklabels(
    MATRIX_ORDER,
    rotation=0,
    ha="center",
    fontsize=14,
)

ax.set_ylabel(
    "Normalized numerical time",
    fontsize=20,
)

ax.set_xlabel(
    "Matrix",
    fontsize=20,
    labelpad=8,
)

ax.set_ylim(0, ymax)

# 网格放在柱子后面
ax.grid(
    axis="y",
    linestyle=":",
    linewidth=0.7,
    alpha=0.75,
    zorder=0,
)

ax.set_axisbelow(True)

# 加强坐标轴边缘
for spine in ax.spines.values():
    spine.set_linewidth(0.9)
    spine.set_color("black")

# 将图例放在图内
legend = ax.legend(
    title="NB",
    ncol=6,
    loc="upper right",
    bbox_to_anchor=(0.985, 0.985),
    frameon=True,
    fancybox=False,
    framealpha=0.92,
    edgecolor="black",
    facecolor="white",
    borderpad=0.7,
    labelspacing=0.45,
    columnspacing=1.0,
    handlelength=1.5,
    handletextpad=0.5,
    fontsize=9,
    title_fontsize=9.5,
)

# 不设置标题，保持原有输出风格
# ax.set_title(
#     "PanguLU-main fixed-NB numerical time on NVIDIA H100 80GB HBM3"
# )

png = OUT / "matrix16_selected10_h100_main_nb_normalized_grouped.png"
pdf = OUT / "matrix16_selected10_h100_main_nb_normalized_grouped.pdf"
eps = OUT / "matrix16_selected10_h100_main_nb_normalized_grouped.eps"

# 保留原有 PNG、PDF 输出，同时新增 EPS
fig.savefig(
    png,
    dpi=600,
    bbox_inches="tight",
)

fig.savefig(
    pdf,
    bbox_inches="tight",
)

fig.savefig(
    eps,
    format="eps",
    bbox_inches="tight",
)

plt.close(fig)

print(f"font={font}")
print(png)
print(pdf)
print(eps)
print(csv_path)
