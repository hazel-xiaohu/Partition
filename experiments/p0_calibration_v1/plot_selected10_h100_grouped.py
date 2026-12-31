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
font=choose_font();plt.rcParams.update({"font.family":font,"mathtext.fontset":"stix","pdf.fonttype":42,"ps.fonttype":42,"font.size":10})
fig,ax=plt.subplots(figsize=(16,6),constrained_layout=True);x=np.arange(len(MATRIX_ORDER));group_width=.84;bar_width=group_width/len(NBS);colors=plt.get_cmap("tab10").colors[:len(NBS)]
successful_values=[v for m in MATRIX_ORDER for v in normalized[m].values() if v is not None];ymax=max(successful_values)*1.14
for j,nb in enumerate(NBS):
 positions=x-group_width/2+(j+.5)*bar_width;heights=[normalized[m][nb] if normalized[m][nb] is not None else 0 for m in MATRIX_ORDER]
 bars=ax.bar(positions,heights,width=bar_width*.92,label=str(nb),color=colors[j],edgecolor="black",linewidth=.25)
 for i,matrix in enumerate(MATRIX_ORDER):
  if normalized[matrix][nb] is None:
   ax.text(positions[i],1.03,"Failed",rotation=90,ha="center",va="bottom",fontsize=7.5,color="crimson",fontweight="bold")
   bars[i].set_facecolor("none");bars[i].set_edgecolor("crimson");bars[i].set_hatch("//");bars[i].set_height(1)
ax.axhline(1,color="black",linestyle="--",linewidth=.8,alpha=.75);ax.set_xticks(x);ax.set_xticklabels(MATRIX_ORDER,rotation=22,ha="right")
ax.set_ylabel("Normalized numerical time\n(relative to per-matrix best)");ax.set_xlabel("Matrix");ax.set_ylim(0,ymax);ax.grid(axis="y",linestyle=":",linewidth=.6,alpha=.7)
ax.legend(title="NB",ncol=6,loc="upper center",bbox_to_anchor=(.5,1.13),frameon=False,columnspacing=1.2,handlelength=1.4)
#ax.set_title("PanguLU-main fixed-NB numerical time on NVIDIA H100 80GB HBM3")
png=OUT/"matrix16_selected10_h100_main_nb_normalized_grouped.png";pdf=OUT/"matrix16_selected10_h100_main_nb_normalized_grouped.pdf"
fig.savefig(png,dpi=600,bbox_inches="tight");fig.savefig(pdf,bbox_inches="tight");plt.close(fig)
print(f"font={font}");print(png);print(pdf);print(csv_path)
