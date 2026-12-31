#!/usr/bin/env python3
"""One-panel normalized NB sensitivity plot for the ten complete matrices."""
import argparse,csv,math
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager

NBS=(1024,2048,4096,8192,16384)

def choose_font():
 names=set()
 for path in font_manager.findSystemFonts():
  try:names.add(font_manager.FontProperties(fname=path).get_name())
  except Exception:pass
 return 'Times New Roman' if 'Times New Roman' in names else 'STIXGeneral'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--runs',required=True);ap.add_argument('--output',required=True);a=ap.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 rows=[r for r in csv.DictReader(open(a.runs)) if r['returncode']=='0' and r['timed_out']=='0' and int(r['nb']) in NBS];by=defaultdict(dict)
 for r in rows:by[r['matrix']][int(r['nb'])]=float(r['numerical_s'])
 by={m:v for m,v in by.items() if all(nb in v for nb in NBS)}
 if len(by)!=10:raise SystemExit(f'expected 10 complete matrices, got {len(by)}')
 font=choose_font();plt.rcParams.update({'font.family':font,'mathtext.fontset':'stix','pdf.fonttype':42,'ps.fonttype':42,'font.size':10})
 markers=('o','s','^','D','v','P','X','<','>','h');colors=plt.get_cmap('tab10').colors;fig,ax=plt.subplots(figsize=(8.2,4.9),constrained_layout=True);x=range(len(NBS));normalized={}
 for i,(matrix,times) in enumerate(sorted(by.items())):
  best=min(times.values());y=[times[nb]/best for nb in NBS];normalized[matrix]=y
  ax.plot(x,y,label=matrix,marker=markers[i],color=colors[i],linewidth=1.45,markersize=4.6)
 geomean=[math.exp(sum(math.log(normalized[m][i]) for m in normalized)/len(normalized)) for i in x]
 ax.plot(x,geomean,label='Geometric mean',color='black',marker='*',linewidth=2.5,markersize=8,zorder=5)
 ax.axhline(1.0,color='gray',linestyle='--',linewidth=.8)
 ax.set_xticks(list(x));ax.set_xticklabels([str(nb) for nb in NBS])
 ax.set_xlabel('Uniform block size (NB)');ax.set_ylabel('Normalized numerical time (relative to per-matrix best)')
 ax.grid(True,linestyle=':',linewidth=.6,alpha=.7);ax.legend(ncol=2,fontsize=8,frameon=False,bbox_to_anchor=(1.01,.5),loc='center left',borderaxespad=0)
 fig.savefig(out/'selected10_normalized_nb.pdf',bbox_inches='tight')
 fig.savefig(out/'selected10_normalized_nb.png',dpi=600,bbox_inches='tight')
 plt.close(fig)
 with (out/'selected10_normalized_nb.csv').open('w',newline='') as f:
  fields=['matrix',*[f'nb_{nb}' for nb in NBS]];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for m,y in sorted(normalized.items()):w.writerow({'matrix':m,**{f'nb_{nb}':v for nb,v in zip(NBS,y)}})
  w.writerow({'matrix':'Geometric mean',**{f'nb_{nb}':v for nb,v in zip(NBS,geomean)}})
 print(f'matrices={len(by)} font={font} output={out}')
if __name__=='__main__':main()
