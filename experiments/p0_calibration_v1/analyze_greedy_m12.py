#!/usr/bin/env python3
"""Compare P=2048/MAX_NUM=12 Greedy against measured uniform-NB baselines."""
import argparse,csv,math,statistics
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt

def geo_change(values):return 100*(math.exp(statistics.mean(math.log1p(x/100) for x in values))-1)
def main():
 q=argparse.ArgumentParser();q.add_argument('--greedy',required=True);q.add_argument('--fixed',required=True);q.add_argument('--output',required=True);a=q.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 g=[x for x in csv.DictReader(open(a.greedy)) if x['returncode']=='0' and x['timed_out']=='0'];f=[x for x in csv.DictReader(open(a.fixed)) if x['returncode']=='0' and x['timed_out']=='0' and int(x['nb'])<=24576];by=defaultdict(dict)
 for x in f:by[x['matrix']][int(x['nb'])]=x
 rows=[]
 for x in g:
  m=x['matrix'];fixed=by[m];num=float(x['numerical_s']);pipe=float(x['pipeline_ms'])/1000;nbn,rn=min(fixed.items(),key=lambda z:float(z[1]['numerical_s']));nbp,rp=min(fixed.items(),key=lambda z:float(z[1]['pipeline_ms']));on=float(rn['numerical_s']);op=float(rp['pipeline_ms'])/1000
  rows.append(dict(matrix=m,p=2048,max_num=12,selected_blocks=int(x['selected_blocks']),base_blocks=int(x['base_blocks']),candidates=int(x['candidates']),build_ms=float(x['build_ms']),search_ms=float(x['search_ms']),decision_ms=float(x['build_ms'])+float(x['search_ms']),greedy_numerical_s=num,numerical_oracle_nb=nbn,numerical_oracle_s=on,numerical_vs_oracle_percent=100*(num/on-1),numerical_vs_nb2048_percent=100*(num/float(fixed[2048]['numerical_s'])-1),numerical_vs_nb4096_percent=100*(num/float(fixed[4096]['numerical_s'])-1),greedy_pipeline_s=pipe,pipeline_oracle_nb=nbp,pipeline_oracle_s=op,pipeline_vs_oracle_percent=100*(pipe/op-1),pipeline_vs_nb2048_percent=100*(pipe/(float(fixed[2048]['pipeline_ms'])/1000)-1),pipeline_vs_nb4096_percent=100*(pipe/(float(fixed[4096]['pipeline_ms'])/1000)-1),gpu_model=x['gpu_model'],measurement_repeats=1))
 fields=list(rows[0]);
 with (out/'comparison.csv').open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(rows)
 metrics={k:[r[k] for r in rows] for k in ('numerical_vs_oracle_percent','numerical_vs_nb2048_percent','numerical_vs_nb4096_percent','pipeline_vs_oracle_percent','pipeline_vs_nb2048_percent','pipeline_vs_nb4096_percent')}
 summary={k:(geo_change(v),statistics.median(v),sum(x<0 for x in v)) for k,v in metrics.items()}
 lines=['# Greedy P=2048, MAX_NUM=12 on RTX PRO 6000','', '- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition','- Warmup: 0; repeats: 1 per configuration','- Ten matrices with complete fixed-NB measurements; audikw_1 excluded because four configurations were killed by resource exhaustion.','', '| Matrix | Blocks (base→selected) | Decision ms | Greedy numerical s | Numerical oracle NB/time | Δ numerical | Greedy pipeline s | Pipeline oracle NB/time | Δ pipeline |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in rows:lines.append(f"| {r['matrix']} | {r['base_blocks']}→{r['selected_blocks']} | {r['decision_ms']:.3f} | {r['greedy_numerical_s']:.3f} | {r['numerical_oracle_nb']} / {r['numerical_oracle_s']:.3f} | {r['numerical_vs_oracle_percent']:+.2f}% | {r['greedy_pipeline_s']:.3f} | {r['pipeline_oracle_nb']} / {r['pipeline_oracle_s']:.3f} | {r['pipeline_vs_oracle_percent']:+.2f}% |")
 lines+=['','## Aggregate','', '| Comparison | Geometric-mean change | Median change | Greedy faster |','|---|---:|---:|---:|']
 labels={'numerical_vs_oracle_percent':'Numerical vs measured uniform oracle','numerical_vs_nb2048_percent':'Numerical vs fixed NB=2048','numerical_vs_nb4096_percent':'Numerical vs fixed NB=4096','pipeline_vs_oracle_percent':'Pipeline vs measured uniform oracle','pipeline_vs_nb2048_percent':'Pipeline vs fixed NB=2048','pipeline_vs_nb4096_percent':'Pipeline vs fixed NB=4096'}
 for k,label in labels.items():gg,med,wins=summary[k];lines.append(f'| {label} | {gg:+.2f}% | {med:+.2f}% | {wins}/10 |')
 lines+=['','Negative values mean that Greedy is faster. Fixed-NB and Greedy points are single runs; small differences require repeated confirmation. For G3_circuit, ecology1, and inline_1 the uniform oracle includes NB=24576; for the other matrices it covers NB up to 16384.']
 (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
 fig,ax=plt.subplots(figsize=(9.2,4.4),constrained_layout=True);names=[r['matrix'] for r in rows];vals=[-r['numerical_vs_oracle_percent'] for r in rows];colors=['#2f7d32' if v>=0 else '#c43c39' for v in vals];ax.bar(range(len(names)),vals,color=colors);ax.axhline(0,color='black',linewidth=.8);ax.set_xticks(range(len(names)));ax.set_xticklabels(names,rotation=38,ha='right',fontsize=8);ax.set_ylabel('Greedy speedup over uniform-NB oracle (%)');ax.set_title('P=2048, MAX_NUM=12 (single run, RTX PRO 6000)');ax.grid(axis='y',linestyle=':',alpha=.6);fig.savefig(out/'greedy_vs_uniform_oracle.pdf',bbox_inches='tight');fig.savefig(out/'greedy_vs_uniform_oracle.png',dpi=300,bbox_inches='tight');plt.close(fig)
 print('rows',len(rows),'numerical_geo_change',summary['numerical_vs_oracle_percent'][0],'pipeline_geo_change',summary['pipeline_vs_oracle_percent'][0])
if __name__=='__main__':main()
