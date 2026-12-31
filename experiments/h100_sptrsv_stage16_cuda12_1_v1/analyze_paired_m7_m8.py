#!/usr/bin/env python3
"""Analyze same-batch, order-balanced paired M=7/M=8 measurements."""
import csv,math,statistics
from collections import Counter
from pathlib import Path

ROOT=Path('/output/Partition')
OUT=ROOT/'artifacts/h100_p2048_maxnum_2_7_stage16_cuda12_1_v1/paired_interleaved_m7_m8'
rows=list(csv.DictReader((OUT/'measurements.csv').open()))
METRICS=('numerical_ms','total_ms')
T95={6:2.447,8:2.306,9:2.262,15:2.131}

def mean(xs):return statistics.mean(xs)
def sd(xs):return statistics.stdev(xs)
def gm(xs):return math.exp(mean([math.log(x) for x in xs]))
def write(path,data):
 with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)

names=list(dict.fromkeys(r['matrix'] for r in rows));detail=[]
for name in names:
 group=[r for r in rows if r['matrix']==name];item={'matrix':name,'cohort':group[0]['cohort'],'pairs':10}
 for metric in METRICS:
  bym={m:[float(r[metric]) for r in group if int(r['MAX_NUM'])==m] for m in (7,8)}
  pairs=[]
  for rep in range(1,11):
   q={int(r['MAX_NUM']):float(r[metric]) for r in group if int(r['repeat'])==rep}
   pairs.append(q[7]-q[8])
  md=mean(pairs);se=sd(pairs)/math.sqrt(10);lo=md-T95[9]*se;hi=md+T95[9]*se
  item.update({f'm7_{metric}_mean':mean(bym[7]),f'm7_{metric}_stdev':sd(bym[7]),f'm7_{metric}_cv_pct':sd(bym[7])/mean(bym[7])*100,
   f'm8_{metric}_mean':mean(bym[8]),f'm8_{metric}_stdev':sd(bym[8]),f'm8_{metric}_cv_pct':sd(bym[8])/mean(bym[8])*100,
   f'{metric}_speedup_m7_over_m8':mean(bym[7])/mean(bym[8]),f'{metric}_improvement_pct':(mean(bym[7])/mean(bym[8])-1)*100,
   f'{metric}_paired_difference_mean_ms':md,f'{metric}_paired_difference_ci95_low_ms':lo,f'{metric}_paired_difference_ci95_high_ms':hi,
   f'{metric}_paired_conclusion':'M8_BETTER' if lo>0 else ('M7_BETTER' if hi<0 else 'NO_CLEAR_DIFFERENCE')})
 detail.append(item)
write(OUT/'per_matrix_paired_summary.csv',detail)

summaries=[]
for cohort in ('cap_active','ptr_invariant_control','all16'):
 group=detail if cohort=='all16' else [r for r in detail if r['cohort']==cohort];n=len(group);item={'cohort':cohort,'matrix_count':n,'pairs_per_matrix':10}
 for metric in METRICS:
  ratios=[r[f'{metric}_speedup_m7_over_m8'] for r in group];logs=[math.log(x) for x in ratios];t=T95[n-1]
  center=mean(logs);half=t*sd(logs)/math.sqrt(n) if n>1 else 0
  item.update({f'{metric}_geomean_speedup_m7_over_m8':math.exp(center),f'{metric}_geomean_speedup_ci95_low':math.exp(center-half),f'{metric}_geomean_speedup_ci95_high':math.exp(center+half),
   f'{metric}_matrices_m8_faster':sum(x>1 for x in ratios),f'{metric}_matrices_m7_faster':sum(x<1 for x in ratios),
   f'{metric}_paired_sig_m8_better':sum(r[f'{metric}_paired_conclusion']=='M8_BETTER' for r in group),f'{metric}_paired_sig_m7_better':sum(r[f'{metric}_paired_conclusion']=='M7_BETTER' for r in group),
   f'{metric}_median_m7_cv_pct':statistics.median(r[f'm7_{metric}_cv_pct'] for r in group),f'{metric}_median_m8_cv_pct':statistics.median(r[f'm8_{metric}_cv_pct'] for r in group)})
  for order,label in [('M7_then_M8','m7_first'),('M8_then_M7','m8_first')]:
   ors=[]
   for name in [r['matrix'] for r in group]:
    z=[r for r in rows if r['matrix']==name and r['execution_order']==order]
    a=mean([float(r[metric]) for r in z if int(r['MAX_NUM'])==7]);b=mean([float(r[metric]) for r in z if int(r['MAX_NUM'])==8]);ors.append(a/b)
   item[f'{metric}_geomean_speedup_{label}']=gm(ors)
 summaries.append(item)
write(OUT/'cohort_paired_summary.csv',summaries)

lines=['# Same-batch paired M=7 versus M=8','', 'Speedup is M7 time / M8 time; values above 1 favor M8.','',
 '| Cohort | N | Numerical speedup (95% CI) | Total speedup (95% CI) | Numerical significant | Total significant |',
 '|---|---:|---:|---:|---:|---:|']
for r in summaries:
 lines.append(f"| {r['cohort']} | {r['matrix_count']} | {r['numerical_ms_geomean_speedup_m7_over_m8']:.4f}x [{r['numerical_ms_geomean_speedup_ci95_low']:.4f}, {r['numerical_ms_geomean_speedup_ci95_high']:.4f}] | {r['total_ms_geomean_speedup_m7_over_m8']:.4f}x [{r['total_ms_geomean_speedup_ci95_low']:.4f}, {r['total_ms_geomean_speedup_ci95_high']:.4f}] | {r['numerical_ms_paired_sig_m8_better']}/{r['matrix_count']} | {r['total_ms_paired_sig_m8_better']}/{r['matrix_count']} |")
(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
for r in summaries:print(r)
