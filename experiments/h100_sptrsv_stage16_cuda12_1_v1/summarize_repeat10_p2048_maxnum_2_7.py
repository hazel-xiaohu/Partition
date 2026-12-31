#!/usr/bin/env python3
"""Summarize per-cell 10-run means across the 16 matrices."""
import csv
import math
import statistics
from collections import Counter
from pathlib import Path

ROOT=Path('/output/Partition')
OUT=ROOT/'artifacts/h100_p2048_maxnum_2_7_stage16_cuda12_1_v1/repeat10_interleaved'
MEAN=OUT/'mean10.csv'
METRICS=['partition_decision_ms','symbolic_exclusive_ms','symbolic_cumulative_ms',
         'preprocess_ms','numerical_ms','solve_ms','unattributed_overhead_ms','total_ms']

def gm(values):
    values=[float(x) for x in values if x not in ('',None) and float(x)>0]
    return math.exp(sum(math.log(x) for x in values)/len(values))

def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

rows=list(csv.DictReader(MEAN.open()))
summary=[]
for max_num in range(2,8):
    group=[r for r in rows if int(r['MAX_NUM'])==max_num]
    passed=[r for r in group if r['correctness_status']=='PASS_LE_1E-5']
    item={'P':2048,'MAX_NUM':max_num,'max_block_size':2048*max_num,
          'matrix_count_all':len(group),'matrix_count_pass':len(passed)}
    for metric in METRICS:
        item[f'geomean_{metric}_mean10_all16']=gm([r[f'{metric}_mean'] for r in group])
        item[f'geomean_{metric}_mean10_pass11']=gm([r[f'{metric}_mean'] for r in passed])
        cvs=[float(r[f'{metric}_cv_percent']) for r in group]
        item[f'median_{metric}_cv_percent_all16']=statistics.median(cvs)
        item[f'max_{metric}_cv_percent_all16']=max(cvs)
    counts=Counter(r['correctness_status'] for r in group)
    item.update(correctness_pass=counts['PASS_LE_1E-5'],correctness_large_finite=counts['LARGE_FINITE'],
                correctness_nonfinite=counts['NONFINITE'])
    summary.append(item)
best_num=min(summary,key=lambda r:r['geomean_numerical_ms_mean10_all16'])['geomean_numerical_ms_mean10_all16']
best_total=min(summary,key=lambda r:r['geomean_total_ms_mean10_all16'])['geomean_total_ms_mean10_all16']
for item in summary:
    item['numerical_slowdown_vs_best']=item['geomean_numerical_ms_mean10_all16']/best_num
    item['total_slowdown_vs_best']=item['geomean_total_ms_mean10_all16']/best_total
write(OUT/'geomean_of_mean10_by_max_num.csv',summary)

best=[]
for matrix in dict.fromkeys(r['matrix'] for r in rows):
    group=[r for r in rows if r['matrix']==matrix]
    bn=min(group,key=lambda r:float(r['numerical_ms_mean']))
    bt=min(group,key=lambda r:float(r['total_ms_mean']))
    best.append({'matrix':matrix,'best_MAX_NUM_numerical_mean10':bn['MAX_NUM'],
                 'best_numerical_ms_mean10':bn['numerical_ms_mean'],
                 'best_MAX_NUM_total_mean10':bt['MAX_NUM'],'best_total_ms_mean10':bt['total_ms_mean'],
                 'correctness_status':bn['correctness_status']})
write(OUT/'best_max_num_by_matrix_mean10.csv',best)
print('best numerical counts',dict(sorted(Counter(r['best_MAX_NUM_numerical_mean10'] for r in best).items())))
print('best total counts',dict(sorted(Counter(r['best_MAX_NUM_total_mean10'] for r in best).items())))
for r in summary:
    print(r['MAX_NUM'],r['geomean_numerical_ms_mean10_all16'],r['geomean_total_ms_mean10_all16'],
          r['median_numerical_ms_cv_percent_all16'],r['median_total_ms_cv_percent_all16'])
