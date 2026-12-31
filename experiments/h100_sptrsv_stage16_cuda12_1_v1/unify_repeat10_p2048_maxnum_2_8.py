#!/usr/bin/env python3
"""Merge the repeat-10 MAX_NUM=2..7 and separately scheduled MAX_NUM=8 batches."""
import csv
import math
import statistics
from collections import Counter
from pathlib import Path

ROOT=Path('/output/Partition')
PARENT=ROOT/'artifacts/h100_p2048_maxnum_2_7_stage16_cuda12_1_v1'
A=PARENT/'repeat10_interleaved'
B=PARENT/'repeat10_max_num8'
OUT=PARENT/'repeat10_unified_max_num2_8'
METRICS=['partition_decision_ms','symbolic_exclusive_ms','symbolic_cumulative_ms',
         'preprocess_ms','numerical_ms','solve_ms','unattributed_overhead_ms','total_ms']

def read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))

def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def gm(values):
    values=[float(x) for x in values if x not in ('',None) and float(x)>0]
    return math.exp(sum(math.log(x) for x in values)/len(values))

OUT.mkdir(parents=True,exist_ok=True)
details=[]
for label,path in [('interleaved_MAX_NUM_2_7',A/'measurements.csv'),('separate_batch_MAX_NUM_8',B/'measurements.csv')]:
    details.extend([{**r,'measurement_batch':label} for r in read(path)])
write(OUT/'measurements_max_num2_8.csv',details)

means=[]
for label,path in [('interleaved_MAX_NUM_2_7',A/'mean10.csv'),('separate_batch_MAX_NUM_8',B/'mean10.csv')]:
    means.extend([{**r,'measurement_batch':label} for r in read(path)])
write(OUT/'mean10_max_num2_8.csv',means)

summary=[]
for max_num in range(2,9):
    group=[r for r in means if int(r['MAX_NUM'])==max_num]
    passed=[r for r in group if r['correctness_status']=='PASS_LE_1E-5']
    item={'P':2048,'MAX_NUM':max_num,'max_block_size':2048*max_num,
          'measurement_batch':group[0]['measurement_batch'],'matrix_count_all':len(group),
          'matrix_count_pass':len(passed),'repeats_per_matrix':10}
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
best_num=min(r['geomean_numerical_ms_mean10_all16'] for r in summary)
best_total=min(r['geomean_total_ms_mean10_all16'] for r in summary)
for r in summary:
    r['numerical_slowdown_vs_best']=r['geomean_numerical_ms_mean10_all16']/best_num
    r['total_slowdown_vs_best']=r['geomean_total_ms_mean10_all16']/best_total
write(OUT/'geomean_max_num2_8.csv',summary)

best=[]
for matrix in dict.fromkeys(r['matrix'] for r in means):
    group=[r for r in means if r['matrix']==matrix]
    bn=min(group,key=lambda r:float(r['numerical_ms_mean']))
    bt=min(group,key=lambda r:float(r['total_ms_mean']))
    best.append({'matrix':matrix,'best_MAX_NUM_numerical_mean10':bn['MAX_NUM'],
        'best_numerical_ms_mean10':bn['numerical_ms_mean'],'best_MAX_NUM_total_mean10':bt['MAX_NUM'],
        'best_total_ms_mean10':bt['total_ms_mean'],'correctness_status':bn['correctness_status']})
write(OUT/'best_max_num_by_matrix_mean10.csv',best)
print('details',len(details),'means',len(means))
print('best numerical counts',dict(sorted(Counter(r['best_MAX_NUM_numerical_mean10'] for r in best).items())))
print('best total counts',dict(sorted(Counter(r['best_MAX_NUM_total_mean10'] for r in best).items())))
for r in summary:
 print(r['MAX_NUM'],r['geomean_numerical_ms_mean10_all16'],r['geomean_total_ms_mean10_all16'],r['numerical_slowdown_vs_best'],r['total_slowdown_vs_best'])
