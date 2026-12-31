#!/usr/bin/env python3
"""Append the repeat-10 P=4096/M=4 configuration to the unified table."""
import csv,math,statistics,shutil
from collections import Counter
from pathlib import Path
ROOT=Path('/output/Partition')
BASE=ROOT/'artifacts/h100_p2048_maxnum_2_7_stage16_cuda12_1_v1/repeat10_unified_max_num2_8'
SRC=ROOT/'artifacts/h100_p4096_max_num4_stage16_cuda12_1_v1/repeat10/mean10.csv'
TABLE=BASE/'geomean_max_num2_8.csv';BACKUP=BASE/'geomean_max_num2_8.before_p4096_max_num4.csv'
METRICS=['total_ms','partition_decision_ms','symbolic_exclusive_ms','symbolic_cumulative_ms','preprocess_ms','numerical_ms','solve_ms','unattributed_overhead_ms']
def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def gm(xs):
 xs=[float(x) for x in xs if x not in ('',None) and float(x)>0];return math.exp(sum(math.log(x) for x in xs)/len(xs))
def write(p,rows):
 fields=[]
 for r in rows:
  for k in r:
   if k not in fields:fields.append(k)
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
if not BACKUP.exists():shutil.copy2(TABLE,BACKUP)
base=[r for r in read(TABLE) if int(r['P'])==2048]
g=read(SRC);passed=[r for r in g if r['correctness_status']=='PASS_LE_1E-5']
item={'P':4096,'MAX_NUM':4,'max_block_size':16384,'measurement_batch':'separate_repeat10_P4096_MAX_NUM4','matrix_count_all':len(g),'matrix_count_pass':len(passed),'repeats_per_matrix':10}
for key in METRICS:
 item[f'geomean_{key}_mean10_all16']=gm([r[f'{key}_mean'] for r in g]);item[f'geomean_{key}_mean10_pass11']=gm([r[f'{key}_mean'] for r in passed]);cvs=[float(r[f'{key}_cv_percent']) for r in g];item[f'median_{key}_cv_percent_all16']=statistics.median(cvs);item[f'max_{key}_cv_percent_all16']=max(cvs)
c=Counter(r['correctness_status'] for r in g);item.update(correctness_pass=c['PASS_LE_1E-5'],correctness_large_finite=c['LARGE_FINITE'],correctness_nonfinite=c['NONFINITE'])
rows=base+[item];bn=min(float(r['geomean_numerical_ms_mean10_all16']) for r in rows);bt=min(float(r['geomean_total_ms_mean10_all16']) for r in rows)
for r in rows:r['numerical_slowdown_vs_best']=float(r['geomean_numerical_ms_mean10_all16'])/bn;r['total_slowdown_vs_best']=float(r['geomean_total_ms_mean10_all16'])/bt
write(TABLE,rows)
write(BASE/'geomean_with_p4096_max_num4.csv',rows)
means=read(BASE/'mean10_max_num2_8.csv')+[{**r,'measurement_batch':'separate_repeat10_P4096_MAX_NUM4'} for r in g]
write(BASE/'mean10_with_p4096_max_num4.csv',means)
print('P4096M4',item['geomean_numerical_ms_mean10_all16'],item['geomean_total_ms_mean10_all16'],item['geomean_numerical_ms_mean10_pass11'],item['geomean_total_ms_mean10_pass11'])
for r in rows:print(r['P'],r['MAX_NUM'],r['geomean_numerical_ms_mean10_all16'],r['geomean_total_ms_mean10_all16'],r['numerical_slowdown_vs_best'],r['total_slowdown_vs_best'])
