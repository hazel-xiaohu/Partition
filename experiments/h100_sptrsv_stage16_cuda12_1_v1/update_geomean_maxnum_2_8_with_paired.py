#!/usr/bin/env python3
"""Update M=2..8 table, replacing M7/M8 with the same-batch paired experiment."""
import csv,math,os,statistics,shutil
from collections import Counter
from pathlib import Path

ROOT=Path('/output/Partition')
PARENT=ROOT/'artifacts/h100_p2048_maxnum_2_7_stage16_cuda12_1_v1'
OLD=PARENT/'repeat10_interleaved'
PAIR=PARENT/'paired_interleaved_m7_m8'
OUT=PARENT/'repeat10_unified_max_num2_8'
TIME=['total_ms','partition_decision_ms','symbolic_exclusive_ms','symbolic_cumulative_ms','preprocess_ms','numerical_ms','solve_ms','unattributed_overhead_ms','process_wall_s']
GM_TIME=TIME[:-1]

def read(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
 fields=[]
 for row in rows:
  for key in row:
   if key not in fields:fields.append(key)
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def gm(xs):
 xs=[float(x) for x in xs if x not in ('',None) and float(x)>0];return math.exp(sum(math.log(x) for x in xs)/len(xs))

# Preserve the previously published cross-batch table once.
old_table=OUT/'geomean_max_num2_8.csv';backup=OUT/'geomean_max_num2_8.before_same_batch_paired_m7_m8.csv'
if old_table.exists() and not backup.exists():shutil.copy2(old_table,backup)

base_means=[{**r,'measurement_batch':'interleaved_MAX_NUM_2_7'} for r in read(OLD/'mean10.csv') if int(r['MAX_NUM'])<=6]
paired=read(PAIR/'measurements.csv');paired_means=[]
for name in dict.fromkeys(r['matrix'] for r in paired):
 for m in (7,8):
  g=[r for r in paired if r['matrix']==name and int(r['MAX_NUM'])==m and r['status']=='OK']
  item={'matrix':name,'P':2048,'MAX_NUM':m,'max_block_size':2048*m,'successful_repeats':len(g),'requested_repeats':10,
        'correctness_status':Counter(r['correctness_status'] for r in g).most_common(1)[0][0],'measurement_batch':'same_batch_paired_MAX_NUM_7_8'}
  for key in TIME:
   vals=[float(r[key]) for r in g];item[f'{key}_mean']=statistics.mean(vals);item[f'{key}_stdev']=statistics.stdev(vals);item[f'{key}_cv_percent']=statistics.stdev(vals)/statistics.mean(vals)*100
  paired_means.append(item)
means=base_means+paired_means;means.sort(key=lambda r:(int(r['MAX_NUM']),r['matrix']))
write(OUT/'mean10_max_num2_8.csv',means)

old_detail=[{**r,'measurement_batch':'interleaved_MAX_NUM_2_7'} for r in read(OLD/'measurements.csv') if int(r['MAX_NUM'])<=6]
paired_detail=[{**r,'measurement_batch':'same_batch_paired_MAX_NUM_7_8'} for r in paired]
write(OUT/'measurements_max_num2_8.csv',old_detail+paired_detail)

summary=[]
for m in range(2,9):
 g=[r for r in means if int(r['MAX_NUM'])==m];passed=[r for r in g if r['correctness_status']=='PASS_LE_1E-5']
 item={'P':2048,'MAX_NUM':m,'max_block_size':2048*m,'measurement_batch':g[0]['measurement_batch'],'matrix_count_all':len(g),'matrix_count_pass':len(passed),'repeats_per_matrix':10}
 for key in GM_TIME:
  item[f'geomean_{key}_mean10_all16']=gm([r[f'{key}_mean'] for r in g]);item[f'geomean_{key}_mean10_pass11']=gm([r[f'{key}_mean'] for r in passed])
  cvs=[float(r[f'{key}_cv_percent']) for r in g];item[f'median_{key}_cv_percent_all16']=statistics.median(cvs);item[f'max_{key}_cv_percent_all16']=max(cvs)
 c=Counter(r['correctness_status'] for r in g);item.update(correctness_pass=c['PASS_LE_1E-5'],correctness_large_finite=c['LARGE_FINITE'],correctness_nonfinite=c['NONFINITE']);summary.append(item)
bn=min(r['geomean_numerical_ms_mean10_all16'] for r in summary);bt=min(r['geomean_total_ms_mean10_all16'] for r in summary)
for r in summary:r['numerical_slowdown_vs_best']=r['geomean_numerical_ms_mean10_all16']/bn;r['total_slowdown_vs_best']=r['geomean_total_ms_mean10_all16']/bt
write(old_table,summary)

best=[]
for name in dict.fromkeys(r['matrix'] for r in means):
 g=[r for r in means if r['matrix']==name];n=min(g,key=lambda r:float(r['numerical_ms_mean']));t=min(g,key=lambda r:float(r['total_ms_mean']))
 best.append({'matrix':name,'best_MAX_NUM_numerical_mean10':n['MAX_NUM'],'best_numerical_ms_mean10':n['numerical_ms_mean'],'best_MAX_NUM_total_mean10':t['MAX_NUM'],'best_total_ms_mean10':t['total_ms_mean'],'correctness_status':n['correctness_status']})
write(OUT/'best_max_num_by_matrix_mean10.csv',best)
print('means',len(means),'details',len(old_detail)+len(paired_detail));print('best num',dict(sorted(Counter(int(r['best_MAX_NUM_numerical_mean10']) for r in best).items())));print('best total',dict(sorted(Counter(int(r['best_MAX_NUM_total_mean10']) for r in best).items())))
for r in summary:print(r['MAX_NUM'],r['geomean_numerical_ms_mean10_all16'],r['geomean_total_ms_mean10_all16'],r['geomean_numerical_ms_mean10_pass11'],r['geomean_total_ms_mean10_pass11'])
