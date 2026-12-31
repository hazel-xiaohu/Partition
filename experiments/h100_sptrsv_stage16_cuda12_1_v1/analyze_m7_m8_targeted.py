#!/usr/bin/env python3
"""Targeted M=7 versus M=8 performance, variability, and partition audit."""
import csv,math
from pathlib import Path
ROOT=Path('/output/Partition')
P=ROOT/'artifacts/h100_p2048_maxnum_2_7_stage16_cuda12_1_v1/repeat10_unified_max_num2_8'
means=list(csv.DictReader((P/'mean10_max_num2_8.csv').open()))
by={(r['matrix'],int(r['MAX_NUM'])):r for r in means}
ptr=list(csv.DictReader((P/'ptr_audit_m7_m8/ptr_summary.csv').open()))
pb={(r['matrix'],int(r['MAX_NUM'])):r for r in ptr}
historical={}
for name in ('cz40948','thermal2','thermomech_TC'):
 path=ROOT/f'artifacts/large_matrix_greedy_quality_h100_v1/{name}/greedy_backward_audit.csv'
 rows=list(csv.DictReader(path.open())); accepted=[int(r['merged_width']) for r in rows if r['action']=='merge']
 historical[name]={'cap_active':int(8 in accepted),'count_width8_actions':accepted.count(8),'source':str(path)}
out=[]
for name in dict.fromkeys(r['matrix'] for r in means):
 a,b=by[name,7],by[name,8]
 p7,p8=pb.get((name,7)),pb.get((name,8))
 if p8:
  max8=int(p8['max_block_width']);cap=int(max8>14336);count=int(p8['count_16384']);source=p8['ptr_audit']
 else:
  max8='';cap=historical[name]['cap_active'];count=historical[name]['count_width8_actions'];source=historical[name]['source']
 def stats(metric):
  m7,m8=float(a[f'{metric}_mean']),float(b[f'{metric}_mean']);s7,s8=float(a[f'{metric}_stdev']),float(b[f'{metric}_stdev'])
  se=math.sqrt(s7*s7/10+s8*s8/10);z=(m7-m8)/se if se else float('inf')
  return m7,m8,m7/m8,(m7/m8-1)*100,float(a[f'{metric}_cv_percent']),float(b[f'{metric}_cv_percent']),z,int(z>1.96)
 ns=stats('numerical_ms');ts=stats('total_ms')
 out.append({'matrix':name,'m8_cap_active':cap,'m8_uses_exact_16384':int(count>0),'m8_width8_block_or_action_count':count,
  'm7_m8_ptr_same':int(p7['ptr']==p8['ptr']) if p7 and p8 else 'UNKNOWN','m7_max_block_width':p7['max_block_width'] if p7 else '',
  'm8_max_block_width':max8,'ptr_evidence_source':source,
  'm7_numerical_mean_ms':ns[0],'m8_numerical_mean_ms':ns[1],'numerical_speedup_m7_over_m8':ns[2],'numerical_improvement_pct':ns[3],
  'm7_numerical_cv_pct':ns[4],'m8_numerical_cv_pct':ns[5],'numerical_difference_z_approx':ns[6],'numerical_m8_better_approx95':ns[7],
  'm7_total_mean_ms':ts[0],'m8_total_mean_ms':ts[1],'total_speedup_m7_over_m8':ts[2],'total_improvement_pct':ts[3],
  'm7_total_cv_pct':ts[4],'m8_total_cv_pct':ts[5],'total_difference_z_approx':ts[6],'total_m8_better_approx95':ts[7],
  'numerical_log_contribution':math.log(ns[2]),'measurement_caveat':'M7 and M8 were measured in separate batches'})
with (P/'m7_vs_m8_targeted_audit.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
print('rows',len(out),'cap_active',sum(r['m8_cap_active'] for r in out),'ptr_same_known',sum(r['m7_m8_ptr_same']==1 for r in out))
