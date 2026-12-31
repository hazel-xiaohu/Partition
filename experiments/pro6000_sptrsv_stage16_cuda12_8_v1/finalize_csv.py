#!/usr/bin/env python3
"""Normalize all stage fields from completed raw logs without rerunning GPU work."""
import csv, math, re
from pathlib import Path

R=Path('/output/Partition')
OUT=R/'artifacts/pro6000_sptrsv_stage16_cuda12_8_v1'
SRC=OUT/'main_structure_greedy_sptrsv_stage_times.csv'
DST=OUT/'main_structure_greedy_sptrsv_stage_times.csv'
FIELDS=['matrix','method','status','correctness_status','total_ms','partition_decision_ms','symbolic_exclusive_ms','symbolic_cumulative_ms','preprocess_ms','numerical_ms','solve_ms','unattributed_overhead_ms','residual_factorization','residual_solve','returncode','process_wall_s','matrix_path','log']
NUM=r'([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)'

def val(p,t,scale=1.0,default=''):
 m=re.search(p,t,re.I|re.M)
 return float(m.group(1))*scale if m else default

def residuals(t):
 return re.findall(r'error is\s+([^\s]+)',t,re.I)

def correctness(x):
 try: z=float(x)
 except Exception: return 'MISSING'
 if not math.isfinite(z): return 'NONFINITE'
 return 'PASS_LE_1E-5' if abs(z)<=1e-5 else 'LARGE_FINITE'

rows=[]
for old in csv.DictReader(SRC.open()):
 t=Path(old['log']).read_text(errors='replace')
 method=old['method']
 sym=val(r'wall_clock symbolic_total_ms='+NUM,t)
 if sym=='': sym=val(r'the symbolic time is\s+'+NUM+r'\s+s',t,1000.0)
 prep=val(r'the preprocess time is\s+'+NUM+r'\s+s',t,1000.0)
 num=val(r'the numerical time is\s+'+NUM+r'\s+s',t,1000.0)
 pipe=val(r'wall_clock pipeline_total_ms='+NUM,t)
 solve=val(r'the sptrsv time is\s+'+NUM+r'\s+s',t,1000.0)
 part=val(r'wall_clock partition_decision_total_ms='+NUM,t,default=0.0) if method=='backward greedy exact' else 0.0
 rs=residuals(t); total=pipe+solve if pipe!='' and solve!='' else ''
 complete=all(x!='' for x in (sym,prep,num,pipe,solve)) and len(rs)>=2 and old['returncode']=='0'
 exclusive=sym-part if sym!='' else ''
 overhead=total-sym-prep-num-solve if complete else ''
 rows.append({**old,'status':'OK' if complete else old['status'],'correctness_status':correctness(rs[-1] if rs else ''),'total_ms':total,'partition_decision_ms':part,'symbolic_exclusive_ms':exclusive,'symbolic_cumulative_ms':sym,'preprocess_ms':prep,'numerical_ms':num,'solve_ms':solve,'unattributed_overhead_ms':overhead,'residual_factorization':rs[0] if rs else '','residual_solve':rs[-1] if rs else ''})

tmp=DST.with_suffix('.csv.tmp')
with tmp.open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=FIELDS,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
tmp.replace(DST)
print(f'wrote {DST}: rows={len(rows)}, ok={sum(r["status"]=="OK" for r in rows)}')
