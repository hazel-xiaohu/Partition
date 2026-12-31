#!/usr/bin/env python3
"""Build the requested 19-matrix Main/greedy stage-time table."""
import csv, re
from pathlib import Path

R=Path('/output/Partition')
BASE=R/'artifacts/greedy_ge1p2_structural30_main_8nb_backward_exact_rtx_pro6000_cuda12_8_v1'
SUP=R/'artifacts/pro6000_two_matrix_main_greedy_cuda12_8_v1'
OUT=SUP/'main_vs_greedy_stage_times.csv'
NAMES='''Trefethen_20000b
a2nnsnsl
Ga3As3H12
t3dl_e
a0nsdsil
rajat21
lowThrust_6
c-55
jan99jac060sc
bodyy5
webbase-1M
delaunay_n17
HTC_336_4438
tmt_sym
va2010
epb3
cz40948
thermal2
thermomech_TC'''.split()
CONFIGS=('main_native','greedy_backward_exact')
FLOAT=r'([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)'
P={
 'partition_decision_ms':re.compile(r'wall_clock partition_decision_total_ms='+FLOAT),
 'symbolic_total_ms':re.compile(r'wall_clock symbolic_total_ms='+FLOAT),
 'preprocess_ms':re.compile(r'the preprocess time is\s+'+FLOAT+r'\s+s'),
 'numerical_ms':re.compile(r'the numerical time is\s+'+FLOAT+r'\s+s'),
 'end_to_end_ms':re.compile(r'wall_clock pipeline_total_ms='+FLOAT),
 'residual':re.compile(r'error is\s+([+\-0-9.eE]+|inf|nan)',re.I),
}
FIELDS=['matrix','method','status','end_to_end_ms','partition_decision_ms','symbolic_total_ms','preprocess_ms','numerical_ms','residual','log']

def extract(log,key):
 text=log.read_text(errors='replace'); m=P[key].search(text)
 if not m: return ''
 try:
  value=float(m.group(1))
 except ValueError:
  return m.group(1)
 return value*1000 if key in ('preprocess_ms','numerical_ms') else value

def main():
 rows=[]
 for matrix in NAMES:
  for config in CONFIGS:
   primary=BASE/'logs'/matrix/f'{config}.log'
   extra=SUP/'logs'/f'{matrix}_{config}.log'
   log=primary if primary.exists() else extra
   data={k:extract(log,k) for k in P}
   status='OK' if data['end_to_end_ms']!='' else ('OOM' if 'cuda malloc error' in log.read_text(errors='replace') else 'INCOMPLETE')
   if config=='main_native': data['partition_decision_ms']=0.0
   rows.append({'matrix':matrix,'method':'Pangu Main' if config=='main_native' else 'greedy backward exact','status':status,**data,'log':str(log)})
 with OUT.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=FIELDS,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
 print(OUT)

if __name__=='__main__': main()
