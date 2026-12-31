#!/usr/bin/env python3
"""Auditable size-throughput diagnostic; not the P0 selector."""
import argparse,csv,math,statistics
from pathlib import Path
K=('GETRF','GESSM','TSTRF','SSSSM_dense');B=(1024,2048,4096,8192,16384)
def main():
 q=argparse.ArgumentParser();q.add_argument('--model-ready',required=True);q.add_argument('--output',required=True);a=q.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True);rows=[];scores={}
 for k in K:
  with open(Path(a.model_ready)/f'{k}.model_ready_v3.csv',newline='') as f:data=list(csv.DictReader(f))
  per={}
  for r in data:
   t=float(r['label_time_ms']);op=float(r['replay_operation_count_v2']);key=(r['matrix_id'],int(r['block_size']))
   if t>0 and op>0:per.setdefault(key,[]).append(op/(t*1e-3))
  qv={b:statistics.median(statistics.median(v) for (m,bb),v in per.items() if bb==b) for b in B};peak=max(qv.values())
  for b in B:scores[k,b]=qv[b]/peak;rows.append({'kernel':k,'block_size':b,'throughput_ops_s':qv[b],'normalized_throughput':scores[k,b]})
 for b in B:
  v=[scores[k,b] for k in K];rows.append({'kernel':'GEOMEAN_4K','block_size':b,'throughput_ops_s':'','normalized_throughput':math.prod(v)**.25})
 with (out/'kernel_size_throughput.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print('wrote',out/'kernel_size_throughput.csv')
if __name__=='__main__':main()
