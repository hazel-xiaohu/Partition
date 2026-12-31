#!/usr/bin/env python3
import csv, os, re, statistics, subprocess
from pathlib import Path
ROOT=Path('/output/Partition');D=ROOT/'artifacts/large_matrix_greedy_quality_h100_v1/a2nnsnsl/gpu_screen/refine'
EXE=ROOT/'artifacts/a2nnsnsl_backward_greedy_strict_proof_h100_v1/bin/PanguLU_output_matrices.h100_cuda12_1_sm90_bound_diag';MATRIX=ROOT/'artifacts/case_study16_candidate_download_20260814/matrices/a2nnsnsl.mtx'
NUM=re.compile(r'the numerical time is\s+([0-9.eE+-]+)\s+s');PIPE=re.compile(r'wall_clock pipeline_total_ms=([0-9.eE+-]+)');SYM=re.compile(r'wall_clock symbolic_total_ms=([0-9.eE+-]+)');RES=re.compile(r'error is\s+([0-9.eE+-]+)')
base=list(csv.DictReader((D/'repeats.csv').open()));ids={0,12,42,20,7};pool={int(x['candidate_id']):x for x in base if int(x['candidate_id']) in ids};rows=[x for x in base if int(x['candidate_id']) in ids];done={(int(x['repeat']),int(x['candidate_id'])) for x in rows if x['status']=='OK'}
def run(x,log):
 ptr=x['ptr'].split(';');env=os.environ.copy();env.update(PANGULU_PARTITION_ALGORITHM='no_merge',PANGULU_PARTITION_VERBOSE='0',PANGULU_PARTITION_CPU_THREADS='8');p=subprocess.run([str(EXE),'-F',str(MATRIX),'-N',str(len(ptr)-2),'-P',','.join(ptr)],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=300);log.write_text(p.stdout)
 def v(rx,scale=1):m=rx.search(p.stdout);return float(m.group(1))*scale if m else ''
 return dict(returncode=p.returncode,status='OK' if p.returncode==0 and NUM.search(p.stdout) else 'FAILED',numerical_ms=v(NUM,1000),pipeline_ms=v(PIPE),symbolic_ms=v(SYM),residual=v(RES),log=str(log))
out=D/'final_repeats.csv'
for repeat in range(30):
 order=sorted(ids) if repeat%2==0 else sorted(ids,reverse=True)
 for cid in order:
  if (repeat,cid) in done:continue
  x=pool[cid];print(repeat,cid,flush=True);z=run(x,D/f'logs/final_{repeat:02d}_candidate_{cid:03d}.log');rows.append(dict(repeat=repeat,candidate_id=cid,source=x['source'],model_rank=x['model_rank'],groups=x['groups'],predicted_ms=x['predicted_ms'],ptr=x['ptr'],**z))
  with out.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
summary=[]
for cid in sorted(ids):
 x=pool[cid];xs=[z for z in rows if int(z['candidate_id'])==cid and z['status']=='OK'];summary.append(dict(candidate_id=cid,source=x['source'],model_rank=x['model_rank'],groups=x['groups'],predicted_ms=x['predicted_ms'],repeats=len(xs),numerical_median_ms=statistics.median(float(z['numerical_ms']) for z in xs),pipeline_median_ms=statistics.median(float(z['pipeline_ms']) for z in xs),symbolic_median_ms=statistics.median(float(z['symbolic_ms']) for z in xs),residual_max=max(float(z['residual']) for z in xs),ptr=x['ptr']))
with (D/'final_summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
