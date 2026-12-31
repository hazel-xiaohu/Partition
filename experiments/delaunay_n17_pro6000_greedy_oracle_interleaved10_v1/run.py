#!/usr/bin/env python3
import csv, math, os, re, statistics, subprocess
from pathlib import Path
ROOT=Path('/output/Partition');ART=ROOT/'artifacts/large_matrix_greedy_quality_h100_v1';NAME=os.environ['TARGET_MATRIX']
EXE=ROOT/'artifacts/greedy_ge1p2_structural30_main_8nb_backward_exact_rtx_pro6000_cuda12_8_v1/binaries/PanguLU_partition_sm120_cuda12_8_profile29_plain_direct_log_abcd'
item=next(x for x in csv.DictReader((ART/'inventory.csv').open()) if x['matrix']==NAME);MATRIX=Path(item['matrix_path']);BASE=ART/NAME/'gpu_screen_pro6000_cuda12_8'
NUM=re.compile(r'the numerical time is\s+(\S+)\s+s');PIPE=re.compile(r'wall_clock pipeline_total_ms=(\S+)');SYM=re.compile(r'wall_clock symbolic_total_ms=(\S+)');RES=re.compile(r'error is\s+(\S+)')
screen=[x for x in csv.DictReader((BASE/'screen.csv').open()) if x['status']=='OK' and x['numerical_ms'] and math.isfinite(float(x['numerical_ms']))]
oracle=min(screen,key=lambda x:float(x['numerical_ms']))
greedy=next(x for x in screen if x['source']=='greedy')
pool=[greedy,oracle] if greedy['candidate_id']!=oracle['candidate_id'] else [greedy]
def run(x,log):
 ptr=x['ptr'].split(';');env=os.environ.copy();env.update(PANGULU_PARTITION_ALGORITHM='no_merge',PANGULU_PARTITION_VERBOSE='0',PANGULU_PARTITION_CPU_THREADS='8');p=subprocess.run([str(EXE),'-F',str(MATRIX),'-N',str(len(ptr)-2),'-P',','.join(ptr)],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=1800);log.write_text(p.stdout)
 def v(rx,scale=1):
  m=rx.search(p.stdout)
  if not m:return ''
  try:return float(m.group(1))*scale
  except ValueError:return ''
 return dict(returncode=p.returncode,status='OK' if p.returncode==0 and NUM.search(p.stdout) else 'FAILED',numerical_ms=v(NUM,1000),pipeline_ms=v(PIPE),symbolic_ms=v(SYM),residual=v(RES),log=str(log))
d=BASE/'refine_greedy_oracle_interleaved10';(d/'logs').mkdir(parents=True,exist_ok=True)
if not pool:
 (d/'NO_VALID_CANDIDATES').write_text('No screen candidate passed status=OK, finite residual, residual<1e-8.\n')
 raise SystemExit('no valid candidates after residual filtering')
out=d/'repeats.csv';rows=list(csv.DictReader(out.open())) if out.exists() else [];done={(int(x['repeat']),int(x['candidate_id'])) for x in rows if x['status']=='OK'}
if not (d/'warmup.done').exists():
 z=run(pool[0],d/'logs/warmup.log');
 if z['status']!='OK':raise SystemExit('warmup failed')
 (d/'warmup.done').write_text('OK\n')
for repeat in range(10):
 order=pool if repeat%2==0 else list(reversed(pool))
 for x in order:
  cid=int(x['candidate_id'])
  if (repeat,cid) in done:continue
  print(NAME,repeat,cid,flush=True);z=run(x,d/f'logs/repeat_{repeat:02d}_candidate_{cid:03d}.log');rows.append(dict(repeat=repeat,candidate_id=cid,source=x['source'],model_rank=x['model_rank'],groups=x['groups'],predicted_ms=x['predicted_ms'],ptr=x['ptr'],**z))
  with out.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
summary=[]
for x in pool:
 cid=int(x['candidate_id']);xs=[z for z in rows if int(z['candidate_id'])==cid and z['status']=='OK'];summary.append(dict(candidate_id=cid,source=x['source'],model_rank=x['model_rank'],groups=x['groups'],predicted_ms=x['predicted_ms'],repeats=len(xs),numerical_median_ms=statistics.median(float(z['numerical_ms']) for z in xs),pipeline_median_ms=statistics.median(float(z['pipeline_ms']) for z in xs),symbolic_median_ms=statistics.median(float(z['symbolic_ms']) for z in xs),residual_max=max(float(z['residual']) for z in xs),ptr=x['ptr']))
with (d/'summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
