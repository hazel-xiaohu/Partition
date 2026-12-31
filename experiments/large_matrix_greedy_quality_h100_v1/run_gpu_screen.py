#!/usr/bin/env python3
import csv, math, os, re, subprocess, time
from pathlib import Path
ROOT=Path('/output/Partition');ART=ROOT/'artifacts/large_matrix_greedy_quality_h100_v1'
EXE=ROOT/'artifacts/a2nnsnsl_backward_greedy_strict_proof_h100_v1/bin/PanguLU_output_matrices.h100_cuda12_1_sm90_bound_diag'
NAME=os.environ['TARGET_MATRIX'];WIDTH=int(os.getenv('BEAM_WIDTH','512'));TOPK=int(os.getenv('TOPK','64'))
item=next(x for x in csv.DictReader((ART/'inventory.csv').open()) if x['matrix']==NAME);matrix=Path(item['matrix_path'])
greedy=next(x for x in csv.DictReader((ART/'greedy_candidates.csv').open()) if x['matrix']==NAME)
beam=list(csv.DictReader((ART/NAME/f'beam_w{WIDTH}.csv').open()))[:TOPK]
D=ART/NAME/'gpu_screen';(D/'logs').mkdir(parents=True,exist_ok=True)
NUM=re.compile(r'the numerical time is\s+(\S+)\s+s');PIPE=re.compile(r'wall_clock pipeline_total_ms=(\S+)');SYM=re.compile(r'wall_clock symbolic_total_ms=(\S+)');RES=re.compile(r'error is\s+(\S+)')
pool=[dict(source='greedy',model_rank='',predicted_ms='',groups=greedy['selected_blocks'],ptr=greedy['ptr'])]+[dict(source=f'beam{WIDTH}',model_rank=x['rank'],predicted_ms=x['predicted_ms'],groups=x['groups'],ptr=x['ptr']) for x in beam]
unique=[];seen=set()
for x in pool:
 if x['ptr'] not in seen:seen.add(x['ptr']);x['candidate_id']=len(unique);unique.append(x)
pool=unique
def run(x,log):
 ptr=x['ptr'].split(';');env=os.environ.copy();env.update(PANGULU_PARTITION_ALGORITHM='no_merge',PANGULU_PARTITION_VERBOSE='0',PANGULU_PARTITION_CPU_THREADS='8');t=time.time()
 try:p=subprocess.run([str(EXE),'-F',str(matrix),'-N',str(len(ptr)-2),'-P',','.join(ptr)],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=1800);text=p.stdout;rc=p.returncode
 except subprocess.TimeoutExpired as e:text=(e.stdout or b'').decode(errors='ignore') if isinstance(e.stdout,bytes) else (e.stdout or '');rc=124
 log.write_text(text)
 def v(rx,scale=1):
  m=rx.search(text)
  if not m:return ''
  try:return float(m.group(1))*scale
  except ValueError:return ''
 return dict(returncode=rc,status='OK' if rc==0 and NUM.search(text) else ('TIMEOUT' if rc==124 else 'FAILED'),numerical_ms=v(NUM,1000),pipeline_ms=v(PIPE),symbolic_ms=v(SYM),residual=v(RES),elapsed_s=time.time()-t,log=str(log))
out=D/'screen.csv';rows=[]
if out.exists():rows=list(csv.DictReader(out.open()))
done={int(x['candidate_id']) for x in rows if x['status']=='OK'}
if not (D/'warmup.done').exists():
 z=run(pool[0],D/'logs/warmup.log')
 if z['status']!='OK':raise SystemExit(f'warmup failed: {z}')
 (D/'warmup.done').write_text('OK\n')
for x in pool:
 cid=x['candidate_id']
 if cid in done:continue
 print(NAME,cid,len(pool),x['source'],x['model_rank'],flush=True);z=run(x,D/f'logs/candidate_{cid:03d}.log');rows.append({**x,**z})
 with out.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
