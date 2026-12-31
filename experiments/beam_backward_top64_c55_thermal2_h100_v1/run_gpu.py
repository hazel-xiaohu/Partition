#!/usr/bin/env python3
import csv, os, re, subprocess, time
from pathlib import Path
ROOT=Path('/output/Partition/artifacts/beam_backward_top64_c55_thermal2_h100_v1')
EXE=ROOT/'bin/PanguLU_output_matrices.h100_cuda12_1_sm90_beam64'
MATS={
 'c-55':Path('/output/Partition/artifacts/greedy_speedup_ge1p4_by_fixed_nb_h100_v1/expansion/matrices/c-55.mtx'),
 'thermal2':Path('/output/Partition/artifacts/external_nb_allowlist_v1/matrices/thermal2.mtx')}
NUM=re.compile(r'the numerical time is\s+([0-9.eE+-]+)\s+s')
PIPE=re.compile(r'wall_clock pipeline_total_ms=([0-9.eE+-]+)')
SYM=re.compile(r'wall_clock symbolic_total_ms=([0-9.eE+-]+)')
PART=re.compile(r'wall_clock partition_decision_total_ms=([0-9.eE+-]+)')
FIELDS=['matrix','model_rank','groups','predicted_ms','ptr','returncode','status','numerical_ms','pipeline_ms','symbolic_ms','partition_ms','wall_elapsed_s','log']
def parse(text,rx,scale=1.0):
 m=rx.search(text); return float(m.group(1))*scale if m else ''
def run(matrix,ptr,log,timeout=1800):
 env=os.environ.copy();env.update(PANGULU_PARTITION_ALGORITHM='no_merge',PANGULU_PARTITION_VERBOSE='0',PANGULU_PARTITION_CPU_THREADS='8')
 cmd=[str(EXE),'-F',str(matrix),'-N',str(len(ptr)-2),'-P',','.join(map(str,ptr))]
 t=time.time()
 try:
  p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env,timeout=timeout)
  text=p.stdout;rc=p.returncode;status='OK' if rc==0 and NUM.search(text) else 'FAILED'
 except subprocess.TimeoutExpired as e:
  text=(e.stdout or '') if isinstance(e.stdout,str) else (e.stdout or b'').decode(errors='ignore');rc=124;status='TIMEOUT'
 log.write_text(text,errors='ignore')
 return dict(returncode=rc,status=status,numerical_ms=parse(text,NUM,1000),pipeline_ms=parse(text,PIPE),symbolic_ms=parse(text,SYM),partition_ms=parse(text,PART),wall_elapsed_s=time.time()-t,log=str(log))
def checkpoint(path,rows):
 tmp=path.with_suffix('.tmp');
 with tmp.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
 tmp.replace(path)
for name,matrix in MATS.items():
 d=ROOT/name/'gpu_actual';logs=d/'logs';logs.mkdir(parents=True,exist_ok=True);out=d/'results.csv'
 candidates=list(csv.DictReader((ROOT/name/'beam_top64.csv').open()))
 existing={}
 if out.exists():
  for x in csv.DictReader(out.open()):existing[int(x['model_rank'])]=x
 first=[int(x) for x in candidates[0]['ptr'].split(';')]
 if not (d/'warmup.done').exists():
  print(f'[{name}] warmup',flush=True);info=run(matrix,first,logs/'warmup.log')
  if info['status']!='OK':raise SystemExit(f'{name} warmup failed: {info}')
  (d/'warmup.done').write_text('OK\n')
 rows=[]
 for c in candidates:
  rank=int(c['rank'])
  if rank in existing and existing[rank].get('status')=='OK':row=existing[rank]
  else:
   ptr=[int(x) for x in c['ptr'].split(';')];print(f'[{name}] {rank}/64',flush=True)
   info=run(matrix,ptr,logs/f'rank_{rank:02d}.log')
   row=dict(matrix=name,model_rank=rank,groups=c['groups'],predicted_ms=c['predicted_ms'],ptr=c['ptr'],**info)
  rows.append(row);checkpoint(out,rows)
 print(f'[{name}] complete',flush=True)
