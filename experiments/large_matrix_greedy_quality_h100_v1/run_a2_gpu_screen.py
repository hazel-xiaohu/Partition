#!/usr/bin/env python3
import csv, os, re, subprocess, time
from pathlib import Path

ROOT=Path('/output/Partition')
ART=ROOT/'artifacts/large_matrix_greedy_quality_h100_v1/a2nnsnsl/gpu_screen'
EXE=ROOT/'artifacts/a2nnsnsl_backward_greedy_strict_proof_h100_v1/bin/PanguLU_output_matrices.h100_cuda12_1_sm90_bound_diag'
MATRIX=ROOT/'artifacts/case_study16_candidate_download_20260814/matrices/a2nnsnsl.mtx'
NUM=re.compile(r'the numerical time is\s+([0-9.eE+-]+)\s+s')
PIPE=re.compile(r'wall_clock pipeline_total_ms=([0-9.eE+-]+)')
SYM=re.compile(r'wall_clock symbolic_total_ms=([0-9.eE+-]+)')
RES=re.compile(r'error is\s+([0-9.eE+-]+)')

def candidates():
    src=ROOT/'artifacts/large_matrix_greedy_quality_h100_v1/a2nnsnsl/beam_w512.csv'
    rows=list(csv.DictReader(src.open()))[:64]
    old=ROOT/'artifacts/a2nnsnsl_backward_greedy_quality_certificate_h100_v1/gpu_summary.csv'
    greedy=next(x for x in csv.DictReader(old.open()) if x['candidate']=='greedy')
    xs=[dict(source='greedy',model_rank='',predicted_ms=greedy['predicted_ms'],groups=greedy['groups'],ptr=greedy['ptr'])]
    xs += [dict(source='beam512',model_rank=x['rank'],predicted_ms=x['predicted_ms'],groups=x['groups'],ptr=x['ptr']) for x in rows]
    out=[];seen=set()
    for x in xs:
        if x['ptr'] not in seen:seen.add(x['ptr']);out.append(x)
    for i,x in enumerate(out):x['candidate_id']=i
    return out

def run(x,log):
    ptr=x['ptr'].split(';');env=os.environ.copy();env.update(PANGULU_PARTITION_ALGORITHM='no_merge',PANGULU_PARTITION_VERBOSE='0',PANGULU_PARTITION_CPU_THREADS='8')
    p=subprocess.run([str(EXE),'-F',str(MATRIX),'-N',str(len(ptr)-2),'-P',','.join(ptr)],env=env,
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=300)
    log.write_text(p.stdout)
    def v(rx,scale=1):m=rx.search(p.stdout);return float(m.group(1))*scale if m else ''
    return dict(returncode=p.returncode,status='OK' if p.returncode==0 and NUM.search(p.stdout) else 'FAILED',
                numerical_ms=v(NUM,1000),pipeline_ms=v(PIPE),symbolic_ms=v(SYM),residual=v(RES),log=str(log))

ART.mkdir(parents=True,exist_ok=True);(ART/'logs').mkdir(exist_ok=True)
pool=candidates();out=ART/'screen.csv';done={};rows=[]
if out.exists():
    rows=list(csv.DictReader(out.open()));done={int(x['candidate_id']):x for x in rows if x['status']=='OK'}
if not (ART/'warmup.done').exists():
    info=run(pool[0],ART/'logs/warmup.log')
    if info['status']!='OK':raise SystemExit('warmup failed')
    (ART/'warmup.done').write_text('OK\n')
for x in pool:
    i=x['candidate_id']
    if i in done:continue
    print(i,len(pool),x['source'],x['model_rank'],flush=True);t=time.time();info=run(x,ART/f'logs/candidate_{i:03d}.log')
    row={**x,**info,'elapsed_s':time.time()-t};rows.append(row)
    fields=list(row.keys())
    with out.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
