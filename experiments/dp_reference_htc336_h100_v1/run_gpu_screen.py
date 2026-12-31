#!/usr/bin/env python3
import csv
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

ROOT=Path('/output/Partition')
NAME=os.environ.get('TARGET_MATRIX','HTC_336_4438')
OUT=(ROOT/'artifacts/dp_reference_htc336_h100_v1' if NAME=='HTC_336_4438'
     else ROOT/'artifacts/dp_reference_large12_h100_v1'/NAME)
MATRIX=ROOT/'artifacts/generality835_main_structure_h100_cuda12_1_v1/matrix_cache'/f'{NAME}.mtx'
EXE=ROOT/'artifacts/a2nnsnsl_backward_greedy_strict_proof_h100_v1/bin/PanguLU_output_matrices.h100_cuda12_1_sm90_bound_diag'
SCREEN=OUT/'gpu_screen';LOGS=SCREEN/'logs';LOGS.mkdir(parents=True,exist_ok=True)
NUM=re.compile(r'the numerical time is\s+(\S+)\s+s')
PIPE=re.compile(r'wall_clock pipeline_total_ms=(\S+)')
SYM=re.compile(r'wall_clock symbolic_total_ms=(\S+)')
RES=re.compile(r'error is\s+(\S+)')
FIELDS=['candidate_id','primary_source','sources','groups','ptr','returncode','status',
        'numerical_ms','pipeline_ms','symbolic_ms','residual','elapsed_s','log','finished_at_utc']

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def val(rx,text,scale=1):
    m=rx.search(text)
    if not m:return ''
    try:return float(m.group(1))*scale
    except ValueError:return ''

def atomic(rows):
    path=SCREEN/'screen.csv';tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
    os.replace(tmp,path)

def run(candidate,log):
    ptr=candidate['ptr'].split(';')
    env=os.environ.copy();env.update(
        PANGULU_PARTITION_ALGORITHM='no_merge',PANGULU_PARTITION_VERBOSE='0',
        PANGULU_PARTITION_CPU_THREADS='8',
        LD_LIBRARY_PATH=':'.join(['/usr/local/cuda-12.1/lib64','/usr/local/cuda-12.1/targets/x86_64-linux/lib',
                                 '/openbayes/home/mpich-install/lib','/usr/local/nvidia/lib','/usr/local/nvidia/lib64']))
    started=time.time()
    try:
        p=subprocess.run([str(EXE),'-F',str(MATRIX),'-N',str(len(ptr)-2),'-P',','.join(ptr)],
                         env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                         errors='replace',timeout=1800)
        text=p.stdout;rc=p.returncode
    except subprocess.TimeoutExpired as e:
        text=e.stdout or ''
        if isinstance(text,bytes):text=text.decode(errors='replace')
        rc=124
    log.write_text(text)
    numerical=val(NUM,text,1000)
    return {'returncode':rc,'status':'OK' if rc==0 and numerical!='' else ('TIMEOUT' if rc==124 else 'FAILED'),
            'numerical_ms':numerical,'pipeline_ms':val(PIPE,text),'symbolic_ms':val(SYM,text),
            'residual':val(RES,text),'elapsed_s':time.time()-started,'log':str(log),
            'finished_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}

def main():
    pool=list(csv.DictReader((OUT/'candidate_pool.csv').open()))
    out=SCREEN/'screen.csv';rows=list(csv.DictReader(out.open())) if out.exists() else []
    done={int(r['candidate_id']) for r in rows if r['status']=='OK'}
    config={'matrix':str(MATRIX),'matrix_sha256':sha(MATRIX),'binary':str(EXE),'binary_sha256':sha(EXE),
            'platform':'NVIDIA H100 80GB HBM3','cuda':'12.1','metric':'single-run numerical_ms',
            'selection':'all unique candidates; no learned-model filtering','candidate_count':len(pool),
            'started_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    (SCREEN/'run_config.json').write_text(json.dumps(config,indent=2)+'\n')
    if not (SCREEN/'warmup.done').exists():
        z=run(pool[0],LOGS/'warmup.log')
        if z['status']!='OK':raise SystemExit(f'warmup failed: {z}')
        (SCREEN/'warmup.done').write_text('OK\n')
    for candidate in pool:
        cid=int(candidate['candidate_id'])
        if cid in done:continue
        print(f'[{len(done)+1}/{len(pool)}] id={cid} source={candidate["primary_source"]} groups={candidate["groups"]}',flush=True)
        z=run(candidate,LOGS/f'candidate_{cid:04d}.log')
        row={k:candidate.get(k,'') for k in ('candidate_id','primary_source','sources','groups','ptr')}
        row.update(z);rows.append(row);atomic(rows)
        if z['status']=='OK':done.add(cid)
        print(z['status'],f'numerical_ms={z["numerical_ms"]}',f'elapsed_s={z["elapsed_s"]:.2f}',flush=True)
    print(f'DONE successful={len(done)}/{len(pool)}',flush=True)

if __name__=='__main__':main()
