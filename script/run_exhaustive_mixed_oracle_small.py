#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, os, re, subprocess, time
from pathlib import Path

FLOAT=r"([+\-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-]?\d+)?)"
PART_RE=re.compile(r"partition greedy v1: algorithm=(\S+) cost_model=(\S+) P=(\d+) max_num=(\d+) base_blocks=(\d+) selected_blocks=(\d+) candidates=(\d+) build="+FLOAT+r" ms search="+FLOAT+r" ms predicted="+FLOAT+r" ms")
NUM_RE=re.compile(r"the numerical time is "+FLOAT+r" s")
PIPE_RE=re.compile(r"wall_clock pipeline_total_ms="+FLOAT)
SYM_RE=re.compile(r"wall_clock symbolic_total_ms="+FLOAT)
EXH_RE=re.compile(r"partition exhaustive mixed oracle: stopped=(\d+) schemes=(\d+)(?: invalid=(\d+))? best_ms="+FLOAT+r" best_groups=(\d+)")

def parse(text, rc, log):
    row={'returncode':rc,'log':str(log)}
    m=PART_RE.search(text)
    if m:
        row.update({'algorithm':m.group(1),'cost_model':m.group(2),'p':int(m.group(3)),'max_num':int(m.group(4)),'base_blocks':int(m.group(5)),'selected_blocks':int(m.group(6)),'candidates':int(m.group(7)),'build_ms':float(m.group(8)),'search_ms':float(m.group(9)),'predicted_ms':float(m.group(10))})
    m=NUM_RE.search(text); row['numerical_ms']=float(m.group(1))*1000 if m else None
    m=PIPE_RE.search(text); row['pipeline_ms']=float(m.group(1)) if m else None
    m=SYM_RE.search(text); row['symbolic_ms']=float(m.group(1)) if m else None
    m=EXH_RE.search(text)
    if m:
        row.update({'exhaustive_stopped':int(m.group(1)),'exhaustive_schemes':int(m.group(2)),'exhaustive_invalid':int(m.group(3) or 0),'exhaustive_best_ms':float(m.group(4)),'exhaustive_best_groups':int(m.group(5))})
    return row

def run(cmd, env, log, timeout, resume):
    if resume and log.exists():
        return parse(log.read_text(errors='replace'),0,log)
    log.parent.mkdir(parents=True,exist_ok=True)
    t=time.monotonic()
    try:
        z=subprocess.run(cmd,env=env,text=True,encoding='utf-8',errors='replace',stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=timeout)
        text=z.stdout; rc=z.returncode
    except subprocess.TimeoutExpired as e:
        text=e.stdout or ''
        if isinstance(text,bytes): text=text.decode(errors='replace')
        rc=124
    log.write_text(text)
    row=parse(text,rc,log); row['process_wall_s']=time.monotonic()-t
    return row

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',required=True)
    ap.add_argument('--binary',default='/openbayes/home/Partition/test/PanguLU_output_matrices')
    ap.add_argument('--timeout',type=float,default=1800)
    ap.add_argument('--max-schemes',type=int,default=200000)
    ap.add_argument('--cpu-threads',type=int,default=2)
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('matrices',nargs='+')
    a=ap.parse_args()
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for mp in a.matrices:
        matrix=Path(mp); name=matrix.stem
        for alg in ['greedy_backward','exhaustive_mixed_oracle']:
            env=os.environ.copy(); env['PANGULU_PARTITION_ALGORITHM']=alg; env['PANGULU_PARTITION_CPU_THREADS']=str(a.cpu_threads)
            if alg=='greedy_backward': env['PANGULU_PARTITION_BACKWARD_AUDIT']=str(out/name/'greedy_backward_audit.csv')
            else:
                env['PANGULU_PARTITION_EXHAUSTIVE_AUDIT']=str(out/name/'exhaustive_audit.csv')
                env['PANGULU_PARTITION_EXHAUSTIVE_MAX_SCHEMES']=str(a.max_schemes)
            print(f'[{name}] {alg}', flush=True)
            r=run([a.binary,str(matrix)], env, out/name/f'{alg}.log', a.timeout, a.resume)
            r.update(matrix=name,matrix_path=str(matrix),configuration=alg)
            rows.append(r)
            with (out/'runs.csv').open('w',newline='') as f:
                fields=sorted({k for row in rows for k in row})
                w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    # pair summary
    import pandas as pd, numpy as np
    df=pd.DataFrame(rows)
    pairs=[]
    for m,g in df.groupby('matrix'):
        gb=g[g.configuration=='greedy_backward']; ex=g[g.configuration=='exhaustive_mixed_oracle']
        if gb.empty or ex.empty: continue
        gb=gb.iloc[0]; ex=ex.iloc[0]
        if gb.get('predicted_ms') and ex.get('predicted_ms'):
            pairs.append({'matrix':m,'base_blocks':gb.get('base_blocks'),'greedy_predicted_ms':gb.get('predicted_ms'),'oracle_predicted_ms':ex.get('predicted_ms'),'model_regret_pct':(gb.get('predicted_ms')-ex.get('predicted_ms'))/ex.get('predicted_ms')*100,'greedy_blocks':gb.get('selected_blocks'),'oracle_blocks':ex.get('selected_blocks'),'oracle_schemes':ex.get('candidates'),'oracle_stopped':ex.get('exhaustive_stopped'),'greedy_numerical_ms':gb.get('numerical_ms'),'oracle_numerical_ms':ex.get('numerical_ms'),'greedy_pipeline_ms':gb.get('pipeline_ms'),'oracle_pipeline_ms':ex.get('pipeline_ms')})
    pd.DataFrame(pairs).to_csv(out/'greedy_vs_exhaustive_mixed_oracle.csv',index=False)
    print(pd.DataFrame(pairs).to_string(index=False))
if __name__=='__main__': main()
