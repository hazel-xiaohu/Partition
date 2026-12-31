#!/usr/bin/env python3
"""Interleaved confirmation of greedy and each source's measured top-5."""
import csv, hashlib, json, math, os, re, subprocess, time
from pathlib import Path

ROOT=Path('/output/Partition');OUT=ROOT/'artifacts/dp_reference_htc336_h100_v1'
NAME=os.environ.get('TARGET_MATRIX','HTC_336_4438')
OUT=(ROOT/'artifacts/dp_reference_htc336_h100_v1' if NAME=='HTC_336_4438'
     else ROOT/'artifacts/dp_reference_large12_h100_v1'/NAME)
SCREEN=OUT/'gpu_screen';REF=OUT/'interleaved_refine';LOGS=REF/'logs';LOGS.mkdir(parents=True,exist_ok=True)
MATRIX=ROOT/'artifacts/generality835_main_structure_h100_cuda12_1_v1/matrix_cache'/f'{NAME}.mtx'
EXE=ROOT/'artifacts/a2nnsnsl_backward_greedy_strict_proof_h100_v1/bin/PanguLU_output_matrices.h100_cuda12_1_sm90_bound_diag'
NUM=re.compile(r'the numerical time is\s+(\S+)\s+s');RES=re.compile(r'error is\s+(\S+)')
REPEATS=5;TOP_PER_SOURCE=5
FIELDS=['round','order','candidate_id','primary_source','sources','groups','ptr','status','returncode','numerical_ms','residual','elapsed_s','log']

def run(c,log):
    ptr=c['ptr'].split(';');env=os.environ.copy();env.update(PANGULU_PARTITION_ALGORITHM='no_merge',PANGULU_PARTITION_VERBOSE='0',PANGULU_PARTITION_CPU_THREADS='8')
    t=time.time()
    try:p=subprocess.run([str(EXE),'-F',str(MATRIX),'-N',str(len(ptr)-2),'-P',','.join(ptr)],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',timeout=1800);text=p.stdout;rc=p.returncode
    except subprocess.TimeoutExpired as e:text=e.stdout or '';text=text.decode(errors='replace') if isinstance(text,bytes) else text;rc=124
    log.write_text(text);m=NUM.search(text);r=RES.search(text)
    return {'status':'OK' if rc==0 and m else ('TIMEOUT' if rc==124 else 'FAILED'),'returncode':rc,
            'numerical_ms':float(m.group(1))*1000 if m else '','residual':r.group(1) if r else '',
            'elapsed_s':time.time()-t,'log':str(log)}

def atomic(rows):
    path=REF/'measurements.csv';tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
    os.replace(tmp,path)

def main():
    rows=[r for r in csv.DictReader((SCREEN/'screen.csv').open()) if r['status']=='OK']
    by_id={r['candidate_id']:r for r in rows};selected={}
    sources=('beam512','fixed_k_dp','lagrangian_pareto_dp','random_perturbation_dp')
    greedy=next(r for r in rows if 'greedy' in r['sources'].split('|'));selected[greedy['candidate_id']]=greedy
    for source in sources:
        eligible=[r for r in rows if source in r['sources'].split('|')]
        eligible.sort(key=lambda r:float(r['numerical_ms']))
        for r in eligible[:TOP_PER_SOURCE]:selected[r['candidate_id']]=r
    candidates=list(selected.values());candidates.sort(key=lambda r:int(r['candidate_id']))
    REF.mkdir(parents=True,exist_ok=True)
    with (REF/'selected_candidates.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(candidates)
    out=REF/'measurements.csv';measures=list(csv.DictReader(out.open())) if out.exists() else []
    done={(int(r['round']),r['candidate_id']) for r in measures if r['status']=='OK'}
    for rnd in range(REPEATS):
        order=candidates if rnd%2==0 else list(reversed(candidates))
        for pos,c in enumerate(order):
            key=(rnd,c['candidate_id'])
            if key in done:continue
            print(f'round={rnd+1}/{REPEATS} order={pos+1}/{len(order)} id={c["candidate_id"]}',flush=True)
            z=run(c,LOGS/f'r{rnd+1:02d}_o{pos+1:02d}_id{int(c["candidate_id"]):04d}.log')
            row={'round':rnd,'order':pos,'candidate_id':c['candidate_id'],'primary_source':c['primary_source'],
                 'sources':c['sources'],'groups':c['groups'],'ptr':c['ptr'],**z}
            measures.append(row);atomic(measures)
    # Median summary and empirical regret.
    summary=[]
    for c in candidates:
        vals=sorted(float(r['numerical_ms']) for r in measures if r['candidate_id']==c['candidate_id'] and r['status']=='OK')
        median=vals[len(vals)//2] if vals else math.nan
        summary.append({'candidate_id':c['candidate_id'],'primary_source':c['primary_source'],'sources':c['sources'],
                        'groups':c['groups'],'repeats':len(vals),'median_numerical_ms':median,'ptr':c['ptr']})
    summary.sort(key=lambda r:r['median_numerical_ms'])
    with (REF/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
    best=summary[0];g=next(r for r in summary if 'greedy' in r['sources'].split('|'))
    result={'best_candidate_id':best['candidate_id'],'best_sources':best['sources'],'best_median_ms':best['median_numerical_ms'],
            'greedy_candidate_id':g['candidate_id'],'greedy_median_ms':g['median_numerical_ms'],
            'greedy_empirical_regret_percent':(g['median_numerical_ms']/best['median_numerical_ms']-1)*100}
    (REF/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
