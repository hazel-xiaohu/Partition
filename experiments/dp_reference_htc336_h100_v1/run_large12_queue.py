#!/usr/bin/env python3
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path('/output/Partition')
HERE=ROOT/'experiments/dp_reference_htc336_h100_v1'
ART=ROOT/'artifacts/dp_reference_large12_h100_v1'
TARGETS=['a2nnsnsl','Ga3As3H12','a0nsdsil','rajat21','c-55','webbase-1M',
         'delaunay_n17','tmt_sym','va2010','epb3','thermal2','thermomech_TC']

def run(matrix,script):
    env=os.environ.copy();env['TARGET_MATRIX']=matrix
    print(f'[{time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}] {matrix}: {script}',flush=True)
    rc=subprocess.call([sys.executable,str(HERE/script)],cwd=ROOT,env=env)
    if rc: raise SystemExit(f'{matrix} {script} failed with rc={rc}')

def summary():
    rows=[]
    for name in TARGETS:
        result=ART/name/'interleaved_refine/result.json'
        screen=ART/name/'gpu_screen/screen.csv'
        ok=0;total=0
        if screen.exists():
            data=list(csv.DictReader(screen.open()));total=len(data);ok=sum(r['status']=='OK' for r in data)
        rows.append({'matrix':name,'screen_ok':ok,'screen_rows':total,'refine_complete':int(result.exists()),
                     'result_json':str(result) if result.exists() else ''})
    ART.mkdir(parents=True,exist_ok=True)
    with (ART/'queue_status.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def main():
    for name in TARGETS:
        run(name,'generate_candidates.py');summary()
        run(name,'run_gpu_screen.py');summary()
        run(name,'run_interleaved_refine.py');summary()
    summary();print('ALL 12 MATRICES COMPLETE',flush=True)

if __name__=='__main__':main()
