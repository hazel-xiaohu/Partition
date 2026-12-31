#!/usr/bin/env python3
import csv, os, re, subprocess
from pathlib import Path

ROOT=Path('/output/Partition')
BASE=ROOT/'artifacts/generality835_main_structure_h100_cuda12_1_v1'
EXE=ROOT/'experiments/h100_sptrsv_stage16_cuda12_1_v1/build_dynamic/test/PanguLU_output_matrices'
OUT=BASE/'ptr_comparison';(OUT/'ptr').mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
rows=list(csv.DictReader((BASE/'run_status.csv').open()))
matrices={r['matrix']:Path(r['matrix_path']) for r in rows if r['status']=='OK' and r['method']=='greedy_backward_cached' and Path(r['matrix_path']).is_file()}
summary=[]
for idx,(name,matrix) in enumerate(sorted(matrices.items()),1):
    records={}
    for alg in ('greedy_backward','greedy_backward_cached'):
        audit=OUT/'ptr'/f'{name}.{alg}.csv';log=OUT/'logs'/f'{name}.{alg}.log'
        if not audit.is_file():
            env=os.environ.copy();env.update(PANGULU_PARTITION_ALGORITHM=alg,PANGULU_PARTITION_BACKWARD_MODEL='v4_2',
                PANGULU_PARTITION_MODEL_MODE='exact',PANGULU_PARTITION_UNIFORM_AUDIT_ONLY='1',
                PANGULU_PARTITION_PTR_AUDIT=str(audit),PANGULU_PARTITION_VERBOSE='0',PANGULU_PARTITION_CPU_THREADS='8',
                PANGULU_PARTITION_V42_FAST_FEATURES='1',PANGULU_PARTITION_V42_BATCH='1',
                PANGULU_PARTITION_SORTED_PANEL_FAST='1',PANGULU_PARTITION_V42_PANEL_BATCH='0',
                PANGULU_PARTITION_SYMMETRY_REUSE='1',PANGULU_PARTITION_SORTED_PANEL_CURSOR='1',
                PANGULU_PARTITION_SUFFIX_STATE_REUSE='1')
            p=subprocess.run([str(EXE),'-F',str(matrix)],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=1800)
            log.write_text(p.stdout)
            if p.returncode!=0 or not audit.is_file():raise RuntimeError(f'{name} {alg} failed rc={p.returncode}')
        ptr=[int(r['ptr']) for r in csv.DictReader(audit.open())]
        text=log.read_text(errors='ignore');m=re.search(r'selected_blocks=(\d+).*?build=([0-9.]+) ms search=([0-9.]+) ms predicted=([0-9.]+) ms',text)
        records[alg]=(ptr,m)
    a,am=records['greedy_backward'];b,bm=records['greedy_backward_cached']
    first=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),-1)
    if first<0 and len(a)!=len(b):first=min(len(a),len(b))
    summary.append({'matrix':name,'ptr_exact_match':int(a==b),'uncached_blocks':len(a)-1,'cached_blocks':len(b)-1,
                    'first_difference_index':'' if first<0 else first,
                    'uncached_first_value':'' if first<0 or first>=len(a) else a[first],
                    'cached_first_value':'' if first<0 or first>=len(b) else b[first],
                    'uncached_search_ms':am.group(3) if am else '','cached_search_ms':bm.group(3) if bm else '',
                    'uncached_predicted_ms':am.group(4) if am else '','cached_predicted_ms':bm.group(4) if bm else ''})
    with (OUT/'ptr_comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
    print(f'[{idx}/{len(matrices)}] {name} match={a==b}',flush=True)
