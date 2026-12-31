#!/usr/bin/env python3
import csv, os, subprocess, time
from pathlib import Path

ROOT=Path('/output/Partition');ART=ROOT/'artifacts/large_matrix_greedy_quality_h100_v1'
EXE=ROOT/'artifacts/a2nnsnsl_backward_greedy_strict_proof_h100_v1/bin/PanguLU_output_matrices.h100_cuda12_1_sm90_bound_diag'
targets=[x for x in csv.DictReader((ART/'inventory.csv').open()) if x['tier']!='direct_exhaustive']
only=os.getenv('TARGET_MATRIX','')
if only:targets=[x for x in targets if x['matrix']==only]

def ready(path,blocks):
    if not path.exists():return False
    try:return sum(1 for _ in csv.DictReader(path.open()))>=blocks-1
    except (OSError,csv.Error):return False

summary_path=ART/'greedy_candidates.csv'
summary=list(csv.DictReader(summary_path.open())) if summary_path.exists() else []
for item in targets:
    name=item['matrix'];blocks=int(item['base_blocks']);n=None;d=ART/name;d.mkdir(exist_ok=True)
    audit=d/'greedy_backward_audit.csv';log=d/'greedy_backward_audit.log';elapsed=''
    if not ready(audit,blocks):
        env=os.environ.copy();env.update(PANGULU_PARTITION_ALGORITHM='greedy_backward_cached',PANGULU_PARTITION_BACKWARD_MODEL='v4_2',
            PANGULU_PARTITION_BACKWARD_AUDIT=str(audit),PANGULU_PARTITION_UNIFORM_AUDIT_ONLY='1',PANGULU_PARTITION_CPU_THREADS='8')
        print(name,flush=True);t=time.time();p=subprocess.Popen([str(EXE),'-F',item['matrix_path']],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        while p.poll() is None and time.time()-t<3600:
            if ready(audit,blocks):p.terminate();break
            time.sleep(1)
        if p.poll() is None:
            try:p.wait(timeout=5)
            except subprocess.TimeoutExpired:p.kill()
        raw,_=p.communicate();log.write_text(raw);elapsed=time.time()-t
    rows=list(csv.DictReader(audit.open()))
    # Audit contains one decision for every base boundary.  A keep action
    # retains `last`; merge removes it.  The final n is first_suffix_end in
    # the first (rightmost) row and may be a short tail block.
    n=max(int(x['first_suffix_end']) for x in rows)
    ptr={0,n}
    for x in rows:
        if x['action']=='keep':ptr.add(int(x['last']))
    ptr=';'.join(map(str,sorted(ptr)))
    out=dict(matrix=name,base_blocks=blocks,selected_blocks=len(ptr.split(';'))-1,ptr=ptr,audit=str(audit),elapsed_s=elapsed)
    summary=[x for x in summary if x['matrix']!=name]
    summary.append(out)
    with summary_path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=out.keys());w.writeheader();w.writerows(summary)
