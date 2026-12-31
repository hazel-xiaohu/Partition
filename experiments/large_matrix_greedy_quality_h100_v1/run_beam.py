#!/usr/bin/env python3
import csv, os, re, subprocess, time
from pathlib import Path

ROOT=Path('/output/Partition')
ART=ROOT/'artifacts/large_matrix_greedy_quality_h100_v1'
EXE=ROOT/'artifacts/a2nnsnsl_backward_greedy_strict_proof_h100_v1/bin/PanguLU_output_matrices.h100_cuda12_1_sm90_bound_diag'
WIDTHS=(8,32,128,512)
RX=re.compile(r'partition beam backward: width=(\d+) finalists=(\d+) model=(\S+) two_stage=(\d+) predicted_ms=([0-9.eE+-]+) groups=(\d+)')

inventory=list(csv.DictReader((ART/'inventory.csv').open()))
targets=[x for x in inventory if x['tier']!='direct_exhaustive']
only={x for x in os.getenv('TARGETS','').split(',') if x}
if only:targets=[x for x in targets if x['matrix'] in only]
summary_file=ART/os.getenv('BEAM_SUMMARY_FILE','beam_summary.csv')
summary=[]
for item in targets:
    name=item['matrix']; matrix=Path(item['matrix_path']); d=ART/name
    d.mkdir(parents=True,exist_ok=True)
    for width in WIDTHS:
        audit=d/f'beam_w{width}.csv'; log=d/f'beam_w{width}.log'
        legacy=ROOT/f'artifacts/a2nnsnsl_backward_greedy_quality_certificate_h100_v1/beam/beam_w{width}.csv'
        if name=='a2nnsnsl' and legacy.exists():
            audit.write_bytes(legacy.read_bytes())
            top=next(csv.DictReader(audit.open()))
            finalists=sum(1 for _ in csv.DictReader(audit.open()))
            log.write_text(f'partition beam backward: width={width} finalists={finalists} model=v4_2_abcd_direct_log two_stage=0 predicted_ms={top["predicted_ms"]} groups={top["groups"]}\n')
        def audit_ready():
            if not audit.exists():return False
            try:return sum(1 for _ in csv.DictReader(audit.open()))>=width
            except (OSError,csv.Error):return False
        if audit_ready():
            top=next(csv.DictReader(audit.open()));finalists=sum(1 for _ in csv.DictReader(audit.open()))
            text=f'partition beam backward: width={width} finalists={finalists} model=v4_2_abcd_direct_log two_stage={int(int(item["base_blocks"])>128)} predicted_ms={top["predicted_ms"]} groups={top["groups"]}\n'
            log.write_text(text);status='OK';elapsed=''
        else:
            env=os.environ.copy();env.update(PANGULU_PARTITION_ALGORITHM='beam_backward',
                PANGULU_PARTITION_BEAM_WIDTH=str(width),PANGULU_PARTITION_BEAM_AUDIT=str(audit),
                PANGULU_PARTITION_BACKWARD_MODEL='v4_2',PANGULU_PARTITION_UNIFORM_AUDIT_ONLY='1',
                PANGULU_PARTITION_CPU_THREADS='8')
            print(name,width,flush=True);t=time.time();status='FAILED';text=''
            p=subprocess.Popen([str(EXE),'-F',str(matrix)],env=env,stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,text=True)
            while p.poll() is None and time.time()-t<3600:
                if audit_ready():
                    p.terminate()
                    try:p.wait(timeout=5)
                    except subprocess.TimeoutExpired:p.kill()
                    status='OK';break
                time.sleep(1)
            if p.poll() is None:p.kill();status='TIMEOUT'
            try:raw,_=p.communicate(timeout=5)
            except subprocess.TimeoutExpired:p.kill();raw,_=p.communicate()
            if audit_ready():
                top=next(csv.DictReader(audit.open()));finalists=sum(1 for _ in csv.DictReader(audit.open()))
                text=f'partition beam backward: width={width} finalists={finalists} model=v4_2_abcd_direct_log two_stage={int(int(item["base_blocks"])>128)} predicted_ms={top["predicted_ms"]} groups={top["groups"]}\n'
                status='OK'
            else:text=raw
            elapsed=time.time()-t;log.write_text(text)
        m=RX.search(text)
        summary.append(dict(matrix=name,base_blocks=item['base_blocks'],legal_schemes=item['legal_schemes'],
            tier=item['tier'],beam_width=width,status=status,finalists=m.group(2) if m else '',
            model=m.group(3) if m else '',two_stage=m.group(4) if m else '',predicted_ms=m.group(5) if m else '',
            groups=m.group(6) if m else '',elapsed_s=elapsed,audit=str(audit),log=str(log)))
        with summary_file.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
