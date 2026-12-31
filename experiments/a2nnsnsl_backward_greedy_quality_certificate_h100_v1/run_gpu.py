#!/usr/bin/env python3
import csv, os, re, statistics, subprocess
from pathlib import Path

ROOT = Path('/output/Partition/artifacts/a2nnsnsl_backward_greedy_quality_certificate_h100_v1')
EXE = Path('/output/Partition/artifacts/beam_backward_top64_c55_thermal2_h100_v1/bin/PanguLU_output_matrices.h100_cuda12_1_sm90_beam64')
MATRIX = Path('/output/Partition/artifacts/case_study16_candidate_download_20260814/matrices/a2nnsnsl.mtx')
NUM = re.compile(r'the numerical time is\s+([0-9.eE+-]+)\s+s')
PIPE = re.compile(r'wall_clock pipeline_total_ms=([0-9.eE+-]+)')
SYM = re.compile(r'wall_clock symbolic_total_ms=([0-9.eE+-]+)')
RES = re.compile(r'error is\s+([0-9.eE+-]+)')

def load_candidates():
    rows = list(csv.DictReader((ROOT/'beam/beam_w512.csv').open()))[:3]
    greedy = next(csv.DictReader((ROOT/'beam/beam_w1.csv').open()))
    return [('greedy', greedy)] + [(f'beam_rank_{r["rank"]}', r) for r in rows]

def run(name, row, repeat, warmup=False):
    ptr = row['ptr'].split(';')
    env = os.environ.copy()
    env.update(PANGULU_PARTITION_ALGORITHM='no_merge', PANGULU_PARTITION_VERBOSE='0', PANGULU_PARTITION_CPU_THREADS='8')
    cmd = [str(EXE), '-F', str(MATRIX), '-N', str(len(ptr)-2), '-P', ','.join(ptr)]
    p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
    log = ROOT/'gpu_logs'/f'{"warmup" if warmup else "repeat"}_{repeat:02d}_{name}.log'
    log.write_text(p.stdout)
    def val(rx, scale=1.0):
        m=rx.search(p.stdout); return float(m.group(1))*scale if m else ''
    return dict(candidate=name, repeat=repeat, warmup=int(warmup), model_rank=row.get('rank',''),
                groups=row['groups'], predicted_ms=row['predicted_ms'], ptr=row['ptr'], returncode=p.returncode,
                numerical_ms=val(NUM,1000), pipeline_ms=val(PIPE), symbolic_ms=val(SYM), residual=val(RES), log=str(log))

def write(path, rows):
    with path.open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

ROOT.mkdir(parents=True, exist_ok=True); (ROOT/'gpu_logs').mkdir(exist_ok=True)
candidates=load_candidates(); all_rows=[]
out=ROOT/'gpu_repeats.csv'
if out.exists(): all_rows=list(csv.DictReader(out.open()))
done={(int(x['repeat']),x['candidate']) for x in all_rows if int(x['returncode'])==0}
if not all_rows:
    for i,(name,row) in enumerate(candidates):
        print('warmup',name,flush=True); run(name,row,i,True)
for repeat in range(10):
    order=candidates if repeat%2==0 else list(reversed(candidates))
    for name,row in order:
        if (repeat,name) in done: continue
        print('repeat',repeat,name,flush=True); all_rows.append(run(name,row,repeat))
        write(out,all_rows)
summary=[]
for name,row in candidates:
    xs=[x for x in all_rows if x['candidate']==name and int(x['returncode'])==0]
    summary.append(dict(candidate=name,model_rank=row.get('rank',''),groups=row['groups'],predicted_ms=row['predicted_ms'],
      numerical_median_ms=statistics.median(float(x['numerical_ms']) for x in xs),numerical_min_ms=min(float(x['numerical_ms']) for x in xs),
      pipeline_median_ms=statistics.median(float(x['pipeline_ms']) for x in xs),symbolic_median_ms=statistics.median(float(x['symbolic_ms']) for x in xs),
      residual_max=max(float(x['residual']) for x in xs),repeats=len(xs),ptr=row['ptr']))
write(ROOT/'gpu_summary.csv',summary)
