#!/usr/bin/env python3
"""Screen c-55 greedy + model top-64 beam candidates on RTX PRO 6000."""
import csv, os, re, subprocess, time
from pathlib import Path

ROOT = Path('/output/Partition')
EXE = ROOT/'artifacts/greedy_ge1p2_structural30_main_8nb_backward_exact_rtx_pro6000_cuda12_8_v1/binaries/PanguLU_partition_sm120_cuda12_8_profile29_plain_direct_log_abcd'
MATRIX = ROOT/'artifacts/greedy_speedup_ge1p4_by_fixed_nb_h100_v1/expansion/matrices/c-55.mtx'
BEAM = ROOT/'artifacts/beam_backward_top64_c55_thermal2_h100_v1/c-55/beam_top64.csv'
OUT = ROOT/'artifacts/c55_beam64_gpu_screen_rtx_pro6000_cuda12_8_v1'
LOGS = OUT/'logs'
LOGS.mkdir(parents=True, exist_ok=True)

NUM = re.compile(r'the numerical time is\s+(\S+)\s+s')
PIPE = re.compile(r'wall_clock pipeline_total_ms=(\S+)')
SYM = re.compile(r'wall_clock symbolic_total_ms=(\S+)')
RES = re.compile(r'error is\s+(\S+)')
FIELDS = ['candidate_id','source','model_rank','groups','predicted_ms','ptr','returncode','status','numerical_ms','pipeline_ms','symbolic_ms','residual','wall_elapsed_s','log']

def value(text, rx, scale=1.0):
    m = rx.search(text)
    if not m: return ''
    try: return float(m.group(1))*scale
    except ValueError: return ''

def invoke(ptr, log, env):
    cmd = [str(EXE), '-F', str(MATRIX)]
    if ptr:
        cmd += ['-N', str(len(ptr)-2), '-P', ','.join(map(str, ptr))]
    t = time.time()
    try:
        p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, timeout=1800)
        text, rc = p.stdout, p.returncode
    except subprocess.TimeoutExpired as e:
        text = e.stdout or ''
        if isinstance(text, bytes): text = text.decode(errors='ignore')
        rc = 124
    log.write_text(text, errors='ignore')
    status = 'OK' if rc == 0 and NUM.search(text) else ('TIMEOUT' if rc == 124 else 'FAILED')
    return dict(returncode=rc, status=status, numerical_ms=value(text,NUM,1000),
                pipeline_ms=value(text,PIPE), symbolic_ms=value(text,SYM), residual=value(text,RES),
                wall_elapsed_s=time.time()-t, log=str(log))

def checkpoint(rows):
    path = OUT/'screen.csv'; tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    tmp.replace(path)

base_env=os.environ.copy()
base_env.update(PANGULU_PARTITION_VERBOSE='0', PANGULU_PARTITION_CPU_THREADS='8')
ptr_audit=OUT/'greedy_ptr.csv'
if not ptr_audit.exists():
    env=base_env.copy(); env.update(PANGULU_PARTITION_ALGORITHM='greedy_backward_cached',
        PANGULU_PARTITION_BACKWARD_MODEL='v4_2', PANGULU_PARTITION_PTR_AUDIT=str(ptr_audit))
    print('[c-55] greedy baseline', flush=True)
    greedy_info=invoke(None, LOGS/'greedy.log', env)
    if greedy_info['status']!='OK' or not ptr_audit.exists(): raise SystemExit('greedy baseline failed')
greedy_ptr=[int(x['ptr']) for x in csv.DictReader(ptr_audit.open())]

pool=[dict(source='greedy',model_rank='',groups=len(greedy_ptr)-1,predicted_ms='',ptr=';'.join(map(str,greedy_ptr)))]
pool += [dict(source='beam512',model_rank=x['rank'],groups=x['groups'],predicted_ms=x['predicted_ms'],ptr=x['ptr']) for x in csv.DictReader(BEAM.open())]
unique=[]; seen=set()
for x in pool:
    if x['ptr'] not in seen:
        seen.add(x['ptr']); x['candidate_id']=len(unique); unique.append(x)

path=OUT/'screen.csv'; old=list(csv.DictReader(path.open())) if path.exists() else []
done={int(x['candidate_id']) for x in old if x['status']=='OK'}; rows=list(old)
env=base_env.copy(); env['PANGULU_PARTITION_ALGORITHM']='no_merge'
if not (OUT/'warmup.done').exists():
    z=invoke([int(v) for v in unique[0]['ptr'].split(';')], LOGS/'warmup.log', env)
    if z['status']!='OK': raise SystemExit(f'warmup failed: {z}')
    (OUT/'warmup.done').write_text('OK\n')
for x in unique:
    if x['candidate_id'] in done: continue
    print(f"[c-55] {x['candidate_id']+1}/{len(unique)} {x['source']} rank={x['model_rank']}", flush=True)
    info=invoke([int(v) for v in x['ptr'].split(';')], LOGS/f"candidate_{x['candidate_id']:03d}.log", env)
    rows.append({**x,**info}); checkpoint(rows)
print(f'[c-55] complete {len(rows)}/{len(unique)}', flush=True)
