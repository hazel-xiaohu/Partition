#!/usr/bin/env python3
"""Counterbalanced 10-repeat H100 study for P=2048, MAX_NUM=2..7."""
import csv
import math
import os
import re
import statistics
import subprocess
import time
from collections import Counter
from pathlib import Path

ROOT = Path('/output/Partition')
PARENT = ROOT / 'artifacts/h100_p2048_maxnum_2_7_stage16_cuda12_1_v1'
OUT = PARENT / 'repeat10_interleaved'
BASE_P = 2048
BINARY_PATTERN = 'PanguLU_p2048_max_num_{max_num}'
MATRIX_SOURCE = PARENT / 'measurements.csv'
NAMES = '''Trefethen_20000b a2nnsnsl Ga3As3H12 a0nsdsil rajat21 lowThrust_6 c-55 jan99jac060sc webbase-1M delaunay_n17 HTC_336_4438 tmt_sym epb3 cz40948 thermal2 thermomech_TC'''.split()
MAX_NUMS = tuple(range(2, 8))
REPEATS = 10
DETAIL_FIELDS = ['matrix','repeat','execution_position','P','MAX_NUM','max_block_size','status',
    'correctness_status','total_ms','partition_decision_ms','symbolic_exclusive_ms',
    'symbolic_cumulative_ms','preprocess_ms','numerical_ms','solve_ms',
    'unattributed_overhead_ms','residual_factorization','residual_solve','returncode',
    'process_wall_s','matrix_path','log']
TIME_FIELDS = ['total_ms','partition_decision_ms','symbolic_exclusive_ms','symbolic_cumulative_ms',
    'preprocess_ms','numerical_ms','solve_ms','unattributed_overhead_ms','process_wall_s']
FP = r'([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)'


def one(pattern, text, scale=1.0, default=''):
    match = re.search(pattern, text, re.I | re.M)
    return float(match.group(1)) * scale if match else default


def correctness(raw):
    try: value = float(raw)
    except Exception: return 'MISSING'
    if not math.isfinite(value): return 'NONFINITE'
    return 'PASS_LE_1E-5' if abs(value) <= 1e-5 else 'LARGE_FINITE'


def atomic_write(path, rows, fields):
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
        handle.flush(); os.fsync(handle.fileno())
    os.replace(temp, path)


def locate_matrices():
    found = {}
    for directory in (ROOT/'artifacts/h100_sptrsv_stage16_cuda12_1_v1/matrices',
                      ROOT/'artifacts/case_study16_candidate_download_20260814/matrices'):
        for name in NAMES:
            path = directory/f'{name}.mtx'
            if path.is_file(): found[name] = path
    source = MATRIX_SOURCE
    for row in csv.DictReader(source.open()):
        path = Path(row['matrix_path'])
        if path.is_file(): found.setdefault(row['matrix'], path)
    missing = set(NAMES)-set(found)
    if missing: raise SystemExit(f'missing matrices: {sorted(missing)}')
    return found


def aggregate(rows):
    result = []
    for name in NAMES:
        for max_num in MAX_NUMS:
            group = [r for r in rows if r['matrix']==name and int(r['MAX_NUM'])==max_num and r['status']=='OK']
            item = {'matrix':name,'P':2048,'MAX_NUM':max_num,'max_block_size':2048*max_num,
                    'successful_repeats':len(group),'requested_repeats':REPEATS,
                    'correctness_status': Counter(r['correctness_status'] for r in group).most_common(1)[0][0] if group else 'MISSING'}
            for key in TIME_FIELDS:
                values=[float(r[key]) for r in group if r[key] != '']
                item[f'{key}_mean']=statistics.mean(values) if values else ''
                item[f'{key}_stdev']=statistics.stdev(values) if len(values)>1 else 0.0 if values else ''
                item[f'{key}_cv_percent']=(statistics.stdev(values)/statistics.mean(values)*100
                    if len(values)>1 and statistics.mean(values)!=0 else 0.0 if values else '')
            result.append(item)
    fields=list(result[0])
    atomic_write(OUT/'mean10.csv',result,fields)


def main():
    OUT.mkdir(parents=True,exist_ok=True); (OUT/'logs').mkdir(exist_ok=True)
    matrices=locate_matrices(); detail=OUT/'measurements.csv'
    rows=list(csv.DictReader(detail.open())) if detail.exists() else []
    done={(r['matrix'],int(r['MAX_NUM']),int(r['repeat'])) for r in rows if r['status']=='OK'}
    env=os.environ.copy(); env['LD_LIBRARY_PATH']=':'.join(['/usr/local/cuda-12.1/lib64',
        '/usr/local/cuda-12.1/targets/x86_64-linux/lib','/openbayes/home/mpich-install/lib',
        '/usr/local/nvidia/lib','/usr/local/nvidia/lib64'])
    env.update(PANGULU_PARTITION_MODEL_MODE='exact',PANGULU_PARTITION_ALGORITHM='greedy_backward_cached',
        PANGULU_PARTITION_BACKWARD_MODEL='v4_2',PANGULU_PARTITION_CPU_THREADS='8',
        PANGULU_PARTITION_VERBOSE='0',PANGULU_PARTITION_V42_FAST_FEATURES='1',
        PANGULU_PARTITION_V42_BATCH='1',PANGULU_PARTITION_SORTED_PANEL_FAST='1',
        PANGULU_PARTITION_V42_PANEL_BATCH='0',PANGULU_PARTITION_SYMMETRY_REUSE='1',
        PANGULU_PARTITION_SORTED_PANEL_CURSOR='1',PANGULU_PARTITION_SUFFIX_STATE_REUSE='1')
    completed=len(done); total=len(NAMES)*len(MAX_NUMS)*REPEATS
    for name in NAMES:
        for repeat in range(1,REPEATS+1):
            shift=(repeat-1)%len(MAX_NUMS)
            order=MAX_NUMS[shift:]+MAX_NUMS[:shift]
            if (repeat//len(MAX_NUMS))%2: order=tuple(reversed(order))
            for position,max_num in enumerate(order,1):
                if (name,max_num,repeat) in done: continue
                completed+=1; print(f'[{completed}/{total}] {name} repeat={repeat} pos={position} MAX_NUM={max_num}',flush=True)
                exe=PARENT/'bin'/BINARY_PATTERN.format(max_num=max_num)
                log=OUT/'logs'/name/f'repeat_{repeat:02d}_max_num_{max_num}.log'; log.parent.mkdir(parents=True,exist_ok=True)
                started=time.monotonic()
                try:
                    proc=subprocess.run([str(exe),'-F',str(matrices[name])],env=env,stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,text=True,errors='replace',timeout=1800)
                    text,code=proc.stdout,proc.returncode
                except subprocess.TimeoutExpired as exc:
                    text=exc.stdout or ''; text=text.decode(errors='replace') if isinstance(text,bytes) else text; code=124
                wall=time.monotonic()-started; log.write_text(text)
                sym=one(r'wall_clock symbolic_total_ms='+FP,text)
                prep=one(r'the preprocess time is\s+'+FP+r'\s+s',text,1000.0)
                numerical=one(r'the numerical time is\s+'+FP+r'\s+s',text,1000.0)
                pipeline=one(r'wall_clock pipeline_total_ms='+FP,text)
                solve=one(r'the sptrsv time is\s+'+FP+r'\s+s',text,1000.0)
                decision=one(r'wall_clock partition_decision_total_ms='+FP,text,default=0.0)
                residuals=re.findall(r'error is\s+([^\s]+)',text,re.I)
                config_ok=re.search(rf'partition greedy v1:.*\bP={BASE_P}\s+max_num={max_num}\b',text) is not None
                ok=code==0 and config_ok and len(residuals)>=2 and all(x!='' for x in (sym,prep,numerical,pipeline,solve))
                total_ms=pipeline+solve if ok else ''
                row={'matrix':name,'repeat':repeat,'execution_position':position,'P':BASE_P,'MAX_NUM':max_num,
                    'max_block_size':BASE_P*max_num,'status':'OK' if ok else ('TIMEOUT' if code==124 else 'FAILED'),
                    'correctness_status':correctness(residuals[-1] if residuals else ''),'total_ms':total_ms,
                    'partition_decision_ms':decision,'symbolic_exclusive_ms':sym-decision if sym!='' else '',
                    'symbolic_cumulative_ms':sym,'preprocess_ms':prep,'numerical_ms':numerical,'solve_ms':solve,
                    'unattributed_overhead_ms':total_ms-sym-prep-numerical-solve if ok else '',
                    'residual_factorization':residuals[0] if residuals else '',
                    'residual_solve':residuals[-1] if residuals else '','returncode':code,'process_wall_s':wall,
                    'matrix_path':str(matrices[name]),'log':str(log)}
                rows.append(row); atomic_write(detail,rows,DETAIL_FIELDS); aggregate(rows)
                print(row['status'],f'total={total_ms} numerical={numerical} wall={wall:.2f}s',flush=True)
    aggregate(rows)


if __name__=='__main__': main()
