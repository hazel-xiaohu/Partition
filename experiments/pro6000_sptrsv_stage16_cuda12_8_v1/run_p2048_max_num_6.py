#!/usr/bin/env python3
"""Run the 16-matrix native/structure-aware/backward-exact SpTRSV study."""
import csv, os, re, subprocess, time
from pathlib import Path

R = Path('/output/Partition')
OUT = R/'artifacts/pro6000_p2048_max_num_4_6_7_8_9_stage16_cuda12_8_v1/max_num_6'
NAMES = '''Trefethen_20000b a2nnsnsl Ga3As3H12 a0nsdsil rajat21 lowThrust_6 c-55 jan99jac060sc webbase-1M delaunay_n17 HTC_336_4438 tmt_sym epb3 cz40948 thermal2 thermomech_TC'''.split()
DYN = R/'artifacts/pro6000_p2048_max_num_4_6_7_8_9_stage16_cuda12_8_v1/bin/PanguLU_p2048_max_num_6'
STRUCT = R/'experiments/pro6000_sptrsv_stage16_cuda12_8_v1/build_structure/test/PanguLU_output_matrices'
NATIVE = R/'experiments/pro6000_sptrsv_stage16_cuda12_8_v1/build_native/test/PanguLU'
BASE = R/'artifacts/greedy_ge1p2_structural30_main_8nb_backward_exact_rtx_pro6000_cuda12_8_v1/runs.csv'
FIELDS = ['matrix','method','status','total_ms','partition_decision_ms','symbolic_exclusive_ms','symbolic_cumulative_ms','preprocess_ms','numerical_ms','solve_ms','residual_factorization','residual_solve','returncode','process_wall_s','matrix_path','log']
FP = r'([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)'

def one(pat, text, default=''):
    m=re.search(pat,text,re.M|re.I); return float(m.group(1)) if m else default

def write(rows):
    p=OUT/'main_structure_greedy_sptrsv_stage_times.csv'; q=p.with_suffix('.tmp')
    with q.open('w',newline='') as f:
        fields=list(rows[0]) if rows else FIELDS; w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    q.replace(p)

def main():
    OUT.mkdir(parents=True,exist_ok=True); (OUT/'logs').mkdir(exist_ok=True)
    idx={}
    with BASE.open() as f:
        for r in csv.DictReader(f):
            p=Path(r['matrix_path'])
            if r['matrix'] in NAMES and p.is_file(): idx.setdefault(r['matrix'],p)
    extra=R/'artifacts/case_study16_candidate_download_20260814/matrices'
    for n in NAMES:
        p=extra/f'{n}.mtx'
        if p.is_file(): idx[n]=p
    for stage_matrices in (OUT/'matrices', R/'artifacts/h100_sptrsv_stage16_cuda12_1_v1/matrices'):
        for n in NAMES:
            p=stage_matrices/f'{n}.mtx'
            if p.is_file(): idx[n]=p
    if set(NAMES)-set(idx): raise SystemExit(f'missing {set(NAMES)-set(idx)}')
    csvpath=OUT/'main_structure_greedy_sptrsv_stage_times.csv'
    rows=list(csv.DictReader(csvpath.open())) if csvpath.exists() else []
    done={(r['matrix'],r['method']) for r in rows if r['status']=='OK' and r['method']=='backward greedy exact' and 'optimized_p2048_max_num_6_20260907' in r.get('log','')}
    rows=[r for r in rows if r['method']!='backward greedy exact' or (r['matrix'],r['method']) in done]
    env0=os.environ.copy(); env0['LD_LIBRARY_PATH']=':'.join(['/output/toolchains/cuda-12.8/lib64','/output/toolchains/cuda-12.8/targets/x86_64-linux/lib','/openbayes/home/mpich-install/lib','/usr/local/nvidia/lib','/usr/local/nvidia/lib64'])
    configs=[('backward greedy exact',DYN,{'PANGULU_PARTITION_MODEL_MODE':'exact','PANGULU_PARTITION_ALGORITHM':'greedy_backward_cached','PANGULU_PARTITION_BACKWARD_MODEL':'v4_2','PANGULU_PARTITION_CPU_THREADS':'8','PANGULU_PARTITION_VERBOSE':'0','PANGULU_PARTITION_V42_FAST_FEATURES':'1','PANGULU_PARTITION_V42_BATCH':'1','PANGULU_PARTITION_SORTED_PANEL_FAST':'1','PANGULU_PARTITION_V42_PANEL_BATCH':'0','PANGULU_PARTITION_SYMMETRY_REUSE':'1','PANGULU_PARTITION_SORTED_PANEL_CURSOR':'1','PANGULU_PARTITION_SUFFIX_STATE_REUSE':'1'})]
    total=len(NAMES)*len(configs); k=len(done)
    for n in NAMES:
      for method,exe,extraenv in configs:
        if (n,method) in done: continue
        k+=1; print(f'[{k}/{total}] {n} | {method}',flush=True)
        env=env0.copy(); env.update(extraenv); log=OUT/'logs'/n/'backward_greedy_exact_optimized_p2048_max_num_6_20260907.log'; log.parent.mkdir(parents=True,exist_ok=True)
        t=time.monotonic()
        try:
            p=subprocess.run([str(exe),'-F',str(idx[n])],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',timeout=1800); text,code=p.stdout,p.returncode
        except subprocess.TimeoutExpired as e:
            text=e.stdout or ''; text=text.decode(errors='replace') if isinstance(text,bytes) else text; code=124
        wall=time.monotonic()-t; log.write_text(text)
        sym=one(r'wall_clock symbolic_total_ms='+FP,text); prep=one(r'the preprocess time is\s+'+FP+r'\s+s',text); num=one(r'the numerical time is\s+'+FP+r'\s+s',text); pipe=one(r'wall_clock pipeline_total_ms='+FP,text); solve=one(r'the sptrsv time is\s+'+FP+r'\s+s',text)
        part=one(r'wall_clock partition_decision_total_ms='+FP,text,0.0) if method=='backward greedy exact' else 0.0
        residuals=re.findall(r'error is\s+([+\-0-9.eE]+|inf|nan)',text,re.I)
        ok=code==0 and all(x!='' for x in (sym,prep,num,pipe,solve)) and len(residuals)>=2
        row={'matrix':n,'method':method,'status':'OK' if ok else ('TIMEOUT' if code==124 else 'FAILED'),'total_ms':pipe+solve*1000 if pipe!='' and solve!='' else '','partition_decision_ms':part,'symbolic_exclusive_ms':sym-part if sym!='' else '','symbolic_cumulative_ms':sym,'preprocess_ms':prep*1000 if prep!='' else '','numerical_ms':num*1000 if num!='' else '','solve_ms':solve*1000 if solve!='' else '','residual_factorization':residuals[0] if residuals else '','residual_solve':residuals[-1] if residuals else '','returncode':code,'process_wall_s':wall,'matrix_path':str(idx[n]),'log':str(log)}
        rows.append(row); write(rows); print(row['status'],f"total={row['total_ms']} solve={row['solve_ms']} residual={row['residual_solve']}",flush=True)

if __name__=='__main__': main()
