#!/usr/bin/env python3
"""Complete Main and greedy-backward-exact pairs for the two added matrices."""
import csv, os, re, subprocess, time
from datetime import datetime, timezone
from pathlib import Path

R = Path('/output/Partition')
BASE = R/'artifacts/greedy_ge1p2_structural30_main_8nb_backward_exact_rtx_pro6000_cuda12_8_v1'
OUT = R/'artifacts/pro6000_two_matrix_main_greedy_cuda12_8_v1'
MAIN = BASE/'binaries/PanguLU_main_sm120_cuda12_8'
GREEDY = BASE/'binaries/PanguLU_partition_sm120_cuda12_8_profile29_plain_direct_log_abcd'
MATS = {
 'Trefethen_20000b': R/'artifacts/case_study16_candidate_download_20260814/matrices/Trefethen_20000b.mtx',
 'Ga3As3H12': R/'artifacts/case_study16_candidate_download_20260814/matrices/Ga3As3H12.mtx',
}
FLOAT=r'([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)'
P={
 'partition_ms':re.compile(r'wall_clock partition_decision_total_ms='+FLOAT),
 'symbolic_ms':re.compile(r'wall_clock symbolic_total_ms='+FLOAT),
 'preprocess_s':re.compile(r'the preprocess time is\s+'+FLOAT+r'\s+s'),
 'numerical_s':re.compile(r'the numerical time is\s+'+FLOAT+r'\s+s'),
 'pipeline_ms':re.compile(r'wall_clock pipeline_total_ms='+FLOAT),
 'residual':re.compile(r'error is\s+([+\-0-9.eE]+|inf|nan)',re.I),
}
FIELDS=['matrix','config',*P,'status','returncode','process_wall_s','log','finished_at_utc']

def main():
 OUT.mkdir(parents=True,exist_ok=True); (OUT/'logs').mkdir(exist_ok=True)
 path=OUT/'runs.csv'
 rows=list(csv.DictReader(path.open())) if path.exists() else []
 done={(r['matrix'],r['config']) for r in rows if r['status']=='OK'}
 env=os.environ.copy(); env['PATH']='/output/toolchains/cuda-12.8/bin:/openbayes/home/mpich-install/bin:'+env.get('PATH','')
 env['LD_LIBRARY_PATH']=':/'.join([]) if False else ':'.join(['/output/toolchains/cuda-12.8/lib64','/output/toolchains/cuda-12.8/targets/x86_64-linux/lib','/openbayes/home/mpich-install/lib','/usr/local/nvidia/lib','/usr/local/nvidia/lib64'])
 greedy_env={'PANGULU_PARTITION_MODEL_MODE':'exact','PANGULU_PARTITION_ALGORITHM':'greedy_backward_cached','PANGULU_PARTITION_BACKWARD_MODEL':'v4_2','PANGULU_PARTITION_CPU_THREADS':'8','PANGULU_PARTITION_VERBOSE':'0','PANGULU_PARTITION_V42_FAST_FEATURES':'1','PANGULU_PARTITION_V42_BATCH':'1','PANGULU_PARTITION_SORTED_PANEL_FAST':'1','PANGULU_PARTITION_V42_PANEL_BATCH':'0'}
 for matrix,mpath in MATS.items():
  for config,binary in [('main_native',MAIN),('greedy_backward_exact',GREEDY)]:
   if (matrix,config) in done: continue
   runenv=env.copy()
   if config.startswith('greedy'): runenv.update(greedy_env)
   print(matrix,config,flush=True); started=time.monotonic()
   try:
    proc=subprocess.run([str(binary),'-F',str(mpath)],env=runenv,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',timeout=1800)
    output,code=proc.stdout,proc.returncode
   except subprocess.TimeoutExpired as e:
    output=e.stdout or ''; output=output.decode(errors='replace') if isinstance(output,bytes) else output; code=124
   wall=time.monotonic()-started; log=OUT/'logs'/f'{matrix}_{config}.log'; log.write_text(output)
   parsed={k:(float(m.group(1)) if (m:=pat.search(output)) else '') for k,pat in P.items()}
   status='OK' if code==0 and parsed['pipeline_ms']!='' else 'FAILED'
   rows.append({'matrix':matrix,'config':config,**parsed,'status':status,'returncode':code,'process_wall_s':wall,'log':str(log),'finished_at_utc':datetime.now(timezone.utc).isoformat()})
   tmp=path.with_suffix('.tmp'); f=tmp.open('w',newline=''); w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(rows); f.close(); tmp.replace(path)
   print(status,parsed,flush=True)

if __name__=='__main__': main()
