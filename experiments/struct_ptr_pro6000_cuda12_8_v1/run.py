#!/usr/bin/env python3
"""Run the pangulu_symbolic.h_struct direct-ptr method on the requested cohort."""
import csv, hashlib, json, os, re, subprocess, time
from datetime import datetime, timezone
from pathlib import Path

R=Path('/output/Partition')
OUT=R/'artifacts/struct_ptr_pro6000_cuda12_8_v1'
BIN=R/'experiments/struct_ptr_pro6000_cuda12_8_v1/build/test/PanguLU_output_matrices'
BASE=R/'artifacts/greedy_ge1p2_structural30_main_8nb_backward_exact_rtx_pro6000_cuda12_8_v1/runs.csv'
NAMES='''Trefethen_20000b a2nnsnsl Ga3As3H12 t3dl_e a0nsdsil rajat21 lowThrust_6 c-55 jan99jac060sc bodyy5 webbase-1M delaunay_n17 HTC_336_4438 tmt_sym va2010 epb3 cz40948 thermal2 thermomech_TC'''.split()
F=r'([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)'
P={'symbolic_total_ms':re.compile(r'wall_clock symbolic_total_ms='+F),'preprocess_ms':re.compile(r'the preprocess time is\s+'+F+r'\s+s'),'numerical_ms':re.compile(r'the numerical time is\s+'+F+r'\s+s'),'end_to_end_ms':re.compile(r'wall_clock pipeline_total_ms='+F),'residual':re.compile(r'error is\s+([+\-0-9.eE]+|inf|nan)',re.I),'blocks':re.compile(r'^k=([0-9]+)',re.M)}
FIELDS=['matrix','method','status','end_to_end_ms','partition_decision_ms','symbolic_exclusive_ms','symbolic_cumulative_ms','preprocess_ms','numerical_ms','residual','blocks','returncode','process_wall_s','matrix_path','log','finished_at_utc']

def sha(path):
 h=hashlib.sha256(); f=path.open('rb')
 for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()

def write(path,rows):
 tmp=path.with_suffix('.tmp'); f=tmp.open('w',newline=''); w=csv.DictWriter(f,fieldnames=FIELDS,extrasaction='ignore'); w.writeheader(); w.writerows(rows); f.close(); tmp.replace(path)

def main():
 OUT.mkdir(parents=True,exist_ok=True); (OUT/'logs').mkdir(exist_ok=True)
 source=list(csv.DictReader(BASE.open())); paths={r['matrix']:Path(r['matrix_path']) for r in source if r['matrix'] in NAMES}
 extra=R/'artifacts/case_study16_candidate_download_20260814/matrices'
 paths.update({'Trefethen_20000b':extra/'Trefethen_20000b.mtx','Ga3As3H12':extra/'Ga3As3H12.mtx'})
 missing=[n for n in NAMES if n not in paths or not paths[n].is_file()]
 if missing:raise SystemExit(f'missing matrices: {missing}')
 manifest={'schema':'struct_ptr_pro6000_cuda12_8_v1','created_at_utc':datetime.now(timezone.utc).isoformat(),'method':'pangulu_symbolic.h_struct direct ptr','gpu':'RTX PRO 6000 Blackwell','cuda':'12.8','arch':'sm_120','ptx':'8.7','warmups':0,'repeats':1,'timeout_s':1800,'binary':str(BIN),'binary_sha256':sha(BIN),'source_header':str(R/'src/pangulu_symbolic.h_struct'),'source_header_sha256':sha(R/'src/pangulu_symbolic.h_struct'),'matrices':NAMES}
 (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 runs=OUT/'runs.csv'; rows=list(csv.DictReader(runs.open())) if runs.exists() else []; done={r['matrix'] for r in rows if r['status']=='OK'}
 env=os.environ.copy(); env['LD_LIBRARY_PATH']=':'.join(['/output/toolchains/cuda-12.8/lib64','/output/toolchains/cuda-12.8/targets/x86_64-linux/lib','/openbayes/home/mpich-install/lib','/usr/local/nvidia/lib','/usr/local/nvidia/lib64'])
 for i,n in enumerate(NAMES,1):
  if n in done:continue
  print(f'[{i}/19] {n}',flush=True); started=time.monotonic()
  try:
   q=subprocess.run([str(BIN),'-F',str(paths[n])],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',timeout=1800); text,code=q.stdout,q.returncode
  except subprocess.TimeoutExpired as e:
   text=e.stdout or ''; text=text.decode(errors='replace') if isinstance(text,bytes) else text; code=124
  wall=time.monotonic()-started; log=OUT/'logs'/f'{n}.log'; log.write_text(text)
  vals={}
  for k,p in P.items():
   m=p.search(text)
   try: vals[k]=float(m.group(1)) if m else ''
   except ValueError: vals[k]=m.group(1) if m else ''
  if vals['preprocess_ms']!='':vals['preprocess_ms']*=1000
  if vals['numerical_ms']!='':vals['numerical_ms']*=1000
  status='OK' if code==0 and vals['end_to_end_ms']!='' else ('OOM' if 'cuda malloc error' in text else 'FAILED')
  rows.append({'matrix':n,'method':'struct direct ptr','status':status,'partition_decision_ms':0.0,'symbolic_exclusive_ms':vals['symbolic_total_ms'],'symbolic_cumulative_ms':vals['symbolic_total_ms'],**vals,'returncode':code,'process_wall_s':wall,'matrix_path':str(paths[n]),'log':str(log),'finished_at_utc':datetime.now(timezone.utc).isoformat()})
  write(runs,rows); print(status,vals,flush=True)

if __name__=='__main__':main()
