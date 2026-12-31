#!/usr/bin/env python3
import csv, math, os, re, subprocess, time
from pathlib import Path

R=Path('/output/Partition'); OUT=R/'artifacts/h100_sptrsv_stage16_cuda12_1_v1'; LOG=OUT/'repeat10_tmt_sym_greedy_optimized/logs'
M=Path('/output/LBLU-main/matrix/56/tmt_sym.mtx')
DYN=R/'experiments/h100_sptrsv_stage16_cuda12_1_v1/build_dynamic/test/PanguLU_output_matrices'
STRUCT=R/'experiments/h100_sptrsv_stage16_cuda12_1_v1/build_structure/test/PanguLU_output_matrices'
NATIVE=R/'experiments/h100_sptrsv_stage16_cuda12_1_v1/build_native/test/PanguLU'
NUM=r'([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)'
METHODS=[
 ('backward greedy exact',DYN,{'PANGULU_PARTITION_MODEL_MODE':'exact','PANGULU_PARTITION_ALGORITHM':'greedy_backward_cached','PANGULU_PARTITION_BACKWARD_MODEL':'v4_2','PANGULU_PARTITION_CPU_THREADS':'8','PANGULU_PARTITION_VERBOSE':'0','PANGULU_PARTITION_V42_FAST_FEATURES':'1','PANGULU_PARTITION_V42_BATCH':'1','PANGULU_PARTITION_SORTED_PANEL_FAST':'1','PANGULU_PARTITION_V42_PANEL_BATCH':'0','PANGULU_PARTITION_SYMMETRY_REUSE':'1','PANGULU_PARTITION_SORTED_PANEL_CURSOR':'1','PANGULU_PARTITION_SUFFIX_STATE_REUSE':'1'})]
DETAIL_FIELDS=['matrix','method','repeat','status','total_ms','partition_decision_ms','symbolic_exclusive_ms','symbolic_cumulative_ms','preprocess_ms','numerical_ms','solve_ms','unattributed_overhead_ms','residual_factorization','residual_solve','process_wall_s','log']

def val(p,t,scale=1.0,default=''):
 m=re.search(p,t,re.I|re.M); return float(m.group(1))*scale if m else default
def write(p,rows,fields):
 q=p.with_suffix(p.suffix+'.tmp')
 with q.open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
 q.replace(p)
def parse(t,method):
 sym=val(r'wall_clock symbolic_total_ms='+NUM,t)
 if sym=='': sym=val(r'the symbolic time is\s+'+NUM+r'\s+s',t,1000)
 prep=val(r'the preprocess time is\s+'+NUM+r'\s+s',t,1000); num=val(r'the numerical time is\s+'+NUM+r'\s+s',t,1000)
 pipe=val(r'wall_clock pipeline_total_ms='+NUM,t); solve=val(r'the sptrsv time is\s+'+NUM+r'\s+s',t,1000)
 part=val(r'wall_clock partition_decision_total_ms='+NUM,t,default=0.0) if method=='backward greedy exact' else 0.0
 rs=re.findall(r'error is\s+([^\s]+)',t,re.I); total=pipe+solve if pipe!='' and solve!='' else ''
 ok=all(x!='' for x in (sym,prep,num,pipe,solve)) and len(rs)>=2
 return {'status':'OK' if ok else 'FAILED','total_ms':total,'partition_decision_ms':part,'symbolic_exclusive_ms':sym-part if sym!='' else '','symbolic_cumulative_ms':sym,'preprocess_ms':prep,'numerical_ms':num,'solve_ms':solve,'unattributed_overhead_ms':total-sym-prep-num-solve if ok else '','residual_factorization':rs[0] if rs else '','residual_solve':rs[-1] if rs else ''}
def correctness(x):
 try: z=float(x)
 except: return 'MISSING'
 if not math.isfinite(z): return 'NONFINITE'
 return 'PASS_LE_1E-5' if abs(z)<=1e-5 else 'LARGE_FINITE'

def main():
 LOG.mkdir(parents=True,exist_ok=True); detail=OUT/'repeat10_tmt_sym_greedy_optimized/measurements.csv'; rows=list(csv.DictReader(detail.open())) if detail.exists() else []
 done={(int(x['repeat']),x['method']) for x in rows if x['status']=='OK'}
 env0=os.environ.copy(); env0['LD_LIBRARY_PATH']=':'.join(['/usr/local/cuda-12.1/lib64','/usr/local/cuda-12.1/targets/x86_64-linux/lib','/openbayes/home/mpich-install/lib','/usr/local/nvidia/lib','/usr/local/nvidia/lib64'])
 for rep in range(1,11):
  order=METHODS
  for method,exe,extra in order:
   if (rep,method) in done: continue
   print(f'[{len(done)+1}/30] repeat={rep} {method}',flush=True); env=env0.copy(); env.update(extra); t0=time.monotonic()
   p=subprocess.run([str(exe),'-F',str(M)],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',timeout=1800); wall=time.monotonic()-t0
   log=LOG/f'repeat_{rep:02d}_{method.replace(" ","_").replace("(","").replace(")","")}.log'; log.write_text(p.stdout)
   z={'matrix':'tmt_sym','method':method,'repeat':rep,**parse(p.stdout,method),'process_wall_s':wall,'log':str(log)}
   if p.returncode: z['status']='FAILED'
   rows.append(z); done.add((rep,method)); write(detail,rows,DETAIL_FIELDS); print(z['status'],f'total={z["total_ms"]} solve={z["solve_ms"]}',flush=True)
 maincsv=OUT/'main_structure_greedy_sptrsv_stage_times.csv'; allrows=list(csv.DictReader(maincsv.open())); fields=list(allrows[0]);
 for extra in ('aggregation','repeat_count','total_ms_stddev','solve_ms_stddev'):
  if extra not in fields: fields.append(extra)
 for method,_,_ in METHODS:
  xs=[x for x in rows if x['method']==method and x['status']=='OK']; assert len(xs)==10
  target=next(x for x in allrows if x['matrix']=='tmt_sym' and x['method']==method)
  for key in ('total_ms','partition_decision_ms','symbolic_exclusive_ms','symbolic_cumulative_ms','preprocess_ms','numerical_ms','solve_ms','unattributed_overhead_ms','process_wall_s'):
   vs=[float(x[key]) for x in xs]; target[key]=sum(vs)/len(vs)
  for key,outkey in (('total_ms','total_ms_stddev'),('solve_ms','solve_ms_stddev')):
   vs=[float(x[key]) for x in xs]; mean=sum(vs)/len(vs); target[outkey]=(sum((v-mean)**2 for v in vs)/(len(vs)-1))**0.5
  target['aggregation']='arithmetic_mean'; target['repeat_count']='10'; target['residual_factorization']=xs[-1]['residual_factorization']; target['residual_solve']=xs[-1]['residual_solve']; target['correctness_status']=correctness(target['residual_solve']); target['log']=str(detail)
 write(maincsv,allrows,fields)
 print(f'updated {maincsv}',flush=True)
if __name__=='__main__': main()
