#!/usr/bin/env python3
"""Counterbalanced 10-repeat RTX Pro 6000 study for nine (P, MAX_NUM) settings."""
import csv,math,os,re,statistics,subprocess,time
from collections import Counter
from pathlib import Path
ROOT=Path('/output/Partition'); OUT=ROOT/'artifacts/pro6000_repeat10_all_p_maxnum_cuda12_8_v1'; BIN=OUT/'bin'
NAMES='Trefethen_20000b a2nnsnsl Ga3As3H12 a0nsdsil rajat21 lowThrust_6 c-55 jan99jac060sc webbase-1M delaunay_n17 HTC_336_4438 tmt_sym epb3 cz40948 thermal2 thermomech_TC'.split()
CONFIGS=tuple([(2048,m) for m in range(2,9)]+[(4096,4),(8192,2)]); REPEATS=10
FP=r'([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)'
DETAIL=['matrix','repeat','execution_position','P','MAX_NUM','max_block_size','status','correctness_status','total_ms','partition_decision_ms','symbolic_exclusive_ms','symbolic_cumulative_ms','preprocess_ms','numerical_ms','solve_ms','unattributed_overhead_ms','residual_factorization','residual_solve','returncode','process_wall_s','matrix_path','binary','log']
TIMES=['total_ms','partition_decision_ms','symbolic_exclusive_ms','symbolic_cumulative_ms','preprocess_ms','numerical_ms','solve_ms','unattributed_overhead_ms','process_wall_s']
SEARCH_DIRS=[ROOT/'artifacts/h100_sptrsv_stage16_cuda12_1_v1/matrices',ROOT/'artifacts/beam_convergence_h100_v1/matrices',ROOT/'artifacts/greedy_speedup_ge1p4_by_fixed_nb_h100_v1/matrices',ROOT/'artifacts/fixed_nb_oracle_balanced40_h100_v1/matrices',ROOT/'artifacts/fixed_nb_oracle_balanced40_h100_v1/round2_download/matrices']
def one(p,t,scale=1.,default=''):
 m=re.search(p,t,re.I|re.M);return float(m.group(1))*scale if m else default
def correctness(s):
 try:v=float(s)
 except:return 'MISSING'
 if not math.isfinite(v):return 'NONFINITE'
 return 'PASS_LE_1E-5' if abs(v)<=1e-5 else 'LARGE_FINITE'
def read(p):
 if not p.exists():return []
 with p.open(newline='') as f:return list(csv.DictReader(f))
def write(p,rows,fields):
 q=p.with_suffix(p.suffix+'.tmp')
 with q.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows);f.flush();os.fsync(f.fileno())
 os.replace(q,p)
def geo(v):
 v=[float(x) for x in v if x!='' and float(x)>0];return math.exp(sum(map(math.log,v))/len(v)) if v else ''
def matrices():
 z={}
 for d in SEARCH_DIRS:
  for n in NAMES:
   p=d/f'{n}.mtx'
   if p.is_file():z.setdefault(n,p)
 miss=set(NAMES)-set(z)
 if miss:raise SystemExit('missing matrices '+str(sorted(miss)))
 return z
def binary(P,M):return BIN/f'PanguLU_p{P}_max_num_{M}'
def summarize(rows):
 means=[]
 for n in NAMES:
  for P,M in CONFIGS:
   g=[x for x in rows if x['matrix']==n and int(x['P'])==P and int(x['MAX_NUM'])==M and x['status']=='OK']
   item={'matrix':n,'P':P,'MAX_NUM':M,'max_block_size':P*M,'successful_repeats':len(g),'requested_repeats':REPEATS,'correctness_status':Counter(x['correctness_status'] for x in g).most_common(1)[0][0] if g else 'MISSING'}
   for k in TIMES:
    v=[float(x[k]) for x in g if x[k]!=''];item[k+'_mean']=statistics.mean(v) if v else '';item[k+'_stdev']=statistics.stdev(v) if len(v)>1 else 0. if v else '';item[k+'_cv_percent']=statistics.stdev(v)/statistics.mean(v)*100 if len(v)>1 and statistics.mean(v)!=0 else 0. if v else ''
   means.append(item)
 write(OUT/'mean10_all_p_maxnum_configs.csv',means,list(means[0]))
 sums=[]
 for P,M in CONFIGS:
  z=[x for x in means if int(x['P'])==P and int(x['MAX_NUM'])==M and int(x['successful_repeats'])==REPEATS];passed=[x for x in z if x['correctness_status']=='PASS_LE_1E-5']
  q={'P':P,'MAX_NUM':M,'max_block_size':P*M,'measurement_batch':'same_batch_interleaved_9_configs','matrix_count_all':len(z),'matrix_count_pass':len(passed),'repeats_per_matrix':REPEATS}
  for k in TIMES[:-1]:
   q[f'geomean_{k}_mean10_all16']=geo([x[k+'_mean'] for x in z]);q[f'geomean_{k}_mean10_pass']=geo([x[k+'_mean'] for x in passed]);c=[float(x[k+'_cv_percent']) for x in z if x[k+'_cv_percent']!=''];q[f'median_{k}_cv_percent_all16']=statistics.median(c) if c else '';q[f'max_{k}_cv_percent_all16']=max(c) if c else ''
  cc=Counter(x['correctness_status'] for x in z);q.update(correctness_pass=cc['PASS_LE_1E-5'],correctness_large_finite=cc['LARGE_FINITE'],correctness_nonfinite=cc['NONFINITE'])
  sums.append(q)
 complete=[x for x in sums if x['matrix_count_all']==len(NAMES)]
 bn=min((float(x['geomean_numerical_ms_mean10_all16']) for x in complete),default=None);bt=min((float(x['geomean_total_ms_mean10_all16']) for x in complete),default=None)
 for x in sums:
  x['numerical_slowdown_vs_best']=float(x['geomean_numerical_ms_mean10_all16'])/bn if bn and x in complete else '';x['total_slowdown_vs_best']=float(x['geomean_total_ms_mean10_all16'])/bt if bt and x in complete else ''
 write(OUT/'geomean_all_p_maxnum_configs.csv',sums,list(sums[0]))
def main():
 OUT.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True);mp=matrices()
 for c in CONFIGS:
  if not binary(*c).is_file():raise SystemExit('missing binary '+str(binary(*c)))
 detail=OUT/'measurements.csv';rows=read(detail);done={(x['matrix'],int(x['P']),int(x['MAX_NUM']),int(x['repeat'])) for x in rows if x['status']=='OK'}
 env=os.environ.copy();env['LD_LIBRARY_PATH']=':'.join(['/output/toolchains/cuda-12.8/lib64','/output/toolchains/cuda-12.8/targets/x86_64-linux/lib','/openbayes/home/mpich-install/lib','/usr/local/nvidia/lib','/usr/local/nvidia/lib64']);env.update(PANGULU_PARTITION_MODEL_MODE='exact',PANGULU_PARTITION_ALGORITHM='greedy_backward_cached',PANGULU_PARTITION_BACKWARD_MODEL='v4_2',PANGULU_PARTITION_CPU_THREADS='8',PANGULU_PARTITION_VERBOSE='0',PANGULU_PARTITION_V42_FAST_FEATURES='1',PANGULU_PARTITION_V42_BATCH='1',PANGULU_PARTITION_SORTED_PANEL_FAST='1',PANGULU_PARTITION_V42_PANEL_BATCH='0',PANGULU_PARTITION_SYMMETRY_REUSE='1',PANGULU_PARTITION_SORTED_PANEL_CURSOR='1',PANGULU_PARTITION_SUFFIX_STATE_REUSE='1')
 total=len(NAMES)*len(CONFIGS)*REPEATS;completed=len(done)
 for n in NAMES:
  for rep in range(1,REPEATS+1):
   sh=(rep-1)%len(CONFIGS);order=CONFIGS[sh:]+CONFIGS[:sh]
   if (rep//len(CONFIGS))%2:order=tuple(reversed(order))
   for pos,(P,M) in enumerate(order,1):
    if (n,P,M,rep) in done:continue
    completed+=1;print(f'[{completed}/{total}] {n} repeat={rep} pos={pos} P={P} MAX_NUM={M}',flush=True);exe=binary(P,M);log=OUT/'logs'/n/f'repeat_{rep:02d}_p{P}_m{M}.log';log.parent.mkdir(parents=True,exist_ok=True);st=time.monotonic()
    try:p=subprocess.run([str(exe),'-F',str(mp[n])],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',timeout=1800);text,code=p.stdout,p.returncode
    except subprocess.TimeoutExpired as e:text=e.stdout or '';text=text.decode(errors='replace') if isinstance(text,bytes) else text;code=124
    wall=time.monotonic()-st;log.write_text(text);sym=one(r'wall_clock symbolic_total_ms='+FP,text);prep=one(r'the preprocess time is\s+'+FP+r'\s+s',text,1000);num=one(r'the numerical time is\s+'+FP+r'\s+s',text,1000);pipe=one(r'wall_clock pipeline_total_ms='+FP,text);solve=one(r'the sptrsv time is\s+'+FP+r'\s+s',text,1000);dec=one(r'wall_clock partition_decision_total_ms='+FP,text,default=0.);res=re.findall(r'error is\s+([^\s]+)',text,re.I);cfg=re.search(rf'partition greedy v1:.*\bP={P}\s+max_num={M}\b',text) is not None;ok=code==0 and cfg and len(res)>=2 and all(x!='' for x in (sym,prep,num,pipe,solve));tot=pipe+solve if ok else ''
    row={'matrix':n,'repeat':rep,'execution_position':pos,'P':P,'MAX_NUM':M,'max_block_size':P*M,'status':'OK' if ok else ('TIMEOUT' if code==124 else 'FAILED'),'correctness_status':correctness(res[-1] if res else ''),'total_ms':tot,'partition_decision_ms':dec,'symbolic_exclusive_ms':sym-dec if sym!='' else '','symbolic_cumulative_ms':sym,'preprocess_ms':prep,'numerical_ms':num,'solve_ms':solve,'unattributed_overhead_ms':tot-sym-prep-num-solve if ok else '','residual_factorization':res[0] if res else '','residual_solve':res[-1] if res else '','returncode':code,'process_wall_s':wall,'matrix_path':str(mp[n]),'binary':str(exe),'log':str(log)}
    rows.append(row);write(detail,rows,DETAIL);summarize(rows);print(row['status'],f'total={tot} numerical={num} wall={wall:.2f}s',flush=True)
 summarize(rows);print('COMPLETE',flush=True)
if __name__=='__main__':main()
