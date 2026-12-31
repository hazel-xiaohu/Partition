#!/usr/bin/env python3
"""Same-batch, order-balanced paired M=7/M=8 measurements on H100."""
import csv, math, os, re, subprocess, time
from pathlib import Path
import repeat10_p2048_maxnum_2_7 as common

ROOT=Path('/output/Partition')
PARENT=ROOT/'artifacts/h100_p2048_maxnum_2_7_stage16_cuda12_1_v1'
OUT=PARENT/'paired_interleaved_m7_m8'
REPEATS=10
FIELDS=['matrix','cohort','repeat','execution_order','execution_position','P','MAX_NUM','max_block_size',
 'status','correctness_status','total_ms','partition_decision_ms','symbolic_exclusive_ms',
 'symbolic_cumulative_ms','preprocess_ms','numerical_ms','solve_ms','unattributed_overhead_ms',
 'residual_factorization','residual_solve','returncode','process_wall_s','matrix_path','log']
FP=r'([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)'
ACTIVE={'lowThrust_6','webbase-1M','delaunay_n17','HTC_336_4438','tmt_sym','epb3','cz40948','thermal2','thermomech_TC'}

def one(pattern,text,scale=1.0,default=''):
 m=re.search(pattern,text,re.I|re.M);return float(m.group(1))*scale if m else default

def main():
 OUT.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
 matrices=common.locate_matrices();path=OUT/'measurements.csv'
 rows=list(csv.DictReader(path.open())) if path.exists() else []
 done={(r['matrix'],int(r['repeat']),int(r['MAX_NUM'])) for r in rows if r['status']=='OK'}
 env0=os.environ.copy();env0['LD_LIBRARY_PATH']=':'.join(['/usr/local/cuda-12.1/lib64','/usr/local/cuda-12.1/targets/x86_64-linux/lib','/openbayes/home/mpich-install/lib','/usr/local/nvidia/lib','/usr/local/nvidia/lib64'])
 env0.update(PANGULU_PARTITION_MODEL_MODE='exact',PANGULU_PARTITION_ALGORITHM='greedy_backward_cached',PANGULU_PARTITION_BACKWARD_MODEL='v4_2',PANGULU_PARTITION_CPU_THREADS='8',PANGULU_PARTITION_VERBOSE='0',PANGULU_PARTITION_V42_FAST_FEATURES='1',PANGULU_PARTITION_V42_BATCH='1',PANGULU_PARTITION_SORTED_PANEL_FAST='1',PANGULU_PARTITION_V42_PANEL_BATCH='0',PANGULU_PARTITION_SYMMETRY_REUSE='1',PANGULU_PARTITION_SORTED_PANEL_CURSOR='1',PANGULU_PARTITION_SUFFIX_STATE_REUSE='1')
 completed=len(done);total=len(common.NAMES)*REPEATS*2
 for name in common.NAMES:
  cohort='cap_active' if name in ACTIVE else 'ptr_invariant_control'
  for repeat in range(1,REPEATS+1):
   order=(7,8) if repeat%2 else (8,7);order_name='M7_then_M8' if repeat%2 else 'M8_then_M7'
   for position,m in enumerate(order,1):
    if (name,repeat,m) in done:continue
    completed+=1;print(f'[{completed}/{total}] {name} {cohort} repeat={repeat} {order_name} M={m}',flush=True)
    log=OUT/'logs'/name/f'repeat_{repeat:02d}_pos_{position}_max_num_{m}.log';log.parent.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    try:
     p=subprocess.run([str(PARENT/'bin'/f'PanguLU_p2048_max_num_{m}'),'-F',str(matrices[name])],env=env0,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',timeout=1800);text,rc=p.stdout,p.returncode
    except subprocess.TimeoutExpired as e:
     text=e.stdout or '';text=text.decode(errors='replace') if isinstance(text,bytes) else text;rc=124
    wall=time.monotonic()-started;log.write_text(text)
    sym=one(r'wall_clock symbolic_total_ms='+FP,text);prep=one(r'the preprocess time is\s+'+FP+r'\s+s',text,1000);num=one(r'the numerical time is\s+'+FP+r'\s+s',text,1000);pipe=one(r'wall_clock pipeline_total_ms='+FP,text);solve=one(r'the sptrsv time is\s+'+FP+r'\s+s',text,1000);decision=one(r'wall_clock partition_decision_total_ms='+FP,text,default=0.0);res=re.findall(r'error is\s+([^\s]+)',text,re.I)
    config_ok=re.search(rf'partition greedy v1:.*\bP=2048\s+max_num={m}\b',text) is not None
    ok=rc==0 and config_ok and len(res)>=2 and all(x!='' for x in (sym,prep,num,pipe,solve));total_ms=pipe+solve if ok else ''
    row={'matrix':name,'cohort':cohort,'repeat':repeat,'execution_order':order_name,'execution_position':position,'P':2048,'MAX_NUM':m,'max_block_size':2048*m,'status':'OK' if ok else ('TIMEOUT' if rc==124 else 'FAILED'),'correctness_status':common.correctness(res[-1] if res else ''),'total_ms':total_ms,'partition_decision_ms':decision,'symbolic_exclusive_ms':sym-decision if sym!='' else '','symbolic_cumulative_ms':sym,'preprocess_ms':prep,'numerical_ms':num,'solve_ms':solve,'unattributed_overhead_ms':total_ms-sym-prep-num-solve if ok else '','residual_factorization':res[0] if res else '','residual_solve':res[-1] if res else '','returncode':rc,'process_wall_s':wall,'matrix_path':str(matrices[name]),'log':str(log)}
    rows.append(row);common.atomic_write(path,rows,FIELDS);print(row['status'],f'num={num} total={total_ms} wall={wall:.2f}s',flush=True)

if __name__=='__main__':main()
