#!/usr/bin/env python3
import csv, math, os, re, subprocess, time
from pathlib import Path

ROOT=Path('/output/Partition/artifacts/v42_fast_features_shadow_h100_v1')
EXE=ROOT/'PanguLU_output_matrices.fast_features_test'
MATRICES={
 't3dl_e':Path('/output/Partition/artifacts/fixed_nb_oracle_balanced40_h100_v1/matrices/t3dl_e.mtx'),
 'bcsstm25':Path('/output/Partition/artifacts/greedy_speedup_ge1p4_by_fixed_nb_h100_v1/expansion/matrices/bcsstm25.mtx'),
 'F2':Path('/output/Partition/artifacts/p0_calibration_v1/matrices/F2.mtx'),
 'delaunay_n17':Path('/output/Partition/artifacts/v4_1_exact_vs_expanded_oracle_h100_20260804/matrices/delaunay_n17.mtx'),
 'NotreDame_www':Path('/output/Partition/artifacts/p0_calibration_v1/matrices/NotreDame_www.mtx'),
}
PATS={
 'build_ms':re.compile(r'partition greedy v1:.*?build=([0-9.eE+-]+) ms'),
 'search_ms':re.compile(r'partition greedy v1:.*?search=([0-9.eE+-]+) ms'),
 'predicted_ms':re.compile(r'partition greedy v1:.*?predicted=([0-9.eE+-]+) ms'),
 'selected_blocks':re.compile(r'partition greedy v1:.*?selected_blocks=([0-9]+)'),
 'pipeline_ms':re.compile(r'wall_clock pipeline_total_ms=([0-9.eE+-]+)'),
}

def run(matrix,path,mode):
 d=ROOT/'runs'/matrix/mode;d.mkdir(parents=True,exist_ok=True)
 env=os.environ.copy();env.update(PANGULU_PARTITION_MODEL_MODE='exact',PANGULU_PARTITION_ALGORITHM='greedy_backward_cached',PANGULU_PARTITION_BACKWARD_MODEL='v4_2',PANGULU_PARTITION_CPU_THREADS='8',PANGULU_PARTITION_VERBOSE='0',PANGULU_PARTITION_PTR_AUDIT=str(d/'ptr.csv'),PANGULU_PARTITION_BACKWARD_AUDIT=str(d/'boundary.csv'))
 env.pop('PANGULU_PARTITION_INTERVAL_CACHE_SHADOW',None);env.pop('PANGULU_PARTITION_JOINT_SHADOW',None)
 if mode=='fast':env['PANGULU_PARTITION_V42_FAST_FEATURES']='1'
 else:env.pop('PANGULU_PARTITION_V42_FAST_FEATURES',None)
 t=time.monotonic();p=subprocess.run([str(EXE),'-F',str(path)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',env=env,timeout=900);wall=time.monotonic()-t
 (d/'run.log').write_text(p.stdout)
 parsed={k:(float(z.group(1)) if k!='selected_blocks' else int(z.group(1))) if (z:=pat.search(p.stdout)) else None for k,pat in PATS.items()}
 return p.returncode,wall,parsed,d

def compare(old,fast):
 ptr_same=(old/'ptr.csv').read_bytes()==(fast/'ptr.csv').read_bytes()
 a=list(csv.DictReader(open(old/'boundary.csv')));b=list(csv.DictReader(open(fast/'boundary.csv')))
 decisions=len(a)==len(b) and all(x['action']==y['action'] and x['forced_action']==y['forced_action'] for x,y in zip(a,b))
 fields=['keep_layer_ms','first_suffix_layer_ms','split_affected_ms','merged_layer_ms','benefit_ratio','suffix_total_ms']
 max_rel=0.0
 if len(a)!=len(b):max_rel=math.inf
 else:
  for x,y in zip(a,b):
   for f in fields:
    u,v=float(x[f]),float(y[f]);max_rel=max(max_rel,abs(u-v)/(1+abs(u)))
 return ptr_same,decisions,max_rel,len(a)

def main():
 rows=[]
 for m,p in MATRICES.items():
  print('[old]',m,flush=True);orc,ow,op,od=run(m,p,'old')
  print('[fast]',m,flush=True);frc,fw,fp,fd=run(m,p,'fast')
  ptr,actions,err,boundaries=compare(od,fd)
  row={'matrix':m,'old_returncode':orc,'fast_returncode':frc,'base_selected_blocks_old':op['selected_blocks'],'base_selected_blocks_fast':fp['selected_blocks'],'boundaries':boundaries,'ptr_exact_match':int(ptr),'actions_exact_match':int(actions),'max_cost_relative_error':err,'predicted_old_ms':op['predicted_ms'],'predicted_fast_ms':fp['predicted_ms'],'old_build_ms':op['build_ms'],'fast_build_ms':fp['build_ms'],'old_search_ms':op['search_ms'],'fast_search_ms':fp['search_ms'],'search_speedup':op['search_ms']/fp['search_ms'],'old_pipeline_ms':op['pipeline_ms'],'fast_pipeline_ms':fp['pipeline_ms'],'old_process_wall_s':ow,'fast_process_wall_s':fw}
  rows.append(row);print('[result]',row,flush=True)
  tmp=ROOT/'comparison.csv.tmp'
  with tmp.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
  tmp.replace(ROOT/'comparison.csv')
  if orc or frc or not ptr or not actions or err>1e-12:raise SystemExit('strict equivalence failed')
if __name__=='__main__':main()
