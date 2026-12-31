#!/usr/bin/env python3
"""Directly measure all 509 legal Trefethen_20000b ptr compositions."""
import csv, math, os, sys
from pathlib import Path

ROOT=Path('/output/Partition')
sys.path.insert(0,str(ROOT/'script'))
from run_exhaustive_gpu_oracle_small import (enumerate_group_widths, matrix_shape, parse_log, ptr_key, run_cmd, scheme_count, widths_to_ptr)

EXE=ROOT/'artifacts/greedy_ge1p2_structural30_main_8nb_backward_exact_rtx_pro6000_cuda12_8_v1/binaries/PanguLU_partition_sm120_cuda12_8_profile29_plain_direct_log_abcd'
MATRIX=ROOT/'artifacts/case_study16_candidate_download_20260814/matrices/Trefethen_20000b.mtx'
OUT=ROOT/'artifacts/trefethen_20000b_exhaustive_ptr_rtx_pro6000_cuda12_8_v1/Trefethen_20000b'
P=2048; MAX_WIDTH=8
FIELDS=['matrix','scheme_id','n','nnz','base_blocks','scheme_count','widths','ptr','num_blocks','returncode','numerical_ms','pipeline_ms','symbolic_ms','partition_ms','residual','wall_elapsed_s','log','is_greedy_backward','is_model_oracle']

def checkpoint(path,rows):
 tmp=path.with_suffix('.csv.tmp')
 with tmp.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=FIELDS,extrasaction='ignore');w.writeheader();w.writerows(rows)
 tmp.replace(path)

def main():
 logs=OUT/'logs';logs.mkdir(parents=True,exist_ok=True);result=OUT/'gpu_scheme_results.csv'
 n,nc,nnz=matrix_shape(MATRIX);blocks=math.ceil(n/P);count=scheme_count(blocks,MAX_WIDTH)
 assert n==nc and count==509
 existing={}
 if result.exists():
  existing={r['ptr']:r for r in csv.DictReader(result.open()) if r.get('numerical_ms')}
 env=os.environ.copy();env.setdefault('PANGULU_PARTITION_ALGORITHM','greedy_backward');env.setdefault('PANGULU_PARTITION_THRESHOLD','0.05')
 rows=[]
 for sid,widths in enumerate(enumerate_group_widths(blocks,MAX_WIDTH)):
  ptr=widths_to_ptr(widths,n,P);key=ptr_key(ptr);log=logs/f'scheme_{sid:05d}.log'
  if key in existing:
   row=existing[key]
  elif log.exists() and (parsed:=parse_log(log.read_text(errors='ignore')))['numerical_ms'] is not None:
   info={**parsed,'returncode':0,'wall_elapsed_s':'','log':str(log)}
   row={'matrix':MATRIX.stem,'scheme_id':sid,'n':n,'nnz':nnz,'base_blocks':blocks,'scheme_count':count,'widths':';'.join(map(str,widths)),'ptr':key,'num_blocks':len(ptr)-1,**info,'is_greedy_backward':0,'is_model_oracle':0}
  else:
   info=run_cmd(EXE,MATRIX,log,env,ptr,1800)
   row={'matrix':MATRIX.stem,'scheme_id':sid,'n':n,'nnz':nnz,'base_blocks':blocks,'scheme_count':count,'widths':';'.join(map(str,widths)),'ptr':key,'num_blocks':len(ptr)-1,**info,'is_greedy_backward':0,'is_model_oracle':0}
  rows.append(row)
  if (sid+1)%8==0 or sid+1==count:
   checkpoint(result,rows);print(f'schemes {sid+1}/{count}',flush=True)
 valid=[r for r in rows if str(r['returncode'])=='0' and r.get('numerical_ms') not in ('',None)]
 summary={'schemes':count,'valid':len(valid),'pipeline_min_ms':min(float(r['pipeline_ms']) for r in valid),'pipeline_max_ms':max(float(r['pipeline_ms']) for r in valid),'numerical_min_ms':min(float(r['numerical_ms']) for r in valid),'numerical_max_ms':max(float(r['numerical_ms']) for r in valid)}
 print(summary,flush=True)

if __name__=='__main__':main()
