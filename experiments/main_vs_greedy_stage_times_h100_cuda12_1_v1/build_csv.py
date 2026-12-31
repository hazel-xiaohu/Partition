#!/usr/bin/env python3
"""Build the H100 counterpart of the Pro6000 three-method stage-time CSV."""
import csv, hashlib, json, re
from datetime import datetime, timezone
from pathlib import Path

R=Path('/output/Partition');OUT=R/'artifacts/main_vs_greedy_stage_times_h100_cuda12_1_v1';OUT.mkdir(parents=True,exist_ok=True)
STRUCT=R/'artifacts/greedy_ge1p2_structural30_e2e_optimized_h100_v1'
CASE_MAIN=R/'artifacts/case_study12_profile29_native_fixed_dp_h100_v1/logs'
NEW=OUT/'logs';STRUCT_PTR=R/'artifacts/struct_ptr_h100_cuda12_1_v1/runs.csv'
NAMES='''Trefethen_20000b a2nnsnsl Ga3As3H12 t3dl_e a0nsdsil rajat21 lowThrust_6 c-55 jan99jac060sc bodyy5 webbase-1M delaunay_n17 HTC_336_4438 tmt_sym va2010 epb3 cz40948 thermal2 thermomech_TC'''.split()
F=r'([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)'
P={'partition':re.compile(r'wall_clock partition_decision_total_ms='+F),'symbolic':re.compile(r'wall_clock symbolic_total_ms='+F),'preprocess':re.compile(r'the preprocess time is\s+'+F+r'\s+s'),'numerical':re.compile(r'the numerical time is\s+'+F+r'\s+s'),'e2e':re.compile(r'wall_clock pipeline_total_ms='+F),'residual':re.compile(r'error is\s+([-+]?(?:[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?|nan|inf))',re.I)}
FIELDS=['matrix','method','status','end_to_end_ms','partition_decision_ms','symbolic_exclusive_ms','symbolic_cumulative_ms','preprocess_ms','numerical_ms','residual','log']

def sha(p):
 h=hashlib.sha256();f=p.open('rb')
 for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()

def parse(matrix,method,log):
 text=log.read_text(errors='replace');v={}
 for k,p in P.items():
  m=p.search(text);v[k]=m.group(1) if m else ''
 part=float(v['partition']) if v['partition'] else 0.0;sym=float(v['symbolic'])
 return {'matrix':matrix,'method':method,'status':'OK','end_to_end_ms':float(v['e2e']),'partition_decision_ms':part,'symbolic_exclusive_ms':sym-part,'symbolic_cumulative_ms':sym,'preprocess_ms':float(v['preprocess'])*1000,'numerical_ms':float(v['numerical'])*1000,'residual':v['residual'].lower() if v['residual'] else '','log':str(log.resolve())}

def main():
 source=list(csv.DictReader((STRUCT/'runs.csv').open()));lookup={(r['matrix'],r['config']):Path(r['log']) for r in source}
 struct={r['matrix']:r for r in csv.DictReader(STRUCT_PTR.open())}
 rows=[]
 for matrix in NAMES:
  if matrix in ('Trefethen_20000b','Ga3As3H12'):
   mainlog=CASE_MAIN/matrix/'main_native.repeat_001.log';greedylog=NEW/f'{matrix}_greedy_backward_exact.log'
  else:
   mainlog=lookup[matrix,'main_native'];greedylog=lookup[matrix,'greedy_v42_optimized']
  rows.append(parse(matrix,'Pangu Main',mainlog));rows.append(parse(matrix,'greedy backward exact',greedylog))
  s=struct[matrix];rows.append({'matrix':matrix,'method':'struct direct ptr (pangulu_symbolic.h_struct)','status':s['status'],'end_to_end_ms':s['end_to_end_ms'],'partition_decision_ms':'0.0','symbolic_exclusive_ms':s['symbolic_exclusive_ms'],'symbolic_cumulative_ms':s['symbolic_cumulative_ms'],'preprocess_ms':s['preprocess_ms'],'numerical_ms':s['numerical_ms'],'residual':s['residual'],'log':s['log']})
 out=OUT/'main_vs_greedy_stage_times.csv';tmp=out.with_suffix('.csv.tmp')
 with tmp.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
 tmp.replace(out)
 mainbin=Path('/output/PanguLU-main/test/PanguLU');greedybin=R/'artifacts/v42_fast_features_shadow_h100_v1/PanguLU_output_matrices.final_default';structbin=R/'experiments/struct_ptr_h100_cuda12_1_v1/build/test/PanguLU_output_matrices'
 manifest={'schema':'main_vs_greedy_stage_times_h100_cuda12_1_v1','created_at_utc':datetime.now(timezone.utc).isoformat(),'gpu':'NVIDIA H100 80GB HBM3','cuda':'12.1','arch':'sm_90','rows':len(rows),'methods':['Pangu Main native','greedy backward exact','struct direct ptr'],'main_binary_sha256':sha(mainbin),'greedy_binary_sha256':sha(greedybin),'struct_binary_sha256':sha(structbin),'source_structural30':str(STRUCT)}
 (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(out)

if __name__=='__main__':main()
