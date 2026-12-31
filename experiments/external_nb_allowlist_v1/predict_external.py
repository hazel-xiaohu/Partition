#!/usr/bin/env python3
"""Create immutable CPU-only NB predictions for external matrices."""
import argparse,csv,hashlib,json,math,os,subprocess
from datetime import datetime,timezone
from pathlib import Path
import joblib,numpy as np
KERNELS=('GETRF','GESSM','TSTRF','SSSSM_dense')
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--matrices',required=True);ap.add_argument('--binary',required=True);ap.add_argument('--model',required=True);ap.add_argument('--output',required=True);ap.add_argument('--timeout',type=int,default=1800);a=ap.parse_args();root=Path(a.output).resolve();(root/'audits').mkdir(parents=True,exist_ok=True);(root/'logs').mkdir(exist_ok=True);binary=Path(a.binary).resolve();model_path=Path(a.model).resolve();bundle=joblib.load(model_path);model=bundle['model'];features=bundle['features'];candidates=tuple(bundle['candidates']);all_rows=[];selections=[]
 for matrix in sorted(Path(a.matrices).glob('*.mtx')):
  matrix=matrix.resolve()
  audit=root/'audits'/(matrix.stem+'.csv');log=root/'logs'/(matrix.stem+'.log');env=os.environ.copy();env.update(PANGULU_PARTITION_ALGORITHM='uniform_nb',PANGULU_PARTITION_UNIFORM_MAX_NB=str(max(candidates)),PANGULU_PARTITION_UNIFORM_AUDIT=str(audit),PANGULU_PARTITION_UNIFORM_AUDIT_ONLY='1',PANGULU_PARTITION_VERBOSE='0')
  with log.open('w') as f:p=subprocess.run([str(binary),str(matrix)],cwd=binary.parent.parent,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=a.timeout)
  if p.returncode:raise RuntimeError(f'prediction audit failed: {matrix}; see {log}')
  rr=list(csv.DictReader(audit.open()));items=[]
  for P in candidates:
   part=[r for r in rr if int(r['candidate_p'])==P];total=next(r for r in part if r['kernel']=='TOTAL');item={'matrix':matrix.stem,'matrix_path':str(matrix.resolve()),'matrix_sha256':sha(matrix),'candidate_p':P,'raw_kernel_sum_ms':float(total['predicted_ms'])}
   for k in KERNELS:item[k.lower()+'_predicted_ms']=float(next(r for r in part if r['kernel']==k)['predicted_ms'])
   for k in ('task_count','block_count','lu_nonzero_blocks'):item[k]=float(total[k])
   items.append(item)
  base=next(r for r in items if r['candidate_p']==bundle['reference_p'])
  def vector(r):return [math.log1p(r[k])-math.log1p(base[k]) for k in features]
  scores=model.predict(np.asarray([vector(r) for r in items]));
  for r,s in zip(items,scores):r['predicted_log_pipeline_ratio_vs_2048']=float(s);r['predicted_pipeline_ratio_vs_2048']=math.exp(float(s));all_rows.append(r)
  chosen=min(items,key=lambda r:r['predicted_log_pipeline_ratio_vs_2048']);selections.append({'matrix':matrix.stem,'matrix_path':str(matrix.resolve()),'matrix_sha256':sha(matrix),'selected_p':chosen['candidate_p'],'predicted_ratio_vs_2048':chosen['predicted_pipeline_ratio_vs_2048']});print(matrix.stem,'selected_P',chosen['candidate_p'],flush=True)
 fields=list(all_rows[0]);
 with (root/'candidate_predictions.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(all_rows)
 with (root/'frozen_selections.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(selections[0]));w.writeheader();w.writerows(selections)
 manifest={'schema':'external_nb_frozen_predictions_v1','created_at_utc':datetime.now(timezone.utc).isoformat(),'model':str(model_path),'model_sha256':sha(model_path),'matrices':len(selections),'candidate_rows':len(all_rows),'candidates':candidates,'predictions_sha256':sha(root/'candidate_predictions.csv'),'selections_sha256':sha(root/'frozen_selections.csv')};(root/'prediction_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
