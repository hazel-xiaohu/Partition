#!/usr/bin/env python3
"""Freeze the development-set relative pipeline selector before external tests."""
import argparse,csv,hashlib,json,math
from datetime import datetime,timezone
from pathlib import Path
import joblib,numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES=('getrf_predicted_ms','gessm_predicted_ms','tstrf_predicted_ms','ssssm_dense_predicted_ms','task_count','block_count','lu_nonzero_blocks')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def vec(r,b):return [math.log1p(float(r[k]))-math.log1p(float(b[k])) for k in FEATURES]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('dataset');ap.add_argument('--output',required=True);ap.add_argument('--alpha',type=float,default=.1);a=ap.parse_args();src=Path(a.dataset).resolve();out=Path(a.output).resolve();out.parent.mkdir(parents=True,exist_ok=True);rows=[r for r in csv.DictReader(src.open()) if r['has_measurement']=='1'];x=[];y=[]
 for matrix in sorted({r['matrix'] for r in rows}):
  rr=[r for r in rows if r['matrix']==matrix];base=next(r for r in rr if r['candidate_p']=='2048')
  for r in rr:x.append(vec(r,base));y.append(math.log(float(r['measured_pipeline_ms'])/float(base['measured_pipeline_ms'])))
 model=make_pipeline(StandardScaler(),Ridge(alpha=a.alpha));model.fit(np.asarray(x),np.asarray(y));joblib.dump({'model':model,'features':FEATURES,'reference_p':2048,'candidates':(2048,4096,6144,8192,10240),'alpha':a.alpha},out)
 meta={'schema':'frozen_relative_pipeline_selector_v1','created_at_utc':datetime.now(timezone.utc).isoformat(),'training_dataset':str(src),'training_dataset_sha256':sha(src),'training_matrices':len({r['matrix'] for r in rows}),'training_rows':len(rows),'features':FEATURES,'reference_p':2048,'candidates':[2048,4096,6144,8192,10240],'alpha':a.alpha,'model_sha256':sha(out)};(out.with_suffix('.json')).write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta,indent=2))
if __name__=='__main__':main()
