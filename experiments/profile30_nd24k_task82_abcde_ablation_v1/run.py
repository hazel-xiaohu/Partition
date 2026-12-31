#!/usr/bin/env python3
"""Profile30 cumulative A--E ablation with an independent 80:20 task split per kernel."""
import importlib.util, json, time
from pathlib import Path
import numpy as np
import pandas as pd

SOURCE=Path('/output/Profiliing/artifacts/platforms/H100_SXM_80GB/profile30_add_nd24k_v1/model_ready_v4_1_profile30')
OUTPUT=Path('/output/Profiliing/artifacts/platforms/H100_SXM_80GB/profile30_add_nd24k_v1/plain_task82_abcde_ablation_v1')
CONTRACT=Path('/output/Partition/script/train_export_direct_log_xgboost_abcd.py')
STAGES=('A','A+B','A+B+C','A+B+C+D','A+B+C+D+E')

def contract():
 s=importlib.util.spec_from_file_location('contract',CONTRACT);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def groups(target):
 axis='row' if target=='TSTRF' else 'col'; inputs={'GETRF':1,'GESSM':2,'TSTRF':2,'SSSSM_dense':3}[target]
 return {
  'A':['replay_main_dimension']+[f'replay_nnz_input_{i}' for i in range(inputs)],
  'B':['replay_operation_count_v2'],
  'C':[f'replay_input_{i}_{axis}_nnz_max' for i in range(inputs)],
  'D':[f'replay_input_{i}_{axis}_nnz_mean' for i in range(inputs)]+[f'replay_input_{i}_{axis}_nnz_std_derived' for i in range(inputs)],
  'E':[f'replay_input_{i}_{axis}_empty_fraction' for i in range(inputs)]}

def load(target,c):
 g=groups(target); features=[x for k in 'ABCDE' for x in g[k]]
 req={'task_id','matrix_id','block_size','label_time_ms','hardware_id',*features}
 for mean,cv in c.DERIVED[target].values(): req.update((mean,cv))
 d=pd.read_csv(SOURCE/f'{target}.model_ready_v4.csv',usecols=lambda x:x in req,low_memory=False)
 for new,(mean,cv) in c.DERIVED[target].items():
  d[new]=pd.to_numeric(d[mean],errors='coerce').fillna(0)*pd.to_numeric(d[cv],errors='coerce').fillna(0)
 y=pd.to_numeric(d.label_time_ms,errors='coerce').to_numpy(float); valid=np.isfinite(y)&(y>0)
 d=d.loc[valid].reset_index(drop=True); y=y[valid]
 if set(d.hardware_id.astype(str))!={'H100_SXM_80GB'}: raise RuntimeError('hardware mismatch')
 return d,y,g

def main():
 OUTPUT.mkdir(parents=True,exist_ok=True)
 if any(OUTPUT.iterdir()): raise SystemExit(f'output must be empty: {OUTPUT}')
 c=contract(); metrics=[]; predictions=[]; splits=[]; timing=[]; started=time.time()
 params=dict(c.PARAMS); params['n_jobs']=1
 for ti,target in enumerate(c.TARGETS):
  d,y,g=load(target,c); seed=c.SEED+ti*1000; order=np.random.default_rng(seed).permutation(len(y))
  n_test=int(np.ceil(0.2*len(y))); test_idx=order[:n_test]; train_idx=order[n_test:]
  train=np.zeros(len(y),bool);test=np.zeros(len(y),bool);train[train_idx]=True;test[test_idx]=True
  split=pd.DataFrame({'target':target,'row_index':np.arange(len(y)),'split':np.where(test,'test','train')})
  split['task_id']=d.task_id.astype(str); splits.append(split)
  cumulative=[]
  for si,stage in enumerate(STAGES):
   cumulative+=g[chr(ord('A')+si)]; x=c.values(d,cumulative)
   model=c.XGBRegressor(**params,random_state=seed)
   t=time.time();model.fit(x[train],np.log1p(y[train]),verbose=False);fit=time.time()-t
   t=time.time();pred=np.maximum(np.expm1(model.predict(x[test])),0);ptime=time.time()-t
   row={'target':target,'stage':stage,'features':len(cumulative),'n_total':len(y),'n_train':int(train.sum()),'n_test':int(test.sum()),**c.metric(y[test],pred),'fit_seconds':fit,'predict_seconds':ptime}
   metrics.append(row);timing.append({'target':target,'stage':stage,'fit_seconds':fit,'predict_seconds':ptime})
   predictions.append(pd.DataFrame({'target':target,'stage':stage,'task_id':d.loc[test,'task_id'].astype(str).to_numpy(),'matrix_id':d.loc[test,'matrix_id'].astype(str).to_numpy(),'actual_ms':y[test],'predicted_ms':pred}))
   print(row,flush=True)
 pd.DataFrame(metrics).to_csv(OUTPUT/'task82_ablation_metrics.csv',index=False)
 pd.concat(predictions,ignore_index=True).to_csv(OUTPUT/'task82_ablation_predictions.csv.gz',index=False,compression='gzip')
 pd.concat(splits,ignore_index=True).to_csv(OUTPUT/'task82_split.csv.gz',index=False,compression='gzip')
 pd.DataFrame(timing).to_csv(OUTPUT/'timing.csv',index=False)
 manifest={'schema':'profile30_nd24k_plain_task82_cumulative_ABCDE_ablation_v1','input_dir':str(SOURCE),'split_unit':'task row independently per target','train_fraction':0.8,'test_fraction':0.2,'test_size_rule':'ceil(0.2*n)','seed_rule':f'{c.SEED} + target_index*1000; identical split/model seed across stages','target':'log1p(label_time_ms)','feature_transform':'log1p(max(feature,0))','xgboost_params':params,'stages':STAGES,'feature_groups':{t:groups(t) for t in c.TARGETS},'wall_seconds':time.time()-started}
 (OUTPUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__': main()
