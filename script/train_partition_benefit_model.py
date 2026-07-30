#!/usr/bin/env python3
"""Train a direct candidate-benefit correction model from paired labels."""
import argparse,json
from pathlib import Path
import joblib,numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
FEATURES=['no_cut_ms','cut_ms','benefit_ms','benefit_ratio','required_ratio','no_cut_ood','cut_ood','getrf1_ms','getrf2_ms','gessm_ms','tstrf_ms','ssssm_ms','cut_launch_ms','cut_preprocess_ms','cut_symbolic_ms','cut_small_ms']
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',nargs='+',required=True);p.add_argument('--output',required=True);p.add_argument('--seed',type=int,default=20260729);a=p.parse_args();frames=[]
 for name in a.input:
  d=pd.read_csv(name);d['measurement_group']=Path(name).stem;frames.append(d)
 d=pd.concat(frames,ignore_index=True);d=d.replace([np.inf,-np.inf],np.nan).dropna(subset=FEATURES+['actual_benefit_ratio']);X=d[FEATURES].astype(float).to_numpy();y=d.actual_benefit_ratio.astype(float).to_numpy();groups=d.measurement_group
 if groups.nunique()<2:raise SystemExit('at least two matrix/run label files are required for grouped evaluation')
 tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=a.seed).split(X,y,groups));m=HistGradientBoostingRegressor(max_iter=250,max_leaf_nodes=15,min_samples_leaf=5,l2_regularization=1,random_state=a.seed).fit(X[tr],y[tr]);pred=m.predict(X[te]);threshold=d.required_ratio.astype(float).to_numpy();actual=y[te]>threshold[te];chosen=pred>threshold[te]
 report={'rows':len(d),'groups':int(groups.nunique()),'n_train':len(tr),'n_test':len(te),'benefit_MAE':float(mean_absolute_error(y[te],pred)),'decision_accuracy':float(np.mean(actual==chosen)),'false_cut_rate':float(np.mean(chosen&~actual)),'missed_cut_rate':float(np.mean(~chosen&actual))};out=Path(a.output);out.mkdir(parents=True,exist_ok=True);joblib.dump({'model':m,'features':FEATURES,'target':'actual_benefit_ratio','seed':a.seed},out/'partition_benefit_hgb.joblib');(out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
