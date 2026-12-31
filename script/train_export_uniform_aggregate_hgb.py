#!/usr/bin/env python3
"""Train/export an aggregate-safe Roofline-residual HGB for uniform-NB scoring.

Only fields reproducible from the lossless symbolic summary are used. Grouped
CV is by matrix_id; the final estimator is fitted on all rows. The C header has
a separate symbol namespace and does not replace the full task-level HGB.
"""
import argparse,csv,json,math,time
from pathlib import Path
import joblib,numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score

TARGETS=("GETRF","GESSM","TSTRF","SSSSM_dense")
FEATURES=[
 ("replay_main_dimension",0),("replay_block_rows",1),("replay_block_cols",2),
 ("replay_operation_count_v2",10),("replay_base_bytes_est",34),
 ("replay_aspect_ratio",58),("replay_min_dimension",59),("replay_max_dimension",60),
]
ROOFLINE={
 "GETRF":(1.4262729625939126,2.036198405691020e-8,1.254338363853750e-7),
 "GESSM":(0.2216071274722567,5.083443866321769e-9,4.976168898895326e-8),
 "TSTRF":(0.2558779062798220,5.077768745289075e-9,6.002931327009347e-8),
 "SSSSM_dense":(0.0239411823095565,5.607089053787713e-9,0.0),
}
KID={"GETRF":0,"GESSM":1,"TSTRF":2,"SSSSM_dense":3}

def args():
 p=argparse.ArgumentParser();p.add_argument('--training-root',default='/openbayes/home/Profiliing/artifacts/platforms/H100_SXM_80GB/model_ready_v3');p.add_argument('--hardware-id',default='H100_SXM_80GB');p.add_argument('--output',default='artifacts/uniform_nb_aggregate_model_v1');p.add_argument('--header',default='src/pangulu_partition_hgb_v3_aggregate_generated.h');p.add_argument('--folds',type=int,default=5);p.add_argument('--seed',type=int,default=20260731);return p.parse_args()
def load(path,target,hardware_id):
 rows=list(csv.DictReader(path.open())); found={r.get("hardware_id","UNSPECIFIED") for r in rows}
 if found!={hardware_id}:raise RuntimeError(f"{path}: expected hardware_id={hardware_id}, got {sorted(found)}")
 X=[];y=[];g=[]
 for r in rows:
  try:
   xx=[float(r[n]) for n,_ in FEATURES]; yy=float(r['label_time_ms'])
   if yy<=0 or not all(math.isfinite(v) for v in xx+[yy]):continue
  except (KeyError,ValueError):continue
  X.append(xx);y.append(yy);g.append(r.get('matrix_id') or r.get('matrix_path') or 'unknown')
 return np.asarray(X),np.asarray(y),np.asarray(g)
def baseline(target,X):
 c,op,by=ROOFLINE[target];return np.maximum(1e-9,c+op*X[:,3]+by*X[:,4])
def model(seed):return HistGradientBoostingRegressor(loss='squared_error',learning_rate=.05,max_iter=160,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=.1,random_state=seed)
def metrics(y,p):
 ape=np.abs(p-y)/np.maximum(np.abs(y),1e-12)*100
 return {'mape_percent':float(np.mean(ape)),'mdape_percent':float(np.median(ape)),'p95_ape_percent':float(np.percentile(ape,95)),'r2':float(r2_score(y,p))}
def export(models,path,hardware_id):
 lines=['#ifndef PANGULU_PARTITION_HGB_V3_AGGREGATE_GENERATED_H','#define PANGULU_PARTITION_HGB_V3_AGGREGATE_GENERATED_H','#define PANGULU_PARTITION_AGGREGATE_HGB_AVAILABLE 1',f'#define PANGULU_PARTITION_MODEL_HARDWARE_ID "{hardware_id}"','typedef struct {double value,threshold;int feature,left,right;unsigned char missing_left,leaf;} pangulu_partition_aggregate_hgb_node;']
 meta={}
 fmap=[i for _,i in FEATURES]
 for target,m in models.items():
  kid=KID[target];nodes=[];offs=[0]
  for iteration in m._predictors:
   tree=iteration[0].nodes;base=len(nodes)
   for node in tree:
    local=int(node['feature_idx']);nodes.append((float(node['value']),float(node['num_threshold']),fmap[local] if not node['is_leaf'] else 0,base+int(node['left']),base+int(node['right']),int(node['missing_go_to_left']),int(node['is_leaf'])))
   offs.append(len(nodes))
  lines.append(f'static const pangulu_partition_aggregate_hgb_node pangulu_aggregate_hgb_nodes_{kid}[]={{')
  lines += [f'{{{v:.17g},{t:.17g},{f},{l},{r},{ml},{leaf}}},' for v,t,f,l,r,ml,leaf in nodes];lines.append('};')
  lines.append(f'static const int pangulu_aggregate_hgb_offsets_{kid}[]={{'+','.join(map(str,offs))+'};')
  mask=sum(1<<x for x in fmap);meta[kid]=(len(offs)-1,float(m._baseline_prediction[0,0]),mask)
 masks=[meta.get(i,(0,0,0))[2] for i in range(5)]
 lines.append('static const uint64_t pangulu_partition_aggregate_hgb_required_mask[5]={'+','.join(f'UINT64_C({x})' for x in masks)+'};')
 lines += ['static inline int pangulu_partition_aggregate_hgb_ready(int k,uint64_t mask){return k>=0&&k<5&&pangulu_partition_aggregate_hgb_required_mask[k]&&(mask&pangulu_partition_aggregate_hgb_required_mask[k])==pangulu_partition_aggregate_hgb_required_mask[k];}','static inline double pangulu_partition_aggregate_hgb_predict(int k,const double*x){const pangulu_partition_aggregate_hgb_node*n=0;const int*o=0;int trees=0;double y=0;switch(k){']
 for kid,(trees,b,_) in sorted(meta.items()):lines.append(f'case {kid}:n=pangulu_aggregate_hgb_nodes_{kid};o=pangulu_aggregate_hgb_offsets_{kid};trees={trees};y={b:.17g};break;')
 lines += ['default:return 0;}for(int t=0;t<trees;t++){int i=o[t];while(!n[i].leaf){double v=x[n[i].feature];int left=isnan(v)?n[i].missing_left:(v<=n[i].threshold);i=left?n[i].left:n[i].right;}y+=n[i].value;}return y;}','#endif','']
 path.write_text('\n'.join(lines))
def main():
 a=args();root=Path(a.training_root);out=Path(a.output);out.mkdir(parents=True,exist_ok=True);models={};report={'schema':'uniform_nb_aggregate_residual_v1','hardware_id':a.hardware_id,'training_root':str(root.resolve()),'features':[n for n,_ in FEATURES],'folds':a.folds,'targets':{}};started=time.monotonic()
 for target in TARGETS:
  X,y,g=load(root/f'{target}.model_ready_v3.csv',target,a.hardware_id);b=baseline(target,X);z=np.log1p(y)-np.log1p(b);pred=np.empty_like(y);folds=[]
  splitter=GroupKFold(n_splits=min(a.folds,len(set(g))))
  for fold,(tr,te) in enumerate(splitter.split(X,y,g),1):
   m=model(a.seed+fold);m.fit(X[tr],z[tr]);pp=np.expm1(np.log1p(b[te])+m.predict(X[te]));pred[te]=np.maximum(pp,0);folds.append({'fold':fold,'test_rows':len(te),**metrics(y[te],pred[te])})
  final=model(a.seed);final.fit(X,z);models[target]=final;joblib.dump({'schema':'uniform_nb_aggregate_residual_v1','features':[n for n,_ in FEATURES],'residual_model':final,'roofline':ROOFLINE[target],'hardware_id':a.hardware_id},out/f'{target}.joblib')
  report['targets'][target]={'rows':len(y),'groups':len(set(g)),'cv':metrics(y,pred),'folds':folds}
  print(target,report['targets'][target]['cv'],flush=True)
 export(models,Path(a.header),a.hardware_id);report['wall_seconds']=time.monotonic()-started;(out/'validation.json').write_text(json.dumps(report,indent=2)+'\n');print('wrote',a.header,out)
if __name__=='__main__':main()
