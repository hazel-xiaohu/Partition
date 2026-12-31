#!/usr/bin/env python3
"""Train frozen direct-log XGBoost A+B+C+D deploy models and export C header for Partition.

Model target: log1p(label_time_ms) = f_XGB(x).  Runtime prediction in C is
max(0, expm1(f_XGB(x))).
"""
from __future__ import annotations
import argparse, csv, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

TARGETS=("GETRF","GESSM","TSTRF","SSSSM_dense")
KERNEL_ID={k:i for i,k in enumerate(TARGETS)}
SEED=20260811
PARAMS=dict(
    objective="reg:squarederror",
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    min_child_weight=20,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.0,
    reg_lambda=1.0,
    gamma=0.0,
    tree_method="hist",
    max_bin=256,
    n_jobs=8,
)
FEATURES={
    "GETRF":[
        "replay_main_dimension","replay_nnz_input_0","replay_operation_count_v2",
        "replay_input_0_col_nnz_max","replay_input_0_col_nnz_mean","replay_input_0_col_nnz_std_derived"],
    "GESSM":[
        "replay_main_dimension","replay_nnz_input_0","replay_nnz_input_1","replay_operation_count_v2",
        "replay_input_0_col_nnz_max","replay_input_1_col_nnz_max",
        "replay_input_0_col_nnz_mean","replay_input_1_col_nnz_mean",
        "replay_input_0_col_nnz_std_derived","replay_input_1_col_nnz_std_derived"],
    "TSTRF":[
        "replay_main_dimension","replay_nnz_input_0","replay_nnz_input_1","replay_operation_count_v2",
        "replay_input_0_row_nnz_max","replay_input_1_row_nnz_max",
        "replay_input_0_row_nnz_mean","replay_input_1_row_nnz_mean",
        "replay_input_0_row_nnz_std_derived","replay_input_1_row_nnz_std_derived"],
    "SSSSM_dense":[
        "replay_main_dimension","replay_nnz_input_0","replay_nnz_input_1","replay_nnz_input_2","replay_operation_count_v2",
        "replay_input_0_col_nnz_max","replay_input_1_col_nnz_max","replay_input_2_col_nnz_max",
        "replay_input_0_col_nnz_mean","replay_input_1_col_nnz_mean","replay_input_2_col_nnz_mean",
        "replay_input_0_col_nnz_std_derived","replay_input_1_col_nnz_std_derived","replay_input_2_col_nnz_std_derived"],
}
DERIVED={
    "GETRF":{"replay_input_0_col_nnz_std_derived":("replay_input_0_col_nnz_mean","replay_input_0_col_nnz_cv")},
    "GESSM":{
        "replay_input_0_col_nnz_std_derived":("replay_input_0_col_nnz_mean","replay_input_0_col_nnz_cv"),
        "replay_input_1_col_nnz_std_derived":("replay_input_1_col_nnz_mean","replay_input_1_col_nnz_cv")},
    "TSTRF":{
        "replay_input_0_row_nnz_std_derived":("replay_input_0_row_nnz_mean","replay_input_0_row_nnz_cv"),
        "replay_input_1_row_nnz_std_derived":("replay_input_1_row_nnz_mean","replay_input_1_row_nnz_cv")},
    "SSSSM_dense":{
        "replay_input_0_col_nnz_std_derived":("replay_input_0_col_nnz_mean","replay_input_0_col_nnz_cv"),
        "replay_input_1_col_nnz_std_derived":("replay_input_1_col_nnz_mean","replay_input_1_col_nnz_cv"),
        "replay_input_2_col_nnz_std_derived":("replay_input_2_col_nnz_mean","replay_input_2_col_nnz_cv")},
}

def values(df, cols):
    x=df[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy(float)
    return np.log1p(np.maximum(x,0.0))

def metric(y,p):
    y=np.asarray(y,float); p=np.maximum(np.asarray(p,float),0.0)
    ape=np.abs(p-y)/np.maximum(np.abs(y),1e-6)*100.0
    ss_res=float(np.sum((y-p)**2)); ss_tot=float(np.sum((y-y.mean())**2))
    yl=np.log1p(y); pl=np.log1p(p)
    ss_res_l=float(np.sum((yl-pl)**2)); ss_tot_l=float(np.sum((yl-yl.mean())**2))
    return dict(n=int(len(y)),MAPE=float(ape.mean()),MdAPE=float(np.median(ape)),P95_APE=float(np.percentile(ape,95)),R2_raw=float(1-ss_res/ss_tot) if ss_tot>0 else 0.0,R2_log=float(1-ss_res_l/ss_tot_l) if ss_tot_l>0 else 0.0)

def export_header(models, output: Path, manifest: dict):
    hardware_id = str(manifest.get("hardware_id", "H100_SXM_80GB"))
    lines=[
        "#ifndef PANGULU_PARTITION_XGBOOST_V4_2_DIRECT_LOG_ABCD_GENERATED_H",
        "#define PANGULU_PARTITION_XGBOOST_V4_2_DIRECT_LOG_ABCD_GENERATED_H",
        "/* Auto-generated: direct log-XGBoost, target log1p(kernel_time_ms), feature set A+B+C+D. */",
        f'#define PANGULU_PARTITION_XGBOOST_V4_2_DIRECT_LOG_ABCD_HARDWARE_ID "{hardware_id}"',
        '#define PANGULU_PARTITION_XGBOOST_V4_2_DIRECT_LOG_HARDWARE_ID PANGULU_PARTITION_XGBOOST_V4_2_DIRECT_LOG_ABCD_HARDWARE_ID',
        "typedef struct { double value, threshold; int feature, left, right; unsigned char missing_left, leaf; } pangulu_partition_xgb_v4_2_node;",
    ]
    meta={}
    for target,model in models.items():
        raw=json.loads(model.get_booster().save_raw(raw_format="json"))
        config=json.loads(model.get_booster().save_config())
        base_raw=config["learner"]["learner_model_param"]["base_score"]
        if isinstance(base_raw, str) and base_raw.startswith("[") and base_raw.endswith("]"):
            base_raw=base_raw[1:-1]
        base_score=float(base_raw)
        trees=raw["learner"]["gradient_booster"]["model"]["trees"]
        nodes=[]; roots=[]
        for tree in trees:
            base=len(nodes); roots.append(base)
            for idx,left in enumerate(tree["left_children"]):
                right=int(tree["right_children"][idx]); leaf=int(left)<0
                nodes.append((
                    float(tree["split_conditions"][idx]) if leaf else 0.0,
                    0.0 if leaf else float(tree["split_conditions"][idx]),
                    -1 if leaf else int(tree["split_indices"][idx]),
                    -1 if leaf else base+int(left),
                    -1 if leaf else base+right,
                    0 if leaf else int(tree["default_left"][idx]),
                    int(leaf)))
        kid=KERNEL_ID[target]
        lines.append(f"static const pangulu_partition_xgb_v4_2_node pangulu_xgb_v4_2_nodes_{kid}[]={{")
        lines.extend(f"{{{v:.17g},{thr:.17g},{feat},{l},{r},{ml},{leaf}}}," for v,thr,feat,l,r,ml,leaf in nodes)
        lines.append("};")
        lines.append(f"static const int pangulu_xgb_v4_2_roots_{kid}[]={{"+",".join(map(str,roots))+"};")
        meta[kid]=(len(roots),base_score,len(FEATURES[target]))
    lines.append("static inline double pangulu_partition_xgb_v4_2_direct_log_raw(int k,const double*x){")
    lines.append(" const pangulu_partition_xgb_v4_2_node*n=0;const int*r=0;int trees=0;double y=0;")
    lines.append(" switch(k){")
    for kid,(trees,base,nf) in sorted(meta.items()):
        lines.append(f" case {kid}:n=pangulu_xgb_v4_2_nodes_{kid};r=pangulu_xgb_v4_2_roots_{kid};trees={trees};y={base:.17g};break;")
    lines.append(" default:return -1.0;}")
    lines.append(" for(int t=0;t<trees;t++){int i=r[t];while(!n[i].leaf){double v=x[n[i].feature];int go_left=isnan(v)?n[i].missing_left:((float)v<(float)n[i].threshold);i=go_left?n[i].left:n[i].right;}y+=n[i].value;}return y;}")
    lines.append("static const int pangulu_partition_xgb_v4_2_feature_count[4]={"+",".join(str(meta[i][2]) for i in range(4))+"};")
    lines.append("#endif")
    lines.append("")
    output.write_text("\n".join(lines))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input-dir',required=True)
    ap.add_argument('--output-dir',required=True)
    ap.add_argument('--header',required=True)
    args=ap.parse_args()
    src=Path(args.input_dir); out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    models={}; report={'schema':'direct_log_xgboost_v4.2_ABCD_deploy_v1','hardware_id':'H100_SXM_80GB','target':'log1p(label_time_ms)','prediction':'expm1(raw_prediction)','xgboost_params':PARAMS,'features':FEATURES,'input_dir':str(src.resolve()),'targets':{},'started_at_unix':time.time()}
    for ti,target in enumerate(TARGETS):
        req=set(['task_id','matrix_id','label_time_ms','hardware_id']+FEATURES[target])
        for mean,cv in DERIVED[target].values(): req.add(mean); req.add(cv)
        d=pd.read_csv(src/f'{target}.model_ready_v4.csv', usecols=lambda c:c in req, low_memory=False)
        for new,(mean,cv) in DERIVED[target].items():
            d[new]=pd.to_numeric(d[mean],errors='coerce').fillna(0)*pd.to_numeric(d[cv],errors='coerce').fillna(0)
        y=pd.to_numeric(d.label_time_ms,errors='coerce').to_numpy(float)
        ok=np.isfinite(y)&(y>0)
        d=d.loc[ok].reset_index(drop=True); y=y[ok]
        if 'hardware_id' in d and set(d.hardware_id.astype(str))!={'H100_SXM_80GB'}:
            raise RuntimeError(f'{target}: hardware mismatch {set(d.hardware_id.astype(str))}')
        X=values(d,FEATURES[target])
        model=XGBRegressor(**PARAMS, random_state=SEED+ti*1000)
        model.fit(X,np.log1p(y),verbose=False)
        pred=np.maximum(np.expm1(model.predict(X)),0)
        model.save_model(out/f'{target}.direct_log_xgboost_ABCD.json')
        models[target]=model
        report['targets'][target]={'rows':int(len(y)),'matrices':int(d.matrix_id.astype(str).nunique()),'train_on_all_profile_rows_metrics_for_sanity_only':metric(y,pred),'model_json':str((out/f'{target}.direct_log_xgboost_ABCD.json').resolve())}
        print(target, report['targets'][target]['train_on_all_profile_rows_metrics_for_sanity_only'], flush=True)
    export_header(models,Path(args.header),report)
    report['header']=str(Path(args.header).resolve())
    report['wall_seconds']=time.time()-report['started_at_unix']
    (out/'deploy_manifest.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print('wrote',args.header,out)
if __name__=='__main__': main()
