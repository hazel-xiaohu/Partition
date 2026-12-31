#!/usr/bin/env python3
"""Matrix-grouped leave-one-out calibration for uniform-P scheme costs."""
import argparse,csv,json,math,statistics
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES=(
 "getrf_predicted_ms","gessm_predicted_ms","tstrf_predicted_ms","ssssm_dense_predicted_ms",
 "task_count","block_count","lu_nonzero_blocks","candidate_p",
)
TARGETS=("measured_numerical_ms","measured_preprocess_ms","measured_pipeline_ms")
RELATIVE_FEATURES=FEATURES[:-1]

def f(row,key):return float(row[key])
def vector(row):return [math.log1p(max(0,f(row,k))) for k in FEATURES]
def fit_predict(train,test,target,alpha):
    model=make_pipeline(StandardScaler(),Ridge(alpha=alpha))
    model.fit(np.asarray([vector(r) for r in train]),np.log1p(np.asarray([f(r,target) for r in train])))
    return np.maximum(0,np.expm1(model.predict(np.asarray([vector(r) for r in test]))))
def relative_vector(row,base):return [math.log1p(max(0,f(row,k)))-math.log1p(max(0,f(base,k))) for k in RELATIVE_FEATURES]
def relative_fit_predict(train,test,target,alpha):
    x=[];y=[]
    for matrix in sorted({r["matrix"] for r in train}):
        rr=[r for r in train if r["matrix"]==matrix];base=next(r for r in rr if int(r["candidate_p"])==2048)
        for r in rr:x.append(relative_vector(r,base));y.append(math.log(f(r,target)/f(base,target)))
    model=make_pipeline(StandardScaler(),Ridge(alpha=alpha));model.fit(np.asarray(x),np.asarray(y))
    base=next(r for r in test if int(r["candidate_p"])==2048);ratio=model.predict(np.asarray([relative_vector(r,base) for r in test]))
    return np.asarray([f(base,target)*math.exp(v) for v in ratio])
def metrics(rows,pred_key,target):
    ape=[abs(r[pred_key]-f(r,target))/max(f(r,target),1e-12)*100 for r in rows]
    return {"mape_percent":statistics.mean(ape),"mdape_percent":statistics.median(ape)}
def selection(rows,pred_key,target):
    result=[]
    for matrix in sorted({r["matrix"] for r in rows}):
        rr=[r for r in rows if r["matrix"]==matrix];chosen=min(rr,key=lambda r:r[pred_key]);oracle=min(rr,key=lambda r:f(r,target));regret=100*(f(chosen,target)/f(oracle,target)-1)
        result.append({"matrix":matrix,"selected_p":int(chosen["candidate_p"]),"oracle_p":int(oracle["candidate_p"]),"regret_percent":regret})
    return {"ranking_accuracy":sum(r["selected_p"]==r["oracle_p"] for r in result)/len(result),"mean_regret_percent":statistics.mean(r["regret_percent"] for r in result),"median_regret_percent":statistics.median(r["regret_percent"] for r in result),"max_regret_percent":max(r["regret_percent"] for r in result)},result
def main():
    ap=argparse.ArgumentParser();ap.add_argument("dataset");ap.add_argument("--output",required=True);ap.add_argument("--alpha",type=float,default=10.0);ap.add_argument("--relative-alpha",type=float,default=0.1);a=ap.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    all_rows=list(csv.DictReader(open(a.dataset)));rows=[r for r in all_rows if r.get("has_measurement")=="1"]
    matrices=sorted({r["matrix"] for r in rows});pred=[]
    for held in matrices:
        train=[r for r in rows if r["matrix"]!=held];test=[dict(r) for r in rows if r["matrix"]==held]
        for target in TARGETS:
            values=fit_predict(train,test,target,a.alpha)
            for r,v in zip(test,values):r["calibrated_"+target]=float(v)
            relative_values=relative_fit_predict(train,test,target,a.relative_alpha)
            for r,v in zip(test,relative_values):r["relative_calibrated_"+target]=float(v)
        pred.extend(test)
    for r in pred:r["raw_prediction_ms"]=f(r,"raw_kernel_sum_ms")
    summary={"schema":"uniform_p_scheme_calibration_lomo_v1","validation":"leave-one-matrix-out","alpha":a.alpha,"relative_alpha":a.relative_alpha,"features":list(FEATURES),"relative_features":list(RELATIVE_FEATURES),"relative_reference_p":2048,"matrices":len(matrices),"labeled_rows":len(rows),"candidate_p":sorted({int(r["candidate_p"]) for r in rows}),"unlabeled_candidate_p":sorted({int(r["candidate_p"]) for r in all_rows if r.get("has_measurement")!="1"})}
    reports={}
    base_num,base_num_rows=selection(pred,"raw_prediction_ms","measured_numerical_ms");base_pipe,base_pipe_rows=selection(pred,"raw_prediction_ms","measured_pipeline_ms")
    reports["raw_kernel_sum_numerical"]={**metrics(pred,"raw_prediction_ms","measured_numerical_ms"),**base_num}
    reports["raw_kernel_sum_pipeline"]={**metrics(pred,"raw_prediction_ms","measured_pipeline_ms"),**base_pipe}
    selections={"raw_numerical":base_num_rows,"raw_pipeline":base_pipe_rows}
    for target in TARGETS:
        key="calibrated_"+target;m,sel=selection(pred,key,target);reports[key]={**metrics(pred,key,target),**m};selections[key]=sel
        relative_key="relative_calibrated_"+target;m,sel=selection(pred,relative_key,target);reports[relative_key]={**metrics(pred,relative_key,target),**m};selections[relative_key]=sel
    summary["reports"]=reports
    fields=list(pred[0]);
    with (out/"lomo_predictions.csv").open("w",newline="") as fobj:w=csv.DictWriter(fobj,fieldnames=fields);w.writeheader();w.writerows(pred)
    for name,data in selections.items():
        with (out/(name+"_selection.csv")).open("w",newline="") as fobj:w=csv.DictWriter(fobj,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n");print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
