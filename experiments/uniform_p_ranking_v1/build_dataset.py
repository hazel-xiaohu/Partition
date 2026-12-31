#!/usr/bin/env python3
"""Generate CPU-only uniform-P summaries and join fixed-NB measurements."""
import argparse,csv,hashlib,json,os,statistics,subprocess
from pathlib import Path

KERNELS=("GETRF","GESSM","TSTRF","SSSSM_dense")

def number(row,key,scale=1.0):
    try:return float(row[key])*scale
    except (KeyError,TypeError,ValueError):return None

def median_measurements(rows,matrix,nb):
    selected=[r for r in rows if r["matrix"]==matrix and r["nb"]==str(nb) and r.get("returncode")=="0" and r.get("timed_out")=="0"]
    result={}
    for source,target,scale in (("numerical_s","measured_numerical_ms",1000),("preprocess_s","measured_preprocess_ms",1000),("pipeline_ms","measured_pipeline_ms",1)):
        values=[v for r in selected if (v:=number(r,source,scale)) is not None]
        if not values:raise RuntimeError(f"missing {source}: matrix={matrix} P={nb}")
        result[target]=statistics.median(values)
    return result

def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--runs",default="artifacts/fixed_nb_oracle_v1/runs.csv")
    ap.add_argument("--exe",default="test/PanguLU_output_matrices")
    ap.add_argument("--output",default="artifacts/uniform_p_ranking_v1")
    ap.add_argument("--timeout",type=int,default=1800)
    ap.add_argument("--candidates",default="2048,4096")
    ap.add_argument("--allow-unlabeled",action="store_true")
    args=ap.parse_args();nbs=tuple(int(x) for x in args.candidates.split(","));root=Path(__file__).resolve().parents[2]
    runs_path=(root/args.runs).resolve();exe=(root/args.exe).resolve();out=(root/args.output).resolve();out.mkdir(parents=True,exist_ok=True);(out/"summaries").mkdir(exist_ok=True);(out/"logs").mkdir(exist_ok=True)
    rows=list(csv.DictReader(runs_path.open()));matrices=sorted({r["matrix"] for r in rows})
    candidates=[]
    for matrix in matrices:
        source=next(r for r in rows if r["matrix"]==matrix)["matrix_path"];matrix_path=Path(source)
        if not matrix_path.is_absolute():matrix_path=(root/matrix_path).resolve()
        if not matrix_path.is_file():raise RuntimeError(f"matrix file not found: {matrix_path}")
        audit=out/"summaries"/f"{matrix}.csv";log=out/"logs"/f"{matrix}.log"
        env=os.environ.copy();env.update(PANGULU_PARTITION_ALGORITHM="uniform_nb",PANGULU_PARTITION_UNIFORM_MAX_NB=str(max(nbs)),PANGULU_PARTITION_UNIFORM_AUDIT=str(audit),PANGULU_PARTITION_UNIFORM_AUDIT_ONLY="1",PANGULU_PARTITION_VERBOSE="0")
        with log.open("w") as f:proc=subprocess.run([str(exe),str(matrix_path)],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=args.timeout)
        if proc.returncode:raise RuntimeError(f"audit failed: {matrix}; see {log}")
        audit_rows=list(csv.DictReader(audit.open()));digest=sha256(matrix_path)
        for nb in nbs:
            rr=[r for r in audit_rows if int(r["candidate_p"])==nb];total=next((r for r in rr if r["kernel"]=="TOTAL"),None)
            if total is None:raise RuntimeError(f"missing TOTAL: matrix={matrix} P={nb}")
            item={"matrix":matrix,"matrix_path":str(matrix_path),"matrix_sha256":digest,"candidate_p":nb,"raw_kernel_sum_ms":float(total["predicted_ms"])}
            for k in KERNELS:
                kr=next((r for r in rr if r["kernel"]==k),None)
                if kr is None:raise RuntimeError(f"missing {k}: matrix={matrix} P={nb}")
                prefix=k.lower();item[f"{prefix}_tasks"]=float(kr["tasks"]);item[f"{prefix}_operations"]=float(kr["operations"]);item[f"{prefix}_bytes"]=float(kr["bytes"]);item[f"{prefix}_predicted_ms"]=float(kr["predicted_ms"])
            for key in ("block_count","task_count","launch_count","lu_nonzero_blocks","l_nonzero_blocks","u_nonzero_blocks","levels","avg_tasks_per_level","max_tasks_per_level","effective_parallelism","aggregation"):item[key]=total[key]
            block_count=float(item["block_count"]);lu=float(item["lu_nonzero_blocks"]);item["block_occupancy"]=lu/(block_count*block_count) if block_count else 0;item["avg_nonzero_blocks_per_row"]=lu/block_count if block_count else 0
            try:item.update(median_measurements(rows,matrix,nb));item["has_measurement"]=1
            except RuntimeError:
                if not args.allow_unlabeled:raise
                item.update(measured_numerical_ms="",measured_preprocess_ms="",measured_pipeline_ms="",has_measurement=0)
            candidates.append(item)
    fields=list(candidates[0]);
    with (out/"candidate_dataset.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(candidates)
    ranking=[]
    for matrix in matrices:
        rr={int(r["candidate_p"]):r for r in candidates if r["matrix"]==matrix};labeled=[p for p in nbs if rr[p]["has_measurement"]]
        pred=min(labeled,key=lambda p:rr[p]["raw_kernel_sum_ms"]);num=min(labeled,key=lambda p:rr[p]["measured_numerical_ms"]);pipe=min(labeled,key=lambda p:rr[p]["measured_pipeline_ms"])
        row={"matrix":matrix,"evaluated_candidates":";".join(map(str,labeled)),"predicted_p":pred,"numerical_oracle_p":num,"pipeline_oracle_p":pipe,"numerical_regret_percent":100*(rr[pred]["measured_numerical_ms"]/rr[num]["measured_numerical_ms"]-1),"pipeline_regret_percent":100*(rr[pred]["measured_pipeline_ms"]/rr[pipe]["measured_pipeline_ms"]-1)}
        for p in nbs:row[f"predicted_{p}_ms"]=rr[p]["raw_kernel_sum_ms"]
        ranking.append(row)
    with (out/"ranking_by_matrix.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(ranking[0]));w.writeheader();w.writerows(ranking)
    summary={"schema":"uniform_p_ranking_v1","matrices":len(matrices),"candidate_rows":len(candidates),"labeled_rows":sum(r["has_measurement"] for r in candidates),"candidate_p":list(nbs),"prediction":"serial sum of task-level kernel predictions","numerical_ranking_accuracy":sum(r["predicted_p"]==r["numerical_oracle_p"] for r in ranking)/len(ranking),"pipeline_ranking_accuracy":sum(r["predicted_p"]==r["pipeline_oracle_p"] for r in ranking)/len(ranking),"mean_numerical_regret_percent":statistics.mean(r["numerical_regret_percent"] for r in ranking),"median_numerical_regret_percent":statistics.median(r["numerical_regret_percent"] for r in ranking),"max_numerical_regret_percent":max(r["numerical_regret_percent"] for r in ranking),"mean_pipeline_regret_percent":statistics.mean(r["pipeline_regret_percent"] for r in ranking),"median_pipeline_regret_percent":statistics.median(r["pipeline_regret_percent"] for r in ranking),"max_pipeline_regret_percent":max(r["pipeline_regret_percent"] for r in ranking)}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n");print(json.dumps(summary,indent=2))

if __name__=="__main__":main()
