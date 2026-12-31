#!/usr/bin/env python3
import argparse,csv,os,re,subprocess,time
from datetime import datetime,timezone
from pathlib import Path

SHADOW=re.compile(r"partition backward joint shadow: checks=(\d+) cost_mismatches=(\d+) feature_mismatches=(\d+) action_mismatches=(\d+) ptr_mismatches=(\d+) elapsed=([0-9.]+) ms")
DECISION=re.compile(r"wall_clock partition_decision_total_ms=([0-9.]+)")
NUMERICAL=re.compile(r"the numerical time is ([0-9.]+) s")
RESIDUAL=re.compile(r"error is\s+([^\s]+)")
FIELDS=("matrix","datasets","matrix_path","returncode","timed_out","process_wall_s","checks","cost_mismatches","feature_mismatches","action_mismatches","ptr_mismatches","shadow_ms","decision_ms","numerical_s","residual","log","finished_at_utc")

def profiling(path,root):
 rows=[]
 for r in csv.DictReader(open(path)):
  if r["Name"]=="boneS10": continue
  hits=list(Path(root).glob(f"*/{r['Name']}/{r['Name']}.mtx"))
  if len(hits)!=1: raise RuntimeError(f"{r['Name']}: found {len(hits)} files")
  rows.append((r["Name"],"profiling",hits[0].resolve(),int(r["rows"])))
 return rows

def independent(path):
 rows=[]
 for r in csv.DictReader(open(path)):
  p=Path(r["matrix_path"]).resolve()
  if not p.is_file(): raise FileNotFoundError(p)
  size=0
  with p.open(errors="ignore") as f:
   for line in f:
    if not line.startswith("%"):
     try:size=int(line.split()[0])
     except Exception:pass
     break
  rows.append((r["matrix"],"independent",p,size))
 return rows

def save(path,rows):
 tmp=path.with_suffix(".tmp")
 with tmp.open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
 tmp.replace(path)

def main():
 a=argparse.ArgumentParser()
 a.add_argument("--profiling-csv",required=True);a.add_argument("--profiling-root",required=True)
 a.add_argument("--independent-csv",required=True);a.add_argument("--binary",required=True)
 a.add_argument("--output",required=True);a.add_argument("--timeout",type=float,default=1800)
 a.add_argument("--resume",action="store_true");x=a.parse_args()
 out=Path(x.output);out.mkdir(parents=True,exist_ok=True);runs=out/"runs.csv"
 old=list(csv.DictReader(open(runs))) if x.resume and runs.exists() else []
 done={r["matrix_path"] for r in old if r["returncode"]=="0" and r["cost_mismatches"]=="0" and r["feature_mismatches"]=="0" and r["action_mismatches"]=="0" and r["ptr_mismatches"]=="0"}
 merged={}
 for name,dataset,path,size in profiling(x.profiling_csv,x.profiling_root)+independent(x.independent_csv):
  key=str(path);entry=merged.setdefault(key,{"matrix":name,"datasets":set(),"path":path,"size":size})
  entry["datasets"].add(dataset)
 jobs=sorted(merged.values(),key=lambda z:(z["size"],z["matrix"]))
 print(f"unique_jobs={len(jobs)} prior_rows={len(old)} verified={len(done)}",flush=True)
 rows=old
 for idx,j in enumerate(jobs,1):
  key=str(j["path"])
  if key in done: continue
  datasets="+".join(sorted(j["datasets"]));log=out/"logs"/f"{j['matrix']}.log";log.parent.mkdir(parents=True,exist_ok=True)
  env=os.environ.copy();env.update(PANGULU_PARTITION_ALGORITHM="greedy_backward",PANGULU_PARTITION_MODEL_MODE="v4_1",PANGULU_PARTITION_JOINT_SHADOW="1",PANGULU_PARTITION_VERBOSE="0")
  print(f"[{idx}/{len(jobs)}] {j['matrix']} datasets={datasets}",flush=True)
  start=time.monotonic();timed=0
  try:
   z=subprocess.run([str(Path(x.binary).resolve()),key],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace",timeout=x.timeout)
   text,rc=z.stdout,z.returncode
  except subprocess.TimeoutExpired as e:
   text=e.stdout or "";text=text.decode(errors="replace") if isinstance(text,bytes) else text;rc=124;timed=1
  log.write_text(text);m=SHADOW.search(text);row={k:"" for k in FIELDS}
  row.update(matrix=j["matrix"],datasets=datasets,matrix_path=key,returncode=rc,timed_out=timed,process_wall_s=f"{time.monotonic()-start:.6f}",log=str(log),finished_at_utc=datetime.now(timezone.utc).isoformat())
  if m:
   for k,v in zip(("checks","cost_mismatches","feature_mismatches","action_mismatches","ptr_mismatches","shadow_ms"),m.groups()):row[k]=v
  for k,pat in (("decision_ms",DECISION),("numerical_s",NUMERICAL),("residual",RESIDUAL)):
   q=pat.search(text);row[k]=q.group(1) if q else ""
  rows.append(row);save(runs,rows)
  if rc==0 and m and all(row[k]=="0" for k in ("cost_mismatches","feature_mismatches","action_mismatches","ptr_mismatches")):done.add(key)
 print("complete",flush=True)

if __name__=="__main__":main()
