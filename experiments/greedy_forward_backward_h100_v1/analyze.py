#!/usr/bin/env python3
"""Summarize forward/backward predicted, numerical, pipeline and decision time."""
import argparse, csv, statistics
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument("--runs",required=True);p.add_argument("--output",required=True);a=p.parse_args()
    with open(a.runs,newline="") as f: rows=list(csv.DictReader(f))
    groups={}
    for r in rows:
        if r["returncode"]=="0": groups.setdefault((r["matrix"],r["configuration"]),[]).append(r)
    metrics=(("predicted_ms",1.0),("numerical_s",1000.0),("pipeline_ms",1.0),("decision_ms",1.0))
    summary=[]
    for key,items in sorted(groups.items()):
        row={"matrix":key[0],"configuration":key[1],"completed":len(items)}
        for field,scale in metrics:
            values=[float(x[field])*scale for x in items if x.get(field)]
            row[field.replace("_s","_ms")]=statistics.median(values) if values else ""
        for field in ("selected_blocks","build_ms","search_ms"):
            values=[float(x[field]) for x in items if x.get(field)]
            row[field]=statistics.median(values) if values else ""
        summary.append(row)
    fields=("matrix","configuration","completed","selected_blocks","predicted_ms","numerical_ms","pipeline_ms","decision_ms","build_ms","search_ms")
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(summary)
    lookup={(r["matrix"],r["configuration"]):r for r in summary};comparison=[]
    for matrix in sorted({r["matrix"] for r in summary}):
        f=lookup.get((matrix,"forward"));b=lookup.get((matrix,"backward"))
        if not f or not b: continue
        row={"matrix":matrix}
        for field in ("predicted_ms","numerical_ms","pipeline_ms","decision_ms"):
            fv,bv=f[field],b[field];row["forward_"+field]=fv;row["backward_"+field]=bv
            row["backward_change_"+field+"_percent"]=(float(bv)/float(fv)-1)*100 if fv not in ("",0) and bv!="" else ""
        comparison.append(row)
    if comparison:
        fields=list(comparison[0]);
        with (out/"comparison.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(comparison)
    print(f"valid configurations={len(summary)} paired matrices={len(comparison)}")

if __name__=="__main__":main()
