#!/usr/bin/env python3
"""Analyze repeated same-binary no-merge vs Greedy measurements."""
import argparse, csv, json, math, statistics
from pathlib import Path
import numpy as np

def load(p):
    with open(p, newline="") as f: return list(csv.DictReader(f))

def med(rows, key, scale=1.0):
    return statistics.median(float(r[key]) * scale for r in rows if r.get(key) not in (None, ""))

def geo(x): return math.exp(statistics.mean(math.log(v) for v in x))

def main():
    q=argparse.ArgumentParser();q.add_argument('--runs',required=True);q.add_argument('--rule-dataset',required=True)
    q.add_argument('--selection',required=True);q.add_argument('--output',required=True);q.add_argument('--threshold',type=float,default=.05)
    a=q.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    rows=load(a.runs);sel={r['matrix']:int(r['model_selected_p']) for r in load(a.selection)}
    rule=load(a.rule_dataset);by={(r['matrix'],int(r['candidate_p'])):r for r in rule}
    groups={}
    for r in rows:
        if r.get('returncode')=='0' and r.get('timed_out','0')=='0': groups.setdefault((r['matrix'],r['configuration']),[]).append(r)
    details=[]
    for m,p in sorted(sel.items()):
        n=groups.get((m,'no_merge'),[]);g=groups.get((m,'greedy'),[])
        if len(n)<3 or len(g)<3: continue
        five=[by[m,x] for x in (2048,4096,6144,8192,10240)]
        oracle=min(five,key=lambda r:float(r['measured_pipeline_ms']))
        nm=med(n,'pipeline_ms');gm=med(g,'pipeline_ms');nn=med(n,'numerical_s',1000);gn=med(g,'numerical_s',1000)
        pred_n=med(n,'predicted_ms');pred_g=med(g,'predicted_ms');benefit=1-pred_g/pred_n
        apply=benefit>=a.threshold;final=gm if apply else nm;om=float(oracle['measured_pipeline_ms'])
        details.append({'matrix':m,'p':p,'no_merge_pipeline_ms':nm,'greedy_pipeline_ms':gm,
          'no_merge_numerical_ms':nn,'greedy_numerical_ms':gn,'predicted_benefit_percent':100*benefit,
          'conditional_applied':int(apply),'conditional_pipeline_ms':final,'five_nb_oracle':oracle['candidate_p'],
          'five_nb_oracle_pipeline_ms':om,'greedy_change_pipeline_percent':100*(gm/nm-1),
          'greedy_change_numerical_percent':100*(gn/nn-1),'conditional_regret_percent':100*(final/om-1)})
    if not details: raise SystemExit('no complete 3-repeat pairs yet')
    pr=[r['greedy_pipeline_ms']/r['no_merge_pipeline_ms'] for r in details]
    nr=[r['greedy_numerical_ms']/r['no_merge_numerical_ms'] for r in details]
    cr=[r['conditional_pipeline_ms']/r['five_nb_oracle_pipeline_ms'] for r in details]
    summary={'complete_matrices':len(details),'threshold_percent':100*a.threshold,
      'greedy_pipeline':{'wins':sum(x<1 for x in pr),'losses':sum(x>1 for x in pr),'geomean_change_percent':100*(geo(pr)-1),'median_change_percent':statistics.median(100*(x-1) for x in pr)},
      'greedy_numerical':{'wins':sum(x<1 for x in nr),'losses':sum(x>1 for x in nr),'geomean_change_percent':100*(geo(nr)-1),'median_change_percent':statistics.median(100*(x-1) for x in nr)},
      'conditional':{'applied':sum(r['conditional_applied'] for r in details),'geomean_regret_percent':100*(geo(cr)-1),'median_regret_percent':statistics.median(100*(x-1) for x in cr),'p90_regret_percent':float(np.percentile([100*(x-1) for x in cr],90))}}
    with (out/'by_matrix_optimized.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(details[0]));w.writeheader();w.writerows(details)
    (out/'summary_optimized.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
