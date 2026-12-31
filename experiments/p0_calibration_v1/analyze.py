#!/usr/bin/env python3
"""Analyze isolated fixed-NB calibration and select the smallest near-oracle P0."""
import argparse,csv,json,math,statistics
from pathlib import Path
import numpy as np

NBS=(1024,2048,4096,8192)
def load(p):
 with open(p,newline='') as f:return list(csv.DictReader(f))
def geo(x):return math.exp(statistics.mean(math.log(v) for v in x))
def main():
 q=argparse.ArgumentParser();q.add_argument('--runs',required=True);q.add_argument('--manifest',required=True);q.add_argument('--output',required=True);q.add_argument('--median-regret-limit',type=float,default=5.0);q.add_argument('--p90-regret-limit',type=float,default=15.0);a=q.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 rows=load(a.runs);meta={r['name']:r for r in load(a.manifest)};good=[r for r in rows if r['returncode']=='0' and r['timed_out']=='0' and r.get('pipeline_ms')]
 g={}
 for r in good:g.setdefault((r['matrix'],int(r['nb'])),[]).append(r)
 matrices=sorted(meta)
 detail=[]
 for m in matrices:
  if any(len(g.get((m,b),[]))<3 for b in NBS):continue
  med={b:statistics.median(float(x['pipeline_ms']) for x in g[m,b]) for b in NBS};oracle=min(med,key=med.get)
  for b in NBS:
   rr=g[m,b];detail.append({'matrix':m,'group':meta[m]['group'],'kind':'','nb':b,'repeats':len(rr),'pipeline_median_ms':med[b],'pipeline_cv_percent':100*statistics.pstdev(float(x['pipeline_ms']) for x in rr)/statistics.mean(float(x['pipeline_ms']) for x in rr),'numerical_median_ms':1000*statistics.median(float(x['numerical_s']) for x in rr),'preprocess_median_ms':1000*statistics.median(float(x['preprocess_s']) for x in rr),'symbolic_median_ms':statistics.median(float(x['symbolic_ms']) for x in rr),'oracle_nb':oracle,'regret_percent':100*(med[b]/med[oracle]-1)})
 if len({r['matrix'] for r in detail})!=len(matrices):raise SystemExit('incomplete calibration runs')
 summaries=[]
 for b in NBS:
  z=[r for r in detail if r['nb']==b];reg=[r['regret_percent'] for r in z];rat=[r['pipeline_median_ms']/next(x['pipeline_median_ms'] for x in detail if x['matrix']==r['matrix'] and x['nb']==r['oracle_nb']) for r in z]
  summaries.append({'nb':b,'matrices':len(z),'oracle_wins':sum(r['oracle_nb']==b for r in z),'median_regret_percent':statistics.median(reg),'p90_regret_percent':float(np.percentile(reg,90)),'max_regret_percent':max(reg),'geomean_regret_percent':100*(geo(rat)-1),'passes':int(statistics.median(reg)<=a.median_regret_limit and np.percentile(reg,90)<=a.p90_regret_limit)})
 passing=[r['nb'] for r in summaries if r['passes']];p0=min(passing) if passing else None
 for name,data in [('by_matrix_nb.csv',detail),('summary_by_nb.csv',summaries)]:
  with (out/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 result={'schema':'isolated_p0_calibration_v1','selection_rule':'smallest NB with median regret <= 5% and P90 regret <= 15%','matrices':len(matrices),'candidate_nb':list(NBS),'selected_p0':p0,'summary':summaries,'note':'P0 is an end-to-end near-oracle granularity, not a kernel-throughput saturation point.'}
 (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
