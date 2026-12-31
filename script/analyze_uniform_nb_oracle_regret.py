#!/usr/bin/env python3
"""Compare online uniform-NB selection with the measured five-NB oracle."""
import argparse,csv,json,math,statistics
from pathlib import Path
NBS=(2048,4096,6144,8192,10240)
def med(rows,f,scale=1):
 v=[]
 for r in rows:
  if r.get('returncode') not in ('0','0.0'):continue
  try:v.append(float(r[f])*scale)
  except:pass
 return statistics.median(v) if v else None
def main():
 p=argparse.ArgumentParser();p.add_argument('runs_csv');p.add_argument('--output',required=True);a=p.parse_args();rows=list(csv.DictReader(open(a.runs_csv)));out=Path(a.output);out.mkdir(parents=True,exist_ok=True);result=[]
 for matrix in sorted({r['matrix'] for r in rows}):
  timings={}
  for nb in NBS:
   cfg='main_fixed_P' if nb==2048 else f'main_fixed_{nb}'
   rr=[r for r in rows if r['matrix']==matrix and r['configuration']==cfg]
   t=med(rr,'numerical_s',1000)
   if t is not None:timings[nb]=t
  ur=[r for r in rows if r['matrix']==matrix and r['configuration']=='partition_uniform_nb']
  predicted=[]
  for r in ur:
   try:predicted.append(int(float(r['selected_nb'])))
   except:pass
  pred_nb=int(statistics.median(predicted)) if predicted else None
  complete=len(timings)==len(NBS);oracle_nb=min(timings,key=timings.get) if timings else None;oracle=timings.get(oracle_nb);chosen=timings.get(pred_nb)
  regret=(chosen/oracle-1)*100 if complete and chosen is not None and oracle else None
  result.append({'matrix':matrix,'complete_five_nb':int(complete),'predicted_nb':pred_nb,'oracle_nb':oracle_nb,'oracle_numerical_ms':oracle,'predicted_nb_numerical_ms':chosen,'oracle_regret_percent':regret,**{f'nb_{nb}_numerical_ms':timings.get(nb) for nb in NBS}})
 fields=list(result[0]) if result else ['matrix'];
 with (out/'uniform_nb_oracle_regret.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(result)
 valid=[r for r in result if r['oracle_regret_percent'] is not None];summary={'schema':'uniform_nb_oracle_regret_v1','matrices':len(result),'complete_matrices':len(valid),'top1_accuracy':sum(r['predicted_nb']==r['oracle_nb'] for r in valid)/len(valid) if valid else None,'median_regret_percent':statistics.median(r['oracle_regret_percent'] for r in valid) if valid else None,'mean_regret_percent':statistics.mean(r['oracle_regret_percent'] for r in valid) if valid else None,'p95_regret_percent':None}
 if valid:
  z=sorted(r['oracle_regret_percent'] for r in valid);q=.95*(len(z)-1);lo=int(q);hi=min(lo+1,len(z)-1);summary['p95_regret_percent']=z[lo]+(z[hi]-z[lo])*(q-lo)
 (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
