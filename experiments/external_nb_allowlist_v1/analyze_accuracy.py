#!/usr/bin/env python3
"""Join immutable external predictions with fixed-NB measurements."""
import argparse,csv,json,statistics
from pathlib import Path
NBS=(2048,4096,6144,8192,10240)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--predictions',required=True);ap.add_argument('--runs',required=True);ap.add_argument('--output',required=True);a=ap.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True);pred={r['matrix']:r for r in csv.DictReader(open(a.predictions))};runs=list(csv.DictReader(open(a.runs)));joined=[]
 for matrix,p in sorted(pred.items()):
  rr={}
  for nb in NBS:
   z=[r for r in runs if r['matrix']==matrix and r['nb']==str(nb) and r['returncode']=='0' and r['timed_out']=='0' and r.get('numerical_s') and r.get('pipeline_ms')]
   if z:rr[nb]=z[-1]
  complete=len(rr)==len(NBS);row={'matrix':matrix,'predicted_p':int(p['selected_p']),'complete':int(complete),'successful_candidates':len(rr)}
  if complete:
   num=min(NBS,key=lambda n:float(rr[n]['numerical_s']));pipe=min(NBS,key=lambda n:float(rr[n]['pipeline_ms']));chosen=int(p['selected_p']);row.update(numerical_oracle_p=num,pipeline_oracle_p=pipe,numerical_regret_percent=100*(float(rr[chosen]['numerical_s'])/float(rr[num]['numerical_s'])-1),pipeline_regret_percent=100*(float(rr[chosen]['pipeline_ms'])/float(rr[pipe]['pipeline_ms'])-1))
  joined.append(row)
 fields=sorted({k for r in joined for k in r});
 with (out/'prediction_accuracy_by_matrix.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(joined)
 valid=[r for r in joined if r['complete']];summary={'schema':'external_nb_accuracy_v1','predicted_matrices':len(pred),'measured_run_rows':len(runs),'complete_matrices':len(valid),'incomplete_matrices':len(joined)-len(valid)}
 for target in ('numerical','pipeline'):
  if valid:
   reg=[r[target+'_regret_percent'] for r in valid];summary[target+'_ranking_accuracy']=sum(r['predicted_p']==r[target+'_oracle_p'] for r in valid)/len(valid);summary[target+'_mean_regret_percent']=statistics.mean(reg);summary[target+'_median_regret_percent']=statistics.median(reg);summary[target+'_max_regret_percent']=max(reg)
 (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
