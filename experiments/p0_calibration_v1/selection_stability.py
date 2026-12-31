#!/usr/bin/env python3
"""Bootstrap and leave-one-matrix-out stability for the frozen P selector."""
import argparse,csv,json,math,random,statistics
from pathlib import Path
import numpy as np
NBS=(1024,2048,4096,8192)
def choose(items):
 score={b:100*(math.exp(statistics.mean(math.log(x[b]) for x in items))-1) for b in NBS}
 p90={b:float(np.percentile([100*(x[b]-1) for x in items],90)) for b in NBS};best=min(score.values())
 eligible=[b for b in NBS if score[b]<=best+1.0 and p90[b]<=10.0]
 return min(eligible) if eligible else min(NBS,key=lambda b:score[b]),score,p90
def main():
 q=argparse.ArgumentParser();q.add_argument('--by-matrix',required=True);q.add_argument('--output',required=True);q.add_argument('--bootstrap',type=int,default=10000);q.add_argument('--seed',type=int,default=20260801);a=q.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 with open(a.by_matrix,newline='') as f:r=list(csv.DictReader(f));g={}
 for x in r:g.setdefault(x['matrix'],{})[int(x['nb'])]=float(x['pipeline_median_ms'])
 items=[]
 for m,z in sorted(g.items()):
  o=min(z.values());items.append({'matrix':m,**{b:z[b]/o for b in NBS}})
 selected,score,p90=choose(items);rng=random.Random(a.seed);counts={b:0 for b in NBS}
 for _ in range(a.bootstrap):
  sample=[items[rng.randrange(len(items))] for _ in items];p,_,_=choose(sample);counts[p]+=1
 loo=[]
 for i,x in enumerate(items):
  p,s,t=choose(items[:i]+items[i+1:]);loo.append({'left_out':x['matrix'],'selected_p':p,'geomean_regret_1024':s[1024],'geomean_regret_2048':s[2048],'geomean_regret_4096':s[4096],'geomean_regret_8192':s[8192]})
 with (out/'leave_one_out.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(loo[0]));w.writeheader();w.writerows(loo)
 result={'schema':'p0_selection_stability_v1','rule':'smallest P within 1 percentage point of best geomean regret and P90 <= 10%','matrices':len(items),'selected_p':selected,'geomean_regret_percent':score,'p90_regret_percent':p90,'bootstrap_replicates':a.bootstrap,'bootstrap_selection_count':counts,'bootstrap_selection_fraction':{b:counts[b]/a.bootstrap for b in NBS},'leave_one_out_selection_count':{b:sum(x['selected_p']==b for x in loo) for b in NBS}}
 (out/'selection_stability.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
