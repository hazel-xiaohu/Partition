#!/usr/bin/env python3
"""Collect paired end-to-end cut/no-cut labels for a small candidate subset."""
import argparse,csv,os,re,subprocess,statistics
from pathlib import Path
TIME_RE=re.compile(r"rank\s+0\s+the numerical time is\s+([0-9.eE+-]+)\s+s")
def main():
 p=argparse.ArgumentParser();p.add_argument('--candidate-log',required=True);p.add_argument('--output',required=True);p.add_argument('--max-candidates',type=int,default=20);p.add_argument('--repeats',type=int,default=3);p.add_argument('--timeout',type=int,default=1800);p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
 cmd=a.command[1:] if a.command and a.command[0]=='--' else a.command
 if not cmd:raise SystemExit('command required after --')
 with open(a.candidate_log,newline='') as f:rows=list(csv.DictReader(f))
 by_origin={r['origin']:r for r in rows};rows=sorted(by_origin.values(),key=lambda r:float(r['benefit_ratio']))
 if len(rows)>a.max_candidates:
  ids=sorted(set(round(i*(len(rows)-1)/(a.max_candidates-1)) for i in range(a.max_candidates))) if a.max_candidates>1 else [len(rows)//2];rows=[rows[i] for i in ids]
 out=[]
 for i,row in enumerate(rows,1):
  measured={}
  for mode in ('no_cut','cut'):
   values=[]
   for repeat in range(a.repeats):
    run=subprocess.run(cmd,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=a.timeout)
    match=TIME_RE.search(run.stdout)
    if run.returncode or not match:raise RuntimeError(f"origin={row['origin']} mode={mode} repeat={repeat+1} failed; output tail:\n{run.stdout[-2000:]}")
    values.append(float(match.group(1))*1000.0)
   measured[mode]=statistics.median(values)
  result=dict(row);result['actual_no_cut_ms']=measured['no_cut'];result['actual_cut_ms']=measured['cut'];result['actual_benefit_ms']=measured['no_cut']-measured['cut'];result['actual_benefit_ratio']=result['actual_benefit_ms']/measured['no_cut'] if measured['no_cut'] else 0;result['actual_prefer_cut']=int(result['actual_benefit_ratio']>float(row['required_ratio']) and result['actual_benefit_ms']>0.1);result['decision_correct']=int(result['actual_prefer_cut']==int(row['decision']));out.append(result);print(f"[{i}/{len(rows)}] origin={row['origin']} predicted={row['decision']} actual={result['actual_prefer_cut']} benefit={100*result['actual_benefit_ratio']:.3f}%",flush=True)
 fields=[]
 for row in out:
  for key in row:
   if key not in fields:fields.append(key)
 path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(out)
if __name__=='__main__':main()
