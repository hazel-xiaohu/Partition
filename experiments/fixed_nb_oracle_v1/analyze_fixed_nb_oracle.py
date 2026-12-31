#!/usr/bin/env python3
"""Compute per-matrix fixed-NB oracle and regret from successful repeats."""
import argparse,csv,json,math,statistics
from collections import Counter
from pathlib import Path
DEFAULT_NBS=(2048,4096,6144,8192,10240)
def pct(xs,p):
 if not xs:return None
 z=sorted(xs);q=(len(z)-1)*p;lo=int(q);hi=min(lo+1,len(z)-1);return z[lo]+(z[hi]-z[lo])*(q-lo)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('runs_csv');ap.add_argument('--output',required=True);ap.add_argument('--expected-repeats',type=int,default=5);ap.add_argument('--nbs',type=int,nargs='+',default=list(DEFAULT_NBS));a=ap.parse_args();NBS=tuple(dict.fromkeys(a.nbs));rows=list(csv.DictReader(open(a.runs_csv,newline='')));out=Path(a.output);out.mkdir(parents=True,exist_ok=True);wide=[];long=[]
 matrices=sorted({r['matrix'] for r in rows})
 for m in matrices:
  times={};pipes={};counts={};cvs={}
  for nb in NBS:
   rr=[r for r in rows if r['matrix']==m and int(r['nb'])==nb and r.get('returncode')=='0']
   vals=[];pv=[]
   for r in rr:
    try: vals.append(float(r['numerical_s'])*1000)
    except:pass
    try: pv.append(float(r['pipeline_ms']))
    except:pass
   counts[nb]=len(vals)
   if vals:
    times[nb]=statistics.median(vals);cvs[nb]=statistics.stdev(vals)/statistics.mean(vals)*100 if len(vals)>1 else 0
   if pv:pipes[nb]=statistics.median(pv)
  complete=all(counts.get(nb,0)>=a.expected_repeats for nb in NBS)
  oracle_nb=min(times,key=times.get) if times else None;oracle=times.get(oracle_nb);ranked=sorted(times,key=times.get);second=times[ranked[1]] if len(ranked)>1 else None
  row={'matrix':m,'complete':int(complete),'oracle_nb':oracle_nb,'oracle_numerical_ms':oracle,'second_best_nb':ranked[1] if len(ranked)>1 else None,'second_best_gap_percent':(second/oracle-1)*100 if oracle and second else None,'nb_2048_headroom_percent':(times.get(2048)/oracle-1)*100 if oracle and 2048 in times else None}
  for nb in NBS:
   regret=(times[nb]/oracle-1)*100 if oracle and nb in times else None
   row.update({f'nb_{nb}_repeats':counts.get(nb,0),f'nb_{nb}_numerical_ms':times.get(nb),f'nb_{nb}_pipeline_ms':pipes.get(nb),f'nb_{nb}_regret_percent':regret,f'nb_{nb}_cv_percent':cvs.get(nb)})
   long.append({'matrix':m,'nb':nb,'successful_repeats':counts.get(nb,0),'median_numerical_ms':times.get(nb),'median_pipeline_ms':pipes.get(nb),'regret_percent':regret,'is_oracle':int(nb==oracle_nb),'repeat_cv_percent':cvs.get(nb)})
  wide.append(row)
 def write(path,data,fields):
  with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
 write(out/'oracle_by_matrix.csv',wide,list(wide[0]) if wide else ['matrix']);write(out/'nb_regret_long.csv',long,list(long[0]) if long else ['matrix','nb'])
 valid=[r for r in wide if r['complete'] and r['nb_2048_headroom_percent'] is not None];gains=[r['nb_2048_headroom_percent'] for r in valid];dist=Counter(str(r['oracle_nb']) for r in valid);meaningful=sum(x>=5 for x in gains)
 if len(valid)<len(matrices):decision='INCOMPLETE: wait for all five NBs and repeats'
 elif gains and (statistics.median(gains)>=3 or meaningful/len(gains)>=.25):decision='IMPLEMENT_EXACT_BUCKET_SELECTOR'
 else:decision='DO_NOT_IMPLEMENT_COMPLEX_SELECTOR_YET'
 summary={'schema':'fixed_nb_oracle_v1','matrices_seen':len(matrices),'complete_matrices':len(valid),'expected_repeats':a.expected_repeats,'oracle_nb_distribution':dict(dist),'median_headroom_over_nb2048_percent':statistics.median(gains) if gains else None,'mean_headroom_over_nb2048_percent':statistics.mean(gains) if gains else None,'p95_headroom_over_nb2048_percent':pct(gains,.95),'matrices_headroom_ge_5_percent':meaningful,'fraction_headroom_ge_5_percent':meaningful/len(gains) if gains else None,'decision':decision,'decision_rule':'implement exact bucket selector if median headroom >=3% OR at least 25% of matrices have >=5% headroom'}
 (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 lines=['# Fixed NB Oracle v1','',f"Complete matrices: {len(valid)}/{len(matrices)}",f"Decision: **{decision}**",'',f"Median headroom over NB=2048: {summary['median_headroom_over_nb2048_percent']}",f"Matrices with >=5% headroom: {meaningful}/{len(valid)}",'', '| Matrix | Oracle NB | Oracle ms | 2048 headroom | Second NB | Second gap |','|---|---:|---:|---:|---:|---:|']
 for r in wide:lines.append(f"| {r['matrix']} | {r['oracle_nb']} | {r['oracle_numerical_ms']} | {r['nb_2048_headroom_percent']} | {r['second_best_nb']} | {r['second_best_gap_percent']} |")
 (out/'report.md').write_text('\n'.join(lines)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
