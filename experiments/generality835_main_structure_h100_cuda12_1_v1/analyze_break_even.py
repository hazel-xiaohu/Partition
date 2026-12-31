#!/usr/bin/env python3
import csv, json, math
from collections import Counter
from pathlib import Path

ROOT=Path('/output/Partition')
BASE=ROOT/'artifacts/generality835_main_structure_h100_cuda12_1_v1'
METHODS=('main_native','structure_aware','greedy_backward_cached')

def main():
    cohort=[r['matrix'] for r in csv.DictReader((BASE/'cohort835.csv').open())]
    latest={}
    for r in csv.DictReader((BASE/'run_status.csv').open()):
        if r['status']=='OK' and r.get('pipeline_ms') and r.get('numerical_ms'):
            latest[(r['matrix'],r['method'])]=r
    rows=[];incomplete=[]
    for name in cohort:
        if not all((name,m) in latest for m in METHODS):
            incomplete.append(name);continue
        d={m:latest[(name,m)] for m in METHODS};g=d['greedy_backward_cached']
        baseline=min(('main_native','structure_aware'),key=lambda m:float(d[m]['pipeline_ms']))
        gp=float(g['pipeline_ms']);bp=float(d[baseline]['pipeline_ms'])
        gn=float(g['numerical_ms']);bn=float(d[baseline]['numerical_ms'])
        if gp<=bp:k=0;reason='greedy_single_run_best'
        elif gn>=bn:k=None;reason='not_amortizable'
        else:k=math.ceil((gp-bp)/(bn-gn)-1e-12);reason='amortizable'
        rows.append({'matrix':name,'baseline':baseline,'greedy_pipeline_ms':gp,'baseline_pipeline_ms':bp,
                     'greedy_numerical_ms':gn,'baseline_numerical_ms':bn,
                     'extra_repeats_to_break_even':'never' if k is None else k,'reason':reason})
    out=BASE/'amortization_distribution_835.csv'
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    exact=Counter(r['extra_repeats_to_break_even'] for r in rows)
    finite=sorted((int(k),v) for k,v in exact.items() if k!='never')
    dist=[{'extra_repeats':k,'matrices':v,'percent':100*v/len(rows)} for k,v in finite]
    if exact.get('never'):dist.append({'extra_repeats':'never','matrices':exact['never'],'percent':100*exact['never']/len(rows)})
    with (BASE/'amortization_exact_distribution_835.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['extra_repeats','matrices','percent']);w.writeheader();w.writerows(dist)
    bins=Counter()
    for r in rows:
        k=r['extra_repeats_to_break_even']
        if k=='never':label='never'
        elif k==0:label='0'
        elif k==1:label='1'
        elif k<=3:label='2-3'
        elif k<=5:label='4-5'
        elif k<=10:label='6-10'
        elif k<=20:label='11-20'
        else:label='>20'
        bins[label]+=1
    summary={'cohort_size':835,'complete_threeway':len(rows),'incomplete_count':len(incomplete),'incomplete':incomplete,
             'definition':'additional numerical factorizations after first run; greedy single-run best = 0',
             'exact_distribution':{str(k):v for k,v in sorted(exact.items(),key=lambda x:(x[0]=='never',999999 if x[0]=='never' else int(x[0])))},
             'binned_distribution':dict(bins),'not_amortizable':exact.get('never',0)}
    (BASE/'amortization_summary_835.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
