#!/usr/bin/env python3
"""Compare native/fixed/uniform-model/greedy/DP partitions on benchmark_taco."""
import argparse,csv,os,re,statistics,subprocess,time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FLOAT=r"([0-9]+(?:\.[0-9]+)?)"
PATTERNS={
 "symbolic_ms":re.compile(r"wall_clock symbolic_total_ms="+FLOAT),
 "pipeline_ms":re.compile(r"wall_clock pipeline_total_ms="+FLOAT),
 "preprocess_s":re.compile(r"the preprocess time is "+FLOAT+r" s"),
 "numerical_s":re.compile(r"the numerical time is "+FLOAT+r" s"),
 "residual":re.compile(r"error is\s+([+\-0-9.eE]+)"),
 "selected_nb":re.compile(r"(?:nb=|selected_NB=)(\d+)"),
 "partition":re.compile(r"partition greedy v1: algorithm=(\S+)(?: cost_model=\S+)? P=(\d+) max_num=(\d+) base_blocks=(\d+) selected_blocks=(\d+) candidates=(\d+) build="+FLOAT+r" ms search="+FLOAT+r" ms predicted="+FLOAT+r" ms"),
}

def args():
 q=argparse.ArgumentParser()
 q.add_argument('--matrices',default=str(ROOT/'matrix'))
 q.add_argument('--partition-bin',default=str(ROOT/'test/PanguLU_output_matrices'))
 q.add_argument('--main-bin',default=str(ROOT.parent/'PanguLU-main/test/PanguLU'))
 q.add_argument('--output',default=str(ROOT/'artifacts/partition_quality_benchmark'))
 q.add_argument('--p',type=int,default=2048);q.add_argument('--repeats',type=int,default=1)
 q.add_argument('--timeout',type=float,default=1800);q.add_argument('--include',action='append',default=[])
 q.add_argument('--limit',type=int,default=0);q.add_argument('--fixed-sweep',type=int,nargs='*',default=[])
 q.add_argument('--resume',action='store_true');q.add_argument('--uniform-oracle-only',action='store_true');return q.parse_args()

def extract(text,key):
 m=PATTERNS[key].search(text)
 if not m:return None
 try:return float(m.group(1))
 except ValueError:return None

def run_one(name,cmd,env,log,timeout,resume):
 if resume and log.exists(): text=log.read_text(errors='replace');rc=0;elapsed=None
 else:
  t=time.monotonic()
  try:
   z=subprocess.run(cmd,env=env,text=True,encoding='utf-8',errors='replace',stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=timeout)
   text=z.stdout;rc=z.returncode
  except subprocess.TimeoutExpired as e:
   text=e.stdout or '';text=text.decode(errors='replace') if isinstance(text,bytes) else text;rc=124
  elapsed=time.monotonic()-t;log.parent.mkdir(parents=True,exist_ok=True);log.write_text(text)
 fatal_markers=('cuda malloc error','Segmentation fault','restore the matrix error')
 if rc==0 and any(x in text for x in fatal_markers):rc=125
 row={'configuration':name,'returncode':rc,'process_wall_s':elapsed}
 for k in ('symbolic_ms','pipeline_ms','preprocess_s','numerical_s','residual','selected_nb'):row[k]=extract(text,k)
 m=PATTERNS['partition'].search(text)
 if m:
  row.update(dict(algorithm=m.group(1),p=int(m.group(2)),max_num=int(m.group(3)),base_blocks=int(m.group(4)),selected_blocks=int(m.group(5)),candidates=int(m.group(6)),build_ms=float(m.group(7)),search_ms=float(m.group(8)),predicted_ms=float(m.group(9))))
 return row

def median(rows,key):
 a=[float(x[key]) for x in rows if x.get(key) not in (None,'')];return statistics.median(a) if a else None

def report(rows,path,pval):
 groups={}
 for r in rows:groups.setdefault((r['matrix'],r['configuration']),[]).append(r)
 lines=['# Partition quality preliminary report','',f'Base block P = {pval}. Times are medians over completed repeats.','',
 '| Matrix | Configuration | NB/Blocks | Predicted ms | Numerical ms | Pipeline ms | Symbolic ms | Status |','|---|---|---:|---:|---:|---:|---:|---|']
 for (mat,cfg),a in sorted(groups.items()):
  ok=sum(int(x['returncode'])==0 for x in a)
  def f(k,scale=1):
   v=median(a,k);return '' if v is None else f'{v*scale:.3f}'
  blocks=median(a,'selected_blocks');nb=median(a,'selected_nb');shape=(f'NB={int(nb)}' if cfg=='partition_uniform_nb' and nb is not None else (int(blocks) if blocks is not None else (f'NB={int(nb)}' if nb is not None else '')))
  lines.append(f"| {mat} | {cfg} | {shape} | {f('predicted_ms')} | {f('numerical_s',1000)} | {f('pipeline_ms')} | {f('symbolic_ms')} | {ok}/{len(a)} |")
 lines += ['','## Greedy quality against model-optimal DP','', '| Matrix | Greedy predicted ms | DP predicted ms | Predicted regret |','|---|---:|---:|---:|']
 for mat in sorted({r['matrix'] for r in rows}):
  g=[r for r in rows if r['matrix']==mat and r['configuration']=='partition_greedy'];d=[r for r in rows if r['matrix']==mat and r['configuration']=='partition_dp']
  gv=median(g,'predicted_ms');dv=median(d,'predicted_ms')
  if gv is not None and dv and dv>0:lines.append(f'| {mat} | {gv:.3f} | {dv:.3f} | {(gv-dv)/dv*100:.3f}% |')
 lines += ['','## Interpretation','',
 '- `main_native` is the restored PanguLU block-size selector baseline.',
 '- `main_fixed_P` is the uniform rule-partition baseline.',
 '- `partition_no_merge` isolates the Partition framework/cache overhead while keeping uniform P blocks.',
 '- `partition_uniform_nb` predicts one uniform NB from P,2P,...,MAX_NUM*P.',
 '- `partition_greedy` is the online method.',
 '- `partition_dp` is the global optimum under the same additive prediction objective, not necessarily the GPU-time oracle.',
  '- Compare actual numerical/pipeline time as well as predicted regret; prediction-optimal DP can lose if the additive model is misspecified.']
 path.write_text('\n'.join(lines)+'\n')

def main():
 a=args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 mats=sorted(Path(a.matrices).glob('*.mtx'))
 if a.include:mats=[m for m in mats if any(x in m.name for x in a.include)]
 if a.limit:mats=mats[:a.limit]
 if not mats:raise SystemExit(f"No matching .mtx files in {a.matrices}")
 runs_path=out/"runs.csv"
 rows=[]
 if a.resume and runs_path.exists():
  with runs_path.open(newline="") as h: rows=list(csv.DictReader(h))
 completed={(r.get("matrix"),r.get("configuration"),str(r.get("repeat"))) for r in rows}
 if rows: print(f"resume: loaded {len(rows)} completed runs from {runs_path}",flush=True)
 for m in mats:
  for rep in range(1,a.repeats+1):
   if a.uniform_oracle_only:
    configs=[('main_fixed_P',[a.main_bin,'-F',str(m),'-O',str(a.p)],None)]
    for nb in a.fixed_sweep:
     if nb!=a.p:configs.append((f'main_fixed_{nb}',[a.main_bin,'-F',str(m),'-O',str(nb)],None))
    configs.append(('partition_uniform_nb',[a.partition_bin,str(m)],'uniform_nb'))
   else:
    configs=[('main_native',[a.main_bin,'-F',str(m)],None),('main_fixed_P',[a.main_bin,'-F',str(m),'-O',str(a.p)],None)]
    for nb in a.fixed_sweep:
     if nb!=a.p:configs.append((f'main_fixed_{nb}',[a.main_bin,'-F',str(m),'-O',str(nb)],None))
    for alg in ('no_merge','uniform_nb','greedy','dp'):
     configs.append((f'partition_{alg}',[a.partition_bin,str(m)],alg))
   for name,cmd,alg in configs:
    run_key=(m.stem,name,str(rep))
    if run_key in completed:
     continue
    env=os.environ.copy()
    if alg:env['PANGULU_PARTITION_ALGORITHM']=alg
    log=out/'logs'/m.stem/f'{name}.repeat_{rep:03d}.log'
    print(f'[{m.name}] {name} repeat={rep}',flush=True)
    r=run_one(name,cmd,env,log,a.timeout,a.resume);r.update(matrix=m.stem,matrix_path=str(m),repeat=rep);rows.append(r);completed.add(run_key)
    with (out/'runs.csv').open('w',newline='') as h:
     fields=sorted({k for x in rows for k in x});w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(rows)
    report(rows,out/'report.md',a.p)
if __name__=='__main__':main()
