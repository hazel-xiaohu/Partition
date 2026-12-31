#!/usr/bin/env python3
"""Run only five fixed PanguLU-main NBs with warmup and safe resume."""
import argparse,csv,json,math,os,random,re,subprocess,time
from datetime import datetime,timezone
from pathlib import Path
NBS=(2048,4096,6144,8192,10240);FLOAT=r"([0-9]+(?:\.[0-9]+)?)"
PATS={'symbolic_ms':re.compile(r'wall_clock symbolic_total_ms='+FLOAT),'pipeline_ms':re.compile(r'wall_clock pipeline_total_ms='+FLOAT),'preprocess_s':re.compile(r'the preprocess time is '+FLOAT+r' s'),'numerical_s':re.compile(r'the numerical time is '+FLOAT+r' s'),'residual':re.compile(r'error is\s+([+\-0-9.eE]+|inf|nan)',re.I)}
def args():
 p=argparse.ArgumentParser();p.add_argument('--matrices',required=True);p.add_argument('--binary',required=True);p.add_argument('--output',required=True);p.add_argument('--nbs',type=int,nargs='+',default=list(NBS));p.add_argument('--warmups',type=int,default=1);p.add_argument('--repeats',type=int,default=5);p.add_argument('--timeout',type=float,default=1800);p.add_argument('--seed',type=int,default=20260731);p.add_argument('--resume',action='store_true');p.add_argument('--dry-run',action='store_true');return p.parse_args()
def extract(text,k):
 m=PATS[k].search(text)
 if not m:return None
 try:return float(m.group(1))
 except:return m.group(1)
def atomic_csv(path,rows):
 fields=['matrix','matrix_path','nb','repeat','returncode','timed_out','process_wall_s','symbolic_ms','pipeline_ms','preprocess_s','numerical_s','residual','log','finished_at_utc'];tmp=path.with_suffix('.tmp')
 with tmp.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 tmp.replace(path)
def execute(cmd,log,timeout):
 started=time.monotonic();timed=False
 try:z=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',timeout=timeout);text=z.stdout;rc=z.returncode
 except subprocess.TimeoutExpired as e:text=e.stdout or '';text=text.decode(errors='replace') if isinstance(text,bytes) else text;rc=124;timed=True
 log.parent.mkdir(parents=True,exist_ok=True);log.write_text(text);return rc,timed,time.monotonic()-started,text
def main():
 a=args();root=Path(a.output);mats=sorted(Path(a.matrices).glob('*.mtx'));binary=Path(a.binary).resolve();nbs=list(dict.fromkeys(a.nbs));root.mkdir(parents=True,exist_ok=True)
 if not binary.is_file() or not os.access(binary,os.X_OK):raise SystemExit(f'bad binary: {binary}')
 print(f'matrices={len(mats)} nbs={nbs} warmups={len(mats)*len(nbs)*a.warmups} measured={len(mats)*len(nbs)*a.repeats}')
 if a.dry_run:
  for m in mats:
   print(m.name,','.join(map(str,nbs)))
  return
 manifest={'schema':'fixed_nb_oracle_v1','created_at_utc':datetime.now(timezone.utc).isoformat(),'binary':str(binary),'matrices':[str(m) for m in mats],'nbs':nbs,'warmups':a.warmups,'repeats':a.repeats,'timeout':a.timeout,'seed':a.seed};(root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 warm=root/'warmup_status.csv';wrows=list(csv.DictReader(warm.open())) if a.resume and warm.exists() else [];wdone={(r['matrix'],int(r['nb']),int(r['warmup'])) for r in wrows if r['returncode']=='0'}
 for m in mats:
  for nb in nbs:
   for wi in range(1,a.warmups+1):
    key=(m.stem,nb,wi)
    if key in wdone:continue
    log=root/'logs'/m.stem/f'nb_{nb}'/f'warmup_{wi:03d}.log';print('[warmup]',m.name,'NB',nb,wi,flush=True);rc,to,elapsed,text=execute([str(binary),'-F',str(m),'-O',str(nb)],log,a.timeout);wrows.append({'matrix':m.stem,'nb':nb,'warmup':wi,'returncode':rc,'timed_out':int(to),'process_wall_s':elapsed,'log':str(log)});fields=list(wrows[0]);tmp=warm.with_suffix('.tmp');f=tmp.open('w',newline='');w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(wrows);f.close();tmp.replace(warm)
 runs=root/'runs.csv';rows=list(csv.DictReader(runs.open())) if a.resume and runs.exists() else [];done={(r['matrix'],int(r['nb']),int(r['repeat'])) for r in rows}
 failed_warm={(r['matrix'],int(r['nb'])) for r in wrows if r['returncode']!='0'}
 for m in mats:
  for rep in range(1,a.repeats+1):
   order=nbs[:];random.Random(a.seed+rep+sum(map(ord,m.stem))).shuffle(order)
   for nb in order:
    key=(m.stem,nb,rep)
    if key in done or (m.stem,nb) in failed_warm:continue
    log=root/'logs'/m.stem/f'nb_{nb}'/f'repeat_{rep:03d}.log';print('[measure]',m.name,'NB',nb,'repeat',rep,flush=True);rc,to,elapsed,text=execute([str(binary),'-F',str(m),'-O',str(nb)],log,a.timeout)
    if rc==0 and any(x in text for x in ('Segmentation fault','cuda malloc error','restore the matrix error')):rc=125
    row={'matrix':m.stem,'matrix_path':str(m),'nb':nb,'repeat':rep,'returncode':rc,'timed_out':int(to),'process_wall_s':elapsed,'log':str(log),'finished_at_utc':datetime.now(timezone.utc).isoformat()}
    for k in PATS:row[k]=extract(text,k)
    rows.append(row);done.add(key);atomic_csv(runs,rows)
 analysis=Path(__file__).with_name('analyze_fixed_nb_oracle.py');subprocess.run(['python3',str(analysis),str(runs),'--output',str(root/'analysis'),'--expected-repeats',str(a.repeats),'--nbs',*map(str,nbs)],check=True)
if __name__=='__main__':main()
