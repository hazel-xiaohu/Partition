#!/usr/bin/env python3
"""Stream 891 SuiteSparse matrices through seven native fixed-NB H100 runs."""
from __future__ import annotations
import csv, hashlib, json, math, os, re, shutil, subprocess, tarfile, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

ROOT=Path('/output/Partition')
COHORT=Path('/output/data_process/pangulu_perf_generality_pro6000.csv')
CATALOG=ROOT/'artifacts/generality856_greedy_backward_exact_abcd_h100_20260812/ssstats.csv'
OUT=ROOT/'artifacts/h100_native_891_fixed7_cuda12_1_v1'
STAGING=OUT/'staging'
EXE=ROOT/'experiments/h100_sptrsv_stage16_cuda12_1_v1/build_native/test/PanguLU'
MWGET=ROOT/'tools/mwget-v1.2.0/mwget'
MWGET_CONNECTIONS=8
MWGET_FALLBACK_CONNECTIONS=1
PREFETCH_DEPTH=4
NBS=(512,1024,2048,4096,8192,16384,32768)
BASE_URL='http://sparse-files.engr.tamu.edu/MM'
TIMEOUT=1800
FLOAT=r'([-+]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|nan|inf))'
RX_NUM=re.compile(r'the numerical time is\s+'+FLOAT+r'\s+s',re.I)
RX_PIPE=re.compile(r'wall_clock pipeline_total_ms='+FLOAT,re.I)
RX_SOLVE=re.compile(r'the sptrsv time is\s+'+FLOAT+r'\s+s',re.I)
RX_RES=re.compile(r'error is\s+'+FLOAT,re.I)
FIELDS=['run_index','matrix','group','nrows','ncols','nnz','nb','status','returncode','timed_out','numerical_ms','pipeline_ms','solve_ms','total_ms','residual_factorization','residual_solve','process_wall_s','download_s','matrix_bytes','error','finished_at_utc']

def sha256(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()

def catalog():
 out={}
 with CATALOG.open() as f:
  next(f); next(f)
  for line in f:
   p=line.rstrip('\n').split(',',12)
   if len(p)>=5: out[p[1]]={'group':p[0],'nrows':p[2],'ncols':p[3],'nnz':p[4]}
 return out

def atomic_csv(path,rows):
 q=path.with_suffix('.csv.tmp')
 with q.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=FIELDS,extrasaction='ignore');w.writeheader();w.writerows(rows)
 q.replace(path)

def extract(archive,name,dest):
 with tarfile.open(archive,'r:gz') as tf:
  members=[m for m in tf.getmembers() if m.isfile() and Path(m.name).suffix=='.mtx']
  if not members: raise RuntimeError('archive has no .mtx')
  m=next((m for m in members if Path(m.name).name==name+'.mtx'),members[0])
  src=tf.extractfile(m)
  if src is None: raise RuntimeError('cannot extract .mtx member')
  with src,dest.open('wb') as dst:
   while True:
    b=src.read(8<<20)
    if not b:break
    dst.write(b)
 if not dest.is_file() or dest.stat().st_size==0: raise RuntimeError('empty extracted matrix')

def fetch_archive(name,group,td):
 t=time.monotonic()
 url=f'{BASE_URL}/{quote(group,safe="")}/{quote(name,safe="")}.tar.gz'
 arc=td/(name+'.tar.gz');mtx=td/(name+'.mtx')
 if mtx.is_file() and mtx.stat().st_size>0:return mtx,None,url,0.0
 marker=td/(name+'.single_fallback');single=td/(name+'.single.part')
 if not marker.exists():
  cmd=[str(MWGET),'-q','-n',str(MWGET_CONNECTIONS),'-T','60','-t','20','-O',str(arc),url]
  p=subprocess.run(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True,errors='replace')
  if p.returncode!=0:
   marker.touch();arc.unlink(missing_ok=True)
  else:
   single.unlink(missing_ok=True)
   return None,arc,url,time.monotonic()-t
 arc.unlink(missing_ok=True)
 cmd=[str(MWGET),'-q','-c','-n',str(MWGET_FALLBACK_CONNECTIONS),'-T','60','-t','20',
      '-O',str(single),url]
 p=subprocess.run(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True,errors='replace')
 if p.returncode!=0:
  raise RuntimeError(f'resumable mwget rc={p.returncode}; partial archive retained: {p.stderr[-500:]}')
 single.replace(arc);marker.unlink(missing_ok=True)
 return None,arc,url,time.monotonic()-t

def materialize(fetched,name,td):
 mtx,arc,url,transfer_s=fetched
 if mtx is not None:return mtx,url,transfer_s
 t=time.monotonic()
 try:extract(arc,name,td/(name+'.mtx'))
 except Exception:
  # Prefer resumable single-stream transfer after a corrupt multipart archive.
  (td/(name+'.single_fallback')).touch()
  arc.unlink(missing_ok=True);(td/(name+'.mtx')).unlink(missing_ok=True)
  raise
 mtx=td/(name+'.mtx')
 arc.unlink(missing_ok=True)
 (td/(name+'.single.part')).unlink(missing_ok=True);(td/(name+'.single_fallback')).unlink(missing_ok=True)
 return mtx,url,transfer_s+(time.monotonic()-t)

def token(rx,text,scale=1.0):

 m=rx.search(text)
 if not m:return ''
 try:return float(m.group(1))*scale
 except ValueError:return ''

def run_one(mtx,nb,env):
 t=time.monotonic();timed=False
 try:
  p=subprocess.run([str(EXE),'-F',str(mtx),'-O',str(nb)],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',timeout=TIMEOUT)
  text,rc=p.stdout,p.returncode
 except subprocess.TimeoutExpired as e:
  text=e.stdout or '';text=text.decode(errors='replace') if isinstance(text,bytes) else text;rc=124;timed=True
 wall=time.monotonic()-t
 num=token(RX_NUM,text,1000);pipe=token(RX_PIPE,text);solve=token(RX_SOLVE,text,1000);res=RX_RES.findall(text)
 complete=rc==0 and all(x!='' for x in (num,pipe,solve))
 hint=''
 if not complete:
  low=text.lower()
  hint='timeout' if timed else ('oom' if 'memory' in low or 'cuda malloc' in low else 'missing_timing_or_nonzero_return')
 return {'status':'OK' if complete else ('TIMEOUT' if timed else 'FAILED'),'returncode':rc,'timed_out':int(timed),'numerical_ms':num,'pipeline_ms':pipe,'solve_ms':solve,'total_ms':pipe+solve if complete else '','residual_factorization':res[0] if res else '','residual_solve':res[-1] if res else '','process_wall_s':wall,'error':hint}

def main():
 OUT.mkdir(parents=True,exist_ok=True);STAGING.mkdir(parents=True,exist_ok=True);outcsv=OUT/'h100_native_891_fixed7_times.csv';statuscsv=OUT/'matrix_status.csv'
 if not MWGET.is_file():raise SystemExit(f'mwget missing: {MWGET}')
 names=list(dict.fromkeys(r['Matrix Name'] for r in csv.DictReader(COHORT.open())))
 if len(names)!=891:raise SystemExit(f'expected 891 unique matrices, got {len(names)}')
 cat=catalog();missing=[n for n in names if n not in cat or not cat[n].get('group')]
 if missing:raise SystemExit(f'{len(missing)} names missing catalog metadata; first={missing[:10]}')
 rows=list(csv.DictReader(outcsv.open())) if outcsv.exists() else []
 rows=[r for r in rows if r.get('status')!='DOWNLOAD_FAILED']
 done={(r['matrix'],int(r['nb'])) for r in rows if r['status'] in ('OK','FAILED','TIMEOUT')}
 env=os.environ.copy();env['LD_LIBRARY_PATH']=':'.join(['/usr/local/cuda-12.1/lib64','/usr/local/cuda-12.1/targets/x86_64-linux/lib','/openbayes/home/mpich-install/lib','/usr/local/nvidia/lib','/usr/local/nvidia/lib64'])
 manifest={'schema':'h100_native_891_fixed7_cuda12_1_v1','created_at_utc':datetime.now(timezone.utc).isoformat(),'cohort':str(COHORT),'cohort_size':891,'nbs':list(NBS),'gpu':'NVIDIA H100 80GB HBM3','cuda':'12.1','arch':'sm_90','ptx':'8.1','binary':str(EXE),'binary_sha256':sha256(EXE),'timeout_s':TIMEOUT,'total_definition':'pipeline_ms + solve_ms','downloader':str(MWGET),'downloader_version':'mwget 1.2.0','download_connections':MWGET_CONNECTIONS,'download_fallback_connections':MWGET_FALLBACK_CONNECTIONS,'download_tries_per_chunk':20,'prefetch_depth':PREFETCH_DEPTH,'storage_policy':'one extracted matrix plus at most four prefetched compressed archives; one download worker fills the bounded queue sequentially; fresh archives use 8-way mwget; failed multipart transfers switch to resumable single-stream mwget; extracted matrices survive runner restarts; each matrix is deleted only after seven terminal rows are atomically recorded'}
 (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 work=[]
 for idx,name in enumerate(names,1):
  pending=[nb for nb in NBS if (name,nb) not in done]
  if pending:work.append((idx,name,pending))
 pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='matrix-prefetch')
 prefetch={}
 for pos,(idx,name,pending) in enumerate(work):
  meta=cat[name];base={'run_index':idx,'matrix':name,**meta}
  print(f'[{idx}/891] DOWNLOAD {name} group={meta["group"]} pending={len(pending)}',flush=True)
  td=STAGING/f'{idx:04d}_{name}';td.mkdir(parents=True,exist_ok=True)
  try:
   future=prefetch.pop(name,None)
   if future is not None:fetched=future.result()
   else:fetched=fetch_archive(name,meta['group'],td)
   mtx,url,download_s=materialize(fetched,name,td);size=mtx.stat().st_size
  except Exception as e:
   print(f'[{idx}/891] DOWNLOAD_RETRY_EXHAUSTED {name}: {e}',flush=True)
   pool.shutdown(wait=True)
   return
  for ahead in range(pos+1,min(len(work),pos+1+PREFETCH_DEPTH)):
   nidx,nname,_=work[ahead]
   if nname in prefetch:continue
   nmeta=cat[nname]
   ntd=STAGING/f'{nidx:04d}_{nname}';ntd.mkdir(parents=True,exist_ok=True)
   print(f'[{nidx}/891] PREFETCH_QUEUE {nname} group={nmeta["group"]}',flush=True)
   prefetch[nname]=pool.submit(fetch_archive,nname,nmeta['group'],ntd)
  for j,nb in enumerate(pending,1):
   print(f'[{idx}/891] RUN {name} NB={nb} ({j}/{len(pending)})',flush=True);z=run_one(mtx,nb,env)
   rows.append({**base,'nb':nb,**z,'download_s':download_s if j==1 else 0.0,'matrix_bytes':size,'finished_at_utc':datetime.now(timezone.utc).isoformat()});atomic_csv(outcsv,rows);done.add((name,nb))
   print(f'[{idx}/891] {z["status"]} {name} NB={nb} numerical_ms={z["numerical_ms"]} total_ms={z["total_ms"]} wall_s={z["process_wall_s"]:.2f}',flush=True)
  # All seven terminal rows now persist; only then remove this matrix.
  shutil.rmtree(td)
  summary=[]
  by={(r['matrix'],int(r['nb'])):r for r in rows}
  for q,n in enumerate(names,1):
   rr=[by.get((n,nb)) for nb in NBS];summary.append({'run_index':q,'matrix':n,'completed':sum(x is not None for x in rr),'ok':sum(x is not None and x['status']=='OK' for x in rr),'terminal':int(all(x is not None for x in rr))})
  q=statuscsv.with_suffix('.tmp')
  with q.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=['run_index','matrix','completed','ok','terminal']);w.writeheader();w.writerows(summary)
  q.replace(statuscsv)
 pool.shutdown(wait=True)
 print(f'COMPLETE rows={len(rows)} csv={outcsv}',flush=True)
if __name__=='__main__':main()
