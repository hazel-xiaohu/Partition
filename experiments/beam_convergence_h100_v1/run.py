#!/usr/bin/env python3
"""Re-time B={8,32,128,512}, reuse screens by ptr, and fill missing GPU candidates."""
import csv,hashlib,json,math,os,re,subprocess,time
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path('/output/Partition');SRC=ROOT/'artifacts/large_matrix_greedy_quality_h100_v1';OUT=ROOT/'artifacts/beam_convergence_h100_v1'
EXE=ROOT/'artifacts/a2nnsnsl_backward_greedy_strict_proof_h100_v1/bin/PanguLU_output_matrices.h100_cuda12_1_sm90_bound_diag'
NAMES=os.getenv('BEAM_MATRIX_NAMES','a2nnsnsl Ga3As3H12 a0nsdsil rajat21 c-55 webbase-1M delaunay_n17 HTC_336_4438 tmt_sym epb3 cz40948 thermal2 thermomech_TC').split();WIDTHS=tuple(map(int,os.getenv('BEAM_WIDTHS','8,32,128,512').split(',')));TOPK=64
FLOAT=r'([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)'

def read(p):
 if not p.exists():return []
 with p.open(newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
 if not rows:return
 fields=[]
 for r in rows:
  for k in r:
   if k not in fields:fields.append(k)
 q=p.with_suffix(p.suffix+'.tmp')
 with q.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows);f.flush();os.fsync(f.fileno())
 os.replace(q,p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ptrkey(s):return ';'.join(str(int(x)) for x in re.split('[,;]',s) if x.strip())

inventory={r['matrix']:r for r in read(SRC/'inventory.csv')};greedy={r['matrix']:r for r in read(SRC/'greedy_candidates.csv')}
# Resolve stale paths from local stage tables.
for table in (ROOT/'artifacts/h100_sptrsv_stage16_cuda12_1_v1/main_structure_greedy_sptrsv_stage_times.csv', ROOT/'artifacts/h100_p2048_maxnum_2_7_stage16_cuda12_1_v1/measurements.csv'):
 for r in read(table):
  name=r.get('matrix',''); pth=Path(r.get('matrix_path',''))
  if name in NAMES and str(pth).startswith('/output/Partition/') and pth.is_file(): inventory.setdefault(name,{})['matrix_path']=str(pth)
fallback=OUT/'matrices'/'tmt_sym.mtx'
if fallback.is_file(): inventory.setdefault('tmt_sym',{})['matrix_path']=str(fallback)
missing_paths=[n for n in NAMES if not str(inventory.get(n,{}).get('matrix_path','')).startswith('/output/Partition/')]
if missing_paths: raise SystemExit('missing local matrix paths: '+','.join(missing_paths))
env0=os.environ.copy();env0['LD_LIBRARY_PATH']=':'.join(['/usr/local/cuda-12.1/lib64','/usr/local/cuda-12.1/targets/x86_64-linux/lib','/openbayes/home/mpich-install/lib','/usr/local/nvidia/lib','/usr/local/nvidia/lib64'])
env0.update(PANGULU_PARTITION_BACKWARD_MODEL='v4_2',PANGULU_PARTITION_CPU_THREADS='8',PANGULU_PARTITION_VERBOSE='0')
OUT.mkdir(parents=True,exist_ok=True);(OUT/'beam_logs').mkdir(exist_ok=True);(OUT/'beam_candidates').mkdir(exist_ok=True);(OUT/'gpu_logs').mkdir(exist_ok=True)
(OUT/'manifest.json').write_text(json.dumps({'created_at_utc':datetime.now(timezone.utc).isoformat(),'gpu':'NVIDIA H100 80GB HBM3','cuda':'12.1','arch':'sm_90','binary':str(EXE),'binary_sha256':sha(EXE),'matrices':NAMES,'beam_widths':WIDTHS,'gpu_screen_rule':{'8':'all 8','32':'all 32','128':'model top 64','512':'model top 64','always_include_greedy':True,'deduplicate_by':'complete ptr','repeats':1}},indent=2)+'\n')

# Phase 1: actual search re-timing and deterministic candidate validation.
timing_path=OUT/'beam_search_timing.csv';timings=read(timing_path);done={(r['matrix'],int(r['beam_width'])) for r in timings if r['status']=='OK' and r.get('top_ptr_sequence_matches_frozen')=='1'}
for name in NAMES:
 for width in WIDTHS:
  if (name,width) in done:continue
  audit=OUT/'beam_candidates'/name/f'beam_w{width}.csv';audit.parent.mkdir(parents=True,exist_ok=True);log=OUT/'beam_logs'/name/f'beam_w{width}.log';log.parent.mkdir(parents=True,exist_ok=True)
  env=env0.copy();env.update(PANGULU_PARTITION_ALGORITHM='beam_backward',PANGULU_PARTITION_BEAM_WIDTH=str(width),PANGULU_PARTITION_BEAM_AUDIT=str(audit),PANGULU_PARTITION_UNIFORM_AUDIT_ONLY='1')
  # Measure launch -> complete candidate audit; do not wait for legacy cleanup.
  if audit.exists(): audit.unlink()
  print('BEAM',name,width,flush=True);start=time.monotonic();ready=False
  with log.open('w') as lf:
   p=subprocess.Popen([str(EXE),'-F',inventory[name]['matrix_path']],env=env,stdout=lf,stderr=subprocess.STDOUT,text=True)
   while time.monotonic()-start < 3600:
    if len(read(audit))==width: ready=True; break
    if p.poll() is not None: break
    time.sleep(0.05)
   wall=time.monotonic()-start
   if p.poll() is None:
    p.terminate()
    try:p.wait(timeout=10)
    except subprocess.TimeoutExpired:p.kill();p.wait()
   rc=0 if ready else (p.returncode if p.returncode is not None else 124)
  text=log.read_text(errors='replace');cand=read(audit);old=read(SRC/name/f'beam_w{width}.csv')
  m=re.search(r'partition beam backward: width=\d+ finalists=(\d+) model=(\S+) two_stage=(\d+) predicted_ms='+FLOAT+r' groups=(\d+)',text);s=re.search(r'partition greedy v1:.*?search='+FLOAT+r' ms',text)
  match=int([ptrkey(x['ptr']) for x in cand]==[ptrkey(x['ptr']) for x in old]) if cand and old else 0
  row={'matrix':name,'beam_width':width,'status':'OK' if ready and len(cand)==width and match else ('TIMEOUT' if rc==124 else 'FAILED'),'returncode':rc,'generated_complete_candidates':len(cand),'model_best_predicted_ms':float(cand[0]['predicted_ms']) if cand else '','search_ms':wall*1000 if ready else '','search_time_definition':'launch_to_complete_candidate_audit','process_wall_s':wall,'finalists':m.group(1) if m else len(cand),'model':m.group(2) if m else 'v4_2','two_stage':m.group(3) if m else '','top_ptr_sequence_matches_frozen':match,'audit':str(audit),'log':str(log)}
  timings=[r for r in timings if not(r['matrix']==name and int(r['beam_width'])==width)]+[row];write(timing_path,timings)

if os.getenv('BEAM_STOP_AFTER_SEARCH')=='1': raise SystemExit(0)

# Phase 2: seed a per-matrix ptr cache from historical B=512 screens.
measure_path=OUT/'gpu_candidate_measurements.csv';measures=read(measure_path);cache={(r['matrix'],ptrkey(r['ptr'])):r for r in measures if r['status']=='OK'}
for name in NAMES:
 for r in read(SRC/name/'gpu_screen/screen.csv'):
  if r['status']!='OK' or not r.get('ptr'):continue
  key=(name,ptrkey(r['ptr']))
  if key not in cache:
   z={'matrix':name,'ptr':key[1],'status':'OK','numerical_ms':r['numerical_ms'],'pipeline_ms':r.get('pipeline_ms',''),'residual':r.get('residual',''),'returncode':r.get('returncode',''),'process_wall_s':r.get('elapsed_s',''),'measurement_origin':'reused_historical_gpu_screen','historical_source':str(SRC/name/'gpu_screen/screen.csv'),'log':r.get('log','')};measures.append(z);cache[key]=z
write(measure_path,measures)

# Required union: top min(B,64) from each B, plus greedy, deduplicated by ptr.
required={}
for name in NAMES:
 required[name]={ptrkey(greedy[name]['ptr']):{'sources':{'greedy'}}}
 for width in WIDTHS:
  candidates=read(OUT/'beam_candidates'/name/f'beam_w{width}.csv')[:min(width,TOPK)]
  for r in candidates:
   key=ptrkey(r['ptr']);required[name].setdefault(key,{'sources':set()})['sources'].add(f'beam{width}')
for name in NAMES:
 for ordinal,(ptr,meta) in enumerate(required[name].items(),1):
  if (name,ptr) in cache:continue
  log=OUT/'gpu_logs'/name/f'candidate_{ordinal:04d}.log';log.parent.mkdir(parents=True,exist_ok=True);parts=ptr.split(';');env=env0.copy();env.update(PANGULU_PARTITION_ALGORITHM='no_merge',PANGULU_PARTITION_VERBOSE='0')
  print('GPU',name,ordinal,len(required[name]),','.join(sorted(meta['sources'])),flush=True);start=time.monotonic()
  try:p=subprocess.run([str(EXE),'-F',inventory[name]['matrix_path'],'-N',str(len(parts)-2),'-P',','.join(parts)],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',timeout=1800);text,rc=p.stdout,p.returncode
  except subprocess.TimeoutExpired as e:text=e.stdout or '';text=text.decode(errors='replace') if isinstance(text,bytes) else text;rc=124
  wall=time.monotonic()-start;log.write_text(text);n=re.search(r'the numerical time is\s+'+FLOAT+r'\s+s',text);pipe=re.search(r'wall_clock pipeline_total_ms='+FLOAT,text);res=re.findall(r'error is\s+(\S+)',text,re.I)
  z={'matrix':name,'ptr':ptr,'status':'OK' if rc==0 and n else ('TIMEOUT' if rc==124 else 'FAILED'),'numerical_ms':float(n.group(1))*1000 if n else '','pipeline_ms':float(pipe.group(1)) if pipe else '','residual':res[-1] if res else '','returncode':rc,'process_wall_s':wall,'measurement_origin':'new_convergence_screen','historical_source':'','log':str(log)}
  measures.append(z);cache[(name,ptr)]=z;write(measure_path,measures)
print('COMPLETE',flush=True)
