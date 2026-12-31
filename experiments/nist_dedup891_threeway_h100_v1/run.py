#!/usr/bin/env python3
import csv, hashlib, json, os, re, subprocess, time
from pathlib import Path

ROOT=Path('/output/Partition');OUT=ROOT/'artifacts/nist_dedup891_threeway_h100_v1'
NATIVE=ROOT/'experiments/h100_sptrsv_stage16_cuda12_1_v1/build_native/test/PanguLU'
STRUCT=ROOT/'experiments/h100_sptrsv_stage16_cuda12_1_v1/build_structure/test/PanguLU_output_matrices'
DYNAMIC=ROOT/'experiments/h100_sptrsv_stage16_cuda12_1_v1/build_dynamic/test/PanguLU_output_matrices'
FP=r'([+\-]?[0-9]+(?:\.[0-9]+)?(?:[eE][+\-]?[0-9]+)?)'
RX={'pipeline':re.compile(r'wall_clock pipeline_total_ms='+FP),'symbolic':re.compile(r'wall_clock symbolic_total_ms='+FP),
    'preprocess':re.compile(r'the preprocess time is\s+'+FP+r'\s+s'),'numerical':re.compile(r'the numerical time is\s+'+FP+r'\s+s'),
    'residual':re.compile(r'error is\s+([+\-0-9.eE]+|inf|nan)',re.I)}
FIELDS=['matrix','nrows','nnz','method','status','returncode','timed_out','process_wall_s','pipeline_ms','symbolic_ms',
        'preprocess_ms','numerical_ms','residual','matrix_path','binary','binary_sha256','log_path','finished_at_utc']
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def val(rx,text,scale=1):
 m=rx.search(text)
 if not m:return ''
 try:return float(m.group(1))*scale
 except:return ''
def atomic(path,rows):
 q=path.with_suffix('.tmp')
 with q.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
 os.replace(q,path)
def run_one(item,method,binary,extra):
 env=os.environ.copy();env.update(extra);env['LD_LIBRARY_PATH']=':'.join(['/usr/local/cuda-12.1/lib64','/usr/local/cuda-12.1/targets/x86_64-linux/lib','/openbayes/home/mpich-install/lib','/usr/local/nvidia/lib','/usr/local/nvidia/lib64'])
 matrix=Path(item['cache_path']);log=OUT/'logs'/item['nist_name']/f'{method}.log';log.parent.mkdir(parents=True,exist_ok=True);t=time.monotonic();timed=False
 try:p=subprocess.run([str(binary),'-F',str(matrix)],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',timeout=1800);text=p.stdout;rc=p.returncode
 except subprocess.TimeoutExpired as e:text=e.stdout or '';text=text.decode(errors='replace') if isinstance(text,bytes) else text;rc=124;timed=True
 wall=time.monotonic()-t;log.write_text(text);pipe=val(RX['pipeline'],text);num=val(RX['numerical'],text,1000);res=RX['residual'].findall(text)
 return {'matrix':item['nist_name'],'nrows':item['nrows'],'nnz':item['stored_nnz'],'method':method,
  'status':'OK' if rc==0 and pipe!='' and num!='' else ('TIMEOUT' if timed else 'FAILED'),'returncode':rc,'timed_out':int(timed),'process_wall_s':wall,
  'pipeline_ms':pipe,'symbolic_ms':val(RX['symbolic'],text),'preprocess_ms':val(RX['preprocess'],text,1000),'numerical_ms':num,'residual':res[0] if res else '',
  'matrix_path':str(matrix),'binary':str(binary),'binary_sha256':sha(binary),'log_path':str(log),'finished_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
def main():
 manifest=OUT/'download_manifest.csv'
 if not manifest.exists():raise SystemExit('run prepare.py first')
 items=[r for r in csv.DictReader(manifest.open()) if r['status']=='ELIGIBLE'];status=OUT/'run_status.csv';rows=list(csv.DictReader(status.open())) if status.exists() else []
 done={(r['matrix'],r['method']) for r in rows if r['status'] in ('OK','FAILED','TIMEOUT')}
 greedy={'PANGULU_PARTITION_MODEL_MODE':'exact','PANGULU_PARTITION_ALGORITHM':'greedy_backward_cached','PANGULU_PARTITION_BACKWARD_MODEL':'v4_2','PANGULU_PARTITION_CPU_THREADS':'8','PANGULU_PARTITION_VERBOSE':'0','PANGULU_PARTITION_V42_FAST_FEATURES':'1','PANGULU_PARTITION_V42_BATCH':'1','PANGULU_PARTITION_SORTED_PANEL_FAST':'1','PANGULU_PARTITION_V42_PANEL_BATCH':'0','PANGULU_PARTITION_SYMMETRY_REUSE':'1','PANGULU_PARTITION_SORTED_PANEL_CURSOR':'1','PANGULU_PARTITION_SUFFIX_STATE_REUSE':'1'}
 configs=[('main_native',NATIVE,{}),('structure_aware',STRUCT,{}),('greedy_backward_cached',DYNAMIC,greedy)]
 (OUT/'run_config.json').write_text(json.dumps({'platform':'NVIDIA H100 80GB HBM3','cuda':'12.1','metric':'wall_clock pipeline_total_ms','eligible':len(items),'binaries':{m:{'path':str(b),'sha256':sha(b)} for m,b,_ in configs}},indent=2)+'\n')
 for i,item in enumerate(items):
  order=configs[i%3:]+configs[:i%3]
  for method,binary,env in order:
   if (item['nist_name'],method) in done:continue
   print(f'[{len(done)+1}/{len(items)*3}] {item["nist_name"]} {method}',flush=True);r=run_one(item,method,binary,env);rows.append(r);atomic(status,rows);done.add((item['nist_name'],method));print(r['status'],r['pipeline_ms'],flush=True)
 print(f'DONE terminal={len(done)}/{len(items)*3}',flush=True)
if __name__=='__main__':main()
