#!/usr/bin/env python3
import csv, hashlib, importlib.util, json, math, os, re, shutil, subprocess, time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path('/output/Partition')
SOURCE = ROOT / 'artifacts/generality856_greedy_backward_exact_abcd_h100_20260812'
OUT = ROOT / 'artifacts/generality835_main_structure_h100_cuda12_1_v1'
NATIVE = ROOT / 'experiments/h100_sptrsv_stage16_cuda12_1_v1/build_native/test/PanguLU'
STRUCT = ROOT / 'experiments/h100_sptrsv_stage16_cuda12_1_v1/build_structure/test/PanguLU_output_matrices'
DYNAMIC = ROOT / 'experiments/h100_sptrsv_stage16_cuda12_1_v1/build_dynamic/test/PanguLU_output_matrices'
OLD_LOGS = {
    '10e5': (ROOT/'test/matrix_10e5_perf_model.log', ROOT/'test/matrix_10e5_struct-aware.log'),
    '225': (ROOT/'test/matrix_225_perf_model.log', ROOT/'test/matrix_225_struct-aware.log'),
    '56': (ROOT/'test/matrix_56_perf_model.log', ROOT/'test/matrix_56_struct-aware.log'),
    '86': (ROOT/'test/matrix_86_perf_model.log', ROOT/'test/matrix_86_struct-aware.log'),
}
FP = r'([+\-]?[0-9]+(?:\.[0-9]+)?(?:[eE][+\-]?[0-9]+)?)'
RX = {
    'pipeline_ms': re.compile(r'wall_clock pipeline_total_ms='+FP),
    'symbolic_ms': re.compile(r'wall_clock symbolic_total_ms='+FP),
    'preprocess_s': re.compile(r'the preprocess time is\s+'+FP+r'\s+s'),
    'numerical_s': re.compile(r'the numerical time is\s+'+FP+r'\s+s'),
    'residual': re.compile(r'error is\s+([+\-0-9.eE]+|inf|nan)', re.I),
}
FIELDS = ['run_index','matrix','group','nrows','nnz','method','status','returncode','timed_out',
          'process_wall_s','pipeline_ms','symbolic_ms','preprocess_ms','numerical_ms','residual',
          'matrix_path','binary','binary_sha256','log_path','finished_at_utc']

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()

def historical_ok(path):
    text=path.read_text(errors='ignore'); starts=list(re.finditer(r'^Matrix is\s+(.+)$',text,re.M)); out=set()
    for i,m in enumerate(starts):
        segment=text[m.start():starts[i+1].start() if i+1<len(starts) else len(text)]
        if RX['numerical_s'].search(segment): out.add(Path(m.group(1).strip()).stem)
    return out

def build_cohort():
    hist=set()
    for main_log,struct_log in OLD_LOGS.values(): hist |= historical_ok(main_log)&historical_ok(struct_log)
    hrows=list(csv.DictReader((SOURCE/'run_status.csv').open()))
    greedy={r['matrix']:r for r in hrows if r['status']=='OK' and r.get('pipeline_ms')}
    names=(set(greedy)&hist)-{'appu'}
    if len(names)!=835: raise RuntimeError(f'expected cohort 835, got {len(names)}')
    catalog={r['matrix']:r for r in csv.DictReader((SOURCE/'run_manifest_with_catalog.csv').open())}
    cohort=[]
    for name in sorted(names,key=lambda n:int(catalog[n]['run_index'])):
        cohort.append({**catalog[name], 'greedy_pipeline_ms':greedy[name]['pipeline_ms'],
                       'greedy_numerical_ms':greedy[name]['numerical_ms'],
                       'greedy_symbolic_ms':greedy[name]['symbolic_total_ms'],
                       'greedy_residual':greedy[name]['residual'],
                       'greedy_log_path':greedy[name]['log_path']})
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'cohort835.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cohort[0].keys());w.writeheader();w.writerows(cohort)
    return cohort

def parse(text,key,scale=1.0):
    m=RX[key].search(text)
    if not m:return ''
    try:return float(m.group(1))*scale
    except ValueError:return ''

def atomic_rows(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
    os.replace(tmp,path)

def run_one(item,method,binary,matrix,log,extra_env=None):
    env=os.environ.copy()
    env['LD_LIBRARY_PATH']=':'.join(['/usr/local/cuda-12.1/lib64','/usr/local/cuda-12.1/targets/x86_64-linux/lib',
                                     '/openbayes/home/mpich-install/lib','/usr/local/nvidia/lib','/usr/local/nvidia/lib64'])
    if extra_env: env.update(extra_env)
    started=time.monotonic(); timed=False
    try:
        p=subprocess.run([str(binary),'-F',str(matrix)],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                         text=True,errors='replace',timeout=1800); text,rc=p.stdout,p.returncode
    except subprocess.TimeoutExpired as e:
        text=e.stdout or '';text=text.decode(errors='replace') if isinstance(text,bytes) else text;rc=124;timed=True
    wall=time.monotonic()-started;log.parent.mkdir(parents=True,exist_ok=True);log.write_text(text)
    pipe=parse(text,'pipeline_ms'); num=parse(text,'numerical_s',1000); sym=parse(text,'symbolic_ms'); prep=parse(text,'preprocess_s',1000)
    residuals=RX['residual'].findall(text); residual=residuals[0] if residuals else ''
    # pipeline_total_ms and numerical time are emitted by all three builds.
    # The historical structure-aware build predates symbolic_total_ms emission,
    # so symbolic_ms is optional and must not invalidate an end-to-end result.
    status='OK' if rc==0 and all(v!='' for v in (pipe,num)) else ('TIMEOUT' if timed else 'FAILED')
    return {'run_index':item['run_index'],'matrix':item['matrix'],'group':item['group'],'nrows':item['nrows'],'nnz':item['nnz'],
            'method':method,'status':status,'returncode':rc,'timed_out':int(timed),'process_wall_s':wall,
            'pipeline_ms':pipe,'symbolic_ms':sym,'preprocess_ms':prep,'numerical_ms':num,'residual':residual,
            'matrix_path':str(matrix),'binary':str(binary),'binary_sha256':sha(binary),'log_path':str(log),
            'finished_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}

def main():
    cohort=build_cohort(); (OUT/'logs').mkdir(exist_ok=True); cache=OUT/'matrices';cache.mkdir(exist_ok=True)
    status_path=OUT/'run_status.csv';rows=list(csv.DictReader(status_path.open())) if status_path.exists() else []
    for row in rows:
        if row['returncode']=='0' and row.get('pipeline_ms') and row.get('numerical_ms'): row['status']='OK'
    if rows: atomic_rows(status_path,rows)
    done={(r['matrix'],r['method']) for r in rows if r['status']=='OK'}
    spec=importlib.util.spec_from_file_location('prefetch',ROOT/'script/prefetch_generality856_segmented.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    dlargs=SimpleNamespace(base_url='http://sparse-files.engr.tamu.edu/MM',segments=4,timeout=25,retries=8)
    archive_root=OUT/'downloads'; archive_root.mkdir(exist_ok=True)
    meta={'schema':'generality835_main_structure_h100_cuda12_1_v1','cohort_size':835,'platform':'NVIDIA H100 80GB HBM3',
          'cuda':'12.1','end_to_end_metric':'wall_clock pipeline_total_ms','repeats':1,'timeout_seconds':1800,
          'binaries':{'main_native':{'path':str(NATIVE),'sha256':sha(NATIVE)},
                      'structure_aware':{'path':str(STRUCT),'sha256':sha(STRUCT)},
                      'greedy_backward_cached':{'path':str(DYNAMIC),'sha256':sha(DYNAMIC)}},
          'greedy_source':str(SOURCE/'run_status.csv'),'started_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    (OUT/'run_config.json').write_text(json.dumps(meta,indent=2)+'\n')
    greedy_env={'PANGULU_PARTITION_MODEL_MODE':'exact','PANGULU_PARTITION_ALGORITHM':'greedy_backward_cached',
                'PANGULU_PARTITION_BACKWARD_MODEL':'v4_2','PANGULU_PARTITION_CPU_THREADS':'8',
                'PANGULU_PARTITION_VERBOSE':'0','PANGULU_PARTITION_V42_FAST_FEATURES':'1',
                'PANGULU_PARTITION_V42_BATCH':'1','PANGULU_PARTITION_SORTED_PANEL_FAST':'1',
                'PANGULU_PARTITION_V42_PANEL_BATCH':'0','PANGULU_PARTITION_SYMMETRY_REUSE':'1',
                'PANGULU_PARTITION_SORTED_PANEL_CURSOR':'1','PANGULU_PARTITION_SUFFIX_STATE_REUSE':'1'}
    configs=[('main_native',NATIVE,{}),('structure_aware',STRUCT,{}),
             ('greedy_backward_cached',DYNAMIC,greedy_env)]
    local={}
    roots=[ROOT/'experiments/h100_sptrsv_stage16_cuda12_1_v1',ROOT/'artifacts',
           Path('/output/LBLU-main'),Path('/output/PanguLU-main/matrix')]
    for root in roots:
        if root.exists():
            for path in root.rglob('*.mtx'):
                if path.is_file(): local.setdefault(path.stem,path)
    local_only=os.environ.get('LOCAL_ONLY','0')=='1'
    total=len(cohort)*3
    for ordinal,item in enumerate(cohort):
        pending=[x for x in (configs if ordinal%2==0 else list(reversed(configs))) if (item['matrix'],x[0]) not in done]
        if not pending:continue
        matrix=local.get(item['matrix'])
        downloaded=False
        if matrix is None:
            if local_only: continue
            result=mod.download_one(item,dlargs,archive_root,cache);matrix=Path(result['matrix_path']);downloaded=True
        for method,binary,extra_env in pending:
            print(f'[{len(done)+1}/{total}] {item["matrix"]} {method}',flush=True)
            row=run_one(item,method,binary,matrix,OUT/'logs'/item['matrix']/f'{method}.log',extra_env)
            rows.append(row);atomic_rows(status_path,rows)
            if row['status']=='OK':done.add((item['matrix'],method))
            print(row['status'],f'pipeline_ms={row["pipeline_ms"]}',f'wall_s={row["process_wall_s"]:.2f}',flush=True)
        if downloaded:
            if matrix.exists():matrix.unlink()
            work=archive_root/item['group'].replace('/','_')/item['matrix']
            if work.exists():shutil.rmtree(work)
    print(f'DONE successful={len(done)}/{total}',flush=True)

if __name__=='__main__':main()
