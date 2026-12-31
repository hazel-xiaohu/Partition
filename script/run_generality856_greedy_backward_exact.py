#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, json, math, os, re, shutil, subprocess, tarfile, tempfile, time
import concurrent.futures
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlretrieve

import pandas as pd

# A complete floating-point token. The former character-class pattern also
# matched a lone '-' in residuals such as '-nan', aborting the batch after
# the numerical run had already completed.
FLOAT=r"([-+]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|nan|inf))"
RE_PART=re.compile(r"partition greedy v1: algorithm=(\S+) cost_model=(\S+) P=(\d+) max_num=(\d+) base_blocks=(\d+) selected_blocks=(\d+) candidates=(\d+) build="+FLOAT+r" ms search="+FLOAT+r" ms predicted="+FLOAT+r" ms")
RE_NUM=re.compile(r"the numerical time is\s+"+FLOAT+r"\s+s")
RE_ERR=re.compile(r"error is\s+"+FLOAT)
RE_PIPE=re.compile(r"wall_clock pipeline_total_ms="+FLOAT)
RE_SYM=re.compile(r"wall_clock symbolic_total_ms="+FLOAT)
RE_PART_WALL=re.compile(r"wall_clock partition_decision_total_ms="+FLOAT)
RE_PRE=re.compile(r"wall_clock preprocessing_total_ms="+FLOAT)


def read_ssstats(path: Path):
    out={}
    with path.open() as f:
        next(f); next(f)
        for line in f:
            parts=line.rstrip('\n').split(',',12)
            if len(parts)>=13:
                out[parts[1]]={'group':parts[0],'name':parts[1],'nrows':parts[2],'ncols':parts[3],'nnz':parts[4],'kind':parts[11]}
    return out


def build_targets(all_csv, profile_csv, calib_csv):
    all_names=pd.read_csv(all_csv)['Matrix Name'].astype(str).tolist()
    profile=set(pd.read_csv(profile_csv)['matrix_id'].astype(str))
    calib=set(pd.read_csv(calib_csv)['matrix'].astype(str).unique())
    exclude=(profile|calib)-{'appu'}
    targets=[n for n in all_names if n not in exclude]
    return all_names, profile, calib, exclude, targets


def index_local_mtx(extra_roots):
    roots=[Path('/output/Partition/test/exhaustic'),Path('/output/LBLU-main/test/exhaustic'),Path('/output/Partition/artifacts'),Path('/output/PanguLU-main/matrix'),Path('/output/PanguLU-main/test')]
    roots += [Path(x) for x in extra_roots]
    idx={}
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob('*.mtx'):
            idx.setdefault(p.stem, str(p))
    return idx


def safe_extract_matrix(archive: Path, matrix_name: str, dest: Path):
    with tarfile.open(archive, 'r:gz') as tf:
        candidates=[]
        for member in tf.getmembers():
            if not member.isfile():
                continue
            base=Path(member.name).name
            if base == f'{matrix_name}.mtx' or base.endswith('.mtx'):
                candidates.append(member)
        if not candidates:
            raise RuntimeError('archive contains no .mtx')
        # Prefer exact MatrixName.mtx.
        member=next((m for m in candidates if Path(m.name).name == f'{matrix_name}.mtx'), candidates[0])
        with tf.extractfile(member) as src, dest.open('wb') as dst:
            shutil.copyfileobj(src, dst)


def ensure_matrix(name, meta, cache_dir, local_index, base_url, retries):
    cache_path=cache_dir/f'{name}.mtx'
    if cache_path.exists() and cache_path.stat().st_size>0:
        return str(cache_path), 'cached'
    if name in local_index and Path(local_index[name]).exists():
        return local_index[name], 'local'
    if not meta:
        raise RuntimeError('missing SuiteSparse catalog metadata')
    group=meta['group']
    url=f"{base_url.rstrip('/')}/{quote(group,safe='')}/{quote(name,safe='')}.tar.gz"
    last=None
    for attempt in range(1,retries+1):
        try:
            with tempfile.TemporaryDirectory(prefix='pangulu_ssget_') as td:
                archive=Path(td)/f'{name}.tar.gz'
                urlretrieve(url, archive)
                safe_extract_matrix(archive, name, cache_path)
            if cache_path.exists() and cache_path.stat().st_size>0:
                return str(cache_path), f'downloaded:{url}'
        except Exception as e:
            last=e
            time.sleep(min(5*attempt, 30))
    raise RuntimeError(f'download failed: {url}: {last}')


def parse_log(text):
    d={}
    m=RE_PART.search(text)
    if m:
        d.update({'algorithm':m.group(1),'cost_model':m.group(2),'p':int(m.group(3)),'max_num':int(m.group(4)),'base_blocks':int(m.group(5)),'selected_blocks':int(m.group(6)),'candidates':int(m.group(7)),'build_ms':float(m.group(8)),'search_ms':float(m.group(9)),'predicted_ms':float(m.group(10))})
    for key,rx,scale in [('numerical_ms',RE_NUM,1000.0),('residual',RE_ERR,1.0),('pipeline_ms',RE_PIPE,1.0),('symbolic_total_ms',RE_SYM,1.0),('partition_decision_total_ms',RE_PART_WALL,1.0),('preprocessing_total_ms',RE_PRE,1.0)]:
        mm=rx.search(text)
        if mm:
            d[key]=float(mm.group(1))*scale
    if 'Segmentation fault' in text:
        d['failure_hint']='segmentation_fault'
    elif 'out of memory' in text.lower() or 'cudaErrorMemoryAllocation' in text:
        d['failure_hint']='out_of_memory'
    elif 'ERROR' in text or 'Error' in text:
        d['failure_hint']='error_in_log'
    return d


def atomic_write_status(path, rows, fields):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--all-csv', default='/output/data_process/pangulu_perf_generality_pro6000.csv')
    ap.add_argument('--profile-csv', default='/output/data_process/profiling25_generality_disjoint_v3_no_appu/shared_matrix_folds_disjoint_25_no_appu.csv')
    ap.add_argument('--calib-csv', default='/output/Partition/artifacts/matrix16_selected10_main_fixed_nb_h100_v1/normalized_grouped/matrix16_selected10_h100_main_nb_normalized.csv')
    ap.add_argument('--ssstats', default='/openbayes/home/Partition/artifacts/generality856_greedy_backward_exact_abcd_h100_20260812/ssstats.csv')
    ap.add_argument('--out', default='/openbayes/home/Partition/artifacts/generality856_greedy_backward_exact_abcd_h100_20260812')
    ap.add_argument('--exe', default='/openbayes/home/Partition/test/PanguLU_output_matrices')
    ap.add_argument('--base-url', default='http://sparse-files.engr.tamu.edu/MM')
    ap.add_argument('--timeout', type=int, default=1800)
    ap.add_argument('--download-retries', type=int, default=3)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--download-workers', type=int, default=4)
    ap.add_argument('--prefetch-window', type=int, default=8)
    ap.add_argument('--extra-local-root', action='append', default=[])
    args=ap.parse_args()
    out=Path(args.out); out.mkdir(parents=True, exist_ok=True)
    log_dir=out/'logs'; log_dir.mkdir(exist_ok=True)
    matrix_cache=out/'matrices'; matrix_cache.mkdir(exist_ok=True)
    all_names, profile, calib, exclude, targets=build_targets(args.all_csv,args.profile_csv,args.calib_csv)
    if len(targets)!=856:
        raise RuntimeError(f'expected 856 targets, got {len(targets)}')
    if 'appu' not in targets:
        raise RuntimeError('appu is not in final target set')
    if args.limit>0:
        targets=targets[:args.limit]
    cat=read_ssstats(Path(args.ssstats))
    local=index_local_mtx([str(matrix_cache)] + args.extra_local_root)
    manifest=[]
    for i,name in enumerate(targets,1):
        meta=cat.get(name,{})
        manifest.append({'run_index':i,'matrix':name,'group':meta.get('group',''),'nrows':meta.get('nrows',''),'ncols':meta.get('ncols',''),'nnz':meta.get('nnz',''),'kind':meta.get('kind','')})
    pd.DataFrame(manifest).to_csv(out/'run_manifest_with_catalog.csv',index=False)
    (out/'exclude_profile25.txt').write_text('\n'.join(sorted(profile))+'\n')
    (out/'exclude_calibration10_appu_back.txt').write_text('\n'.join(sorted(calib-{'appu'}))+'\n')
    run_meta={'schema':'generality856_greedy_backward_exact_abcd_h100_v1','targets':len(targets),'all_csv':args.all_csv,'profile_csv':args.profile_csv,'calib_csv':args.calib_csv,'appu_restored':True,'env':{'PANGULU_PARTITION_MODEL_MODE':'exact','PANGULU_PARTITION_ALGORITHM':'greedy_backward'},'timeout_seconds':args.timeout,'download_workers':args.download_workers,'prefetch_window':args.prefetch_window,'started_at_unix':time.time()}
    (out/'run_config.json').write_text(json.dumps(run_meta,indent=2,ensure_ascii=False)+'\n')
    status_path=out/'run_status.csv'
    fields=['run_index','matrix','group','nrows','ncols','nnz','kind','matrix_path','path_source','status','returncode','elapsed_s','algorithm','cost_model','p','max_num','base_blocks','selected_blocks','candidates','build_ms','search_ms','predicted_ms','numerical_ms','pipeline_ms','symbolic_total_ms','partition_decision_total_ms','preprocessing_total_ms','residual','failure_hint','log_path']
    rows=[]
    done=set()
    if args.resume and status_path.exists():
        old=list(csv.DictReader(open(status_path)))
        rows=old
        done={r['matrix'] for r in old if r.get('status') in ('OK','FAILED','TIMEOUT','DOWNLOAD_FAILED')}
    env=os.environ.copy(); env['PANGULU_PARTITION_MODEL_MODE']='exact'; env['PANGULU_PARTITION_ALGORITHM']='greedy_backward'
    env.pop('PANGULU_PARTITION_JOINT_SHADOW', None)
    exe=Path(args.exe)

    def download_job(item):
        idx,name=item
        meta=cat.get(name,{})
        return idx,name,ensure_matrix(name, meta, matrix_cache, local, args.base_url, args.download_retries)

    pending_items=[(idx,name) for idx,name in enumerate(targets,1) if name not in done]
    futures={}
    next_submit=0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1,args.download_workers)) as pool:
        def fill_prefetch(current_pos=0):
            nonlocal next_submit
            while next_submit < len(pending_items) and len(futures) < max(1,args.prefetch_window):
                item=pending_items[next_submit]
                fut=pool.submit(download_job,item)
                futures[item]=fut
                next_submit += 1
        fill_prefetch()
        for item in pending_items:
            idx,name=item
            meta=cat.get(name,{})
            row={'run_index':idx,'matrix':name,'group':meta.get('group',''),'nrows':meta.get('nrows',''),'ncols':meta.get('ncols',''),'nnz':meta.get('nnz',''),'kind':meta.get('kind','')}
            log_path=log_dir/f'{idx:04d}_{name}.log'
            fut=futures.pop(item, None)
            if fut is None:
                fut=pool.submit(download_job,item)
            try:
                _,_,(mtx,source)=fut.result()
                row['matrix_path']=mtx; row['path_source']=source
            except Exception as e:
                row.update({'status':'DOWNLOAD_FAILED','failure_hint':str(e),'log_path':str(log_path)})
                log_path.write_text(str(e)+'\n')
                rows.append(row); atomic_write_status(status_path,rows,fields)
                print(f'[{idx}/{len(targets)}] DOWNLOAD_FAILED {name}: {e}', flush=True)
                fill_prefetch()
                continue
            fill_prefetch()
            print(f'[{idx}/{len(targets)}] RUN {name} group={row["group"]} source={row["path_source"]}', flush=True)
            t0=time.time()
            try:
                proc=subprocess.run([str(exe),'-F',row['matrix_path']],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env,timeout=args.timeout)
                elapsed=time.time()-t0
                log_path.write_text(proc.stdout, errors='ignore')
                parsed=parse_log(proc.stdout)
                row.update(parsed); row['returncode']=proc.returncode; row['elapsed_s']=elapsed; row['log_path']=str(log_path)
                row['status']='OK' if proc.returncode==0 and 'numerical_ms' in parsed else 'FAILED'
                if row['status']=='FAILED' and 'failure_hint' not in row:
                    row['failure_hint']='nonzero_return_or_missing_numerical_time'
            except subprocess.TimeoutExpired as e:
                elapsed=time.time()-t0
                text=e.stdout or ''
                log_path.write_text(text+'\nTIMEOUT\n', errors='ignore')
                row.update(parse_log(text)); row['returncode']='TIMEOUT'; row['elapsed_s']=elapsed; row['status']='TIMEOUT'; row['failure_hint']='timeout'; row['log_path']=str(log_path)
            rows.append(row); atomic_write_status(status_path,rows,fields)
            print(f'[{idx}/{len(targets)}] {row["status"]} {name} numerical_ms={row.get("numerical_ms","")} pipeline_ms={row.get("pipeline_ms","")} selected={row.get("selected_blocks","")} elapsed={row.get("elapsed_s",0):.1f}s', flush=True)
    run_meta['finished_at_unix']=time.time(); run_meta['wall_seconds']=run_meta['finished_at_unix']-run_meta['started_at_unix']; (out/'run_config.json').write_text(json.dumps(run_meta,indent=2,ensure_ascii=False)+'\n')
if __name__=='__main__': main()
