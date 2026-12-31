#!/usr/bin/env python3
import csv, hashlib, json, os, shutil, subprocess, time
from pathlib import Path
from scipy.io import hb_read, mmwrite

ROOT=Path('/output')
EXP=Path('/output/Partition/artifacts/generality835_main_structure_h100_cuda12_1_v1')
CACHE=EXP/'matrix_cache'
COHORT={r['matrix']:r for r in csv.DictReader((EXP/'cohort835.csv').open())}
SKIP=(str(CACHE),)

def candidates():
    proc=subprocess.run(['find',str(ROOT),'-type','f','(', '-name','*.mtx','-o','-name','*.rb',')','-printf','%p\n'],
                        text=True,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,check=True)
    mtx={};rb={}
    for line in proc.stdout.splitlines():
        p=Path(line)
        if any(str(p).startswith(x) for x in SKIP):continue
        if p.stem not in COHORT:continue
        (mtx if p.suffix=='.mtx' else rb).setdefault(p.stem,[]).append(p)
    return mtx,rb

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()

def inspect_mtx(path,full=True):
    h=hashlib.sha256();data_lines=0
    with path.open('rb') as f:
        first=f.readline();h.update(first)
        banner=first.decode(errors='replace').strip().lower().split()
        if len(banner)<5 or banner[0]!='%%matrixmarket' or banner[1]!='matrix':raise ValueError('invalid MatrixMarket banner')
        storage=banner[2];dims=None
        for line in f:
            h.update(line)
            s=line.strip()
            if not s or s.startswith(b'%'):continue
            dims=s.split();break
        if dims is None:raise ValueError('missing dimensions')
        nrows,ncols=int(dims[0]),int(dims[1]);declared=int(dims[2]) if storage=='coordinate' else nrows*ncols
        for line in f:
            h.update(line)
            s=line.strip()
            if s and not s.startswith(b'%'):data_lines+=1
    if data_lines!=declared:raise ValueError(f'entry mismatch declared={declared} actual={data_lines}')
    return {'nrows':nrows,'ncols':ncols,'stored_entries':declared,'sha256':h.hexdigest(),'banner':' '.join(banner)}

def catalog_match(name,info):
    row=COHORT[name]
    return int(row['nrows'])==info['nrows'] and int(row['ncols'])==info['ncols']

def choose_mtx(name,paths):
    checked=[]
    for p in paths:
        try:
            info=inspect_mtx(p);checked.append((p,info))
        except Exception:continue
    matching=[x for x in checked if catalog_match(name,x[1])]
    if not matching:return None,None,checked
    # Identical content is deduplicated by hash; prefer the shortest stable path.
    matching.sort(key=lambda x:(len(str(x[0])),str(x[0])))
    return matching[0][0],matching[0][1],checked

def link_or_copy(src,dst):
    tmp=dst.with_suffix('.mtx.tmp')
    if tmp.exists():tmp.unlink()
    try:os.link(src,tmp);mode='hardlink'
    except OSError:shutil.copy2(src,tmp);mode='copy'
    os.replace(tmp,dst);return mode

def atomic_csv(path,rows):
    fields=sorted({k for r in rows for k in r})
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    os.replace(tmp,path)

def main():
    CACHE.mkdir(parents=True,exist_ok=True);mtx,rb=candidates();rows=[]
    for ordinal,name in enumerate(sorted(COHORT,key=lambda n:int(COHORT[n]['run_index'])),1):
        dst=CACHE/f'{name}.mtx';sources=mtx.get(name,[]);source,info,checked=choose_mtx(name,sources) if sources else (None,None,[])
        conversion='';mode='';error=''
        try:
            if source:
                if not dst.exists() or sha256(dst)!=info['sha256']:mode=link_or_copy(source,dst)
                else:mode='existing'
            elif name in rb:
                source=sorted(rb[name],key=lambda p:(len(str(p)),str(p)))[0]
                expected=COHORT[name]
                tmp=dst.with_suffix('.mtx.tmp')
                try:
                    matrix=hb_read(str(source))
                    if matrix.shape!=(int(expected['nrows']),int(expected['ncols'])):raise ValueError(f'RB dimension mismatch {matrix.shape}')
                    mmwrite(str(tmp),matrix,field='real',symmetry='general',precision=17)
                    generated=Path(str(tmp)+'.mtx') if not tmp.exists() else tmp
                    os.replace(generated,dst);conversion='scipy.io.hb_read+mmwrite_general'
                except ValueError as scipy_error:
                    converter=Path(__file__).with_name('hb_to_mtx')
                    env=os.environ.copy();env['LD_LIBRARY_PATH']='/usr/local/cuda-12.1/targets/x86_64-linux/lib:'+env.get('LD_LIBRARY_PATH','')
                    p=subprocess.run([str(converter),str(source),str(tmp)],env=env,stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT,text=True,timeout=1800)
                    if p.returncode!=0 or not tmp.is_file():raise RuntimeError(f'SuperLU RB conversion failed: {p.stdout[-1000:]}') from scipy_error
                    os.replace(tmp,dst);conversion='SuperLU_DIST.dreadrb_dist+general_MatrixMarket'
                mode='converted'
                info=inspect_mtx(dst)
            else:continue
            final=inspect_mtx(dst)
            if not catalog_match(name,final):raise ValueError('cached dimensions differ from cohort catalog')
            rows.append({'matrix':name,'status':'OK','cache_path':str(dst),'source_path':str(source),'source_format':source.suffix[1:],
                         'cache_mode':mode,'conversion':conversion,'nrows':final['nrows'],'ncols':final['ncols'],
                         'stored_entries':final['stored_entries'],'catalog_nnz':COHORT[name]['nnz'],'sha256':final['sha256'],
                         'source_candidates':len(sources) if sources else len(rb.get(name,[])),'distinct_valid_mtx_hashes':len({x[1]['sha256'] for x in checked})})
        except Exception as exc:
            rows.append({'matrix':name,'status':'FAILED','cache_path':str(dst),'source_path':str(source or ''),'error':repr(exc)})
        atomic_csv(EXP/'matrix_cache_manifest.csv',rows)
        print(f'[{ordinal}/835] {name} {rows[-1]["status"]} {mode or error}',flush=True)
    summary={'cohort_size':835,'cached_ok':sum(r['status']=='OK' for r in rows),'failed':sum(r['status']=='FAILED' for r in rows),
             'mtx_sources':sum(r.get('source_format')=='mtx' and r['status']=='OK' for r in rows),
             'rb_converted':sum(r.get('source_format')=='rb' and r['status']=='OK' for r in rows),
             'created_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    (EXP/'matrix_cache_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary)

if __name__=='__main__':main()
