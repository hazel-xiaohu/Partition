#!/usr/bin/env python3
"""Prepare the untouched allowlist test split with auditable pattern conversion."""
import argparse,csv,hashlib,json,shutil,subprocess,tarfile,tempfile,time
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request,urlopen

def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def header_shape(path):
 with path.open(errors='replace') as f:
  banner=f.readline().strip()
  for line in f:
   if not line.lstrip().startswith('%'):
    n,m,z=map(int,line.split()[:3]);return banner,n,m,z
 raise RuntimeError(f'missing dimensions: {path}')
def normalize(src,dst):
 banner,n,m,z=header_shape(src);parts=banner.split();converted=parts[3].lower()=='pattern'
 if parts[:3]!=['%%MatrixMarket','matrix','coordinate'] or parts[3].lower() not in ('real','integer','pattern'):raise RuntimeError(f'unsupported banner: {banner}')
 with src.open(errors='replace') as fi,dst.open('w') as fo:
  first=fi.readline();fo.write(first.replace(' pattern ',' real ') if converted else first)
  dimensions=False
  for line in fi:
   if line.lstrip().startswith('%') or not dimensions:fo.write(line);dimensions=dimensions or not line.lstrip().startswith('%');continue
   if converted and line.strip():fo.write(line.rstrip()+' 1.0\n')
   else:fo.write(line)
 return converted,n,m,z,banner
def download(group,name,target):
 suffix=f'/MM/{quote(group,safe="")}/{quote(name,safe="")}.tar.gz';last=None;archive_dir=target.parent.parent/'archives';archive_dir.mkdir(parents=True,exist_ok=True);arc=archive_dir/(name+'.tar.gz.part')
 for attempt in range(3):
  for scheme in ('http','https'):
   url=f'{scheme}://sparse-files.engr.tamu.edu{suffix}'
   try:
    cmd=['curl','--fail','--location','--retry','2','--retry-delay','2','--connect-timeout','20','--max-time','1800','--continue-at','-','--output',str(arc),url]
    run=subprocess.run(cmd,check=False)
    if run.returncode:raise RuntimeError(f'curl exit {run.returncode}')
    with tarfile.open(arc,'r:gz') as tf:
     members=[m for m in tf.getmembers() if m.isfile() and Path(m.name).name==name+'.mtx']
     if len(members)!=1:raise RuntimeError(f'{group}/{name}: archive members={len(members)}')
     with tf.extractfile(members[0]) as fi,target.open('wb') as fo:shutil.copyfileobj(fi,fo,1<<20)
    arc.rename(arc.with_suffix(''))
    return url
   except Exception as exc:last=exc
  time.sleep(2**attempt)
 raise RuntimeError(f'{group}/{name}: download failed: {last}')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('allowlist');ap.add_argument('--output',required=True);ap.add_argument('--split',default='test');ap.add_argument('--include',nargs='*',default=[]);ap.add_argument('--search-root',action='append',default=['/openbayes/home','/output']);a=ap.parse_args();out=Path(a.output).resolve();raw=out/'raw';mats=out/'matrices';raw.mkdir(parents=True,exist_ok=True);mats.mkdir(exist_ok=True)
 rows=[r for r in csv.DictReader(open(a.allowlist,encoding='utf-8-sig')) if r['split']==a.split and (not a.include or r['name'] in set(a.include))];files=[]
 for root in a.search_root:files+=subprocess.check_output(['rg','--files',root],text=True,errors='replace').splitlines()
 lookup={}
 for x in files:
  p=Path(x)
  if p.suffix=='.mtx':lookup.setdefault(p.stem,[]).append(p)
 manifest=[]
 for i,r in enumerate(rows,1):
  name=r['name'];expected=(int(r['nrows']),int(r['ncols']));source=None;source_kind=None;url=None
  for p in lookup.get(name,[]):
   try:
    _,n,m,_=header_shape(p)
    if (n,m)==expected:source=p;source_kind='local-cache';break
   except Exception:pass
  staged=raw/(name+'.mtx')
  if source:shutil.copyfile(source,staged)
  else:url=download(r['group'],name,staged);source=staged;source_kind='download'
  dst=mats/(name+'.mtx');converted,n,m,z,banner=normalize(staged,dst)
  if (n,m)!=expected:raise RuntimeError(f'{name}: expected {expected}, got {(n,m)}')
  item={'split':a.split,'split_index':int(r['split_index']),'group':r['group'],'name':name,'full_name':r['full_name'],'path':str(dst),'nrows':n,'ncols':m,'stored_nnz':z,'catalog_nnz':int(r['nnz']),'source_kind':source_kind,'source_path':str(source),'download_url':url,'original_banner':banner,'pattern_to_real_ones':converted,'sha256':digest(dst)};manifest.append(item);print(f'[{i}/{len(rows)}] {r["full_name"]} source={source_kind} converted={converted} sha256={item["sha256"][:12]}',flush=True)
 (out/'matrix_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 with (out/'matrix_manifest.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(manifest[0]));w.writeheader();w.writerows(manifest)
if __name__=='__main__':main()
