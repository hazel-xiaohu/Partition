#!/usr/bin/env python3
"""Download NIST Matrix Market once, validate, and deduplicate against cohort891."""
import csv, gzip, hashlib, html.parser, os, re, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urljoin
import requests

ROOT=Path('/output/Partition')
OUT=ROOT/'artifacts/nist_dedup891_threeway_h100_v1'
CACHE=OUT/'matrix_cache';CACHE.mkdir(parents=True,exist_ok=True)
INDEX='https://math.nist.gov/MatrixMarket/matrices.html'
COHORT=Path('/output/data_process/pangulu_perf_generality_pro6000.csv')
INV=ROOT/'artifacts/taco_revision_supplement_20260917/matrix_inventory_891.csv'
FIELDS=['index','nist_name','normalized_name','home_url','download_url','status','reason','nrows','ncols',
        'stored_nnz','symmetry','field','sha256','cache_path','dedup_match','download_bytes']

class Links(html.parser.HTMLParser):
 def __init__(self):super().__init__();self.links=[]
 def handle_starttag(self,tag,attrs):
  if tag.lower()=='a':
   d=dict(attrs)
   if d.get('href'):self.links.append(d['href'])

def norm(s):return re.sub(r'[^a-z0-9]','',s.casefold())
def session():
 # The lowercase proxy variables point at an unavailable local proxy here.
 os.environ.pop('http_proxy',None);os.environ.pop('https_proxy',None)
 s=requests.Session();s.headers['User-Agent']='PanguLU-research-cache/1.0 (download-once)';return s
def get(url,tries=5):
 last=None
 for i in range(tries):
  try:
   r=session().get(url,timeout=60);r.raise_for_status();return r.content
  except Exception as e:last=e;time.sleep(min(8,2**i))
 raise last
def links(content):
 p=Links();p.feed(content.decode(errors='replace'));return p.links
def atomic(path,rows):
 q=path.with_suffix('.tmp')
 with q.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
 os.replace(q,path)
def metadata(raw):
 text=raw.decode(errors='replace').splitlines()
 banner=text[0].split()
 if len(banner)<5 or banner[0].lower()!='%%matrixmarket' or banner[1].lower()!='matrix' or banner[2].lower()!='coordinate':
  raise ValueError('not coordinate Matrix Market')
 field=banner[3].lower();sym=banner[4].lower();line=next(x for x in text[1:] if x.strip() and not x.lstrip().startswith('%'))
 m,n,z=map(int,line.split()[:3]);return m,n,z,field,sym

def main():
 OUT.mkdir(parents=True,exist_ok=True);manifest=OUT/'download_manifest.csv'
 old={r['home_url']:r for r in csv.DictReader(manifest.open())} if manifest.exists() else {}
 cohort_names={norm(r['Matrix Name']) for r in csv.DictReader(COHORT.open())}
 inv=list(csv.DictReader(INV.open()));fingerprints={(r['nrows'],r['ncols'],r['nnz']):r['matrix'] for r in inv}
 idx=get(INDEX);homes=[]
 for href in links(idx):
  u=urljoin(INDEX,href)
  if '/MatrixMarket/data/' in u and u.endswith('.html') and u not in homes:homes.append(u)
 print('NIST home pages',len(homes),flush=True)
 def discover(pair):
  i,u=pair
  try:
   h=get(u);downloads=[urljoin(u,x) for x in links(h) if x.lower().endswith('.mtx.gz') and 'rhs' not in x.lower()]
   if not downloads:return i,u,'','NO_MATRIX_LINK'
   return i,u,downloads[0],''
  except Exception as e:return i,u,'',f'DISCOVERY:{type(e).__name__}:{e}'
 discovered=[]
 with ThreadPoolExecutor(max_workers=6) as ex:
  fut=[ex.submit(discover,x) for x in enumerate(homes,1)]
  for f in as_completed(fut):discovered.append(f.result())
 discovered.sort()
 rows=[]
 for i,home,url,error in discovered:
  name=Path(url).name[:-7] if url else Path(home).stem
  prior=old.get(home)
  if prior and prior['status'] in ('ELIGIBLE','DUPLICATE_891','UNSUPPORTED') and Path(prior.get('cache_path') or '/nonexistent').exists():
   rows.append(prior);continue
  row={k:'' for k in FIELDS};row.update(index=i,nist_name=name,normalized_name=norm(name),home_url=home,download_url=url)
  if error:row.update(status='DOWNLOAD_FAILED',reason=error);rows.append(row);atomic(manifest,rows);continue
  try:
   compressed=get(url);raw=gzip.decompress(compressed);m,n,z,field,sym=metadata(raw)
   sha=hashlib.sha256(raw).hexdigest();row.update(nrows=m,ncols=n,stored_nnz=z,field=field,symmetry=sym,sha256=sha,download_bytes=len(compressed))
   reason='';match=''
   if norm(name) in cohort_names:
    status='DUPLICATE_891';reason='normalized_name';match=next((r['matrix'] for r in inv if norm(r['matrix'])==norm(name)),'name_match')
   elif (str(m),str(n),str(z)) in fingerprints:
    status='DUPLICATE_891';reason='dimensions_stored_nnz';match=fingerprints[(str(m),str(n),str(z))]
   elif m!=n:status='UNSUPPORTED';reason='rectangular'
   elif field not in ('real','integer'):status='UNSUPPORTED';reason=f'field={field}'
   else:
    status='ELIGIBLE';dest=CACHE/f'{name}.mtx'
    if not dest.exists():dest.write_bytes(raw)
    row['cache_path']=str(dest)
   row.update(status=status,reason=reason,dedup_match=match)
  except Exception as e:row.update(status='DOWNLOAD_FAILED',reason=f'{type(e).__name__}:{e}')
  rows.append(row);atomic(manifest,rows)
  if i%25==0:print(f'processed {i}/{len(discovered)}',flush=True)
 atomic(manifest,rows)
 counts={s:sum(r['status']==s for r in rows) for s in sorted({r['status'] for r in rows})}
 print('COMPLETE',counts,flush=True)

if __name__=='__main__':main()
