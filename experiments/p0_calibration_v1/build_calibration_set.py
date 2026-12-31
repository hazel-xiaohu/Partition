#!/usr/bin/env python3
"""Build the frozen 16-matrix cross-platform P0 calibration manifest."""
import argparse,csv,hashlib
from pathlib import Path

CORE=('nd24k','F2','NotreDame_www','rajat10','powersim','g7jac100')
ADDED=('vibrobox','lhr17c','TEM27623','viscorocks','ABACUS_shell_ud',
       'imagesensor','thermomech_dK','soc-sign-Slashdot081106','delaunay_n17','bundle1')

def read(path,encoding=None):
 with open(path,newline='',encoding=encoding) as f:return list(csv.DictReader(f))
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 q=argparse.ArgumentParser();q.add_argument('--allowlist',required=True);q.add_argument('--core-manifest',required=True);q.add_argument('--external-manifest',required=True);q.add_argument('--formal33',required=True);q.add_argument('--profiling25',required=True);q.add_argument('--output',required=True);a=q.parse_args()
 allow={r['name']:r for r in read(a.allowlist,'utf-8-sig')};core={r['name']:r for r in read(a.core_manifest)};ext={r['name']:r for r in read(a.external_manifest)}
 formal={r['matrix'] for r in read(a.formal33)};prof={r['Name'] for r in read(a.profiling25)};rows=[]
 for index,name in enumerate(CORE+ADDED,1):
  src=core[name] if name in CORE else ext[name];meta=allow[name];path=Path(src['path']).resolve()
  if not path.is_file():raise RuntimeError(f'missing {path}')
  if name in formal or name in prof:raise RuntimeError(f'overlap: {name}')
  actual=sha(path)
  if actual!=src['sha256']:raise RuntimeError(f'hash mismatch: {name}')
  role='development_core' if name in CORE else 'expanded_calibration'
  rows.append({'calibration_index':index,'role':role,'original_split':meta['split'],'group':meta['group'],'name':name,'full_name':meta['full_name'],'kind':meta['kind'],'structural_archetype':meta['structural_archetype'],'nrows':meta['nrows'],'ncols':meta['ncols'],'catalog_nnz':meta['nnz'],'density':meta['density'],'avg_nnz_per_row':meta['avg_nnz_per_row'],'is_binary':meta['is_binary'],'is_2d3d':meta['is_2d3d'],'is_posdef':meta['is_posdef'],'pattern_symmetry':meta['pattern_symmetry'],'numerical_symmetry':meta['numerical_symmetry'],'matrix_path':str(path),'matrix_sha256':actual,'original_banner':src['original_banner'],'pattern_to_real_ones':src['pattern_to_real_ones'],'download_url':src['download_url'],'source_snapshot_url':meta['source_snapshot_url'],'source_snapshot_sha256':meta['source_snapshot_sha256'],'formal33_overlap':0,'profiling25_overlap':0,'selection_reason':'pre-existing validation core' if name in CORE else 'different SuiteSparse group/kind; bounded size; locally normalized and hashed'})
 out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
 with out.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(f'wrote {out}: {len(rows)} matrices, {len({r["group"] for r in rows})} groups, {len({r["kind"] for r in rows})} kinds')
if __name__=='__main__':main()
