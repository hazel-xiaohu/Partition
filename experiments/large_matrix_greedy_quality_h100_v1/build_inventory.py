#!/usr/bin/env python3
import csv, glob, re
from pathlib import Path

ROOT=Path('/output/Partition')
OUT=ROOT/'artifacts/large_matrix_greedy_quality_h100_v1'
NAMES='Trefethen_20000b a2nnsnsl Ga3As3H12 t3dl_e a0nsdsil rajat21 lowThrust_6 c-55 jan99jac060sc bodyy5 webbase-1M delaunay_n17 HTC_336_4438 tmt_sym va2010 epb3 cz40948 thermal2 thermomech_TC'.split()

def schemes(blocks, max_width=8):
    x=[0]*(blocks+1);x[0]=1
    for i in range(1,blocks+1):x[i]=sum(x[max(0,i-max_width):i])
    return x[blocks]

def locate(name):
    for f in ROOT.glob('artifacts/**/*.csv'):
        try:
            with f.open(errors='ignore') as h:
                r=csv.DictReader(h)
                if not r.fieldnames or 'matrix' not in r.fieldnames or 'matrix_path' not in r.fieldnames:continue
                for row in r:
                    if row.get('matrix')==name and row.get('matrix_path') and Path(row['matrix_path']).exists():return row['matrix_path']
        except (OSError,csv.Error):pass
    matches=list(ROOT.glob(f'artifacts/**/{name}.mtx'))
    return str(matches[0]) if matches else ''

def blocks_from_logs(name):
    for f in ROOT.glob('artifacts/**/*.log'):
        if name not in str(f):continue
        try:s=f.read_text(errors='ignore')
        except OSError:continue
        m=re.search(r'base_blocks=(\d+)',s)
        if m:return int(m.group(1))
    return None

rows=[]
for name in NAMES:
    blocks=blocks_from_logs(name); count=schemes(blocks) if blocks else None
    if count is None:tier='missing'
    elif count<=1_000_000:tier='direct_exhaustive'
    elif count<=1_000_000_000_000:tier='branch_and_bound'
    else:tier='bounded_quality'
    rows.append(dict(matrix=name,matrix_path=locate(name),base_nb=2048,max_width=8,
                     base_blocks=blocks,legal_schemes=count,tier=tier))
OUT.mkdir(parents=True,exist_ok=True)
with (OUT/'inventory.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
