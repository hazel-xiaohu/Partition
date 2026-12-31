#!/usr/bin/env python3
"""Generate model-independent DP references for HTC_336_4438.

The objective uses only Matrix Market sparsity: row/column work, interval-internal
nonzeros, interval width, and edge crossings at cut boundaries.  It never calls
the learned partition cost model.
"""
import csv
import hashlib
import json
import math
import os
import random
from pathlib import Path

ROOT = Path('/output/Partition')
SRC = ROOT / 'artifacts/large_matrix_greedy_quality_h100_v1'
NAME = os.environ.get('TARGET_MATRIX','HTC_336_4438')
OUT = (ROOT / 'artifacts/dp_reference_htc336_h100_v1' if NAME == 'HTC_336_4438'
       else ROOT / 'artifacts/dp_reference_large12_h100_v1' / NAME)
P = 2048
MAX_WIDTH = 8
TOP_L = 32
RANDOM_SEEDS = 512

def ptr_text(path):
    return ';'.join(map(str, path))

def read_matrix(path):
    with path.open() as f:
        banner = f.readline().strip().lower()
        if not banner.startswith('%%matrixmarket matrix coordinate'):
            raise ValueError('coordinate Matrix Market input required')
        line = f.readline()
        while line.startswith('%'):
            line = f.readline()
        nrows, ncols, declared = map(int, line.split())
        entries = []
        for line in f:
            if not line.strip() or line.startswith('%'): continue
            fields = line.split()
            entries.append((int(fields[0])-1, int(fields[1])-1))
    if len(entries) != declared:
        raise ValueError(f'nnz mismatch: declared {declared}, read {len(entries)}')
    if nrows != ncols:
        raise ValueError('square matrix required')
    return nrows, entries

def structural_edges(n, entries):
    blocks = (n + P - 1) // P
    grid = [[0] * blocks for _ in range(blocks)]
    row = [0] * blocks; col = [0] * blocks
    diff = [0] * (blocks + 1)
    for r, c in entries:
        br = min(r // P, blocks-1); bc = min(c // P, blocks-1)
        grid[br][bc] += 1; row[br] += 1; col[bc] += 1
        lo, hi = sorted((br, bc))
        if lo < hi:
            diff[lo+1] += 1; diff[hi+1] -= 1
    crossing = [0] * (blocks + 1)
    cur = 0
    for b in range(1, blocks):
        cur += diff[b]; crossing[b] = cur
    rowpre = [0]; colpre = [0]
    for x in row: rowpre.append(rowpre[-1] + x)
    for x in col: colpre.append(colpre[-1] + x)
    # 2-D prefix sum for interval-internal nnz.
    pref = [[0] * (blocks + 1) for _ in range(blocks + 1)]
    for i in range(blocks):
        acc = 0
        for j in range(blocks):
            acc += grid[i][j]
            pref[i+1][j+1] = pref[i][j+1] + acc
    total = max(1, len(entries))
    edges = {}
    for i in range(blocks):
        for j in range(i+1, min(blocks, i+MAX_WIDTH)+1):
            internal = pref[j][j] - pref[i][j] - pref[j][i] + pref[i][i]
            incident = rowpre[j]-rowpre[i] + colpre[j]-colpre[i]
            # Independent structural work proxy. Internal entries are reused by
            # both triangular sides and therefore receive one extra unit.
            work = incident + internal
            width = j-i
            cut = 0 if j == blocks else crossing[j]
            edges[(i,j)] = (float(work), float(width), float(cut))
    return blocks, crossing, edges

def top_l_fixed_k(blocks, edges, k, limit=TOP_L):
    # Scalar objective normalized for this fixed K.  All terms are structural.
    total_work = edges[(0, min(MAX_WIDTH, blocks))][0]
    # Use sum of one-block incident work as a stable total scale.
    total_work = sum(edges[(i,i+1)][0] for i in range(blocks))
    target_work = total_work / k
    target_width = blocks / k
    max_cut = max(1.0, max(v[2] for v in edges.values()))
    states = [[[] for _ in range(blocks+1)] for _ in range(k+1)]
    states[0][0] = [(0.0, (0,))]
    for used in range(1, k+1):
        lo_j = used
        hi_j = min(blocks, used*MAX_WIDTH)
        for j in range(lo_j, hi_j+1):
            cand = []
            for i in range(max(used-1, j-MAX_WIDTH), j):
                work, width, cut = edges[(i,j)]
                edge_cost = (work/target_work)**2 + (width/target_width)**2 + cut/(max_cut*k)
                for score, path in states[used-1][i]:
                    cand.append((score+edge_cost, path+(j,)))
            cand.sort(key=lambda z:(z[0],z[1]))
            states[used][j] = cand[:limit]
    return states[k][blocks]

def pareto_prune(candidates, limit, lam):
    # Candidates are (a,b,c,path), all objectives minimized.
    unique = {}
    for x in candidates:
        unique.setdefault(x[3], x)
    ordered = sorted(unique.values(), key=lambda x:(x[0],x[1],x[2],x[3]))
    front = []
    for x in ordered:
        dominated = False
        for y in front:
            if y[0] <= x[0] and y[1] <= x[1] and y[2] <= x[2]:
                dominated = True; break
        if not dominated:
            front = [y for y in front if not (x[0] <= y[0] and x[1] <= y[1] and x[2] <= y[2])]
            front.append(x)
    if len(front) <= limit: return front
    # Lambda changes which capped region of the Pareto front survives.
    return sorted(front, key=lambda x:(x[0]+x[1]+lam*x[2],x[3]))[:limit]

def lagrangian_pareto(blocks, edges, lam, limit=TOP_L):
    total_work = sum(edges[(i,i+1)][0] for i in range(blocks))
    max_cut = max(1.0, max(v[2] for v in edges.values()))
    states = [[] for _ in range(blocks+1)]
    states[0] = [(0.0,0.0,0.0,(0,))]
    for j in range(1, blocks+1):
        cand = []
        for i in range(max(0,j-MAX_WIDTH),j):
            work,width,cut = edges[(i,j)]
            da=(work/total_work)**2; db=(width/blocks)**2; dc=cut/max_cut
            for a,b,c,path in states[i]: cand.append((a+da,b+db,c+dc,path+(j,)))
        states[j] = pareto_prune(cand,limit,lam)
    return states[blocks]

def random_dp(blocks, edges, seed):
    rng = random.Random(seed)
    total_work = sum(edges[(i,i+1)][0] for i in range(blocks))
    max_cut = max(1.0, max(v[2] for v in edges.values()))
    dp = [math.inf]*(blocks+1); paths=[None]*(blocks+1)
    dp[0]=0.0; paths[0]=(0,)
    # Random log weights plus edge-specific Gumbel perturbation.
    wa=10**rng.uniform(-1,1); wb=10**rng.uniform(-1,1); wc=10**rng.uniform(-2,1)
    for j in range(1,blocks+1):
        for i in range(max(0,j-MAX_WIDTH),j):
            work,width,cut=edges[(i,j)]
            base=wa*(work/total_work)**2+wb*(width/blocks)**2+wc*cut/max_cut
            u=min(1-1e-12,max(1e-12,rng.random())); g=-math.log(-math.log(u))
            score=dp[i]+base*(1.0+0.15*g)
            if score < dp[j]: dp[j]=score;paths[j]=paths[i]+(j,)
    return dp[blocks],paths[blocks]

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    item=next(x for x in csv.DictReader((SRC/'inventory.csv').open()) if x['matrix']==NAME)
    matrix=Path(item['matrix_path'])
    if not matrix.exists():
        matrix=ROOT/'artifacts/generality835_main_structure_h100_cuda12_1_v1/matrix_cache'/f'{NAME}.mtx'
    n,entries=read_matrix(matrix)
    blocks,crossing,edges=structural_edges(n,entries)
    if blocks != int(item['base_blocks']): raise ValueError((blocks,item['base_blocks']))
    records=[]
    def add(source, detail, score, block_path):
        ptr=tuple(min(n,b*P) for b in block_path)
        records.append({'source':source,'detail':detail,'objective':score,'groups':len(ptr)-1,'ptr':ptr_text(ptr)})

    # 16 unique K values, geometrically spread over the legal [ceil(B/8), B].
    kmin=math.ceil(blocks/MAX_WIDTH)
    ks=[]
    for t in range(64):
        k=round(kmin*(blocks/kmin)**(t/63))
        if k not in ks: ks.append(k)
    pick=[ks[round(i*(len(ks)-1)/15)] for i in range(16)]
    pick=list(dict.fromkeys(pick))
    if len(pick)!=16: raise RuntimeError(f'failed to form 16 K values: {pick}')
    for k in pick:
        for rank,(score,path) in enumerate(top_l_fixed_k(blocks,edges,k),1):
            add('fixed_k_dp',f'K={k};rank={rank}',score,path)

    lambdas=[10**(-3+6*i/31) for i in range(32)]
    for li,lam in enumerate(lambdas):
        for rank,(a,b,c,path) in enumerate(lagrangian_pareto(blocks,edges,lam),1):
            add('lagrangian_pareto_dp',f'lambda_index={li};lambda={lam:.12g};rank={rank}',a+b+lam*c,path)

    for seed in range(RANDOM_SEEDS):
        score,path=random_dp(blocks,edges,seed)
        add('random_perturbation_dp',f'seed={seed}',score,path)

    # Existing beam candidates are included in full, without model top-64 filtering.
    for row in csv.DictReader((SRC/NAME/'beam_w512.csv').open()):
        records.append({'source':'beam512','detail':f'model_rank={row["rank"]}',
                        'objective':row['predicted_ms'],'groups':row['groups'],'ptr':row['ptr']})
    greedy=next(x for x in csv.DictReader((SRC/'greedy_candidates.csv').open()) if x['matrix']==NAME)
    records.append({'source':'greedy','detail':'published_greedy','objective':'',
                    'groups':greedy['selected_blocks'],'ptr':greedy['ptr']})

    # Exact-ptr deduplication while retaining every provenance label.
    merged={}
    for r in records:
        p=r['ptr']
        if p not in merged:
            merged[p]={'candidate_id':len(merged),'primary_source':r['source'],'sources':[r['source']],
                       'details':[r['detail']],'groups':r['groups'],'ptr':p}
        else:
            if r['source'] not in merged[p]['sources']: merged[p]['sources'].append(r['source'])
            merged[p]['details'].append(r['detail'])
    rows=[]
    for r in merged.values():
        rows.append({**r,'sources':'|'.join(r['sources']),'details':'|'.join(r['details'])})
    fields=['candidate_id','primary_source','sources','details','groups','ptr']
    with (OUT/'candidate_pool.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows([{k:r[k] for k in fields} for r in rows])
    counts={}
    for source in ('greedy','beam512','fixed_k_dp','lagrangian_pareto_dp','random_perturbation_dp'):
        counts[source]=sum(source in r['sources'].split('|') for r in rows)
    meta={'matrix':NAME,'matrix_path':str(matrix),'n':n,'nnz':len(entries),'base_nb':P,
          'base_blocks':blocks,'max_width':MAX_WIDTH,'fixed_k_values':pick,'top_l':TOP_L,
          'lambda_values':lambdas,'random_seeds':RANDOM_SEEDS,'source_membership_after_dedup':counts,
          'raw_records':len(records),'unique_ptrs':len(rows),
          'objective_independence':'raw Matrix Market sparsity only; learned cost model not called',
          'matrix_sha256':hashlib.sha256(matrix.read_bytes()).hexdigest()}
    (OUT/'generation_config.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta,indent=2))

if __name__=='__main__': main()
