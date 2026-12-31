#!/usr/bin/env python3
"""Export existing XGBoost JSON deploy models to a C header for direct-log prediction."""
from __future__ import annotations
import argparse, json
from pathlib import Path
TARGETS=("GETRF","GESSM","TSTRF","SSSSM_dense")
KERNEL_ID={k:i for i,k in enumerate(TARGETS)}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model-dir',required=True)
    ap.add_argument('--manifest',required=True)
    ap.add_argument('--output',required=True)
    args=ap.parse_args()
    model_dir=Path(args.model_dir); manifest=json.load(open(args.manifest))
    lines=[
        '#ifndef PANGULU_PARTITION_XGBOOST_V4_2_DIRECT_LOG_GENERATED_H',
        '#define PANGULU_PARTITION_XGBOOST_V4_2_DIRECT_LOG_GENERATED_H',
        '/* Auto-generated from XGBoost JSON deploy models. Target is log1p(kernel_time_ms). */',
        '#define PANGULU_PARTITION_XGBOOST_V4_2_DIRECT_LOG_HARDWARE_ID "H100_SXM_80GB"',
        'typedef struct { double value, threshold; int feature, left, right; unsigned char missing_left, leaf; } pangulu_partition_xgb_v4_2_node;',
    ]
    meta={}; features={}
    for target in TARGETS:
        model_path=model_dir/f'{target}.xgboost_A_B_C_D_E.json'
        m=json.load(open(model_path))
        booster=m['learner']['gradient_booster']['model']
        cfg=m['learner']['learner_model_param']
        base_score=float(cfg['base_score'])
        trees=booster['trees']
        nodes=[]; roots=[]
        for tree in trees:
            base=len(nodes); roots.append(base)
            for idx,left in enumerate(tree['left_children']):
                right=int(tree['right_children'][idx]); leaf=int(left)<0
                nodes.append((
                    float(tree['split_conditions'][idx]) if leaf else 0.0,
                    0.0 if leaf else float(tree['split_conditions'][idx]),
                    -1 if leaf else int(tree['split_indices'][idx]),
                    -1 if leaf else base+int(left),
                    -1 if leaf else base+right,
                    0 if leaf else int(tree['default_left'][idx]),
                    int(leaf)))
        kid=KERNEL_ID[target]
        lines.append(f'static const pangulu_partition_xgb_v4_2_node pangulu_xgb_v4_2_nodes_{kid}[]={{')
        lines.extend(f'{{{v:.17g},{thr:.17g},{feat},{l},{r},{ml},{leaf}}},' for v,thr,feat,l,r,ml,leaf in nodes)
        lines.append('};')
        lines.append(f'static const int pangulu_xgb_v4_2_roots_{kid}[]={{'+','.join(map(str,roots))+'};')
        flist=manifest['targets'][target]['deploy_model']['features']
        features[target]=flist
        meta[kid]=(len(roots),base_score,len(flist))
    lines.append('static inline double pangulu_partition_xgb_v4_2_direct_log_raw(int k,const double*x){')
    lines.append(' const pangulu_partition_xgb_v4_2_node*n=0;const int*r=0;int trees=0;double y=0;')
    lines.append(' switch(k){')
    for kid,(trees,base,nf) in sorted(meta.items()):
        lines.append(f' case {kid}:n=pangulu_xgb_v4_2_nodes_{kid};r=pangulu_xgb_v4_2_roots_{kid};trees={trees};y={base:.17g};break;')
    lines.append(' default:return -1.0;}')
    lines.append(' for(int t=0;t<trees;t++){int i=r[t];while(!n[i].leaf){double v=x[n[i].feature];int go_left=isnan(v)?n[i].missing_left:((float)v<(float)n[i].threshold);i=go_left?n[i].left:n[i].right;}y+=n[i].value;}return y;}')
    lines.append('static const int pangulu_partition_xgb_v4_2_feature_count[4]={'+','.join(str(meta[i][2]) for i in range(4))+'};')
    lines.append('#endif')
    lines.append('')
    Path(args.output).write_text('\n'.join(lines))
    meta_out=Path(args.output).with_suffix('.features.json')
    meta_out.write_text(json.dumps({'features':features,'source_model_dir':str(model_dir),'source_manifest':str(Path(args.manifest))},indent=2)+'\n')
    print('wrote',args.output)
    print('wrote',meta_out)
if __name__=='__main__': main()
