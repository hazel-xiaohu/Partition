#!/usr/bin/env python3
"""Export the frozen H100 online-safe-v4.1 XGBoost residuals to C."""
import argparse
import json
from pathlib import Path

import joblib


TARGETS = ("GETRF", "GESSM", "TSTRF", "SSSSM_dense")
KERNEL_ID = {name: index for index, name in enumerate(TARGETS)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    model_dir = Path(args.model_dir)
    lines = [
        "#ifndef PANGULU_PARTITION_XGBOOST_V4_1_GENERATED_H",
        "#define PANGULU_PARTITION_XGBOOST_V4_1_GENERATED_H",
        '#define PANGULU_PARTITION_XGBOOST_V4_1_HARDWARE_ID "H100_SXM_80GB"',
        "typedef struct { double value, threshold; int feature, left, right; unsigned char missing_left, leaf; } pangulu_partition_xgb_v4_1_node;",
    ]
    metadata = {}
    for target in TARGETS:
        path = model_dir / f"{target}.roofline_xgboost_v4_1.joblib"
        bundle = joblib.load(path)
        if bundle.get("schema") != "roofline_xgboost_v4.1":
            raise RuntimeError(f"{path}: wrong schema")
        if bundle.get("hardware_id") != "H100_SXM_80GB":
            raise RuntimeError(f"{path}: wrong hardware")
        model = bundle["model"]
        config = json.loads(model.get_booster().save_config())
        base_score = float(config["learner"]["learner_model_param"]["base_score"])
        raw = json.loads(model.get_booster().save_raw(raw_format="json"))
        raw_trees = raw["learner"]["gradient_booster"]["model"]["trees"]
        nodes, roots = [], []
        for tree in raw_trees:
            base = len(nodes)
            roots.append(base)
            for index, left in enumerate(tree["left_children"]):
                right = int(tree["right_children"][index])
                leaf = int(left) < 0
                nodes.append((
                    float(tree["split_conditions"][index]) if leaf else 0.0,
                    0.0 if leaf else float(tree["split_conditions"][index]),
                    -1 if leaf else int(tree["split_indices"][index]),
                    -1 if leaf else base + int(left),
                    -1 if leaf else base + right,
                    0 if leaf else int(tree["default_left"][index]), int(leaf),
                ))
        kid = KERNEL_ID[target]
        lines.append(f"static const pangulu_partition_xgb_v4_1_node pangulu_xgb_v4_1_nodes_{kid}[]={{")
        lines.extend(
            f"{{{v:.17g},{t:.17g},{f},{l},{r},{ml},{leaf}}},"
            for v, t, f, l, r, ml, leaf in nodes
        )
        lines.append("};")
        lines.append(f"static const int pangulu_xgb_v4_1_roots_{kid}[]={{" + ",".join(map(str, roots)) + "};")
        scale = bundle["baseline_scale"]
        coef = bundle["baseline_coef"]
        metadata[kid] = (len(roots), base_score, len(bundle["features"]), scale, coef)
    lines.append("static inline double pangulu_partition_xgb_v4_1_residual(int k,const double*x){")
    lines.append(" const pangulu_partition_xgb_v4_1_node*n=0;const int*r=0;int trees=0;double y=0;")
    lines.append(" switch(k){")
    for kid, (trees, base, _, _, _) in metadata.items():
        lines.append(f" case {kid}:n=pangulu_xgb_v4_1_nodes_{kid};r=pangulu_xgb_v4_1_roots_{kid};trees={trees};y={base:.17g};break;")
    lines.append(" default:return 0.0;}")
    lines.append(" for(int t=0;t<trees;t++){int i=r[t];while(!n[i].leaf){double v=x[n[i].feature];int go_left=isnan(v)?n[i].missing_left:((float)v<(float)n[i].threshold);i=go_left?n[i].left:n[i].right;}y+=n[i].value;}return y;}")
    lines.append("static const int pangulu_partition_xgb_v4_1_feature_count[4]={" + ",".join(str(metadata[i][2]) for i in range(4)) + "};")
    lines.append("static const double pangulu_partition_xgb_v4_1_roofline[4][3]={")
    for kid in range(4):
        _, _, _, scale, coef = metadata[kid]
        lines.append(f"{{{float(coef[0]):.17g},{float(coef[1]/scale[0]):.17g},{float(coef[2]/scale[1]):.17g}}},")
    lines.extend(["};", "#endif", ""])
    Path(args.output).write_text("\n".join(lines))


if __name__ == "__main__":
    main()
