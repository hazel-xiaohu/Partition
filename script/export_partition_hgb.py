#!/usr/bin/env python3
"""Export sklearn HistGradientBoosting residual models as a C++ header.

The generated backend checks a per-kernel required-feature mask.  If the
symbolic candidate extractor cannot provide every feature used by a model,
the residual stays disabled and the analytical baseline remains active.
"""
import argparse
from pathlib import Path

import joblib


FEATURES = [
    "block_size", "replay_block_rows", "replay_block_cols",
    "replay_nnz_input_0", "replay_nnz_input_1", "replay_nnz_input_2",
    "replay_nnz_output_0", "replay_nnz_output_1", "replay_num_macs",
    "replay_num_divisions", "replay_operation_count_v2",
    "replay_row_nnz_mean", "replay_row_nnz_max", "replay_row_nnz_cv",
    "replay_row_nnz_max_mean_ratio", "replay_row_empty_fraction",
    "replay_col_nnz_mean", "replay_col_nnz_max", "replay_col_nnz_cv",
    "replay_col_nnz_max_mean_ratio", "replay_col_empty_fraction",
    "replay_work_mean", "replay_work_max", "replay_work_cv",
    "replay_work_max_mean_ratio", "replay_active_work_fraction",
    "replay_density_input_0", "replay_density_input_1", "replay_density_input_2",
    "replay_value_bytes_est", "replay_index_bytes_est", "replay_pointer_bytes_est",
    "replay_output_write_bytes_est", "replay_dense_workspace_bytes_est",
    "replay_base_bytes_est", "replay_index_value_byte_ratio",
    "replay_reuse_factor_est", "replay_block_csc_index_gap_mean",
    "replay_block_csc_index_gap_cv", "replay_block_csc_consecutive_fraction",
    "replay_derived_csr_index_gap_mean", "replay_derived_csr_index_gap_cv",
    "replay_derived_csr_consecutive_fraction", "replay_active_rows",
    "replay_active_cols", "replay_ssssm_bin_1", "replay_ssssm_bin_2",
    "replay_ssssm_bin_3", "replay_ssssm_bin_4", "replay_ssssm_bin_5",
    "replay_ssssm_bin_6", "replay_ssssm_bin_7", "replay_ssssm_bin_8",
    "replay_ssssm_bin_9", "replay_ssssm_bin_10",
    "replay_ssssm_nonempty_bins", "replay_ssssm_max_bin_fraction",
    "replay_ssssm_sparse_launches_est",
    "replay_aspect_ratio", "replay_min_dimension", "replay_max_dimension",
]
KERNEL_ID = {
    "GETRF": 0, "GESSM": 1, "TSTRF": 2,
    "SSSSM_dense": 3, "SSSSM_sparse": 4,
}


def load_model(path):
    bundle = joblib.load(path)
    model = bundle.get("residual_model", bundle.get("model"))
    if model is None or not hasattr(model, "_predictors"):
        raise ValueError(f"{path}: not an sklearn HistGradientBoosting model")
    names = bundle["features"]
    indices = []
    for name in names:
        if name == "replay_main_dimension":
            indices.append(0)  # online PPF_BLOCK_SIZE is the launch main dimension
            continue
        if name not in FEATURES:
            raise ValueError(f"{path}: unsupported feature {name}")
        indices.append(FEATURES.index(name))
    return model, indices


def main():
    ap = argparse.ArgumentParser()
    for name in KERNEL_ID:
        ap.add_argument(f"--{name.lower().replace('_', '-')}")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    supplied = {}
    for name in KERNEL_ID:
        value = getattr(args, name.lower())
        if value:
            supplied[name] = load_model(Path(value))
    if not supplied:
        raise SystemExit("at least one model must be supplied")

    lines = [
        "#ifndef PANGULU_PARTITION_HGB_GENERATED_H",
        "#define PANGULU_PARTITION_HGB_GENERATED_H",
        "#define PANGULU_PARTITION_HGB_AVAILABLE 1",
        "typedef struct { double value, threshold; int feature, left, right; "
        "unsigned char missing_left, leaf; } pangulu_partition_hgb_node;",
    ]
    model_meta = {}
    for name, (model, feature_map) in supplied.items():
        kid = KERNEL_ID[name]
        nodes, offsets = [], [0]
        for iteration in model._predictors:
            tree = iteration[0].nodes
            base = len(nodes)
            for node in tree:
                local_feature = int(node["feature_idx"])
                nodes.append((
                    float(node["value"]), float(node["num_threshold"]),
                    feature_map[local_feature] if not node["is_leaf"] else 0,
                    base + int(node["left"]), base + int(node["right"]),
                    int(node["missing_go_to_left"]), int(node["is_leaf"]),
                ))
            offsets.append(len(nodes))
        array = f"pangulu_hgb_nodes_{kid}"
        lines.append(f"static const pangulu_partition_hgb_node {array}[]={{")
        lines.extend(
            f"{{{v:.17g},{t:.17g},{f},{l},{r},{ml},{leaf}}},"
            for v, t, f, l, r, ml, leaf in nodes
        )
        lines.append("};")
        lines.append(
            f"static const int pangulu_hgb_offsets_{kid}[]={{"
            + ",".join(map(str, offsets)) + "};"
        )
        required = sum(1 << i for i in feature_map)
        model_meta[kid] = (
            array, f"pangulu_hgb_offsets_{kid}", len(offsets) - 1,
            float(model._baseline_prediction[0, 0]), required,
        )

    masks = [model_meta.get(i, ("", "", 0, 0, 0))[4] for i in range(5)]
    lines.append(
        "static const uint64_t pangulu_hgb_required_mask[5]={"
        + ",".join(f"UINT64_C({x})" for x in masks) + "};"
    )
    lines.extend([
        "static inline int pangulu_partition_hgb_ready(int k,uint64_t mask){",
        " return k>=0&&k<5&&pangulu_hgb_required_mask[k]!=0&&"
        "(mask&pangulu_hgb_required_mask[k])==pangulu_hgb_required_mask[k];}",
        "static inline double pangulu_partition_hgb_predict(int k,const double*x){",
        " const pangulu_partition_hgb_node*n=0; const int*o=0; int trees=0; double y=0;",
        " switch(k){",
    ])
    for kid, (array, offsets, trees, baseline, _) in sorted(model_meta.items()):
        lines.append(
            f" case {kid}: n={array};o={offsets};trees={trees};"
            f"y={baseline:.17g};break;"
        )
    lines.extend([
        " default:return 0.0;}",
        " for(int t=0;t<trees;t++){int i=o[t];while(!n[i].leaf){double v=x[n[i].feature];"
        "int left=isnan(v)?n[i].missing_left:(v<=n[i].threshold);"
        "i=left?n[i].left:n[i].right;}y+=n[i].value;}return y;}",
        "#endif",
        "",
    ])
    Path(args.output).write_text("\n".join(lines))


if __name__ == "__main__":
    main()
