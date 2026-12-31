#!/usr/bin/env python3
"""Build the evidence-backed 891-matrix role inventory for the TACO supplement."""

import csv
import json
from pathlib import Path

ROOT = Path("/output/Partition")
OUT = ROOT / "artifacts" / "taco_revision_supplement_20260917"
FIXED7 = ROOT / "artifacts/h100_native_891_fixed7_cuda12_1_v1/h100_native_891_fixed7_times.csv"
PROFILE_FOLDS = Path("/output/Profiliing/artifacts/platforms/H100_SXM_80GB/profile30_add_nd24k_v1/model_ready_v4_1_profile30/shared_matrix_folds.csv")
UNSEEN = Path("/output/Profiliing/artifacts/platforms/H100_SXM_80GB/unseen10_random840_profile30_v2_no_duplicate_chimera/selected10.csv")

CASE16 = {
    "Trefethen_20000b", "a2nnsnsl", "Ga3As3H12", "a0nsdsil", "rajat21",
    "lowThrust_6", "c-55", "jan99jac060sc", "webbase-1M", "delaunay_n17",
    "HTC_336_4438", "tmt_sym", "epb3", "cz40948", "thermal2", "thermomech_TC",
}


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fixed = rows(FIXED7)
    master = {}
    for r in fixed:
        name = r["matrix"]
        master.setdefault(name, {
            "run_index": r["run_index"], "matrix": name, "group": r["group"],
            "nrows": r["nrows"], "ncols": r["ncols"], "nnz": r["nnz"],
        })
    profile_rows = rows(PROFILE_FOLDS)
    profile_names = {r.get("matrix_id") or r.get("matrix") for r in profile_rows}
    unseen_rows = [r for r in rows(UNSEEN) if r.get("status") == "SELECTED"]
    unseen_names = {r["matrix"] for r in unseen_rows}
    all_names = set(master)
    unmatched = {
        "profile30": sorted(profile_names - all_names),
        "unseen10": sorted(unseen_names - all_names),
        "case16": sorted(CASE16 - all_names),
    }
    fieldnames = [
        "run_index", "matrix", "group", "nrows", "ncols", "nnz",
        "in_profile30_model_training", "in_unseen10_prediction_validation",
        "in_case16_parameter_and_case_study", "in_broad835_role",
        "used_for_p_and_max_block_calibration", "used_for_internal_matrix_grouped_cv",
        "used_for_feature_ablation", "used_for_max_num_selection",
        "used_for_search_quality", "used_for_solver_case_analysis",
        "not_used_for_model_training",
    ]
    output = []
    for name, base in sorted(master.items(), key=lambda kv: int(kv[1]["run_index"])):
        p, u, c = name in profile_names, name in unseen_names, name in CASE16
        # Broad-performance role is the complement of the three explicitly named roles.
        b = not (p or u or c)
        output.append({**base,
            "in_profile30_model_training": p,
            "in_unseen10_prediction_validation": u,
            "in_case16_parameter_and_case_study": c,
            "in_broad835_role": b,
            "used_for_p_and_max_block_calibration": True,
            "used_for_internal_matrix_grouped_cv": p,
            "used_for_feature_ablation": p,
            "used_for_max_num_selection": c,
            "used_for_search_quality": c,
            "used_for_solver_case_analysis": c,
            "not_used_for_model_training": not p,
        })
    with (OUT / "matrix_inventory_891.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader(); w.writerows(output)
    sets = {"profile30": profile_names, "unseen10": unseen_names, "case16": CASE16,
            "broad835": {r["matrix"] for r in output if r["in_broad835_role"]}}
    intersections = {}
    keys = list(sets)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            intersections[f"{a}_intersection_{b}"] = sorted(sets[a] & sets[b])
    audit = {
        "master_count": len(master),
        "role_counts": {k: len(v) for k, v in sets.items()},
        "union_count": len(set().union(*sets.values())),
        "unmatched_role_names": unmatched,
        "pairwise_intersections": intersections,
        "role_definition_note": "broad835 is defined here as the complement of profile30, unseen10, and case16 within the 891-record fixed-NB cohort; this definition must be author-confirmed before publication.",
        "sources": {"master": str(FIXED7), "profile30": str(PROFILE_FOLDS), "unseen10": str(UNSEEN)},
    }
    (OUT / "matrix_inventory_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
