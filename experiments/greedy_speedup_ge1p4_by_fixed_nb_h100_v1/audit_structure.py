#!/usr/bin/env python3
"""Audit numeric Matrix Market values and empty rows for greedy screening."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/output/Partition")
ART = ROOT / "artifacts/greedy_speedup_ge1p4_by_fixed_nb_h100_v1"
NBS = tuple(range(2048, 16385, 2048))
TARGET = 3
MIN_SPEEDUP = 1.4


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def atomic_csv(path, rows, fields):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def index_matrices():
    roots = [
        ART / "matrices",
        ROOT / "artifacts/fixed_nb_oracle_balanced40_h100_v1",
        ROOT / "artifacts/case_study16_candidate_download_20260814/matrices",
        ROOT / "test/exhaustic",
        Path("/output/LBLU-main/matrix"),
        Path("/output/PanguLU-main/matrix"),
        Path("/output/Profiliing/matrix"),
    ]
    result = {}
    for root in roots:
        if root.exists():
            for path in root.rglob("*.mtx"):
                if path.is_file() and path.stat().st_size > 0:
                    result.setdefault(path.stem, path)
    return result


def inspect(path):
    result = {
        "matrix_market_field": "", "matrix_market_symmetry": "",
        "nrows": "", "ncols": "", "declared_nnz": "", "parsed_nnz": "",
        "empty_rows": "", "numeric_real_or_integer": 0,
        "no_empty_rows": 0, "structure_eligible": 0,
        "structure_audit_status": "FAILED",
    }
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            header = handle.readline().strip().split()
            if len(header) != 5 or header[0].lower() != "%%matrixmarket":
                raise ValueError("invalid Matrix Market header")
            _, obj, storage, field, symmetry = [token.lower() for token in header]
            result["matrix_market_field"] = field
            result["matrix_market_symmetry"] = symmetry
            result["numeric_real_or_integer"] = int(field in ("real", "integer"))
            if obj != "matrix" or storage != "coordinate":
                raise ValueError(f"unsupported {obj}/{storage}")
            line = handle.readline()
            while line and (not line.strip() or line.lstrip().startswith("%")):
                line = handle.readline()
            nrows, ncols, declared = map(int, line.split()[:3])
            result.update(nrows=nrows, ncols=ncols, declared_nnz=declared)
            active = bytearray(nrows)
            parsed = 0
            for line in handle:
                if not line.strip() or line.lstrip().startswith("%"):
                    continue
                tokens = line.split()
                row, col = int(tokens[0]) - 1, int(tokens[1]) - 1
                if not (0 <= row < nrows and 0 <= col < ncols):
                    raise ValueError("coordinate outside dimensions")
                active[row] = 1
                if symmetry != "general" and row != col and col < nrows:
                    active[col] = 1
                parsed += 1
            result["parsed_nnz"] = parsed
            if parsed != declared:
                raise ValueError(f"NNZ mismatch {declared}!={parsed}")
            empty = nrows - sum(active)
            result["empty_rows"] = empty
            result["no_empty_rows"] = int(empty == 0)
            result["structure_eligible"] = int(
                result["numeric_real_or_integer"] and result["no_empty_rows"])
            result["structure_audit_status"] = "OK"
    except Exception as error:
        result["structure_audit_status"] = f"FAILED: {error}"
    return result


def main():
    rows = read_csv(ART / "screening_results.csv")
    index = index_matrices()
    audited = []
    for row in rows:
        raw = row.get("matrix_path", "")
        path = Path(raw) if raw else index.get(row["matrix"])
        if path and path.is_file():
            audit = inspect(path)
            path_text = str(path)
        else:
            audit = {"structure_audit_status": "MISSING_MATRIX", "structure_eligible": 0}
            path_text = ""
        try:
            speedup = float(row.get("speedup_fixed_over_greedy", ""))
        except ValueError:
            speedup = float("nan")
        eligible = int(row.get("greedy_status") == "OK"
                       and audit.get("structure_eligible") == 1
                       and speedup >= MIN_SPEEDUP)
        audited.append({**row, **audit, "audited_matrix_path": path_text,
                        "eligible_qualified_ge_1p4": eligible})
    fields = list(audited[0]) if audited else ["matrix"]
    atomic_csv(ART / "screening_results_structural_audit.csv", audited, fields)

    qualified = defaultdict(list)
    for row in audited:
        if row["eligible_qualified_ge_1p4"]:
            qualified[int(row["oracle_nb"])].append(row)
    selected = []
    progress = []
    for nb in NBS:
        candidates = sorted(qualified[nb], key=lambda row: (
            -float(row["speedup_fixed_over_greedy"]), row["matrix"]))
        for rank, row in enumerate(candidates[:TARGET], 1):
            selected.append({"rank_in_bucket": rank, **row})
        progress.append({
            "oracle_nb": nb, "eligible_qualified": len(candidates),
            "selected": min(TARGET, len(candidates)), "target": TARGET,
            "remaining": max(0, TARGET - len(candidates)),
            "greedy_screened": sum(int(row["oracle_nb"]) == nb for row in audited),
            "structure_ineligible": sum(
                int(row["oracle_nb"]) == nb and row.get("structure_eligible") != 1
                for row in audited),
        })
    selected_fields = ["rank_in_bucket"] + fields
    atomic_csv(ART / "eligible_selected_3_per_nb.csv", selected, selected_fields)
    progress_fields = ["oracle_nb", "eligible_qualified", "selected", "target",
                       "remaining", "greedy_screened", "structure_ineligible"]
    atomic_csv(ART / "eligible_bucket_progress.csv", progress, progress_fields)
    state = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "criteria": {"minimum_speedup": MIN_SPEEDUP,
                     "matrix_market_fields": ["real", "integer"],
                     "empty_rows": 0},
        "complete": all(row["remaining"] == 0 for row in progress),
        "progress": progress,
    }
    (ART / "eligible_progress.json").write_text(
        json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
