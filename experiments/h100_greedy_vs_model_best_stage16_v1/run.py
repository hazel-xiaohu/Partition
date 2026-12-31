#!/usr/bin/env python3
"""Select greedy/model-best ptrs with the cost model, then replay each on GPU.

Selection and measurement deliberately use separate PanguLU processes.  The
selection process has PANGULU_PARTITION_UNIFORM_AUDIT_ONLY=1, so no GPU timing
can influence either ptr.  The measurement process replays the exported ptr
through PanguLU's -N/-P manual-partition interface.
"""

import csv
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path("/output/Partition")
ART = ROOT / "artifacts/h100_greedy_vs_model_best_stage16_v1"
EXE = ROOT / "experiments/h100_sptrsv_stage16_cuda12_1_v1/build_dynamic/test/PanguLU_output_matrices"
SOURCE_CSV = ROOT / "artifacts/h100_sptrsv_stage16_cuda12_1_v1/main_structure_greedy_sptrsv_stage_times.csv"
MATRICES = [
    "Trefethen_20000b", "a2nnsnsl", "Ga3As3H12", "a0nsdsil",
    "rajat21", "lowThrust_6", "c-55", "jan99jac060sc", "webbase-1M",
    "delaunay_n17", "HTC_336_4438", "tmt_sym", "epb3", "cz40948",
    "thermal2", "thermomech_TC",
]
# Preserve the classification used by the prior 19-matrix regret experiment.
EXACT = {"Trefethen_20000b", "lowThrust_6", "jan99jac060sc"}
BEAM_WIDTH = 512

RX_NUM = re.compile(r"the numerical time is\s+(\S+)\s+s")
RX_RES = re.compile(r"error is\s+(\S+)")
RX_GREEDY = re.compile(
    r"partition greedy v1:.*?base_blocks=(\d+).*?selected_blocks=(\d+).*?"
    r"candidates=(\d+).*?build=([0-9.eE+-]+) ms search=([0-9.eE+-]+) ms "
    r"predicted=([0-9.eE+-]+) ms"
)
RX_EXACT = re.compile(
    r"partition exhaustive mixed oracle: stopped=(\d+) schemes=(\d+)"
    r"(?: invalid=(\d+)| max_schemes=(\d+))?.*?best_ms=([0-9.eE+-]+) best_groups=(\d+)"
)
RX_BNB = re.compile(r"partition branch-bound backward: proved=(\d+).*?model=(\S+).*?nodes=(\d+).*?leaves=(\d+).*?best_bound_ms=([0-9.eE+-]+) groups=(\d+)")
RX_BEAM = re.compile(
    r"partition beam backward: width=(\d+) finalists=(\d+) model=(\S+) "
    r"two_stage=(\d+) predicted_ms=([0-9.eE+-]+) groups=(\d+)"
)


def matrix_paths():
    rows = list(csv.DictReader(SOURCE_CSV.open()))
    ans = {}
    for name in MATRICES:
        candidates = [Path(r["matrix_path"]) for r in rows if r["matrix"] == name]
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"no existing matrix path for {name}: {candidates}")
        ans[name] = path
    return ans


def run_process(cmd, env, log, timeout):
    start = time.time()
    try:
        p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, timeout=timeout)
        text, rc = p.stdout, p.returncode
    except subprocess.TimeoutExpired as e:
        text = e.stdout or ""
        if isinstance(text, bytes):
            text = text.decode(errors="replace")
        text += "\nTIMEOUT\n"
        rc = 124
    log.write_text(text)
    return text, rc, time.time() - start


def read_ptr(path):
    rows = list(csv.DictReader(path.open()))
    ptr = [int(r["ptr"]) for r in rows]
    if len(ptr) < 2 or ptr[0] != 0 or any(a >= b for a, b in zip(ptr, ptr[1:])):
        raise ValueError(f"invalid ptr in {path}")
    return ptr


def select(name, matrix, method):
    d = ART / name
    d.mkdir(parents=True, exist_ok=True)
    ptr_file = d / f"ptr_{method}.csv"
    log = d / f"select_{method}.log"
    meta_file = d / f"select_{method}.meta.csv"
    if ptr_file.exists() and meta_file.exists():
        return next(csv.DictReader(meta_file.open())), read_ptr(ptr_file)
    if method == "model_best" and name not in EXACT:
        prior = ROOT / "artifacts/large_matrix_greedy_quality_h100_v1" / name / "beam_w512.csv"
        if prior.is_file():
            top = next(csv.DictReader(prior.open()))
            ptr = [int(x) for x in top["ptr"].split(";")]
            with ptr_file.open("w", newline="") as f:
                w = csv.writer(f); w.writerow(["block_index", "ptr"]); w.writerows(enumerate(ptr))
            meta = {"matrix": name, "method": method, "strategy": "beam512_model_best_reused_audit", "status": "OK", "base_blocks": "", "selected_blocks": len(ptr)-1, "candidates": 512, "build_ms": "", "search_ms": "", "predicted_ms": top["predicted_ms"], "selection_wall_s": 0, "ptr": ";".join(map(str, ptr)), "ptr_file": str(ptr_file), "selection_log": str(prior)}
            with meta_file.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=meta.keys()); w.writeheader(); w.writerow(meta)
            return meta, ptr

    env = os.environ.copy()
    env.update({
        "PANGULU_PARTITION_UNIFORM_AUDIT_ONLY": "1",
        "PANGULU_PARTITION_BACKWARD_MODEL": "v4_2",
        "PANGULU_PARTITION_CPU_THREADS": "8",
        "PANGULU_PARTITION_PTR_AUDIT": str(ptr_file),
        "PANGULU_PARTITION_VERBOSE": "0",
    })
    if method == "greedy":
        env["PANGULU_PARTITION_ALGORITHM"] = "greedy_backward_cached"
        strategy = "greedy_backward_exact"
    elif name in EXACT:
        env["PANGULU_PARTITION_ALGORITHM"] = "branch_bound_backward"
        env["PANGULU_PARTITION_EXHAUSTIVE_MAX_SCHEMES"] = "1000000000"
        strategy = "exact_branch_bound_model_best"
    else:
        env["PANGULU_PARTITION_ALGORITHM"] = "beam_backward"
        env["PANGULU_PARTITION_BEAM_WIDTH"] = str(BEAM_WIDTH)
        env["PANGULU_PARTITION_BEAM_AUDIT"] = str(d / "beam512_candidates.csv")
        strategy = "beam512_model_best"
    text, rc, elapsed = run_process([str(EXE), "-F", str(matrix)], env, log, 7200)
    if rc != 0 or not ptr_file.exists():
        raise RuntimeError(f"selection failed: {name} {method}, rc={rc}, log={log}")
    ptr = read_ptr(ptr_file)
    m = RX_GREEDY.search(text)
    meta = {
        "matrix": name, "method": method, "strategy": strategy,
        "status": "OK", "base_blocks": m.group(1) if m else "",
        "selected_blocks": len(ptr) - 1,
        "candidates": m.group(3) if m else "",
        "build_ms": m.group(4) if m else "",
        "search_ms": m.group(5) if m else "",
        "predicted_ms": m.group(6) if m else "",
        "selection_wall_s": elapsed, "ptr": ";".join(map(str, ptr)),
        "ptr_file": str(ptr_file), "selection_log": str(log),
    }
    if method == "model_best":
        z = RX_BNB.search(text) if name in EXACT else RX_BEAM.search(text)
        if z:
            if name in EXACT:
                meta["candidates"] = z.group(3)
                meta["predicted_ms"] = z.group(5)
                if z.group(1) != "1":
                    raise RuntimeError(f"exact branch-and-bound was not proved: {name}")
            else:
                meta["predicted_ms"] = z.group(5)
    with meta_file.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=meta.keys()); w.writeheader(); w.writerow(meta)
    return meta, ptr


def measure(name, matrix, method, ptr):
    d = ART / name
    log = d / f"measure_{method}.log"
    result = d / f"measure_{method}.meta.csv"
    if result.exists():
        return next(csv.DictReader(result.open()))
    env = os.environ.copy()
    env.update({
        "PANGULU_PARTITION_ALGORITHM": "no_merge",
        "PANGULU_PARTITION_CPU_THREADS": "8",
        "PANGULU_PARTITION_VERBOSE": "0",
    })
    cmd = [str(EXE), "-F", str(matrix), "-N", str(len(ptr) - 2),
           "-P", ",".join(map(str, ptr))]
    text, rc, elapsed = run_process(cmd, env, log, 3600)
    n = RX_NUM.search(text); r = RX_RES.search(text)
    status = "OK" if rc == 0 and n else ("TIMEOUT" if rc == 124 else "FAILED")
    row = {
        "matrix": name, "method": method, "status": status,
        "numerical_ms": float(n.group(1)) * 1000 if n else "",
        "residual_factorization": r.group(1) if r else "",
        "returncode": rc, "measurement_wall_s": elapsed,
        "selected_blocks": len(ptr) - 1, "ptr": ";".join(map(str, ptr)),
        "matrix_path": str(matrix), "measurement_log": str(log),
    }
    with result.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=row.keys()); w.writeheader(); w.writerow(row)
    if status != "OK":
        raise RuntimeError(f"GPU measurement failed: {name} {method}, log={log}")
    return row


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def main():
    ART.mkdir(parents=True, exist_ok=True)
    paths = matrix_paths()
    only = {x for x in os.getenv("TARGETS", "").split(",") if x}
    targets = [x for x in MATRICES if not only or x in only]
    selections, measurements = [], []
    for i, name in enumerate(targets, 1):
        print(f"[{i}/{len(targets)}] {name}: selecting ptr_g", flush=True)
        gmeta, pg = select(name, paths[name], "greedy")
        selections.append(gmeta); write_csv(ART / "selection_summary.csv", selections)
        print(f"[{i}/{len(targets)}] {name}: selecting ptr_m", flush=True)
        mmeta, pm = select(name, paths[name], "model_best")
        selections.append(mmeta); write_csv(ART / "selection_summary.csv", selections)
        print(f"[{i}/{len(targets)}] {name}: GPU measuring ptr_g", flush=True)
        measurements.append(measure(name, paths[name], "greedy", pg))
        write_csv(ART / "gpu_numerical_measurements.csv", measurements)
        print(f"[{i}/{len(targets)}] {name}: GPU measuring ptr_m", flush=True)
        measurements.append(measure(name, paths[name], "model_best", pm))
        write_csv(ART / "gpu_numerical_measurements.csv", measurements)
    paired = []
    by = {(r["matrix"], r["method"]): r for r in measurements}
    sm = {(r["matrix"], r["method"]): r for r in selections}
    for name in targets:
        g, m = by[(name, "greedy")], by[(name, "model_best")]
        gn, mn = float(g["numerical_ms"]), float(m["numerical_ms"])
        paired.append({
            "matrix": name, "reference_strategy": sm[(name, "model_best")]["strategy"],
            "greedy_predicted_ms": sm[(name, "greedy")]["predicted_ms"],
            "model_best_predicted_ms": sm[(name, "model_best")]["predicted_ms"],
            "greedy_numerical_ms": gn, "model_best_numerical_ms": mn,
            "greedy_vs_model_best_regret_pct": (gn / mn - 1.0) * 100.0,
            "greedy_selected_blocks": g["selected_blocks"],
            "model_best_selected_blocks": m["selected_blocks"],
            "ptr_equal": g["ptr"] == m["ptr"],
            "ptr_g": g["ptr"], "ptr_m": m["ptr"],
        })
    write_csv(ART / "greedy_vs_model_best_gpu_numerical.csv", paired)


if __name__ == "__main__":
    main()
