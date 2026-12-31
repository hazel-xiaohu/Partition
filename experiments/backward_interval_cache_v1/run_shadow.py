#!/usr/bin/env python3
"""Symbolic-only zero-mismatch validation for greedy_backward_cached."""
import argparse, csv, hashlib, json, os, re, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

SHADOW = re.compile(r"partition backward interval shadow: checks=(\d+) cost_mismatches=(\d+) feature_mismatches=(\d+) action_mismatches=(\d+) ptr_mismatches=(\d+) elapsed=([0-9.]+) ms")
DECISION = re.compile(r"wall_clock partition_decision_total_ms=([0-9.]+)")
CACHE = re.compile(r"interval_cache=(\w+) hits=(\d+) misses=(\d+) build=([0-9.]+)_ms")
FIELDS = ("matrix", "dataset", "matrix_path", "returncode", "timed_out", "process_wall_s", "checks", "cost_mismatches", "feature_mismatches", "action_mismatches", "ptr_mismatches", "decision_ms", "cache_hits", "cache_misses", "cache_build_ms", "ptr_sha256", "log", "finished_at_utc")

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()

def profiling(path, root):
    rows = []
    for r in csv.DictReader(open(path)):
        name = r["Name"]
        hits = list(Path(root).glob(f"*/{name}/{name}.mtx"))
        if len(hits) != 1: raise RuntimeError(f"{name}: expected one matrix, found {len(hits)}")
        rows.append((name, "profiling", hits[0].resolve(), int(r["rows"])))
    return rows

def independent(path):
    rows = []
    for r in csv.DictReader(open(path)):
        p = Path(r["matrix_path"]).resolve()
        if not p.is_file(): raise FileNotFoundError(p)
        rows.append((r["matrix"], "independent", p, int(r.get("nrows") or r.get("rows") or 0)))
    return rows

def save(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    tmp.replace(path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiling-csv", required=True); ap.add_argument("--profiling-root", required=True)
    ap.add_argument("--independent-csv", required=True); ap.add_argument("--binary", required=True)
    ap.add_argument("--output", required=True); ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--resume", action="store_true"); a = ap.parse_args()
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True); binary = Path(a.binary).resolve()
    sources = [Path("src/pangulu_partition_greedy_v1.h"), Path("src/pangulu_partition_joint_shadow.h"), Path("src/pangulu_partition_symbolic_features.h"), binary]
    (out / "manifest.json").write_text(json.dumps({"schema": "backward_interval_cache_shadow_v1", "algorithm": "greedy_backward_cached", "actual_frozen_predictor": "v4_1_compatibility_path", "symbolic_only": True, "sha256": {str(p): sha256(p) for p in sources}, "created_at_utc": datetime.now(timezone.utc).isoformat()}, indent=2) + "\n")
    merged = {}
    for name, ds, path, size in profiling(a.profiling_csv, a.profiling_root) + independent(a.independent_csv):
        item = merged.setdefault(str(path), {"matrix": name, "datasets": set(), "path": path, "size": size}); item["datasets"].add(ds)
    jobs = sorted(merged.values(), key=lambda x: (x["size"], x["matrix"])); runs = out / "runs.csv"
    rows = list(csv.DictReader(open(runs))) if a.resume and runs.exists() else []
    done = {r["matrix_path"] for r in rows if r["returncode"] == "0" and all(r[k] == "0" for k in ("cost_mismatches", "feature_mismatches", "action_mismatches", "ptr_mismatches"))}
    failed = False
    for i, job in enumerate(jobs, 1):
        key = str(job["path"])
        if key in done: continue
        log = out / "logs" / f"{job['matrix']}.log"; ptr = out / "ptr" / f"{job['matrix']}.csv"
        log.parent.mkdir(parents=True, exist_ok=True); ptr.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy(); env.update(PANGULU_PARTITION_ALGORITHM="greedy_backward_cached", PANGULU_PARTITION_MODEL_MODE="exact", PANGULU_PARTITION_INTERVAL_CACHE_SHADOW="1", PANGULU_PARTITION_UNIFORM_AUDIT_ONLY="1", PANGULU_PARTITION_PTR_AUDIT=str(ptr), PANGULU_PARTITION_VERBOSE="0"); env.pop("PANGULU_PARTITION_JOINT_SHADOW", None)
        print(f"[{i}/{len(jobs)}] {job['matrix']}", flush=True); started = time.monotonic(); timed_out = 0
        try:
            z = subprocess.run([str(binary), key], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", timeout=a.timeout); text, rc = z.stdout, z.returncode
        except subprocess.TimeoutExpired as e:
            text = e.stdout or ""; text = text.decode(errors="replace") if isinstance(text, bytes) else text; rc, timed_out = 124, 1
        log.write_text(text); row = {k: "" for k in FIELDS}
        row.update(matrix=job["matrix"], dataset="+".join(sorted(job["datasets"])), matrix_path=key, returncode=rc, timed_out=timed_out, process_wall_s=f"{time.monotonic()-started:.6f}", log=str(log), finished_at_utc=datetime.now(timezone.utc).isoformat())
        sm = SHADOW.search(text)
        if sm:
            for k, v in zip(("checks", "cost_mismatches", "feature_mismatches", "action_mismatches", "ptr_mismatches"), sm.groups()[:5]): row[k] = v
        dm = DECISION.search(text); row["decision_ms"] = dm.group(1) if dm else ""
        cm = CACHE.search(text)
        if cm: row["cache_hits"], row["cache_misses"], row["cache_build_ms"] = cm.group(2), cm.group(3), cm.group(4)
        if ptr.is_file(): row["ptr_sha256"] = sha256(ptr)
        valid = rc == 0 and sm is not None and all(row[k] == "0" for k in ("cost_mismatches", "feature_mismatches", "action_mismatches", "ptr_mismatches")); failed |= not valid
        rows.append(row); save(runs, rows)
    return 2 if failed else 0

if __name__ == "__main__": sys.exit(main())
