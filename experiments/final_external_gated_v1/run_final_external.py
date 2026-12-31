#!/usr/bin/env python3
"""Run isolated H100 final-test no_merge/gated/enumerative configurations."""
import argparse, csv, json, os, random, re, subprocess, time
from datetime import datetime, timezone
from pathlib import Path

F = r"([0-9]+(?:\.[0-9]+)?)"
PATS = {
    "symbolic_ms": re.compile(r"wall_clock symbolic_total_ms=" + F),
    "pipeline_ms": re.compile(r"wall_clock pipeline_total_ms=" + F),
    "preprocess_s": re.compile(r"the preprocess time is " + F + r" s"),
    "numerical_s": re.compile(r"the numerical time is " + F + r" s"),
    "residual": re.compile(r"error is\s+([+\-0-9.eE]+|inf|nan)", re.I),
    "partition": re.compile(r"partition greedy v1: algorithm=(\S+) P=(\d+) max_num=(\d+) base_blocks=(\d+) selected_blocks=(\d+) candidates=(\d+) build=" + F + r" ms search=" + F + r" ms predicted=" + F + r" ms"),
}
FIELDS = ("matrix", "matrix_path", "model_selected_p", "configuration", "repeat",
          "returncode", "timed_out", "process_wall_s", "symbolic_ms", "preprocess_s",
          "numerical_s", "pipeline_ms", "residual", "algorithm", "base_blocks",
          "selected_blocks", "candidates", "build_ms", "search_ms", "predicted_ms",
          "log", "finished_at_utc")

def load(p):
    with open(p, newline="") as f: return list(csv.DictReader(f))

def atomic(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    tmp.replace(path)

def main():
    q = argparse.ArgumentParser()
    q.add_argument("--selection", required=True)
    q.add_argument("--greedy-covered", required=True)
    q.add_argument("--bin-2048", required=True)
    q.add_argument("--bin-4096", required=True)
    q.add_argument("--output", required=True)
    q.add_argument("--repeats", type=int, default=3)
    q.add_argument("--timeout", type=float, default=1800)
    q.add_argument("--threads", type=int, default=8)
    q.add_argument("--include", nargs="*", default=[])
    q.add_argument("--resume", action="store_true")
    a = q.parse_args()
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    selected = {r["matrix"]: r for r in load(a.selection)}
    covered = {r["matrix"]: r["matrix_path"] for r in load(a.greedy_covered)
               if r.get("returncode") == "0" and r.get("timed_out", "0") == "0"}
    if a.include:
        covered = {k: v for k, v in covered.items() if k in set(a.include)}
    bins = {2048: str(Path(a.bin_2048).resolve()), 4096: str(Path(a.bin_4096).resolve())}
    rows_path = out / "runs.csv"
    rows = load(rows_path) if a.resume and rows_path.exists() else []
    done = {(r["matrix"], r["configuration"], int(r["repeat"])) for r in rows
            if r.get("returncode") == "0"}
    jobs = []
    for matrix in sorted(set(selected) & set(covered)):
        p = int(selected[matrix]["model_selected_p"])
        if p not in bins: raise RuntimeError(f"unsupported P {p}")
        for rep in range(1, a.repeats + 1):
            configs = ["no_merge", "greedy_gated", "greedy_enum"]
            random.Random(20260801 + rep + sum(map(ord, matrix))).shuffle(configs)
            for cfg in configs: jobs.append((matrix, covered[matrix], p, cfg, rep))
    manifest = {"schema": "final_external_gated_v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "threads": a.threads, "repeats": a.repeats, "timeout": a.timeout,
                "jobs": len(jobs), "binaries": bins, "selection": str(Path(a.selection).resolve())}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"jobs={len(jobs)} completed={len(done)} threads={a.threads}", flush=True)
    for matrix, mpath, p, cfg, rep in jobs:
        key = (matrix, cfg, rep)
        if key in done: continue
        log = out / "logs" / matrix / f"p_{p}.{cfg}.repeat_{rep:03d}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy(); env["PANGULU_PARTITION_ALGORITHM"] = cfg
        env["PANGULU_PARTITION_CPU_THREADS"] = str(a.threads)
        env["PANGULU_PARTITION_GATE_TOPK"] = "6"
        env["PANGULU_PARTITION_GATE_EPSILON"] = "0.02"
        print(f"[{len(done)+1}/{len(jobs)}] {matrix} P={p} {cfg} repeat={rep}", flush=True)
        start = time.monotonic(); timed = False
        try:
            z = subprocess.run([bins[p], mpath], env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, errors="replace", timeout=a.timeout)
            text, rc = z.stdout, z.returncode
        except subprocess.TimeoutExpired as e:
            text = e.stdout or ""; text = text.decode(errors="replace") if isinstance(text, bytes) else text
            rc, timed = 124, True
        elapsed = time.monotonic() - start; log.write_text(text)
        if rc == 0 and any(x in text for x in ("cuda malloc error", "Segmentation fault", "restore the matrix error")): rc = 125
        row = {k: "" for k in FIELDS}
        row.update(matrix=matrix, matrix_path=mpath, model_selected_p=p, configuration=cfg,
                   repeat=rep, returncode=rc, timed_out=int(timed), process_wall_s=elapsed,
                   log=str(log), finished_at_utc=datetime.now(timezone.utc).isoformat())
        for k in ("symbolic_ms", "preprocess_s", "numerical_s", "pipeline_ms", "residual"):
            m = PATS[k].search(text); row[k] = m.group(1) if m else ""
        m = PATS["partition"].search(text)
        if m:
            row.update(algorithm=m.group(1), base_blocks=m.group(4), selected_blocks=m.group(5),
                       candidates=m.group(6), build_ms=m.group(7), search_ms=m.group(8), predicted_ms=m.group(9))
        rows.append(row); atomic(rows_path, rows)
        if rc == 0: done.add(key)
    print("complete", flush=True)

if __name__ == "__main__": main()
