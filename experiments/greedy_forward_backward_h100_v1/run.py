#!/usr/bin/env python3
"""Run forward and backward mixed-partition policies on one frozen matrix list."""
import argparse, csv, os, re, subprocess, time
from datetime import datetime, timezone
from pathlib import Path

F = r"([0-9]+(?:\.[0-9]+)?)"
PATS = {
    "symbolic_ms": re.compile(r"wall_clock symbolic_total_ms=" + F),
    "pipeline_ms": re.compile(r"wall_clock pipeline_total_ms=" + F),
    "numerical_s": re.compile(r"the numerical time is " + F + r" s"),
    "residual": re.compile(
        r"error is\s+([+\-]?(?:nan|inf|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-]?\d+)?))",
        re.I,
    ),
    "decision_ms": re.compile(r"wall_clock partition_decision_total_ms=" + F),
    "partition": re.compile(
        r"partition greedy v1: algorithm=(\S+) cost_model=(\S+) P=(\d+) "
        r"max_num=(\d+) base_blocks=(\d+) selected_blocks=(\d+) "
        r"candidates=(\d+) build=" + F + r" ms search=" + F
        + r" ms predicted=" + F + r" ms"
    ),
}
FIELDS = (
    "matrix", "matrix_path", "configuration", "repeat", "returncode",
    "timed_out", "process_wall_s", "symbolic_ms", "decision_ms",
    "numerical_s", "pipeline_ms", "residual", "algorithm", "cost_model",
    "p", "max_num", "base_blocks", "selected_blocks", "candidates",
    "build_ms", "search_ms", "predicted_ms", "audit", "log",
    "finished_at_utc",
)

def load_csv(path):
    if not path.exists(): return []
    with path.open(newline="") as f: return list(csv.DictReader(f))

def save_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    tmp.replace(path)

def matrices(path):
    rows = load_csv(path); result = []
    for row in rows:
        matrix = Path(row["matrix_path"])
        if not matrix.is_file(): raise FileNotFoundError(matrix)
        result.append((row["matrix"], matrix))
    return result

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--matrix-list", required=True)
    p.add_argument("--binary", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--timeout", type=float, default=1800)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--forward-algorithm", default="greedy",
                   choices=("greedy", "greedy_forward_exact"),
                   help="forward policy; use greedy_forward_exact for a fair exact-v4.1 direction comparison")
    a = p.parse_args(); out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    runs = out / "runs.csv"; rows = load_csv(runs) if a.resume else []
    done = {(r["matrix"], r["configuration"], int(r["repeat"])) for r in rows
            if r.get("returncode") == "0"}
    configs = (("forward", a.forward_algorithm), ("backward", "greedy_backward"))
    jobs = [(name, matrix, cfg, alg, rep)
            for name, matrix in matrices(Path(a.matrix_list))
            for cfg, alg in configs for rep in range(1, a.repeats + 1)]
    print(f"jobs={len(jobs)} completed={len(done)}", flush=True)
    for name, matrix, cfg, alg, rep in jobs:
        key = (name, cfg, rep)
        if key in done: continue
        log = out / "logs" / name / f"{cfg}.repeat_{rep:03d}.log"
        audit = out / "audits" / name / f"{cfg}.repeat_{rep:03d}.csv"
        log.parent.mkdir(parents=True, exist_ok=True); audit.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update(PANGULU_PARTITION_ALGORITHM=alg,
                   PANGULU_PARTITION_MODEL_MODE="v4_1",
                   PANGULU_PARTITION_VERBOSE="0")
        if cfg == "backward":
            env["PANGULU_PARTITION_BACKWARD_AUDIT"] = str(audit)
        elif alg == "greedy_forward_exact":
            env["PANGULU_PARTITION_FORWARD_EXACT_AUDIT"] = str(audit)
        print(f"[{name}] {cfg} repeat={rep}", flush=True)
        start = time.monotonic(); timed_out = False
        try:
            z = subprocess.run([str(Path(a.binary).resolve()), str(matrix)], env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, errors="replace", timeout=a.timeout)
            text, rc = z.stdout, z.returncode
        except subprocess.TimeoutExpired as exc:
            text = exc.stdout or ""
            if isinstance(text, bytes): text = text.decode(errors="replace")
            rc, timed_out = 124, True
        elapsed = time.monotonic() - start; log.write_text(text)
        if rc == 0 and any(x in text for x in
                           ("cuda malloc error", "Segmentation fault", "restore the matrix error")):
            rc = 125
        row = {field: "" for field in FIELDS}
        row.update(matrix=name, matrix_path=str(matrix), configuration=cfg,
                   repeat=rep, returncode=rc, timed_out=int(timed_out),
                   process_wall_s=f"{elapsed:.9f}",
                   audit=str(audit) if (cfg == "backward" or alg == "greedy_forward_exact") else "",
                   log=str(log), finished_at_utc=datetime.now(timezone.utc).isoformat())
        for key2 in ("symbolic_ms", "decision_ms", "numerical_s", "pipeline_ms", "residual"):
            match = PATS[key2].search(text); row[key2] = match.group(1) if match else ""
        match = PATS["partition"].search(text)
        if match:
            names = ("algorithm", "cost_model", "p", "max_num", "base_blocks",
                     "selected_blocks", "candidates", "build_ms", "search_ms", "predicted_ms")
            for column, value in zip(names, match.groups()): row[column] = value
        rows.append(row); save_csv(runs, rows)
        if rc == 0: done.add(key)
    print("complete", flush=True)

if __name__ == "__main__": main()
