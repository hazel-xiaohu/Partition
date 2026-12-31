#!/usr/bin/env python3
"""Run resumable Main-native and v4.1 exact comparisons on one matrix directory."""
import argparse, csv, os, re, subprocess, time
from datetime import datetime, timezone
from pathlib import Path

F = r"([0-9]+(?:\.[0-9]+)?)"
PATS = {
    "symbolic_ms": re.compile(r"wall_clock symbolic_total_ms=" + F),
    "pipeline_ms": re.compile(r"wall_clock pipeline_total_ms=" + F),
    "preprocess_s": re.compile(r"the preprocess time is " + F + r" s"),
    "numerical_s": re.compile(r"the numerical time is " + F + r" s"),
    "residual": re.compile(r"error is\s+([+\-0-9.eE]+|inf|nan)", re.I),
    "decision_ms": re.compile(r"partition decision summary:.*total=([0-9.]+) ms"),
}
FIELDS = ("matrix", "matrix_path", "configuration", "repeat", "returncode",
          "timed_out", "process_wall_s", "symbolic_ms", "preprocess_s",
          "numerical_s", "pipeline_ms", "residual", "decision_ms", "log",
          "finished_at_utc")

def load(path):
    if not path.exists(): return []
    with path.open(newline="") as f: return list(csv.DictReader(f))

def save(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    tmp.replace(path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--matrices", required=True)
    p.add_argument("--main-binary", required=True)
    p.add_argument("--partition-binary", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--timeout", type=float, default=1800)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    path = out / "runs.csv"; rows = load(path) if a.resume else []
    done = {(r["matrix"], r["configuration"], int(r["repeat"])) for r in rows
            if r.get("returncode") == "0"}
    jobs = [(m, cfg, rep) for m in sorted(Path(a.matrices).glob("*.mtx"))
            for rep in range(1, a.repeats + 1) for cfg in ("main_native", "v4_1_exact")]
    print(f"jobs={len(jobs)} completed={len(done)}", flush=True)
    for m, cfg, rep in jobs:
        key = (m.stem, cfg, rep)
        if key in done: continue
        binary = a.main_binary if cfg == "main_native" else a.partition_binary
        cmd = [str(Path(binary).resolve()), "-F", str(m)] if cfg == "main_native" else [str(Path(binary).resolve()), str(m)]
        env = os.environ.copy()
        if cfg == "v4_1_exact":
            env["PANGULU_PARTITION_MODE"] = "task_view"
            env["PANGULU_PARTITION_MODEL_MODE"] = "v4_1"
        log = out / "logs" / m.stem / f"{cfg}.repeat_{rep:03d}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        print(f"[{len(done)+1}/{len(jobs)}] {m.name} {cfg}", flush=True)
        start = time.monotonic(); timed = False
        try:
            z = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, errors="replace", timeout=a.timeout)
            text, rc = z.stdout, z.returncode
        except subprocess.TimeoutExpired as e:
            text = e.stdout or ""; text = text.decode(errors="replace") if isinstance(text, bytes) else text
            rc, timed = 124, True
        elapsed = time.monotonic() - start; log.write_text(text)
        if rc == 0 and any(x in text for x in ("cuda malloc error", "Segmentation fault", "restore the matrix error")): rc = 125
        row = {k: "" for k in FIELDS}
        row.update(matrix=m.stem, matrix_path=str(m), configuration=cfg, repeat=rep,
                   returncode=rc, timed_out=int(timed), process_wall_s=elapsed,
                   log=str(log), finished_at_utc=datetime.now(timezone.utc).isoformat())
        for k, pat in PATS.items():
            q = pat.search(text); row[k] = q.group(1) if q else ""
        rows.append(row); save(path, rows)
        if rc == 0: done.add(key)
    print("complete", flush=True)

if __name__ == "__main__": main()
