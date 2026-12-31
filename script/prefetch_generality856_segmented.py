#!/usr/bin/env python3
"""Persistent segmented prefetcher for the generality856 experiment.

Priority order:
  1. historical DOWNLOAD_FAILED entries, in original run order;
  2. not-yet-recorded entries, in reverse manifest order.

Every HTTP range part and completed archive is retained.  A matrix becomes
visible to the GPU runner only after content-length, tar, and extraction checks
pass; publication to matrices/<name>.mtx is an atomic rename.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import shutil
import tarfile
import threading
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import pandas as pd


WRITE_LOCK = threading.Lock()


def atomic_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def remote_size(url: str, timeout: int, retries: int) -> int:
    last = None
    for attempt in range(retries):
        try:
            req = Request(url, method="HEAD", headers={"User-Agent": "PanguLU-prefetch/1.0"})
            with urlopen(req, timeout=timeout) as r:
                size = int(r.headers["Content-Length"])
                if size <= 0:
                    raise RuntimeError("invalid Content-Length")
                return size
        except Exception as e:
            last = e
            time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(f"HEAD failed after {retries} attempts: {last}")


def fetch_part(url: str, part: Path, begin: int, end: int,
               timeout: int, retries: int) -> None:
    expected = end - begin + 1
    part.parent.mkdir(parents=True, exist_ok=True)
    if part.exists() and part.stat().st_size > expected:
        with part.open("r+b") as f:
            f.truncate(expected)
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        if have == expected:
            return
        try:
            start = begin + have
            req = Request(
                url,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "User-Agent": "PanguLU-prefetch/1.0",
                    "Connection": "close",
                },
            )
            with urlopen(req, timeout=timeout) as r:
                if r.status != 206:
                    raise RuntimeError(f"range request returned HTTP {r.status}")
                mode = "ab" if have else "wb"
                with part.open(mode) as f:
                    shutil.copyfileobj(r, f, length=1024 * 1024)
            if part.stat().st_size == expected:
                return
        except Exception:
            if attempt + 1 == retries:
                raise
            time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(f"incomplete part: {part}")


def validate_matrix_market(path: Path) -> tuple[bool, str]:
    if not path.exists() or path.stat().st_size <= 0:
        return False, "missing_or_empty"
    try:
        with path.open("rt", encoding="utf-8", errors="replace") as f:
            banner = f.readline()
            if not banner.lower().startswith("%%matrixmarket"):
                return False, "missing_matrixmarket_banner"
            parts = banner.strip().lower().split()
            if len(parts) < 5 or parts[0] != "%%matrixmarket" or parts[1] != "matrix":
                return False, "invalid_matrixmarket_banner"
            storage = parts[2]
            dims = None
            for line in f:
                stripped = line.strip()
                if stripped and not stripped.startswith("%"):
                    dims = stripped.split()
                    break
            if dims is None:
                return False, "missing_dimension_line"
            if storage == "coordinate":
                if len(dims) < 3:
                    return False, "invalid_coordinate_dimensions"
                expected = int(dims[2])
            elif storage == "array":
                if len(dims) < 2:
                    return False, "invalid_array_dimensions"
                expected = int(dims[0]) * int(dims[1])
            else:
                return False, f"unsupported_storage:{storage}"
            seen = 0
            for line in f:
                stripped = line.strip()
                if stripped and not stripped.startswith("%"):
                    seen += 1
            if seen != expected:
                return False, f"entry_count_mismatch:expected={expected}:seen={seen}"
            return True, "ok"
    except Exception as exc:
        return False, f"validation_error:{exc!r}"


def quarantine_invalid_matrix(path: Path, reason: str) -> None:
    if not path.exists():
        return
    stamp = int(time.time())
    target = path.with_name(f".{path.name}.invalid-{stamp}-{os.getpid()}")
    os.replace(path, target)
    print(f"[INVALID_CACHE] {path} -> {target} reason={reason}", flush=True)


def cached_matrix_ok(path: Path) -> bool:
    ok, reason = validate_matrix_market(path)
    if ok:
        return True
    if path.exists():
        quarantine_invalid_matrix(path, reason)
    return False


def publish_matrix(archive: Path, matrix: str, cache: Path) -> Path:
    final = cache / f"{matrix}.mtx"
    if final.exists():
        if cached_matrix_ok(final):
            return final
    with tarfile.open(archive, "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.isfile() and Path(m.name).suffix == ".mtx"]
        if not members:
            raise RuntimeError("archive contains no .mtx")
        member = next((m for m in members if Path(m.name).name == f"{matrix}.mtx"), members[0])
        tmp = cache / f".{matrix}.mtx.prefetch-{os.getpid()}-{threading.get_ident()}"
        try:
            src = tf.extractfile(member)
            if src is None:
                raise RuntimeError("cannot extract matrix member")
            with src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
                dst.flush()
                os.fsync(dst.fileno())
            ok, reason = validate_matrix_market(tmp)
            if not ok:
                raise RuntimeError(f"extracted matrix failed validation: {reason}")
            os.replace(tmp, final)
        finally:
            if tmp.exists():
                tmp.unlink()
    return final


def download_one(item: dict, args, archive_root: Path, cache: Path) -> dict:
    idx, matrix, group = int(item["run_index"]), str(item["matrix"]), str(item["group"])
    final = cache / f"{matrix}.mtx"
    if final.exists() and cached_matrix_ok(final):
        return {**item, "status": "CACHED", "matrix_path": str(final), "bytes": "",
                "elapsed_s": 0.0, "error": "", "updated_at": time.time()}

    safe_group = group.replace("/", "_")
    work = archive_root / safe_group / matrix
    work.mkdir(parents=True, exist_ok=True)
    archive = work / f"{matrix}.tar.gz"
    url = f"{args.base_url.rstrip('/')}/{quote(group, safe='')}/{quote(matrix, safe='')}.tar.gz"
    t0 = time.time()
    size = remote_size(url, args.timeout, args.retries)
    meta = work / "download.json"
    meta_tmp = work / "download.json.tmp"
    meta_tmp.write_text(json.dumps({"url": url, "content_length": size,
                                    "segments": args.segments}, indent=2) + "\n")
    os.replace(meta_tmp, meta)

    if not (archive.exists() and archive.stat().st_size == size):
        width = (size + args.segments - 1) // args.segments
        ranges = []
        for seg in range(args.segments):
            begin = seg * width
            if begin >= size:
                break
            end = min(size - 1, begin + width - 1)
            ranges.append((seg, begin, end))
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(ranges)) as pool:
            futs = [pool.submit(fetch_part, url, work / f"part-{seg:02d}", begin, end,
                                args.timeout, args.retries)
                    for seg, begin, end in ranges]
            for f in futs:
                f.result()
        assembling = work / f".{matrix}.tar.gz.assembling"
        with assembling.open("wb") as dst:
            for seg, begin, end in ranges:
                part = work / f"part-{seg:02d}"
                expected = end - begin + 1
                if part.stat().st_size != expected:
                    raise RuntimeError(f"part size mismatch: {part}")
                with part.open("rb") as src:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())
        if assembling.stat().st_size != size:
            raise RuntimeError("assembled archive size mismatch")
        with tarfile.open(assembling, "r:gz") as tf:
            if not any(m.isfile() and Path(m.name).suffix == ".mtx" for m in tf.getmembers()):
                raise RuntimeError("assembled archive has no matrix")
        os.replace(assembling, archive)

    final = publish_matrix(archive, matrix, cache)
    return {**item, "status": "READY", "matrix_path": str(final), "bytes": size,
            "elapsed_s": time.time() - t0, "error": "", "updated_at": time.time()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default="/openbayes/home/Partition/artifacts/generality856_greedy_backward_exact_abcd_h100_20260812")
    ap.add_argument("--base-url", default="http://sparse-files.engr.tamu.edu/MM")
    ap.add_argument("--matrix-workers", type=int, default=2)
    ap.add_argument("--segments", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=25)
    ap.add_argument("--retries", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only-matrix", default="")
    args = ap.parse_args()
    exp = Path(args.experiment)
    manifest = pd.read_csv(exp / "run_manifest_with_catalog.csv")
    status_path = exp / "run_status.csv"
    status = pd.read_csv(status_path) if status_path.exists() else pd.DataFrame()
    cache = exp / "matrices"
    cache.mkdir(parents=True, exist_ok=True)
    archive_root = exp / "prefetch_segments"
    archive_root.mkdir(parents=True, exist_ok=True)

    recorded = set(status["matrix"].astype(str)) if len(status) else set()
    failed_names = set(status.loc[status["status"].eq("DOWNLOAD_FAILED"), "matrix"].astype(str)) if len(status) else set()
    historical = manifest[manifest["matrix"].astype(str).isin(failed_names)].sort_values("run_index")
    remaining = manifest[~manifest["matrix"].astype(str).isin(recorded)].sort_values("run_index", ascending=False)
    queue = pd.concat([historical, remaining], ignore_index=True).drop_duplicates("matrix", keep="first")
    queue = queue[~queue["matrix"].map(lambda x: cached_matrix_ok(cache / f"{x}.mtx"))]
    if args.only_matrix:
        queue = queue[queue["matrix"].astype(str).eq(args.only_matrix)]
    if args.limit > 0:
        queue = queue.head(args.limit)
    items = queue[["run_index", "matrix", "group"]].to_dict("records")

    fields = ["run_index", "matrix", "group", "priority", "status", "matrix_path",
              "bytes", "elapsed_s", "error", "updated_at"]
    progress_path = exp / "prefetch_status.csv"
    rows = list(csv.DictReader(progress_path.open())) if progress_path.exists() else []
    by_name = {r["matrix"]: r for r in rows}
    hist = failed_names
    print(f"prefetch queue={len(items)} historical_failed={len(historical)} reverse_remaining={len(remaining)} "
          f"matrix_workers={args.matrix_workers} segments={args.segments}", flush=True)

    def task(item):
        item = dict(item)
        item["priority"] = "historical_download_failed" if item["matrix"] in hist else "reverse_remaining"
        try:
            return download_one(item, args, archive_root, cache)
        except Exception as e:
            return {**item, "status": "ERROR", "matrix_path": "", "bytes": "",
                    "elapsed_s": "", "error": repr(e), "updated_at": time.time()}

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.matrix_workers)) as pool:
        future_to_item = {pool.submit(task, item): item for item in items}
        for fut in concurrent.futures.as_completed(future_to_item):
            result = fut.result()
            with WRITE_LOCK:
                by_name[result["matrix"]] = result
                ordered = sorted(by_name.values(), key=lambda r: int(r["run_index"]))
                atomic_csv(progress_path, ordered, fields)
            print(f"[{result['status']}] index={result['run_index']} matrix={result['matrix']} "
                  f"elapsed={result.get('elapsed_s', '')} error={result.get('error', '')}", flush=True)


if __name__ == "__main__":
    main()
