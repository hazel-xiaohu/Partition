#!/usr/bin/env python3
"""Audit the eight dimension/NNZ-only NIST deduplications by coordinate pattern."""
import csv
import gzip
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import requests

ROOT = Path('/output/Partition')
SOURCE = ROOT / 'artifacts/nist_dedup891_threeway_h100_v1'
MANIFEST = SOURCE / 'download_manifest.csv'
ART = ROOT / 'artifacts/nist_pattern_audit_v1'
DOWNLOADS = ART / 'downloads'
AUDIT_CSV = ART / 'pattern_audit.csv'
AUDITED_MANIFEST = SOURCE / 'download_manifest_pattern_audited.csv'
INDEPENDENT = SOURCE / 'independent_cohort_pattern_audited.csv'
EXTRA = ['pattern_audit_status', 'nist_raw_pattern_sha256', 'nist_effective_pattern_sha256',
         'nist_effective_pattern_nnz', 'match_raw_pattern_sha256',
         'match_effective_pattern_sha256', 'match_effective_pattern_nnz',
         'pattern_equal', 'exclude_from_independent', 'audited_status',
         'audited_reason', 'audited_cache_path']


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def download_once(url, gz_path, raw_path, expected_sha):
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    if not raw_path.exists():
        if not gz_path.exists():
            session = requests.Session()
            session.trust_env = False  # configured lowercase proxy is unavailable in this environment
            with session.get(url, stream=True, timeout=120,
                             headers={'User-Agent': 'PanguLU-pattern-audit/1.0'}) as response:
                response.raise_for_status()
                tmp = gz_path.with_suffix('.tmp')
                with tmp.open('wb') as f:
                    for block in response.iter_content(1 << 20):
                        if block:
                            f.write(block)
                os.replace(tmp, gz_path)
        tmp = raw_path.with_suffix('.tmp')
        with gzip.open(gz_path, 'rb') as source, tmp.open('wb') as target:
            shutil.copyfileobj(source, target, 1 << 20)
        os.replace(tmp, raw_path)
    actual = sha256(raw_path)
    if expected_sha and actual != expected_sha:
        raise RuntimeError(f'{raw_path.name}: SHA mismatch {actual} != {expected_sha}')


def pattern(path):
    # Some legacy NIST comments contain ISO-8859-1 author names; matrix data
    # and coordinate tokens remain ASCII.
    with path.open(encoding='latin-1') as f:
        banner = f.readline().strip().lower().split()
        if len(banner) < 5 or banner[:3] != ['%%matrixmarket', 'matrix', 'coordinate']:
            raise ValueError(f'unsupported Matrix Market file: {path}')
        symmetry = banner[4]
        line = f.readline()
        while line.lstrip().startswith('%'):
            line = f.readline()
        nrows, ncols, stored_nnz = map(int, line.split()[:3])
        coords = np.empty(stored_nnz, dtype=np.uint64)
        used = 0
        for line in f:
            if not line.strip() or line.lstrip().startswith('%'):
                continue
            fields = line.split()
            row = int(fields[0]) - 1; col = int(fields[1]) - 1
            coords[used] = (np.uint64(row) << np.uint64(32)) | np.uint64(col)
            used += 1
    if used != stored_nnz:
        raise ValueError(f'{path}: declared {stored_nnz}, parsed {used}')
    coords.sort(); raw = np.unique(coords)
    raw_hash = hashlib.sha256(f'{nrows},{ncols};'.encode() + raw.tobytes()).hexdigest()
    if symmetry != 'general':
        rows = raw >> np.uint64(32); cols = raw & np.uint64(0xffffffff)
        off = rows != cols
        transpose = (cols[off] << np.uint64(32)) | rows[off]
        effective = np.unique(np.concatenate((raw, transpose)))
    else:
        effective = raw
    effective_hash = hashlib.sha256(
        f'{nrows},{ncols};'.encode() + effective.tobytes()).hexdigest()
    return {'nrows': nrows, 'ncols': ncols, 'stored_nnz': stored_nnz,
            'symmetry': symmetry, 'raw_pattern_nnz': len(raw),
            'effective_pattern_nnz': len(effective),
            'raw_pattern_sha256': raw_hash,
            'effective_pattern_sha256': effective_hash}


def find_match(name):
    preferred = ROOT / 'artifacts/generality835_main_structure_h100_cuda12_1_v1/matrix_cache' / f'{name}.mtx'
    if preferred.exists():
        return preferred
    found = list(Path('/output/PanguLU-main/matrix').rglob(f'{name}.mtx'))
    if not found:
        raise FileNotFoundError(name)
    return found[0]


def write(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    os.replace(tmp, path)


def main():
    rows = list(csv.DictReader(MANIFEST.open()))
    fields = list(rows[0]) + EXTRA
    weak = [r for r in rows if r['status'] == 'DUPLICATE_891'
            and r['reason'] == 'dimensions_stored_nnz']
    if len(weak) != 8:
        raise RuntimeError(f'expected 8 weak duplicates, found {len(weak)}')
    local_cache = {}
    audits = []
    by_index = {}
    for position, row in enumerate(weak, 1):
        name = row['nist_name']
        gz_path = DOWNLOADS / f'{name}.mtx.gz'
        raw_path = DOWNLOADS / f'{name}.mtx'
        print(f'[{position}/8] download/audit {name}', flush=True)
        download_once(row['download_url'], gz_path, raw_path, row['sha256'])
        match_path = find_match(row['dedup_match'])
        nist = pattern(raw_path)
        key = str(match_path.resolve())
        if key not in local_cache:
            local_cache[key] = pattern(match_path)
        match = local_cache[key]
        equal = (nist['nrows'] == match['nrows'] and nist['ncols'] == match['ncols']
                 and nist['effective_pattern_sha256'] == match['effective_pattern_sha256'])
        audit = dict(row)
        audit.update(pattern_audit_status='COMPLETE',
                     nist_raw_pattern_sha256=nist['raw_pattern_sha256'],
                     nist_effective_pattern_sha256=nist['effective_pattern_sha256'],
                     nist_effective_pattern_nnz=nist['effective_pattern_nnz'],
                     match_raw_pattern_sha256=match['raw_pattern_sha256'],
                     match_effective_pattern_sha256=match['effective_pattern_sha256'],
                     match_effective_pattern_nnz=match['effective_pattern_nnz'],
                     pattern_equal=int(equal), exclude_from_independent=int(equal),
                     audited_cache_path=str(raw_path))
        if equal:
            audit.update(audited_status='DUPLICATE_891',
                         audited_reason='effective_coordinate_pattern_sha256',
                         cache_path='')
        elif int(row['nrows']) != int(row['ncols']):
            audit.update(audited_status='UNSUPPORTED', audited_reason='rectangular', cache_path='')
        elif row['field'] not in ('real', 'integer'):
            audit.update(audited_status='UNSUPPORTED', audited_reason=f'field={row["field"]}', cache_path='')
        else:
            dest = SOURCE / 'matrix_cache' / f'{name}.mtx'
            if not dest.exists():
                shutil.copyfile(raw_path, dest)
            audit.update(audited_status='ELIGIBLE',
                         audited_reason='pattern_distinct_from_891_match',
                         cache_path=str(dest), audited_cache_path=str(dest))
        audits.append(audit); by_index[row['index']] = audit
        print(f'  equal={equal} nist_nnz={nist["effective_pattern_nnz"]} '
              f'match_nnz={match["effective_pattern_nnz"]}', flush=True)

    output = []
    for original in rows:
        if original['index'] in by_index:
            output.append(by_index[original['index']]); continue
        item = dict(original)
        item.update({key: '' for key in EXTRA})
        item.update(pattern_audit_status='NOT_REQUIRED', audited_status=original['status'],
                    audited_reason=original['reason'], audited_cache_path=original['cache_path'],
                    exclude_from_independent=int(original['status'] != 'ELIGIBLE'))
        output.append(item)
    write(AUDIT_CSV, audits, fields)
    write(AUDITED_MANIFEST, output, fields)
    cohort = [r for r in output if r['audited_status'] == 'ELIGIBLE']
    write(INDEPENDENT, cohort, fields)
    summary = {
        'weak_dedup_audited': len(audits),
        'pattern_equal': sum(int(r['pattern_equal']) for r in audits),
        'pattern_distinct': sum(not int(r['pattern_equal']) for r in audits),
        'independent_eligible_after_audit': len(cohort),
        'audit_csv': str(AUDIT_CSV),
        'audited_manifest': str(AUDITED_MANIFEST),
        'independent_cohort': str(INDEPENDENT),
        'results': [{'matrix': r['nist_name'], 'match': r['dedup_match'],
                     'pattern_equal': bool(int(r['pattern_equal'])),
                     'audited_status': r['audited_status'],
                     'audited_reason': r['audited_reason']} for r in audits],
    }
    (ART / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
