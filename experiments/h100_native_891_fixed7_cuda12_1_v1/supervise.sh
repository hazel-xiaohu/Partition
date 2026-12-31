#!/usr/bin/env bash
set -u
cd /output/Partition
runner="experiments/h100_native_891_fixed7_cuda12_1_v1/run.py"
csv="artifacts/h100_native_891_fixed7_cuda12_1_v1/h100_native_891_fixed7_times.csv"
log="artifacts/h100_native_891_fixed7_cuda12_1_v1/supervisor.log"
while true; do
  rows=$(python3 -c "import csv,os; p='$csv'; print(len({(r['matrix'],r['nb']) for r in csv.DictReader(open(p))}) if os.path.exists(p) else 0)")
  if [ "$rows" -ge 6237 ]; then
    printf '%s COMPLETE unique_rows=%s\n' "$(date -u +%FT%TZ)" "$rows" >> "$log"
    exit 0
  fi
  if pgrep -f "^python3 $runner$" >/dev/null; then
    sleep 60
    continue
  fi
  printf '%s RESTART unique_rows=%s\n' "$(date -u +%FT%TZ)" "$rows" >> "$log"
  python3 "$runner" >> "$log" 2>&1
  rc=$?
  printf '%s EXIT rc=%s; retrying in 60s\n' "$(date -u +%FT%TZ)" "$rc" >> "$log"
  sleep 60
done
