#!/usr/bin/env bash
set -euo pipefail

partition=/output/Partition
experiment="$partition/artifacts/generality840_backward_exact_rtx_pro6000_cuda12_8_v1"
prefetch="$partition/experiments/generality840_backward_exact_rtx_pro6000_cuda12_8_v1/prefetch_batch.py"
consumer="$partition/experiments/generality840_backward_exact_rtx_pro6000_cuda12_8_v1/run_ready_batch.py"
batch_size="${PANGULU_GENERALITY_BATCH_SIZE:-50}"
no_progress=0

while true; do
  pending=$(python3 - "$experiment" <<'PY'
import csv,sys
from pathlib import Path
root=Path(sys.argv[1])
manifest=list(csv.DictReader((root/'run_manifest_with_catalog.csv').open()))
status=list(csv.DictReader((root/'run_status.csv').open())) if (root/'run_status.csv').exists() else []
terminal={'OK','FAILED','TIMEOUT','DOWNLOAD_FAILED'}
done={r['matrix'] for r in status if r.get('status') in terminal}
print(len(manifest)-len(done))
PY
)
  if [[ "$pending" -eq 0 ]]; then
    echo "generality840 complete"
    exit 0
  fi

  before=$((840-pending))
  echo "batch start terminal=$before/840 pending=$pending batch_size=$batch_size"
  python3 "$prefetch" \
    --experiment "$experiment" \
    --limit "$batch_size" \
    --matrix-workers 4 \
    --segments 4 \
    --timeout 25 \
    --retries 8
  python3 "$consumer" --experiment "$experiment" --timeout 1800

  after=$(python3 - "$experiment" <<'PY'
import csv,sys
from pathlib import Path
root=Path(sys.argv[1])
status=list(csv.DictReader((root/'run_status.csv').open())) if (root/'run_status.csv').exists() else []
terminal={'OK','FAILED','TIMEOUT','DOWNLOAD_FAILED'}
print(len({r['matrix'] for r in status if r.get('status') in terminal}))
PY
)
  if [[ "$after" -le "$before" ]]; then
    no_progress=$((no_progress+1))
    echo "batch made no terminal progress: attempt=$no_progress/3"
    if [[ "$no_progress" -ge 3 ]]; then
      echo "stopping after three no-progress batches; inspect prefetch_status.csv" >&2
      exit 4
    fi
  else
    no_progress=0
  fi
done
