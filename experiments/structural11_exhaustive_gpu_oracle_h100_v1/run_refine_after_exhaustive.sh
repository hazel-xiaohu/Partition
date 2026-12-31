#!/usr/bin/env bash
set -euo pipefail

ROOT=/output/Partition/artifacts/structural11_exhaustive_gpu_oracle_h100_cuda12_1_v1
SUMMARY="${ROOT}/gpu_oracle_regret_summary.csv"

while [[ ! -s "${SUMMARY}" ]]; do
  sleep 30
done

gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
if [[ "${gpu_name}" != *H100* ]]; then
  echo "refusing H100 refinement on unexpected GPU: ${gpu_name}" >&2
  exit 3
fi

exec python3 /output/Partition/experiments/structural30_nlt20000_gpu_oracle_pro6000_v1/refine_top10.py \
  --root "${ROOT}" \
  --exe "${ROOT}/binaries/PanguLU_partition_sm90_cuda12_1_profile29_v42_abcd_fast_exact" \
  --cuda-root /usr/local/cuda-12.1
