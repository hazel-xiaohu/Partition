#!/usr/bin/env bash
set -euo pipefail

export PATH=/output/toolchains/cuda-12.8/bin:/openbayes/home/mpich-install/bin:"${PATH}"
export LD_LIBRARY_PATH=/output/toolchains/cuda-12.8/lib64:/output/toolchains/cuda-12.8/targets/x86_64-linux/lib:/openbayes/home/mpich-install/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
export PANGULU_PARTITION_MODEL_MODE=exact
export PANGULU_PARTITION_BACKWARD_MODEL=v4_2
export PANGULU_PARTITION_CPU_THREADS=8
export PANGULU_PARTITION_VERBOSE=0

python3 /output/Partition/script/run_exhaustive_gpu_oracle_small.py \
  --exe /output/Partition/artifacts/greedy_ge1p2_structural30_main_8nb_backward_exact_rtx_pro6000_cuda12_8_v1/binaries/PanguLU_partition_sm120_cuda12_8_profile29_plain_direct_log_abcd \
  --out /output/Partition/artifacts/structural30_next4_exhaustive_gpu_oracle_rtx_pro6000_cuda12_8_v1 \
  --p 2048 \
  --max-num 8 \
  --max-schemes 5000 \
  --timeout 1800 \
  --resume \
  --matrix /output/Partition/artifacts/fixed_nb_oracle_balanced40_h100_v1/matrices/t3dl_e.mtx \
  --matrix /output/Partition/artifacts/fixed_nb_oracle_balanced40_h100_v1/round2_download/matrices/jan99jac060sc.mtx \
  --matrix /output/Partition/artifacts/greedy_speedup_ge1p4_by_fixed_nb_h100_v1/expansion/matrices/c-51.mtx \
  --matrix /output/Partition/artifacts/greedy_speedup_ge1p4_by_fixed_nb_h100_v1/matrices/dtoc.mtx
