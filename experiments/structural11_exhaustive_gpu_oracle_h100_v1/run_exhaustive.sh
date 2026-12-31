#!/usr/bin/env bash
set -euo pipefail

export PATH=/usr/local/cuda-12.1/bin:/openbayes/home/mpich-install/bin:"${PATH}"
export LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:/openbayes/home/mpich-install/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
export PANGULU_PARTITION_MODEL_MODE=exact
export PANGULU_PARTITION_BACKWARD_MODEL=v4_2
export PANGULU_PARTITION_CPU_THREADS=8
export PANGULU_PARTITION_VERBOSE=0

python3 /output/Partition/script/run_exhaustive_gpu_oracle_small.py \
  --exe /output/Partition/artifacts/structural11_exhaustive_gpu_oracle_h100_cuda12_1_v1/binaries/PanguLU_partition_sm90_cuda12_1_profile29_v42_abcd_fast_exact \
  --out /output/Partition/artifacts/structural11_exhaustive_gpu_oracle_h100_cuda12_1_v1 \
  --p 2048 \
  --max-num 8 \
  --max-schemes 5000 \
  --timeout 1800 \
  --resume \
  --matrix /output/Partition/artifacts/case_study16_candidate_download_20260814/matrices/shermanACb.mtx \
  --matrix /output/Partition/artifacts/greedy_speedup_ge1p4_by_fixed_nb_h100_v1/matrices/lowThrust_6.mtx \
  --matrix /output/Partition/artifacts/fixed_nb_oracle_balanced40_h100_v1/matrices/bodyy5.mtx \
  --matrix /output/Partition/artifacts/greedy_speedup_ge1p4_by_fixed_nb_h100_v1/expansion/matrices/bcsstm25.mtx \
  --matrix /output/Partition/test/exhaustic/nopss_11k.mtx \
  --matrix /output/Partition/test/exhaustic/OPF_3754.mtx \
  --matrix /output/Partition/artifacts/greedy_speedup_ge1p4_by_fixed_nb_h100_v1/expansion/matrices/c-46.mtx \
  --matrix /output/Partition/artifacts/fixed_nb_oracle_balanced40_h100_v1/matrices/t3dl_e.mtx \
  --matrix /output/Partition/artifacts/fixed_nb_oracle_balanced40_h100_v1/round2_download/matrices/jan99jac060sc.mtx \
  --matrix /output/Partition/artifacts/greedy_speedup_ge1p4_by_fixed_nb_h100_v1/expansion/matrices/c-51.mtx \
  --matrix /output/Partition/artifacts/greedy_speedup_ge1p4_by_fixed_nb_h100_v1/matrices/dtoc.mtx
