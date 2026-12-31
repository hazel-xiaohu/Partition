#!/usr/bin/env bash
set -euo pipefail

partition=/output/Partition
main=/output/PanguLU-main
out="$partition/artifacts/greedy_ge1p2_structural30_main_8nb_backward_exact_rtx_pro6000_cuda12_8_v1/binaries"
model=/output/Profiliing/artifacts/platforms/RTX_PRO_6000_BLACKWELL/profile29_plain_vs_matrix_balanced_abcd_20260818/deploy_models/pangulu_partition_xgb_v4_2_ABCD_plain.h
active_model="$partition/src/pangulu_partition_xgboost_v4_2_direct_log_generated.h"
cuda=/output/toolchains/cuda-12.8
mpicxx=/openbayes/home/mpich-install/bin/mpic++

mkdir -p "$out/backups"
test -f "$model"
grep -q 'RTX_PRO_6000_BLACKWELL' "$model"
cp "$active_model" "$out/backups/pangulu_partition_xgboost_v4_2_direct_log_generated.before_pro6000.h"
cp "$partition/test/PanguLU_output_matrices" "$out/backups/PanguLU_partition_before_pro6000"
cp "$main/test/PanguLU" "$out/backups/PanguLU_main_before_pro6000"
cp "$model" "$active_model"
cp "$model" "$out/pangulu_partition_xgb_v4_2_ABCD_plain_profile29_pro6000.h"

export PATH="$cuda/bin:/openbayes/home/mpich-install/bin:$PATH"
export LD_LIBRARY_PATH="$cuda/lib64:$cuda/targets/x86_64-linux/lib:/openbayes/home/mpich-install/lib:${LD_LIBRARY_PATH:-}"
cuda_inc="-I$cuda/include -I$cuda/targets/x86_64-linux/include"
# The persisted CUDA 12.8 compiler/runtime bundle intentionally contains the
# CUDA runtime used by PanguLU. Neither Main nor Partition references a
# cuSPARSE symbol (the validated binaries have no libcusparse DT_NEEDED), so do
# not require an unrelated CUDA 12.1 cuSPARSE linker shim here.
cuda_lib="-L$cuda/lib64 -L$cuda/targets/x86_64-linux/lib -lcudart"
nvcc_flags="-O3 -w -Xptxas -dlcm=cg -gencode=arch=compute_120,code=sm_120 -gencode=arch=compute_120,code=compute_120 -I../include $cuda_inc $cuda_lib -I/openbayes/home/cuda/include -allow-unsupported-compiler"

cleanup_and_restore() {
  make -C "$partition" clean >/dev/null 2>&1 || true
  make -C "$main" clean >/dev/null 2>&1 || true
  cp "$out/backups/pangulu_partition_xgboost_v4_2_direct_log_generated.before_pro6000.h" "$active_model"
  cp "$out/backups/PanguLU_partition_before_pro6000" "$partition/test/PanguLU_output_matrices"
  cp "$out/backups/PanguLU_main_before_pro6000" "$main/test/PanguLU"
}
trap cleanup_and_restore EXIT

make -C "$partition" -j8 \
  CUDA_PATH="$cuda" CUDA_INC="$cuda_inc" CUDA_LIB="$cuda_lib" \
  NVCC="$cuda/bin/nvcc" MPICPP="$mpicxx" NVCCFLAGS="$nvcc_flags"
cp "$partition/test/PanguLU_output_matrices" "$out/PanguLU_partition_sm120_cuda12_8_profile29_plain_direct_log_abcd"

make -C "$main" -j8 \
  CUDA_PATH="$cuda" CUDA_INC="$cuda_inc" CUDA_LIB="$cuda_lib" \
  NVCC="$cuda/bin/nvcc" MPICPP="$mpicxx" NVCCFLAGS="$nvcc_flags"
cp "$main/test/PanguLU" "$out/PanguLU_main_sm120_cuda12_8"

for binary in \
  "$out/PanguLU_partition_sm120_cuda12_8_profile29_plain_direct_log_abcd" \
  "$out/PanguLU_main_sm120_cuda12_8"; do
  "$cuda/bin/cuobjdump" --dump-ptx "$binary" > "$binary.ptx.txt"
  grep -q '^\.version 8\.7' "$binary.ptx.txt"
  grep -q '^\.target sm_120' "$binary.ptx.txt"
done
sha256sum \
  "$out/PanguLU_partition_sm120_cuda12_8_profile29_plain_direct_log_abcd" \
  "$out/PanguLU_main_sm120_cuda12_8" \
  "$out/pangulu_partition_xgb_v4_2_ABCD_plain_profile29_pro6000.h" \
  > "$out/SHA256SUMS"
echo "built and verified CUDA 12.8 / PTX 8.7 / sm_120 binaries in $out"
