#!/usr/bin/env bash
set -u -o pipefail

root=/output/Partition
out="$root/artifacts/h100_wels_stage16_cuda12_1_v1"
bin="$root/experiments/h100_sptrsv_stage16_cuda12_1_v1/build_dynamic/test/PanguLU_output_matrices"
mkdir -p "$out/logs" "$out/ptr" "$out/done"

names=(Trefethen_20000b a2nnsnsl Ga3As3H12 a0nsdsil rajat21 lowThrust_6 c-55 jan99jac060sc webbase-1M delaunay_n17 HTC_336_4438 tmt_sym epb3 cz40948 thermal2 thermomech_TC)
paths=(
 "$root/test/exhaustic/Trefethen_20000b.mtx"
 "$root/artifacts/h100_sptrsv_stage16_cuda12_1_v1/matrices/a2nnsnsl.mtx"
 "$root/artifacts/h100_sptrsv_stage16_cuda12_1_v1/matrices/Ga3As3H12.mtx"
 "$root/artifacts/h100_sptrsv_stage16_cuda12_1_v1/matrices/a0nsdsil.mtx"
 "$root/artifacts/h100_sptrsv_stage16_cuda12_1_v1/matrices/rajat21.mtx"
 "$root/artifacts/greedy_speedup_ge1p4_by_fixed_nb_h100_v1/matrices/lowThrust_6.mtx"
 "$root/artifacts/h100_sptrsv_stage16_cuda12_1_v1/matrices/c-55.mtx"
 "$root/artifacts/fixed_nb_oracle_balanced40_h100_v1/round2_download/matrices/jan99jac060sc.mtx"
 "$root/artifacts/h100_sptrsv_stage16_cuda12_1_v1/matrices/webbase-1M.mtx"
 "$root/artifacts/h100_sptrsv_stage16_cuda12_1_v1/matrices/delaunay_n17.mtx"
 "$root/artifacts/fixed_nb_oracle_balanced40_h100_v1/matrices/HTC_336_4438.mtx"
 "/output/LBLU-main/matrix/56/tmt_sym.mtx"
 "$root/artifacts/greedy_speedup_ge1p4_by_fixed_nb_h100_v1/matrices/epb3.mtx"
 "$root/artifacts/greedy_speedup_ge1p4_by_fixed_nb_h100_v1/matrices/cz40948.mtx"
 "$root/artifacts/h100_sptrsv_stage16_cuda12_1_v1/matrices/thermal2.mtx"
 "$root/artifacts/greedy_speedup_ge1p4_by_fixed_nb_h100_v1/matrices/thermomech_TC.mtx"
)

printf 'matrix\tstatus\trc\twall_s\tlog\n' > "$out/run_status.tsv"
for i in "${!names[@]}"; do
 name=${names[$i]}
 matrix=${paths[$i]}
 log="$out/logs/$name.wels.log"
 ptr="$out/ptr/$name.wels.csv"
 if [[ -f "$out/done/$name" ]]; then
  printf '%s\tSKIPPED_DONE\t0\t0\t%s\n' "$name" "$log" >> "$out/run_status.tsv"
  continue
 fi
 if [[ ! -s "$matrix" ]]; then
  printf '%s\tMATRIX_MISSING\t2\t0\t%s\n' "$name" "$log" >> "$out/run_status.tsv"
  continue
 fi
 started=$(date +%s)
 printf 'START %s %s\n' "$(date -u +%FT%TZ)" "$name" | tee -a "$out/runner.log"
 set +e
 timeout --signal=TERM --kill-after=30s 1800s env \
  PANGULU_PARTITION_ALGORITHM=window_exact_global \
  PANGULU_PARTITION_BACKWARD_MODEL=v4_2 \
  PANGULU_PARTITION_WINDOW_SIZE=12 \
  PANGULU_PARTITION_WINDOW_STRIDE=4 \
  PANGULU_PARTITION_WINDOW_PASSES=5 \
  PANGULU_PARTITION_TIME_LIMIT_SECONDS=600 \
  PANGULU_PARTITION_PTR_AUDIT="$ptr" \
  "$bin" -F "$matrix" > "$log" 2>&1
 rc=$?
 set -e
 wall=$(( $(date +%s) - started ))
 status=FAILED
 if [[ $rc -eq 0 ]] && grep -q 'pangulu_test---------------------------finish' "$log"; then
  status=COMPLETE
  touch "$out/done/$name"
 fi
 printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$status" "$rc" "$wall" "$log" >> "$out/run_status.tsv"
 printf 'END %s %s status=%s rc=%s wall_s=%s\n' "$(date -u +%FT%TZ)" "$name" "$status" "$rc" "$wall" | tee -a "$out/runner.log"
done
