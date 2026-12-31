#!/usr/bin/env bash
set -u

root=/output/Partition
out="$root/artifacts/h100_wels_stage16_cuda12_1_v1"
csv="$out/wels_stage16_times.csv"
names=(Trefethen_20000b a2nnsnsl Ga3As3H12 a0nsdsil rajat21 lowThrust_6 c-55 jan99jac060sc webbase-1M delaunay_n17 HTC_336_4438 tmt_sym epb3 cz40948 thermal2 thermomech_TC)

key_from_line() {
 local pattern=$1 key=$2 file=$3
 grep "$pattern" "$file" 2>/dev/null | tail -1 | tr ' ' '\n' | awk -F= -v key="$key" '$1==key && NF>1 {print $2}'
}

printf '%s\n' 'matrix,status,window,stride,passes,wels_candidates,improvements,timed_out,initial_model_ms,best_model_ms,groups,wels_elapsed_ms,partition_build_ms,partition_search_ms,partition_total_ms,symbolic_total_ms,preprocess_s,numerical_s,solve_s,pipeline_total_ms,ptr_file,log_file' > "$csv"
for name in "${names[@]}"; do
 log="$out/logs/$name.wels.log"
 ptr="$out/ptr/$name.wels.csv"
 status=NOT_RUN
 [[ -s "$log" ]] && status=INCOMPLETE
 [[ -f "$out/done/$name" ]] && status=COMPLETE
 window=$(key_from_line 'partition window exact global:' window "$log")
 stride=$(key_from_line 'partition window exact global:' stride "$log")
 passes=$(key_from_line 'partition window exact global:' passes "$log")
 candidates=$(key_from_line 'partition window exact global:' candidates "$log")
 improvements=$(key_from_line 'partition window exact global:' improvements "$log")
 timed_out=$(key_from_line 'partition window exact global:' timed_out "$log")
 initial=$(key_from_line 'partition window exact global:' initial_ms "$log")
 best=$(key_from_line 'partition window exact global:' best_ms "$log")
 groups=$(key_from_line 'partition window exact global:' groups "$log")
 elapsed=$(key_from_line 'partition window exact global:' elapsed_ms "$log")
 build=$(key_from_line 'partition greedy v1:' build "$log")
 search=$(key_from_line 'partition greedy v1:' search "$log")
 partition=$(key_from_line 'wall_clock partition_decision_total_ms=' wall_clock "$log")
 [[ -z "$partition" ]] && partition=$(grep 'wall_clock partition_decision_total_ms=' "$log" 2>/dev/null | tail -1 | awk -F= '{print $2}')
 symbolic=$(grep 'wall_clock symbolic_total_ms=' "$log" 2>/dev/null | tail -1 | awk -F= '{print $2}')
 preprocess=$(grep 'rank 0 the preprocess time is' "$log" 2>/dev/null | tail -1 | awk '{print $(NF-1)}')
 numerical=$(grep 'rank 0 the numerical time is' "$log" 2>/dev/null | tail -1 | awk '{print $(NF-3)}')
 solve=$(grep 'rank 0 the sptrsv time is' "$log" 2>/dev/null | tail -1 | awk '{print $(NF-1)}')
 pipeline=$(grep 'wall_clock pipeline_total_ms=' "$log" 2>/dev/null | tail -1 | awk -F= '{print $2}')
 printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
  "$name" "$status" "$window" "$stride" "$passes" "$candidates" "$improvements" "$timed_out" "$initial" "$best" "$groups" "$elapsed" "$build" "$search" "$partition" "$symbolic" "$preprocess" "$numerical" "$solve" "$pipeline" "$ptr" "$log" >> "$csv"
done
printf '%s\n' "$csv"
