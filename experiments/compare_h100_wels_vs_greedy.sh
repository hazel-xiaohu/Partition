#!/usr/bin/env bash
set -u

root=/output/Partition
out="$root/artifacts/h100_wels_stage16_cuda12_1_v1"
wels="$out/wels_stage16_times.csv"
greedy="$root/artifacts/h100_sptrsv_stage16_cuda12_1_v1/main_structure_greedy_sptrsv_stage_times.csv"
csv="$out/wels_vs_backward_greedy_completed.csv"

printf '%s\n' 'matrix,greedy_groups,wels_groups,greedy_model_ms,wels_model_ms,model_improvement_pct,greedy_partition_ms,wels_partition_ms,partition_overhead_x,greedy_numerical_ms,wels_numerical_ms,numerical_speedup_greedy_over_wels,numerical_improvement_pct,greedy_solve_ms,wels_solve_ms,greedy_total_ms,wels_total_ms,total_speedup_greedy_over_wels,greedy_correctness,wels_factor_residual,wels_solve_residual' > "$csv"

tail -n +2 "$wels" | while IFS=, read -r matrix status window stride passes candidates improvements timed_out initial best groups elapsed build search partition symbolic preprocess_s numerical_s solve_s pipeline ptr log; do
 [[ "$status" == COMPLETE ]] || continue
 baseline=$(awk -F, -v matrix="$matrix" '$1==matrix && $2=="backward greedy exact" {print; exit}' "$greedy")
 [[ -n "$baseline" ]] || continue
 greedy_total=$(awk -F, '{print $5}' <<< "$baseline")
 greedy_partition=$(awk -F, '{print $6}' <<< "$baseline")
 greedy_numerical=$(awk -F, '{print $10}' <<< "$baseline")
 greedy_solve=$(awk -F, '{print $11}' <<< "$baseline")
 greedy_correctness=$(awk -F, '{print $4}' <<< "$baseline")
 greedy_log=$(awk -F, '{print $18}' <<< "$baseline")
 greedy_groups=$(grep 'partition greedy v1:' "$greedy_log" 2>/dev/null | tail -1 | tr ' ' '\n' | awk -F= '$1=="selected_blocks" {print $2}')
 wels_numerical=$(awk -v x="$numerical_s" 'BEGIN {printf "%.6f",1000*x}')
 wels_solve=$(awk -v x="$solve_s" 'BEGIN {printf "%.6f",1000*x}')
 wels_total=$(awk -v p="$pipeline" -v s="$wels_solve" 'BEGIN {printf "%.6f",p+s}')
 model_improvement=$(awk -v g="$initial" -v w="$best" 'BEGIN {if(g>0) printf "%.6f",100*(g-w)/g}')
 partition_factor=$(awk -v g="$greedy_partition" -v w="$partition" 'BEGIN {if(g>0) printf "%.6f",w/g}')
 numerical_speedup=$(awk -v g="$greedy_numerical" -v w="$wels_numerical" 'BEGIN {if(w>0) printf "%.6f",g/w}')
 numerical_improvement=$(awk -v g="$greedy_numerical" -v w="$wels_numerical" 'BEGIN {if(g>0) printf "%.6f",100*(g-w)/g}')
 total_speedup=$(awk -v g="$greedy_total" -v w="$wels_total" 'BEGIN {if(w>0) printf "%.6f",g/w}')
 factor_residual=$(grep 'the vec2norm |Ax - B | / AX' "$log" 2>/dev/null | sed -n '1s/.*is[[:space:]]*//p')
 solve_residual=$(grep 'the vec2norm |Ax - B | / AX' "$log" 2>/dev/null | sed -n '2s/.*is[[:space:]]*//p')
 printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
  "$matrix" "$greedy_groups" "$groups" "$initial" "$best" "$model_improvement" \
  "$greedy_partition" "$partition" "$partition_factor" "$greedy_numerical" "$wels_numerical" \
  "$numerical_speedup" "$numerical_improvement" "$greedy_solve" "$wels_solve" \
  "$greedy_total" "$wels_total" "$total_speedup" "$greedy_correctness" "$factor_residual" "$solve_residual" >> "$csv"
done
printf '%s\n' "$csv"
