#!/usr/bin/env bash
set -euo pipefail
cd /openbayes/home/Partition
current_root=artifacts/greedy_ablation_p2048_m5
model_root=artifacts/uniform_nb_aggregate_model_v1
oracle_root=artifacts/uniform_nb_oracle_v1
log="$oracle_root/pipeline.log"
mkdir -p "$oracle_root"
exec >>"$log" 2>&1
printf 'pipeline_start_utc=%s\n' "$(date -u +%FT%TZ)"
old_pid=$(cat "$current_root/resume_runner.pid" 2>/dev/null || true)
while test -n "$old_pid" && kill -0 "$old_pid" 2>/dev/null; do
  printf 'waiting_for_ablation utc=%s pid=%s\n' "$(date -u +%FT%TZ)" "$old_pid"
  sleep 30
done
rows=$(($(wc -l < "$current_root/runs.csv")-1))
printf 'ablation_rows=%s\n' "$rows"
if test "$rows" -lt 1; then
  printf 'ERROR no preserved ablation rows before model/build\n'
  exit 20
fi
printf 'ablation_ended_early_preserved_rows=%s\n' "$rows"
python3 script/train_export_uniform_aggregate_hgb.py \
  --training-root /openbayes/home/Profiliing/artifacts/online_safe_v3/model_ready_v3 \
  --output "$model_root" \
  --header src/pangulu_partition_hgb_v3_aggregate_generated.h \
  --folds 5 --seed 20260731
cp -a test/PanguLU_output_matrices test/PanguLU_output_matrices.before-uniform-aggregate
make -j8
PANGULU_PARTITION_ALGORITHM=uniform_nb timeout 1800 \
  ./test/PanguLU_output_matrices /openbayes/home/LBLU-main/matrix/benchmark_taco/EAT_RS.mtx \
  > "$oracle_root/smoke_uniform_nb.log" 2>&1
python3 script/run_partition_quality_benchmark.py \
  --matrices /openbayes/home/LBLU-main/matrix/benchmark_taco \
  --main-bin /openbayes/home/PanguLU-main/test/PanguLU \
  --partition-bin /openbayes/home/Partition/test/PanguLU_output_matrices \
  --p 2048 --fixed-sweep 4096 6144 8192 10240 \
  --uniform-oracle-only --repeats 5 --timeout 1800 \
  --output "$oracle_root"
python3 script/analyze_uniform_nb_oracle_regret.py \
  "$oracle_root/runs.csv" --output "$oracle_root/analysis"
printf 'pipeline_complete_utc=%s\n' "$(date -u +%FT%TZ)"
