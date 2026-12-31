# Forward/backward greedy comparison on H100

Both modes use `P=2048`, `MAX_NUM=8`, the H100 v4.1 model, the same binary,
matrix order, repetition count and timing points. `forward` is the existing
coarse/exact binary greedy. `backward` uses exact mixed-suffix task views at
every boundary. No warmup is inserted by this runner.

```bash
python3 run.py \
  --matrix-list ../v4_1_exact_vs_expanded_oracle_h100/test_matrices.csv \
  --binary ../../test/PanguLU_output_matrices \
  --output ../../artifacts/greedy_forward_backward_h100_v1 \
  --repeats 1 --timeout 1800 --resume

python3 analyze.py \
  --runs ../../artifacts/greedy_forward_backward_h100_v1/runs.csv \
  --output ../../artifacts/greedy_forward_backward_h100_v1/analysis
```

Primary fields are `predicted_ms`, `numerical_s`, `pipeline_ms`, and
`decision_ms`. Failed GPU runs remain in `runs.csv` and are excluded from the
paired comparison. Each backward run also writes a per-boundary audit CSV.
