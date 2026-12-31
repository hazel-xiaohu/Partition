# Partition H100 model modes (v4.1)

The public partition output remains `ptr[]`, with `P=2048` and `MAX_NUM=8`.

Two cost-model modes are retained:

- `light`: the low-overhead aggregate Roofline + residual model used by the
  Greedy family (`greedy`, `greedy_gated`, and `greedy_enum`).
- `v4_1`: the H100 task-view Roofline + XGBoost residual model. It consumes
  the exact pre-kernel A/L/U input statistics emitted by
  `pp_capture()`. Select it with both environment variables below.

The deployed online hybrid is the binary Greedy path:

```bash
PANGULU_PARTITION_MODE=greedy \
PANGULU_PARTITION_ALGORITHM=greedy \
./test/PanguLU_output_matrices matrix.mtx
```

It evaluates every adjacent merge with the aggregate light model. A coarse
benefit at or below 4% cuts directly, and a benefit at or above 6% merges
directly. Only the 4%--6% uncertainty band constructs exact task views and
sums the H100 v4.1 predictions. The final exact acceptance threshold is 5%.
The band remains configurable with `PANGULU_PARTITION_BINARY_LOW_RATIO` and
`PANGULU_PARTITION_BINARY_HIGH_RATIO`.

```bash
PANGULU_PARTITION_MODE=task_view \
PANGULU_PARTITION_MODEL_MODE=v4_1 \
./test/PanguLU_output_matrices matrix.mtx
```

The comparable light task-view audit is:

```bash
PANGULU_PARTITION_MODE=task_view \
PANGULU_PARTITION_MODEL_MODE=light \
./test/PanguLU_output_matrices matrix.mtx
```

The generated model is hardware-specific to `H100_SXM_80GB`. The exact mode
does not run GPU kernels while deciding, but its symbolic view scans are much
more expensive than aggregate Greedy scoring. It is therefore an audit and
precision-refinement path, not the default low-overhead path.
