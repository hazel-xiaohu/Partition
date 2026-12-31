# v4.1 versus v4.2 backward partition A/B

This experiment compares only the cost model while holding the executable,
matrix, search direction, cache implementation, base block size, maximum merge
width, threshold, and CPU thread count fixed.

Configurations:

- `v4_1`: Roofline plus XGBoost residual.
- `v4_2_abcd`: direct log-time XGBoost using the frozen A+B+C+D features.

Both configurations use `greedy_backward_cached`, `P=2048`, `MAX_NUM=8`, a
5% merge threshold, and eight CPU threads. The five matrices are the frozen
independent final-test set after excluding `coPapersDBLP` for its resource
failure and retaining its replacement `mc2depi`.

## Build

```bash
cd /output/Partition
make -j8 \
  MPICPP=/openbayes/home/mpich-install/bin/mpic++ \
  NVCC=/usr/local/cuda/bin/nvcc
```

## Run on H100

One preliminary measurement, no warmup:

```bash
cd /output/Partition
python3 experiments/backward_model_v4_1_v4_2_five_h100_v1/run.py
```

For a publication-quality paired comparison, use an even repeat count so every
matrix receives balanced AB/BA execution order:

```bash
python3 experiments/backward_model_v4_1_v4_2_five_h100_v1/run.py \
  --repeats 4 \
  --resume
```

The runner rejects a nominal exit code zero when the log contains CUDA
allocation, out-of-memory, segmentation-fault, or matrix-restore errors. It
also rejects incomplete terminal logs, a requested/reported model mismatch, or
an invalid `ptr[]`. A valid partition must start at zero, end at `N`, be
strictly increasing, contain exactly `selected_blocks + 1` entries, and have no
block wider than `P * MAX_NUM = 16384`.

Outputs are stored under
`artifacts/backward_model_v4_1_v4_2_five_h100_gpu_v1/`:

- `runs.csv`: one row per execution;
