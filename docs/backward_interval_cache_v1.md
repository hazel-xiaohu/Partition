# Backward interval-cache optimization v1

This implementation preserves the frozen `greedy_backward` search rule and its current v4.1 compatibility predictor. It does not change the 5% merge threshold, `P=2048`, `MAX_NUM=8`, task order, prediction accumulation order, or `ptr[]` interface.

The opt-in production mode is:

```bash
PANGULU_PARTITION_ALGORITHM=greedy_backward_cached \
PANGULU_PARTITION_MODEL_MODE=exact \
./test/PanguLU_output_matrices matrix.mtx
```

Implemented optimizations:

1. `bcost[] + suffix_total` retain the finalized mixed-size suffix cost.
2. A head offset replaces per-keep `memmove()` of `bptr[]/bcost[]`.
3. Exact integral images of `lcell/ucell` make empty interval tests O(1).
4. Suffix/suffix SSSSM A-view summaries are cached by `(r0,r1,c0,c1)`.
5. L/U panel row/column statistics are computed once per candidate workspace and reused across SSSSM task pairs.
6. The two keep/merge workspaces remain reusable across all boundaries; inactive capacity is no longer cleared.
7. A merge candidate wider than `MAX_NUM` is not evaluated.

`PANGULU_PARTITION_INTERVAL_CACHE_SHADOW=1` runs the reference and cached paths together and compares ordered full features, costs, actions and final `ptr[]`. A cache allocation/evaluation failure falls back to the reference path. Use `PANGULU_PARTITION_UNIFORM_AUDIT_ONLY=1` to validate symbolic logic without initializing or running GPU numerical kernels.

Important: the pre-existing mixed evaluator calls `pangulu_partition_predict_v4_1()` directly even when the old log claimed `v4_2_direct_log`. This version deliberately preserves that behavior and now reports it accurately. Switching the mixed evaluator to v4.2 is a separate model migration and will require a new frozen baseline.
