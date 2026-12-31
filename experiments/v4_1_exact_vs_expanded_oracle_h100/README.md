# v4.1 exact vs expanded fixed-NB oracle (H100)

The frozen test set contains 12 matrices absent from the v4 profiling set.
All configurations run on the same H100 binary build, without warmup, once in
the preliminary pass. Failed configurations are retained and excluded from the
oracle minimum.

The primary constrained oracle uses `NB = 2048 * n`, `n=1,...,8`:

`2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384`.

The expanded stress oracle additionally uses `1024, 24576, 32768`. These extra
points diagnose whether the best uniform NB lies outside the range representable
by the current `P=2048, MAX_NUM=8` partition method.

Numerical and pipeline oracles must be computed independently. The comparison
uses `numerical_s` and `wall_clock pipeline_total_ms`; process wall time is only
a runner-level sanity check.
