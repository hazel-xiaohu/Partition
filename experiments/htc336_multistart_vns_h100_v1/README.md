# HTC_336_4438 model-independent multi-start VNS

This experiment searches bounded compositions of the 111 base blocks using
`P=2048` and `MAX_NUM=8`.  It does not load the learned/XGBoost cost model.
Every search decision uses directly measured H100 numerical-factorization
time.

The five starts are:

- uniform maximum-width partition;
- the existing structure-aware boundaries projected onto the base-block grid;
- three uniformly sampled legal compositions with `K=18`, `K=32`, and `K=56`.

The neighborhoods are boundary moves, legal adjacent merges, and legal block
splits.  At most 16 unseen neighbors are sampled per neighborhood visit, with
a limit of 96 new GPU evaluations per start.  A move must improve the current
single-run numerical time by at least 1%.  Start incumbents, the three best
screened candidates, and the published greedy partition are finally measured
in three interleaved rounds and compared by median numerical time.

Run with:

```bash
python3 experiments/htc336_multistart_vns_h100_v1/run.py
```
