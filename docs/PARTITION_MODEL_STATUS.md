# Partition model status

Snapshot date: 2026-07-30

This source snapshot contains the online-safe symbolic partition decision path,
reusable candidate-view workspace, rolling GETRF suffix cache, staged overhead
timing, serial kernel-cost accumulation, and the lightweight Roofline-residual
HGB models.

The runtime does not train online or append new matrices to the training set.
See `docs/20260729.md` for the detailed milestone and measured results.

Build order:

```bash
export PATH=/openbayes/home/mpich-install/bin:$PATH
make -C src -B -j2
make -C lib -B
make -C test -B -j2
```

The local `make.inc` may need CUDA and METIS paths adapted to the target host.
