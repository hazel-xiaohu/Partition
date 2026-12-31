# NIST matrix FLOP counts

`generate.py` runs the instrumented PanguLU H100 binary with
`PANGULU_LOG_VERBOSE=1` and records the exact integer `Flops:` value produced
from the symbolic L/U structure.  It does not infer the value from rounded
timing output.

For a numerical factorization time measured in seconds:

```text
GFLOPS = factorization_flops / numerical_time_s / 1e9
```

For a numerical factorization time measured in milliseconds:

```text
GFLOPS = factorization_flops / numerical_time_ms / 1e6
```

Equivalently, the CSV provides `gflops_numerator_for_ms`, so a table that
already contains `numerical_ms` can use:

```text
GFLOPS = gflops_numerator_for_ms / numerical_ms
```

The count is PanguLU's factorization arithmetic count
`2*sum_i((1+nnz_U_column_i)*nnz_L_row_i)` and is independent of the partition
method for a fixed symbolic L/U structure.
