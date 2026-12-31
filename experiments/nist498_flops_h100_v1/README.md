# NIST 498-entry FLOP manifest

The output contains one row for every entry in
`artifacts/nist_dedup891_threeway_h100_v1/download_manifest.csv`.

For supported square-real matrices, `factorization_flops` is the exact integer
printed by PanguLU from its symbolic L/U structure.  It is not reconstructed
from rounded timing output.  Name-confirmed duplicates use the corresponding
local 891-cohort matrix.  Entries excluded as pattern, complex, rectangular,
failed downloads, or weak dimension/NNZ-only duplicates retain an explicit
`flop_status` and an empty FLOP field.

For millisecond timing columns:

```text
GFLOPS = gflops_numerator_for_ms / numerical_ms
```
