# v4.1 local-delta scan exploration

The frozen `task_view` implementation scans every symbolic L/U entry in the
suffix `[origin,N)` at every base-block boundary. Its suffix cache preserves
only the previous GETRF feature vector; it does not preserve the row/column
counts needed to construct the next split. The resulting cumulative scan cost
is approximately proportional to the sum of suffix NNZ counts.

The local-delta implementation must remain opt-in until exact equivalence is
verified. The frozen mode remains `PANGULU_PARTITION_MODE=task_view`. The new
experimental mode will be selected explicitly and must fall back to the frozen
scan whenever its cache is unavailable or inconsistent.

For consecutive boundaries, the next whole suffix is exactly the previous
lower-right view `(a2,l2,u2)`. Peeling one base block changes only the diagonal
views `(a1,l1,u1)`, the upper-right GESSM view `ug`, the lower-left TSTRF view
`lt`, and the lower-right suffix counts obtained after removing those boundary
contributions. A CSC traversal is sufficient for the diagonal and `lt`; an
auxiliary CSR representation of symbolic U permits `ug` to be scanned by only
the peeled rows instead of rescanning all future columns.

Required validation invariants for every boundary are:

1. all 11 view dimensions and NNZ counts match the frozen full scan;
2. every row/column count vector used by v4.1 matches exactly;
3. all four kernel feature vectors match within floating-point tolerance;
4. predicted task costs, merge decision, and final `ptr[]` match;
5. on any mismatch, log the first differing field and use the frozen result.

The first implementation stage should add the cache and shadow validation
without changing decisions. Only after zero mismatches on the profiling and
independent test matrices should local-delta results become selectable.
