# Scheme-level aggregation validation

This validation is added because the online partition decision is made at the
scheme/candidate level rather than at the isolated kernel-task level.  For a
candidate partition scheme \(\Pi\), the predicted time is evaluated as

\[
\widehat T_{\mathrm{scheme}}(\Pi)
=
\sum_{k}\sum_{q\in\mathcal Q_k(\Pi)}
\widehat T_{k,q}.
\]

The key question is whether this aggregated prediction preserves the ordering
of complete schemes, especially the local decision between keeping the current
boundary and merging across it.

## Metrics

For any candidate-level CSV containing one row per complete scheme, use

```bash
python3 /openbayes/home/Partition/script/analyze_scheme_level_aggregation.py \
  --input <candidate_dataset.csv> \
  --output-dir <output_dir> \
  --actual-col measured_numerical_ms \
  --baseline-candidate 2048
```

The script reports:

- scheme-level MAPE, MdAPE, P95 APE, \(R^2_{\mathrm{raw}}\), and \(R^2_{\log}\);
- pairwise ranking accuracy within each matrix;
- oracle top-1 accuracy and final regret,
  \[
  \mathrm{Regret}
  =
  (T_{\mathrm{selected}}-T_{\mathrm{oracle}})/T_{\mathrm{oracle}};
  \]
- actual gain over the fixed baseline \(NB=P\);
- candidate-vs-baseline sign accuracy.

The same script can evaluate multiple prediction columns, so direct XGBoost and
Roofline+XGBoost residual predictions should be retained side by side whenever
both are available in the same candidate CSV.

## Current available validation

The current available candidate CSV is a uniform-NB scheme dataset:

```text
/openbayes/home/Partition/artifacts/scheme_nb_ranker_v2/combined_33_candidate_dataset.csv
```

It contains 33 matrices and 5 uniform-NB candidates per matrix.  It validates
scheme-level aggregation and candidate ranking over complete schemes.  It is
not yet a boundary-level keep/merge validation.

Current outputs:

```text
/openbayes/home/Partition/artifacts/scheme_level_aggregation_eval_v1/combined_33_numerical
/openbayes/home/Partition/artifacts/scheme_level_aggregation_eval_v1/combined_33_pipeline
```

## Boundary-level keep/merge validation still required

To directly report

\[
\operatorname{sign}
(\widehat T_{\mathrm{merge}}-\widehat T_{\mathrm{keep}})
=
\operatorname{sign}
(T_{\mathrm{merge}}-T_{\mathrm{keep}}),
\]

the runtime must collect paired labels for each tested boundary \(b\):

- `matrix`
- `boundary_id` or `base_block`
- `P`, `MAX_NUM`
- `pred_keep_ms`
- `pred_merge_ms`
- `actual_keep_ms`
- `actual_merge_ms`
- `selected_by_model`
- `selected_by_oracle`

Only this paired boundary CSV can support the exact keep/merge accuracy defined
in the manuscript.  The existing uniform-NB validation is still useful, but it
answers the coarser question of whether complete candidate schemes are ranked
correctly.

## Strict boundary-level keep/merge collection

For the mixed-size online partitioner, strict boundary validation is collected
with:

```bash
python3 /openbayes/home/Partition/script/collect_strict_boundary_keep_merge_labels.py \
  --matrix <matrix.mtx> \
  --binary /openbayes/home/Partition/test/PanguLU_output_matrices \
  --output <output_dir> \
  --algorithm greedy_backward \
  --threshold 0.05 \
  --repeats 1
```

For the left-to-right exact variant, replace `greedy_backward` with
`greedy_forward_exact`.

The implementation adds two experiment-only environment variables:

```text
PANGULU_PARTITION_GREEDY_FORCE_BLOCK=<base block id>
PANGULU_PARTITION_GREEDY_FORCE_ACTION=keep|merge
```

When these variables are absent, the partitioner behaves exactly as before.
When they are present, exactly one audited boundary is forced to keep or merge,
while all other boundaries are still decided by the same greedy algorithm.  The
measured label is therefore a real executable partition with a complete GPU
numerical factorization.

The output files are:

```text
normal_audit.csv                  # predicted keep/merge cost for each visited boundary
boundary_keep_merge_labels.csv    # predicted and measured keep/merge labels
forced_runs.csv                   # raw forced-run timing records
summary.json                      # strict boundary metrics
logs/                             # full stdout/stderr logs
```

The main strict metrics are:

- sign accuracy between
+  `pred_merge_ms - pred_keep_ms` and
+  `actual_merge_numerical_ms - actual_keep_numerical_ms`;
- threshold decision accuracy under the same 5% rule used by the partitioner;
- weighted sign/threshold accuracy, where the weight is the measured absolute
+  keep/merge time gap;
- boundary regret, defined as the extra measured numerical time of the model's
+  selected action relative to the better of forced keep and forced merge.

This is stricter than scheme-level uniform-NB validation, but it is still a
single-boundary intervention test.  A full global partition oracle still
requires exhaustive or DP-style enumeration with real GPU measurements and
cannot be inferred by summing independent single-boundary interventions.
