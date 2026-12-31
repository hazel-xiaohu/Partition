# P0 跨平台 Calibration v1

冻结矩阵清单由 `build_calibration_set.py` 从已有、带哈希的规范化manifest生成。

```bash
cd /openbayes/home
python3 Partition/experiments/p0_calibration_v1/build_calibration_set.py \
  --allowlist suitesparse_block_lu_matrix_split_pro6000_allowlist.csv \
  --core-manifest Partition/artifacts/p0_calibration_v1/matrix_manifest.csv \
  --external-manifest Partition/artifacts/external_nb_allowlist_v1/matrix_manifest.csv \
  --formal33 Partition/artifacts/scheme_nb_ranker_v2/combined_33_candidate_dataset.csv \
  --profiling25 Profiliing/matrix/profiling_candidates.csv \
  --output Partition/artifacts/p0_calibration_v1/calibration_matrices_16.csv
```

换平台时必须使用CSV中的同一规范化矩阵文件并校验 `matrix_sha256`。候选固定为
`NB={1024,2048,4096,8192}`；每组至少3次，pipeline小于1秒的组合补足10次。

注意：10个 `expanded_calibration` 矩阵原属allowlist test split；从本实验开始它们被
消耗为calibration数据，不能再宣称为未触碰外部测试。剩余未使用test矩阵应另行冻结。
