# 方案级 NB 排序模型 v2

目标是直接对同一矩阵的五个候选 NB 预测 `pipeline_ms` 并排序，不使用
NB=2048 作为参考标签或默认答案。

## 固定评估协议

1. 14 个开发矩阵按矩阵执行五折 `GroupKFold`。同一矩阵的五个候选不会跨折。
2. 仅根据交叉验证的平均 oracle regret 选择模型。
3. 用全部 14 个矩阵重训并冻结模型。
4. 外部测试自动排除训练集同名矩阵，以及五种 NB 未全部成功的矩阵。
5. 外部集只评估一次，不参与模型或超参数选择。

## 运行

```bash
python3 experiments/scheme_nb_ranker_v2/train_evaluate.py \
  --training artifacts/uniform_p_ranking_5nb_v1/candidate_dataset.csv \
  --external-features artifacts/external_nb_allowlist_v1/predictions/candidate_predictions.csv \
  --external-runs artifacts/external_nb_allowlist_v1/measurements/runs.csv \
  --output artifacts/scheme_nb_ranker_v2
```

主结果位于 `artifacts/scheme_nb_ranker_v2/summary.json`。外部逐矩阵结果位于
`external_by_matrix.csv`，被排除的矩阵及原因位于 `external_excluded.csv`。
