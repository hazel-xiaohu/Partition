# 模型选 P + 条件性 Greedy 决定性验证

冻结协议：

- 五种规则 NB：`2048,4096,6144,8192,10240`；
- 基础 P 只在当前已实现的 `2048,4096` 中选择；
- 使用按矩阵分组的五折 OOF ExtraTrees 预测，目标是 pipeline time；
- Greedy 预测收益至少 5% 才允许偏离安全规则 P；
- 不使用当前矩阵自身的标签训练该矩阵的 P 选择器；
- 不根据结果调整 5% 阈值。

运行：

```bash
cd /openbayes/home
python3 Partition/experiments/decisive_model_p_conditional_greedy_v1/analyze.py \
  --dataset Partition/artifacts/scheme_nb_ranker_v2/combined_33_candidate_dataset.csv \
  --greedy-2048 Partition/artifacts/scheme_nb_ranker_v2/greedy_p2048_m5_vs_fixed_oracle/runs.csv \
  --greedy-4096 Partition/artifacts/scheme_nb_ranker_v2/greedy_p4096_m5_vs_fixed_oracle/runs.csv \
  --output Partition/artifacts/decisive_model_p_conditional_greedy_v1
```

当前 Greedy 严格配对覆盖 19 个矩阵，每个 P 只有一次测量。报告必须同时保留这一限制。
