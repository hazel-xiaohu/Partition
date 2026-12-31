# fixed_nb_oracle_v1

独立测量 PanguLU-main 在 `NB={2048,4096,6144,8192,10240}` 下的真实性能。不会调用 Partition、greedy、DP 或 uniform selector，也不复用旧消融数据。

每个 `matrix × NB`：预热1次，正式测量5次。正式测量在每个 repeat 内按确定性随机顺序执行五种 NB，降低温度/顺序偏差。每完成一次即原子更新 `runs.csv`，支持 `--resume`。

运行：

```bash
python3 experiments/fixed_nb_oracle_v1/run_fixed_nb_oracle.py \
  --matrices /openbayes/home/LBLU-main/matrix/benchmark_taco \
  --binary /openbayes/home/PanguLU-main/test/PanguLU \
  --output artifacts/fixed_nb_oracle_v1 \
  --nbs 2048 4096 6144 8192 10240 \
  --warmups 1 --repeats 5 --timeout 1800
```

输出：

```text
artifacts/fixed_nb_oracle_v1/
├── manifest.json
├── warmup_status.csv
├── runs.csv
├── logs/<matrix>/nb_<NB>/
└── analysis/
    ├── oracle_by_matrix.csv
    ├── nb_regret_long.csv
    ├── summary.json
    └── report.md
```

主指标为 numerical time 中位数。对每个矩阵定义：

```text
oracle_nb = argmin_NB median(numerical_time)
regret(NB) = time(NB) / time(oracle_nb) - 1
headroom_2048 = regret(2048)
```

是否继续精确分桶 selector 的预注册判据：

- 中位 `headroom_2048 >= 3%`；或者
- 至少25%的矩阵 `headroom_2048 >= 5%`。

满足任一条件：`IMPLEMENT_EXACT_BUCKET_SELECTOR`；否则先不实现复杂 selector。
