# 实验入口

首次使用请先完成[根目录 README](../README.md) 的 `make check` 和单矩阵运行。该流程使用仓库自带的模型。以下批量实验还需要矩阵集、基线程序或历史采样数据。

## 比较分块策略

从仓库根目录执行。将 `--matrices` 指向直接包含 `.mtx` 的目录，将 `--main-bin` 指向独立编译的 PanguLU 基线。脚本逐个启动单进程程序，完整比较需要 GPU。

```bash
python3 script/run_partition_quality_benchmark.py \
  --matrices /path/to/matrices \
  --main-bin /path/to/PanguLU-main/test/PanguLU \
  --partition-bin ./test/PanguLU_output_matrices \
  --p 2048 --repeats 3 --limit 2 \
  --output results/quality
```

- `--p` 控制基线固定块宽，应与当前 Partition 编译时的 `SLAB_SIZE` 一致。默认对比基线原生选择、固定块宽，以及 Partition 的 `no_merge`、`uniform_nb`、`greedy` 和 `dp`。
- `--limit` 限制矩阵数量。移除后运行整个目录。使用 `--fixed-sweep 4096 8192` 增加固定块宽对照。
- 查看 `runs.csv` 中的返回码和误差，再对照 `logs/` 原始输出与 `report.md` 汇总。仅在输入、二进制和配置不变时使用 `--resume`。更换条件时请换输出目录。
- 比较 `greedy_backward_cached` 与参考版时，使用根目录的命令分别运行并导出两个边界文件。两个命令需使用相同的 `PANGULU_PARTITION_BACKWARD_MODEL`。

## 查找历史实验

| 目录或脚本 | 内容 |
| --- | --- |
| [backward_interval_cache_v1](backward_interval_cache_v1/) | 缓存与参考计算的对照检查 |
| [backward_model_v4_1_v4_2_five_h100_v1](backward_model_v4_1_v4_2_five_h100_v1/) | 同一组矩阵比较两版反向预测器 |
| [h100_sptrsv_stage16_cuda12_1_v1](h100_sptrsv_stage16_cuda12_1_v1/) | H100 分阶段计时、三角求解与分块参数扫描 |
| [pro6000_sptrsv_stage16_cuda12_8_v1](pro6000_sptrsv_stage16_cuda12_8_v1/) | RTX PRO 6000 平台对照 |
| [beam_convergence_h100_v1](beam_convergence_h100_v1/) | 束搜索宽度和收敛性分析 |
| [train_export_direct_log_xgboost_abcd.py](../script/train_export_direct_log_xgboost_abcd.py) | 从外部 profiling 样本训练并导出预测器 |

历史脚本保存了原实验环境的目录布局。运行前检查脚本中的 `/output/Partition`、`/openbayes/home`、CUDA 路径、矩阵清单和输出目录。部分分析脚本直接消费之前的 CSV，部分运行脚本会下载矩阵或覆盖结果。各实验所需的 `build_native`、`build_structure`、`build_dynamic` 可执行文件、原始数据、平台库和运行日志需自行准备。主程序的构建和符号检查均不依赖这些目录。

[从 profiling 到分块的历史记录](../docs/profiling_to_partition_reproducibility_20260803.md) 提供早期流程背景。[区间缓存设计](../docs/backward_interval_cache_v1.md) 描述 v4.1 阶段的实现。当前代码已支持通过环境变量选择反向模型。
