# PanguLU：从 GPU Profiling 到性能模型驱动 Partition 的可复现报告

> 状态冻结日期：2026-08-03
> Profiling 平台：NVIDIA H100 80GB HBM3（`H100_SXM_80GB`）
> 当前 Partition 基本粒度：`P=2048`；最大合并宽度：`MAX_NUM=12`
> 当前 Partition SSSSM 路径：dense-only
> 本报告以当前源码、正式 v3 manifest 和已冻结产物为准；旧日志中的 `P=4096, MAX_NUM=5` 等配置只属于历史实验。

## 1. 方法目标与边界

本方法不是训练一个跨所有 GPU 架构通用的模型。完整流程是：

1. 在目标 GPU 上对 GETRF、GESSM、TSTRF、SSSSM 做任务级 profiling；
2. 在 kernel 启动前，由 CPU symbolic replay 重建任务输入结构特征；
3. 用严格任务身份、结构哈希和 NNZ 将特征与 GPU 时间一对一连接；
4. 按矩阵分组训练和验证 kernel 时间模型；
5. 将 H100 模型导出为 C/C++ 推理代码；
6. symbolic 阶段先按基本粒度 `P` 构造块和任务摘要，再预测统一或混合分块方案的数值阶段代价；
7. 仅在预测收益超过安全阈值时合并相邻基本块，最终仍输出原有 `ptr[]` 接口。

模型具有 input-aware 特性，因为输入包括尺寸、NNZ、稀疏不规则度、局部性和估算 operations/bytes；模型具有 platform-specific hardware-aware 特性，因为时间标签、Roofline 系数和 residual 树均来自指定 GPU。换 GPU 时必须重新 profiling、训练和导出，不能混用 H100 标签。

## 2. 代码与数据版本

| 组件 | 路径 | 当前 Git HEAD | 用途 |
|---|---|---|---|
| Profiling | `/output/Profiliing` | `d98a46893bd10f7ee9847c1613aa0d679a95d916` | GPU 采集、feature replay、严格合并、v3 训练 |
| Partition | `/output/Partition` | `4615643c4a02329b84a979a133eefa1fb0311873` | symbolic 缓存、模型推理、统一/混合分块 |
| Baseline | `/output/PanguLU-main` | 当前目录不是 Git 仓库 | 原生规则分块基线 |

两个 Git 仓库当前均有未提交工作树修改。因此，严格复现时除记录 HEAD 外，还必须保存以下内容的补丁或完整快照：

```bash
git -C /output/Profiliing status --short
git -C /output/Profiliing diff > profiling_worktree_20260803.patch
git -C /output/Partition status --short
git -C /output/Partition diff > partition_worktree_20260803.patch
```

硬件注册表位于：

- `/output/Profiliing/artifacts/platform_registry.json`
- `/output/Partition/artifacts/platform_registry.json`

隔离规则是：GPU 时间标签必须带 `hardware_id`；不同 GPU 标签不得混训；CPU replay 只有在结构校验通过后才可复用；部署模型必须与运行 GPU 匹配。目前 kernel profiling 和建模属于 H100。RTX PRO 6000 Blackwell 数据只包括规则 NB 实验，不属于 H100 kernel 训练集。

## 3. Kernel 定义与预测目标

| Kernel | 运行前输入 | 输出 | 建模标签 |
|---|---|---|---|
| GETRF | 对角块 A | L、U | `time_kernel_ms` |
| GESSM | A、L | X | `time_kernel_ms` |
| TSTRF | A、U | X | `time_kernel_ms` |
| SSSSM | A、L、U | 更新后的 A | `time_kernel_ms` |

所有结构特征必须在目标 kernel 启动前可得到。禁止将 kernel launch 后测得的 cache 命中率、实际 occupancy、动态临时缓冲使用量或执行后输出统计作为在线输入。CUDA Event 只测目标 GPU kernel；`time_total_ms` 和 `time_preprocess_ms` 可用于诊断，但不是当前纯 kernel 模型标签。

历史 profiling 同时强制运行 SSSSM dense 和 sparse，以同一批 task identity 分别训练两个模型。当前 Partition 中：

```c
#define PANGULU_SSSSM_DENSE_ONLY 1
```

因此在线决策只累加 `SSSSM_dense`；`SSSSM_sparse` 数据和模型保留作历史对照，不进入当前决策。

## 4. Profiling 矩阵与实验设计

正式在线安全数据来自 24 个矩阵、24 个不同 SuiteSparse group：

```text
2cubes_sphere, ASIC_320k, Andrews, CoupCons3D, FEM_3D_thermal2,
analytics, bauru5727, boneS10, crashbasis, denormal, ecology1,
inline_1, lhr71, lowThrust_13, mac_econ_fwd500, marine1,
parabolic_fem, power197k, pwtk, qa8fk, ss1, stokes128, wang4, xenon2
```

冻结路径：`Profiliing/artifacts/online_safe_v2/complete_24_matrices.txt`。候选原表为 `Profiliing/matrix/profiling_candidates.csv`。矩阵选择遵守：行数不超过 1,000,000；numeric real/integer；拒绝 complex 和 pattern-only；尽量不同 group 和应用类型。

Profiling 维度：

```text
block_size = {1024, 2048, 4096, 8192, 16384}
SSSSM variant = {dense, sparse}
MPI ranks = 1
timeout = 1800 s / run
seed = 20260727
```

现存正式数据来自每种配置一次 measured run。历史 campaign 使用过一次 warmup；新的正式复现应在论文 protocol 中固定 warmup/repeat，并完整报告。非有限残差 `inf/nan` 可记录并忽略，但非零退出、超时、catalog 缺失或进程提前退出仍判失败。

示例采集命令：

```bash
cd /output/Profiliing
python3 script/run_profiling_suite.py \
  --matrix-list artifacts/online_safe_v2/complete_24_matrices.txt \
  --binary ./test/PanguLU \
  --block-sizes 1024 2048 4096 8192 16384 \
  --repeats 1 --warmups 1 --np 1 --timeout 1800 \
  --hardware-id H100_SXM_80GB \
  --gpu-model "NVIDIA H100 80GB HBM3" \
  --output artifacts/online_safe_v2/campaigns/run_reproduced
```

断点续跑在相同命令末尾增加 `--resume`。下载可用 `--suitesparse-csv` 和 `--matrix-cache`；GPU 运行开始后，已下载矩阵的 profiling 本身不需要网络。

每个矩阵聚合目录含四份 CSV：`GETRF.csv`、`GESSM.csv`、`TSTRF.csv`、`SSSSM.csv`。SSSSM CSV 用 `kernel_variant` 区分 dense/sparse。

## 5. Feature replay v3

Feature replay 只执行 CPU symbolic 分析，不启动目标 GPU kernel。它重建每个 kernel task 在运行前可知的块 CSC/派生 CSR 结构，并输出 v3 catalog。

```bash
cd /output/Profiliing
bash script/build_feature_replay.sh
python3 script/run_feature_replay.py \
  --matrix-list artifacts/online_safe_v2/complete_24_matrices.txt \
  --block-sizes 1024 2048 4096 8192 16384 \
  --binary build/feature_replay_v3/PanguLUFeatureReplay \
  --schema-version v3 --timeout 1800 --resume \
  --output artifacts/online_safe_v3/feature_replay_v3_24_csc
```

如果失败项已经修复，可重新运行相同 `--resume` 命令。Replay 可以断网执行。

### 5.1 v3 尺寸语义

- `block_rows`、`block_cols`：实际矩形任务尺寸；GESSM/TSTRF 不再假设方块。
- `aspect_ratio = block_rows / block_cols`。
- `min_dimension`、`max_dimension`：矩形两维的最小/最大值。
- `main_dimension`：实际 kernel launch 使用的主维度；GETRF 和 SSSSM 当前以 row 为主维度，GESSM/TSTRF 按各自 launch 逻辑定义，不能简单用 `max(rows, cols)`。

### 5.2 operations 与 bytes

统一 operations 定义：

\[
O_{v2}=2N_{MAC}+N_{DIV}.
\]

一个乘加计为 2 个浮点运算；一次实际除法计 1 个浮点运算。该定义不是把除法等价为与加法相同的硬件成本，而是提供稳定的算法操作计数；除法数量另以 `num_divisions` 保留，让 residual 模型修正不同指令成本。

`base_bytes_est` 是运行前结构估算，而不是硬件计数器：

\[
B_{base}=B_{value}+B_{index}+B_{pointer}+B_{output-write}.
\]

其中当前在线摘要采用 FP64 value 8 bytes、索引 4 bytes，并按输入/输出 NNZ 和指针数组长度计算。它不声称精确包含 cache line 重放、临时缓冲、atomic 流量或不规则访问放大；这些影响由结构/局部性特征和 residual 学习吸收。

### 5.3 正式 v3 特征组

共同尺寸 6 项：`main_dimension, block_rows, block_cols, aspect_ratio, min_dimension, max_dimension`。

GETRF 共 30 项：共同尺寸；输入/两个输出 NNZ；MAC、division；row NNZ mean/max/CV/max-to-mean/empty fraction；work mean/max/CV/max-to-mean/active fraction；输入密度；index/value byte ratio；reuse estimate；block-CSC gap mean/CV/consecutive fraction；active rows；`operation_count_v2`；`base_bytes_est`。

GESSM/TSTRF 各 38 项：共同尺寸；两个输入和一个输出 NNZ；MAC；row 与 col 不规则度；work 统计；两个输入密度；index/value ratio；reuse；block-CSC 和 derived-CSR gap/locality；active rows/cols；operations；bytes。

SSSSM dense/sparse 各 53 项：共同尺寸；三个输入和一个输出 NNZ；MAC；row/col/work 统计；三个输入密度；value bytes、index/value ratio、reuse；CSC/CSR 局部性；active rows/cols；10 个 SSSSM 工作量 bin、nonempty bins、max-bin fraction、estimated sparse launches；operations；bytes。

权威 allowlist 在 `Profiliing/script/feature_sets_v3.py`；逐目标实际清单在 `experiment_manifest_v3.json`。任何报告中的手写清单都应以这两个文件为最终依据。

## 6. GPU CSV 与 replay 的严格连接

严格 join identity 为：

```text
task_id, matrix_id, kernel_type, level, block_row, block_col,
update_k, rank, block_size, process_rows, process_cols
```

连接后还必须检查 `structure_hash` 以及对应输入/输出 NNZ。结构不一致时整条任务拒绝进入训练集，不能以近似 join 或缺失值填充绕过。

```bash
python3 script/merge_feature_replay_gpu.py \
  --campaign artifacts/online_safe_v2/campaigns/run_001 \
  --replay artifacts/online_safe_v3/feature_replay_v3_24_csc \
  --matrix-list artifacts/online_safe_v2/complete_24_matrices.txt \
  --output artifacts/online_safe_v3/training_v3_strict

python3 script/build_model_ready_v3.py \
  --input artifacts/online_safe_v3/training_v3_strict/merged_tasks.csv \
  --output artifacts/online_safe_v3/model_ready_v3
```

当前严格审计：accepted 727,546 行；GETRF 23,362、GESSM 91,196、TSTRF 96,026、SSSSM 516,962；拒绝 19,262 行，全部为 `structure_hash` mismatch；accepted 中不存在重复 join key，也不存在结构/NNZ mismatch。

GETRF/GESSM/TSTRF 在 dense/sparse campaign 中是同一 kernel 的重复实测，严格校验后按相同 task identity 取两次时间的中位数：

- GETRF：11,681 个逻辑样本；
- GESSM：45,598 个逻辑样本；
- TSTRF：48,013 个逻辑样本。

SSSSM dense/sparse 各保留 258,481 个样本并独立训练，二者 task identity 和五折划分严格对齐。

## 7. 正式 v3 训练与验证

### 7.1 数据划分

正式协议是共享、确定性的 matrix-grouped 5-fold，而不是逐行随机划分：同一矩阵的所有任务只能位于一个 fold。五个目标共享同一个矩阵 fold 映射，seed 为 `20260729`；算法使用 SHA-256 稳定排序并平衡五个目标的样本负载。

```bash
cd /output/Profiliing
source .venv-ebm/bin/activate
python3 script/run_v3_shared_split_experiments.py \
  --input-dir artifacts/online_safe_v3/model_ready_v3 \
  --output artifacts/online_safe_v3/experiments_grouped_5fold_v3_reproduced \
  --seed 20260729 --folds 5
```

输出目录必须为空。训练先生成 OOF 预测和指标，再在全数据上重训部署模型。旧的 19/5 矩阵 holdout 和矩阵内部 8:2 仅用于历史诊断，不是当前正式主结果。

### 7.2 消融

每个目标按同一 folds 依次使用：A size/NNZ；B + arithmetic；C + irregularity；D + memory；E + locality；F filtered-full。消融用于回答不规则访问、稀疏索引、memory traffic 与 locality 是否提供超出 FLOPs/bytes 的信息。

### 7.3 HGB

目标为 `log1p(time_kernel_ms)`，预测后 `expm1` 并截断到非负：

```python
HistGradientBoostingRegressor(
    loss="squared_error",
    learning_rate=0.07,
    max_iter=300,
    max_leaf_nodes=31,
    min_samples_leaf=30,
    l2_regularization=1.0,
    random_state=seed_for_target_fold,
)
```

### 7.4 EBM

```python
ExplainableBoostingRegressor(
    max_bins=128, max_interaction_bins=32, interactions=10,
    outer_bags=4, inner_bags=0, learning_rate=0.04,
    max_rounds=1800, early_stopping_rounds=100,
    min_samples_leaf=20, n_jobs=4, random_state=seed_for_target_fold,
)
```

EBM 同样拟合 `log1p(time)`，用于可解释曲线和交互诊断；当前部署并未采用 EBM。

### 7.5 Analytical Roofline 与 Roofline-residual HGB

对每折训练集，先将 operations 和 bytes 分别除以其正值中位数，然后以 NNLS 拟合非负线性基线：

\[
T_R=\beta_0+\beta_O\frac{O}{s_O}+\beta_B\frac{B}{s_B},\qquad \beta\ge0.
\]

代码部署时将尺度吸收入系数，等价写为：

\[
T_R=b_0+b_OO+b_BB.
\]

Residual 模型使用与 F filtered-full 相同的结构特征拟合：

\[
r(x)=\log(1+T)-\log(1+T_R),
\]

最终预测为：

\[
\hat T=\max\{0,(1+T_R)\exp(\hat r(x))-1\}.
\]

因此它不是只含计算密度的传统 Roofline；Roofline 提供物理尺度，HGB residual 学习稀疏不规则性、局部性和形状造成的偏差。

### 7.6 五折正式结果

| Kernel | 推荐离线模型 | MAPE | MdAPE | P95 APE | R² |
|---|---|---:|---:|---:|---:|
| GETRF | Roofline-residual HGB | 14.53% | 7.51% | 54.63% | 0.9979 |
| GESSM | HGB | 8.96% | 5.46% | 27.73% | 0.6718 |
| TSTRF | HGB | 8.32% | 5.41% | 25.39% | 0.6902 |
| SSSSM-dense | Roofline-residual HGB | 12.74% | 9.26% | 37.42% | 0.9624 |
| SSSSM-sparse | HGB | 39.08% | 25.91% | 114.49% | 0.5717 |

MAPE 是逐任务绝对百分比误差的均值；MdAPE 是中位数；P95 APE 是 95% 样本不超过的误差；R² 衡量绝对时间方差解释度。MAPE 与 R²关注点不同，不能相互替代。当前正式训练 wall-clock 为 1727.044 s，其中 CV fit 1434.615 s、最终全量 fit 267.171 s。

## 8. 从正式模型到在线轻量模型

正式 30/38/53 维模型适合离线精度与消融，但逐候选提取全部特征成本较高。已有五折审计比较 full-v3 与 Partition-light：GETRF 30→26、GESSM 38→30、TSTRF 38→30、SSSSM-dense 53→32。MAPE 差值分别为 -0.424、-0.052、+0.096、+0.330 个百分点。SSSSM 的 locality 特征不能无损删除；当前 32 维是明确的 latency/accuracy trade-off。

不过当前 greedy 实际部署使用更轻的“聚合 Roofline + HGB residual”，每类 kernel 只传入 8 项：

```text
block_size, block_rows, block_cols, operation_count_v2,
base_bytes_est, aspect_ratio, min_dimension, max_dimension
```

聚合模型以该候选区间内某类任务的平均 operations、平均 bytes、平均 rows/cols 做一次预测，再乘任务数。生成代码位于：

- `Partition/src/pangulu_partition_hgb_v3_aggregate_generated.h`
- `Partition/src/pangulu_partition_hgb_v3_light_generated.h`
- `Partition/src/pangulu_partition_model.h`

当前 H100 Roofline 系数（单位为 ms）为：

| Kernel | intercept | ms/operation | ms/byte |
|---|---:|---:|---:|
| GETRF | 1.426272963 | 2.036198406e-8 | 1.254338364e-7 |
| GESSM | 0.221607127 | 5.083443866e-9 | 4.976168899e-8 |
| TSTRF | 0.255877906 | 5.077768745e-9 | 6.002931327e-8 |
| SSSSM-dense | 0.023941182 | 5.607089054e-9 | 0 |
| SSSSM-sparse | 0.277641006 | 8.151661422e-9 | 3.645705081e-9 |

对某类 kernel，在线聚合代价为：

\[
T_k=n_k\left[(1+T_R(\bar O,\bar B))\exp(r_k(\bar x))-1\right].
\]

单 GPU 假设下，层/方案总代价直接相加：

\[
T_{scheme}=T_{GETRF}+T_{GESSM}+T_{TSTRF}+T_{SSSSM-dense}.
\]

注意：当前 `pangulu_partition_greedy_refine_layer_cost()` 仍直接调用同一个聚合模型。53 维精筛接口已预留但尚未真正部署；不能把当前实现描述成“8 维粗筛 + 53 维精筛已完成”。

## 9. P 与 MAX_NUM 的确定

### 9.1 基本粒度 P

P 不是从单个 kernel 最优 block size直接推出，而是独立 calibration 集上的端到端规则 NB operating point。16 个不同 group/kind 矩阵测试 `NB={1024,2048,4096,8192}`；常规配置 3 次、亚秒配置 10 次，取中位数，共 360 次成功。

选择规则：计算每个 P 相对候选 oracle 的 geometric-mean regret；保留距最佳不超过 1 个百分点且 P90 regret≤10%的候选；选其中最小 P，以保留组合搜索分辨率。结果：2048 geomean regret 2.51%、P90 6.95%；4096 为 3.35%/7.13%，两者合格，故选择较小的 `P=2048`。16/16 leave-one-matrix-out 仍选 2048；10,000 次 bootstrap 中 2048 选择率 75.31%。它应表述为 calibration-selected operating point，不是数学唯一最优。

### 9.2 MAX_NUM

RTX PRO 6000 的大矩阵 NB 扫描表明 1024 无胜出，2048 是合理下界；边界矩阵额外测 `24576,32768`，24576 偶有收益，32768 未产生新收益。因此在该轮 calibration 上冻结：

```text
P = 2048
MAX_NUM = 12
最大块宽 = P * MAX_NUM = 24576
```

这只是候选上界的经验校准。换平台或重新定义正式矩阵集后，应重做 P/MAX_NUM calibration；尤其不能把 RTX 的 NB 标签混入 H100 kernel 模型。

## 10. Symbolic 缓存与候选任务摘要

当前 `pangulu_symbolic.h` 在生成最终排序后的 symbolic L、并构造 `U=L^T` 时，同步调用缓存接口，不再事后完整重扫 L/U：

1. 按 `P=2048` 将矩阵划为 `ceil(N/P)` 个基本块；
2. 为 L/U 建立 block-cell NNZ、按列 group 指针、block id 和 count；
3. 为每个基本层生成 GETRF/GESSM/TSTRF/SSSSM 的 task count、operations、bytes、rows/cols sum；
4. 对基本层摘要建立 prefix；
5. 廉价候选摘要用 prefix 差在 O(核种类) 时间得到；
6. 只有需要精确检查的候选才调用 `summarize_layer()` 扫描相关边界结构；
7. 最终只改变内部决策，`ptr[]` 输出接口保持不变。

可通过 `PANGULU_PARTITION_CPU_THREADS=1|2|4|8` 控制 base summary/cache 的 OpenMP 并行；依赖前缀状态的最终 `ptr[]` 发射仍保持串行，以保证确定性。

## 11. Partition 搜索策略

运行选择：

```bash
export PANGULU_PARTITION_MODE=greedy       # 非 legacy 路径
export PANGULU_PARTITION_ALGORITHM=greedy  # 或 no_merge/uniform_nb/dp/greedy_gated/greedy_enum
```

### 11.1 no_merge

固定所有基本块宽度为 1，即规则 `NB=P=2048`。它是与 Partition 相同二进制、相同 preprocessing 路径的安全基线。

### 11.2 uniform_nb

枚举统一宽度 `w=1..MAX_NUM`，但默认不超过训练最大 NB 16384，即实际 `NB∈{2048,4096,...,16384}`。对每个统一方案聚合四类任务代价，选择最低者；若相对 `NB=P` 的预测收益不足 5%，回退到 P。该路径用于“模型选择统一 NB”，不是混合分块。

### 11.3 greedy_enum（离线枚举参考）

从前向后，在当前位置枚举 `width=2..min(MAX_NUM, remaining)`；对每个宽度比较：

\[
gain(w)=\frac{T_{separate}(w)-T_{fused}(w)}{T_{separate}(w)}.
\]

选择 gain 最大的宽度；若最大 gain <5%，保留 width=1。接受后跳到新区间末端继续。因此它是局部前向贪心枚举，不是全局 GPU 实测 oracle，也不是 DP。

### 11.4 greedy_gated

先用 prefix 聚合摘要给所有宽度廉价排序；保留 coarse top-K、与 coarse best 相差不超过 epsilon 的候选，以及 width=2 anchor；只对 survivor 做精确 `summarize_layer()`。默认：

```text
PANGULU_PARTITION_GATE_TOPK=6
PANGULU_PARTITION_GATE_EPSILON=0.02
PANGULU_PARTITION_GREEDY_MIN_BENEFIT_RATIO=0.05
anchor_width=2
```

### 11.5 greedy（当前最低开销相邻二元扩展）

每个边界只判断“当前块是否再吞并下一个 P 块”，直到 cut、尾部或宽度达到 MAX_NUM：

- coarse gain ≥8%：直接 merge；
- coarse gain ≤2%：直接 cut；
- 2% < gain <8%：调用一次 exact summary/refine；
- refined gain ≥5%：merge，否则 cut。

环境变量：`PANGULU_PARTITION_BINARY_LOW_RATIO=0.02`、`PANGULU_PARTITION_BINARY_HIGH_RATIO=0.08`。由于当前 refine cost 与 coarse cost 共用同一聚合模型，所谓 refine 目前主要区别是候选摘要精确程度，而不是模型维数。

### 11.6 DP

DP 在当前可加预测代价下寻找全局最小预测 cost 的分块路径；它是模型 oracle，不是实测 oracle。它适合离线评价 greedy 搜索损失，不是当前最低开销在线默认。

## 12. 计时与公平对比

Partition 输出：

```text
partition greedy v1: ... build=... ms search=... ms predicted=... ms
```

- `build + search`：混合分块决策内部 overhead；
- `predicted`：模型估计的最终数值 kernel 总时间，不是在线决策耗时；
- `symbolic_total_ms`：完整 symbolic wall-clock，包含原生 symbolic 与新增缓存/决策；
- `pipeline_total_ms`：程序统一 pipeline wall-clock；
- numerical 时间：只比较数值分解阶段。

对 overhead 的最公平估计不是简单用 Partition 自报的 build+search 与 Main 相减，而是：

\[
overhead_{symbolic}=T^{Partition}_{symbolic\_total}-T^{Main}_{symbolic\_total},
\]

并要求相同矩阵、GPU、MPI、编译选项、日志级别和重复协议。端到端主指标是 `pipeline_total_ms`；numerical 改善用于解释机制。逐候选日志和 `fflush` 默认关闭，详细诊断用 `PANGULU_LOG_VERBOSE=1` 或相应 audit 环境变量开启，但不能在正式计时中开启。

## 13. 当前实验证据与正确表述

33 个具有五-NB实测的矩阵上，按矩阵 OOF ExtraTrees 在 P={2048,4096} 二选一：top-1 75.76%，相对五-NB oracle 中位 regret 0%、geomean regret 1.64%、P90 5.42%。这是方案级 P 选择证据，不等于 kernel 模型准确率。

19 个严格配对矩阵上，Greedy 相对同 Partition 二进制 `no_merge`：numerical 几何平均下降 9.62%，pipeline 下降 0.90%；5% 条件门控后 pipeline 下降 1.03%。因此可靠主张是“模型选择 P/NB + 安全规则基线，Greedy 为条件性增量”，不能声称混合分块普遍显著改善端到端性能。

近期 H100 六方案和 10 矩阵六 NB 实验属于后续验证批次，不应与 RTX calibration 或 H100 kernel 训练标签混成一个统计总体。

## 14. 完整复现顺序

1. 冻结 GPU、驱动、CUDA、MPI、编译器、Git HEAD、dirty patch 和矩阵 SHA-256。
2. 在新硬件上重做独立 P/MAX_NUM calibration；冻结后不得根据 final test 改参。
3. 下载冻结 profiling 矩阵并校验格式/哈希。
4. 编译 Profiling；用固定 block sizes、warmup/repeat/timeout 采集 GPU CSV。
5. 编译并运行 feature replay v3；检查所有矩阵×block size 完成状态。
6. 严格 join；任何 structure hash/NNZ 不一致任务拒绝。
7. 合并 GETRF/GESSM/TSTRF 重复标签中位数；SSSSM 两 variant 独立保留。
8. 运行共享 matrix-grouped 5-fold 消融及 HGB/EBM/Roofline-residual 对比。
9. 依据 OOF 指标选择模型；再用全数据训练部署 artifact。
10. 导出目标硬件对应的 C/C++ residual 树和 Roofline 系数；核对 `PANGULU_PARTITION_MODEL_HARDWARE_ID`。
11. 用同一 symbolic 输入对 Python joblib 与 C 推理逐样本比对，设置数值容差并保存结果。
12. 先跑 `no_merge`、`uniform_nb`、`greedy_enum` 审计，再冻结 gated/binary 阈值。
13. 在完全独立 final test 集上比较 Main native、Main fixed P、模型 uniform NB、固定-NB oracle、Partition no_merge、greedy/gated/enum。
14. 每个配置先验证 residual/正确性，再按同一重复数报告 median numerical、symbolic、preprocessing 与 pipeline；失败明确记 Failed，不插值。

## 15. 关键产物索引

```text
Profiliing/artifacts/online_safe_v3/model_ready_v3/
Profiliing/artifacts/online_safe_v3/training_v3_strict/training_set_audit_v3.json
Profiliing/artifacts/online_safe_v3/experiments_grouped_5fold_v3/
Profiliing/script/feature_sets_v3.py
Profiliing/script/run_v3_shared_split_experiments.py
Profiliing/artifacts/platform_registry.json

Partition/src/pangulu_symbolic.h
Partition/src/pangulu_partition_model.h
Partition/src/pangulu_partition_greedy_v1.h
Partition/src/pangulu_partition_hgb_v3_aggregate_generated.h
Partition/artifacts/p0_calibration_v1/CALIBRATION_16_REPORT.md
Partition/artifacts/decisive_model_p_conditional_greedy_v1/FINAL_REPORT.md
Partition/artifacts/platform_registry.json
```

## 16. 尚未闭合的复现缺口

1. 当前仓库有未提交修改，仅记录 Git HEAD 不足以复现，必须提交或保存 patch。
2. 当前 full-v3 多特征模型没有真正部署为 greedy 第二层精筛；论文和代码说明必须一致。
3. 当前聚合模型按平均任务特征分桶预测再乘频次，需继续用逐任务求和验证候选排序误差。
4. `base_bytes_est` 是结构估算，不是精确 DRAM traffic；需用消融和 launch-sensitivity 实验支撑稳健性表述。
5. 当前 H100 profiling 最大训练 block size 为 16384；对 24576 等候选属于外推，应由安全阈值、分布检查和实测验证约束。
6. 当前 dense-only SSSSM 与原生 PanguLU-main mixed/auto SSSSM 实现不同。若作为论文主比较，必须额外提供同 kernel-policy 对齐的 baseline，或明确把差异单独消融。
7. calibration、训练、门控规则开发和 final test 的矩阵集合必须互斥；已被用于调参的矩阵不能再次宣称为 untouched final test。

只有在上述版本、硬件、数据隔离和模型部署状态全部冻结后，这套流程才能作为论文中的完整可复现方法。
