# Symbolic 非均匀分块流程

本文描述 `src/pangulu_symbolic.h` 当前启用的 symbolic 分块路径，以及
`src/pangulu_preprocess.h` 如何消费分块结果。

## 总体结构

```mermaid
flowchart TD
    A["输入稀疏矩阵 A"] --> B{"是否定义 symmetric"}
    B -- 否 --> C["fill_in_2_no_sort_pruneL<br/>直接生成符号 L/U"]
    B -- 是 --> D["at_plus_a_dist<br/>构造 A + Aᵀ"]
    D --> E["fill_in_sym_prune<br/>生成符号 L/U"]
    C --> F["L/U symbolic structure"]
    E --> F
    F --> G["计算 L/U NNZ 与估算 FLOPs"]
    G --> H["按4096行顺序扫描 slabs"]
    H --> I["pangulu_selectpoint<br/>比较不分块与候选分块时间"]
    I --> J{"候选分块更快<br/>或累计到5个slab?"}
    J -- 否 --> K["累计当前 slab"]
    J -- 是 --> L["向 ptr[] 写入新边界"]
    K --> H
    L --> H
    H --> M{"最后边界 < N?"}
    M -- 是 --> N["追加非空尾块边界 N"]
    M -- 否 --> O["禁止重复追加 N"]
    N --> P["block_length + ptr"]
    O --> P
    P --> Q["MPI广播边界"]
    Q --> R["建立 index → block 映射"]
    R --> S["符号 L/U 映射到二维块矩阵"]
    S --> T["生成四类数值kernel任务图"]
```

## 切点评估模型

`pangulu_selectpoint()` 比较：

```text
T_unblocked =
    2 * flops_all / GETRF_GFLOPS_FUNC(flops_all)
```

和候选切分后的：

```text
T_blocked =
    T_GETRF(left)
  + T_GETRF(trailing)
  + T_GESSM
  + T_TSTRF
  + T_SSSSM
```

其中每项采用：

```text
T_kernel =
    2 * estimated_flops_kernel
    / KERNEL_GFLOPS_FUNC(estimated_flops_kernel)
```

当 `T_unblocked > T_blocked` 时接受候选切点。

## 边界生成规则

当前常量：

```text
SLAB_SIZE = 4096
MAX_SLAB_PER_BLOCK = 5
```

算法顺序处理完整的4096-row slab：

1. 性能模型建议切分时，在当前 slab 结束处写入边界。
2. 如果模型一直不切分，累计到第5个 slab时强制写边界。
3. 扫描结束后，仅当最后边界小于 `N` 时追加 `N`。

常规块最多约为 `5 × 4096 = 20480` 行，最后一个块可以是小于4096行的尾部。

有效边界必须满足：

```text
ptr[0] = 0
ptr[i] < ptr[i+1]
ptr[block_length] = N
```

## 并行数据竞争修复

边界构造依赖以下共享前缀状态：

```text
block_id
acc_rows
acc_slabs
ptr[]
```

第 `i` 个 slab 是否与前面的 slab合并，会改变后续边界。原OpenMP
`parallel for` 会竞争这些对象，可能造成 `ptr[]` 无序、覆盖、重复、遗漏和
不同运行得到不同分块。

当前修复保持边界生成循环串行。若以后需要并行，应拆成：

```text
阶段1：并行计算各slab结构统计和候选代价
阶段2：串行prefix scan生成ptr[]
```

## 零尺寸尾块修复

旧实现无条件追加 `N`。当最后一个完整 slab已经在 `N` 处切分时，会形成：

```text
..., N, N
```

即零尺寸块 `[N,N)`。当前仅在 `ptr[block_id] < N` 时追加尾部边界。

## Preprocess 如何消费边界

`pangulu_preprocess()` 计算：

```text
block_size[i] = ptr[i+1] - ptr[i]
```

然后建立：

```text
for each block i:
    for global index j in [ptr[i], ptr[i+1]):
        block_row[j] = i

block_col = block_row
```

符号非零元 `(row,col)` 通过 `block_row[row]` 和 `block_col[col]` 映射到二维
块矩阵，继而构建块稀疏结构、进程映射以及GETRF/GESSM/TSTRF/SSSSM任务图。

## 当前性能估算框架

切点已通过 `pangulu_partition_model.h` 接入可替换框架：

```text
候选符号结构
→ online-safe-v2顺序的特征向量
→ provisional Roofline基线
→ 可选HGB residual
→ kernel时间（ms）
```

解析系数集中在 `pangulu_partition_roofline_v2[]`，以后替换系数不需要修改
`pangulu_selectpoint()`。HGB通过以下编译宏安装：

```text
-DPANGULU_PARTITION_HGB_HEADER='"generated_model.h"'
```

若候选特征的 `available_mask` 未覆盖模型所需全部列，HGB residual自动禁用，
不会将缺失特征静默填0后参与决策。

当前构造器已提供size、rows/cols、NNZ、operations、row分布、density和estimated
bytes等汇总特征；逐列局部性与SSSSM bins仍待精确虚拟任务构造器补齐。在这些列
补齐或模型按可构造特征重新训练前，框架只使用解析基线。

`script/export_partition_hgb.py` 可将sklearn HistGradientBoosting树导出为静态
C++节点数组，并生成每个kernel的required-feature mask。

## Online-safe v2 feature construction

`pangulu_selectpoint()` now receives both symbolic L and U plus the candidate origin. It builds temporary structural views for the candidate tasks before any GPU kernel is launched:

- GETRF: diagonal `A = L union U`, with symbolic L and U as outputs.
- GESSM: upper-right U block as A and the first diagonal L block.
- TSTRF: lower-left L block as A and the first diagonal U block.
- SSSSM: trailing diagonal `A = L union U`, lower-left L, and upper-right U.

`pangulu_partition_symbolic_features.h` derives all 61 online-safe-v3 fields from those views: CSR/CSC NNZ distributions, task-specific work items, divisions, byte estimates, index locality and the exact `pangulu_bin_map()` SSSSM bins. A failed allocation rejects the model decision and returns `false`; partially available features never enable the HGB residual. The public result remains the same boolean used to emit `ptr[]`.
