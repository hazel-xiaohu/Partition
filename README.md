# Partition

Partition 基于 PanguLU，在稀疏 LU 分解的符号分析阶段选择分块边界。输入为 Matrix Market 方阵，输出为一组有序边界 `ptr[]`。可以只导出边界，也可以继续在 GPU 上执行数值分解、三角求解和误差检查。

程序先用 METIS 重排序，从符号 L/U 提取每个候选块的稀疏结构特征，再估计 GETRF、GESSM、TSTRF 和 SSSSM 的计算代价。MPI 的 0 号进程选择边界，完整求解时将边界广播给其他进程。仓库包含推理所需的模型头文件，编译和运行无需安装 Python 版 XGBoost。

## 快速开始

在 Linux 上准备 GNU Make、支持 C++11 和 OpenMP 的编译器、MPI C++ 编译包装器、CUDA Toolkit（含 nvcc、cuSPARSE 和 CUDA Runtime）以及 METIS 5。示例测试使用 Python 3 标准库。完整求解需要可用的 NVIDIA GPU 和驱动，符号测试只需能编译并加载这些库。

**先确认 METIS 的类型宽度。** 随附的 [metis.h](include/metis.h) 设置了 `IDXTYPEWIDTH=64` 和 `REALTYPEWIDTH=64`。请选择匹配的库。链接器可能接受 32 位索引库，但调用 `METIS_NodeND` 时可能崩溃或返回错误排列。

```bash
git clone https://github.com/hazel-xiaohu/Partition.git
cd Partition
export CUDA_PATH=/usr/local/cuda
export CUDA_ARCH=90
export METISFLAGS=/path/to/64bit/libmetis.a
make -j4
make check
```

将 `METISFLAGS` 替换为实际库路径。如果系统默认库与头文件匹配，可省略该行，默认链接 `-lmetis`。静态库依赖独立 GKlib 时，把两者按链接顺序写入同一变量，例如 `export METISFLAGS="/path/to/libmetis.a /path/to/libGKlib.a"`。

| 构建参数 | 默认值 | 调整方式 |
| --- | --- | --- |
| `CUDA_PATH` | `/usr/local/cuda` | 指向包含 `bin/nvcc`、`include` 和 `lib64` 的 Toolkit 根目录 |
| `CUDA_ARCH` | `90` | H100 用 `90`，A100 用 `80`。nvcc 需要支持目标架构 |
| `MPICPP` | `mpic++` | 可指定 `mpicxx` 或 MPI 包装器的绝对路径 |
| `NVCC` | `$(CUDA_PATH)/bin/nvcc` | 可指定其他 nvcc 路径 |

切换架构、编译器或链接参数时，先执行 `make clean`，再用新参数构建。构建产物为 `lib/libpangulu.a` 和 `test/PanguLU_output_matrices`。若运行时提示找不到共享库，请检查所用 MPI 和 CUDA 的库目录是否在动态加载器搜索路径中。

`make check` 生成 4101 阶三对角矩阵，检查默认分块、未合并尾块、反向贪心的缓存与参考结果，以及手动边界覆盖。成功时输出 `Partition symbolic checks passed`。该测试使用默认的 2048 行基础块，在临时目录内执行，跳过 GPU 数值计算。

## 导出分块边界

从仓库根目录运行以下示例。`--write-example` 只创建新文件，重复运行时可以直接复用已有的 `example.mtx`。

```bash
mkdir -p results
python3 test/check_partition.py --write-example results/example.mtx
PANGULU_PARTITION_UNIFORM_AUDIT_ONLY=1 \
PANGULU_PARTITION_ALGORITHM=greedy_backward_cached \
PANGULU_PARTITION_MODEL_MODE=exact \
PANGULU_PARTITION_BACKWARD_MODEL=v4_2 \
PANGULU_PARTITION_PTR_AUDIT=results/ptr.csv \
PANGULU_PARTITION_BACKWARD_AUDIT=results/decisions.csv \
./test/PanguLU_output_matrices -F results/example.mtx
cat results/ptr.csv
```

`ptr.csv` 的列为 `block_index,ptr`。第 i 个块覆盖重排序后的半开区间 `[ptr[i], ptr[i+1])`。第一项为 0，最后一项为矩阵阶数，边界严格递增。切换到 `no_merge` 后，示例的边界为 `0, 2048, 4096, 4101`。`decisions.csv` 记录反向搜索逐步保留或合并边界的预测开销和选择。输出文件以写模式打开，比较多次运行时请使用不同路径。

手动指定边界时，`-N` 表示内部切点数量，必须放在 `-P` 前面。`-P` 包含首尾端点。以下命令将示例分成两块，自动搜索仍会运行，以最终导出的边界为准。

```bash
PANGULU_PARTITION_UNIFORM_AUDIT_ONLY=1 \
PANGULU_PARTITION_PTR_AUDIT=results/manual.csv \
./test/PanguLU_output_matrices -F results/example.mtx -N 1 -P 0,2000,4101
```

## 在 GPU 上求解

使用实数、坐标格式的方阵。加载器会优先尝试读取同名 `.tsv` 二进制缓存，替换矩阵时请避免旧缓存与新输入同名。下面使用单个 MPI 进程，省略仅做符号分析的开关。

```bash
PANGULU_PARTITION_ALGORITHM=greedy_backward_cached \
PANGULU_PARTITION_MODEL_MODE=exact \
PANGULU_PARTITION_BACKWARD_MODEL=v4_2 \
PANGULU_PARTITION_CPU_THREADS=8 \
mpirun -np 1 ./test/PanguLU_output_matrices -F results/example.mtx
```

检查日志中的算法名、模型名、求解误差和结束标记 `pangulu_test---------------------------finish`。启用 `PANGULU_REFACTOR_REPEATS=5` 可复用同一符号结构，恢复矩阵并重复数值分解。加上 `PANGULU_REFACTOR_VERBOSE=1` 可查看逐轮时间。多进程运行前请核对 MPI 线程支持和进程到 GPU 的映射。

| 日志字段 | 含义 |
| --- | --- |
| `base_blocks` / `selected_blocks` | 初始基础块数和自动搜索选出的块数 |
| `predicted` | 模型预测代价，单位 ms。实测时间见 numerical 行 |
| `partition_decision_total_ms` | 分块决策墙钟时间，包含启用的边界文件写入 |
| `symbolic_total_ms` | 包含分块决策的符号阶段时间，不能再加一次决策时间 |
| `the preprocess time` / `the numerical time` | 实测预处理和数值分解时间，单位 s |
| `pipeline_total_ms` | 读入和 METIS 排序后至首次数值分解完成，包含设备初始化、符号分析和预处理。后续验证与三角求解另计 |
| `the sptrsv time` | 三角求解的独立计时，单位 s |

## 选择算法

通过 `PANGULU_PARTITION_ALGORITHM` 切换算法。[符号分析入口](src/pangulu_symbolic.h) 默认设置 `SLAB_SIZE=2048`、`MAX_SLAB_PER_BLOCK=8`。混合分块搜索最多合并 8 个相邻基础块。命令行 `-O` 不会改变上述常量。

| 算法 | 适用场景 |
| --- | --- |
| `greedy`（默认） | 正向贪心，先做粗筛，对临界候选进一步估计 |
| `no_merge` | 保留所有基础块，检查分块与尾块处理 |
| `uniform_nb` | 为整张矩阵选择统一块宽 |
| `greedy_backward` / `greedy_backward_cached` | 从右向左比较保留和合并的代价，默认收益阈值 5%。缓存版复用区间统计量 |
| `dp` | 在可加的预测代价下做动态规划 |
| `beam_backward` / `window_exact_global` | 扩展搜索范围，分别由 `PANGULU_PARTITION_BEAM_WIDTH` 和 `PANGULU_PARTITION_WINDOW_SIZE` 控制 |
| `exhaustive_mixed_oracle` | 在小规模候选空间枚举混合方案，搜索量随基础块数迅速增长 |

反向搜索单独读取 `PANGULU_PARTITION_BACKWARD_MODEL`，默认 `v4_1`。上面的示例显式选择 `v4_2`，对应 H100 SXM 80GB 上训练的直接对数时间模型。更换硬件后请对照实测耗时评估模型。设置 `PANGULU_PARTITION_MODE=legacy` 或 `task_view` 会绕过上述搜索入口。

## 代码与实验

- [分块搜索](src/pangulu_partition_greedy_v1.h)、[结构特征](src/pangulu_partition_symbolic_features.h)、[代价模型](src/pangulu_partition_model.h) 和 [区间缓存](src/pangulu_partition_joint_shadow.h) 实现核心决策。模型参数保存在 `src/*_generated.h`。
- [执行流程](src/pangulu_test.h) 负责边界广播、预处理、分解和求解。[重复分解](src/pangulu_refactor.h) 管理快照与恢复。
- [实验指南](experiments/README.md) 说明基线比较、训练脚本和平台实验的输入依赖。[历史设计文档](docs/) 记录不同时期的实现，当前默认值以源码和本页为准。
- `make kernel_test` 构建四个独立的 [kernel 微基准](kernel_test/ReadME.md)。它们读取导出的矩阵块，输入格式与主程序的 `.mtx` 不同。

本项目沿用 PanguLU 源码中的 [GNU AGPL v3 许可证](LICENSE)。
