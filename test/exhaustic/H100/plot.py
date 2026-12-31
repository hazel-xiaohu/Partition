#!/usr/bin/env python3
"""
矩阵性能范围可视化工具
输入：
  - 日志文件夹：包含多个 .log 文件，每个文件名=矩阵名，内容包含 "nb=数字" 和 "数字 GFlops"
  - 实际性能文件（可选）：CSV，列：matrix, actual
输出：
  - perf_data.csv：汇总所有提取数据
  - 图表：箱线图展示每个矩阵的性能范围，红色星标实际值
"""

import re
import csv
import sys
import os
import glob
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np

def extract_data(filename):
    """从日志文件提取 nb 和 GFlops 对"""
    nb_list = []
    gflops_list = []
    nb_pattern = re.compile(r'nb=(\d+)', re.IGNORECASE)
    gflops_pattern = re.compile(r'(\d+\.?\d*)\s*GFlops', re.IGNORECASE)
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            for line in f:
                m = nb_pattern.search(line)
                if m:
                    nb_list.append(int(m.group(1)))
                m2 = gflops_pattern.search(line)
                if m2:
                    gflops_list.append(float(m2.group(1)))
    except:
        return [], []
#    if len(nb_list) != len(gflops_list):
#        min_len = min(len(nb_list), len(gflops_list))
#        nb_list = nb_list[:min_len]
#        gflops_list = gflops_list[:min_len]
    return nb_list, gflops_list

def read_actual_file(filepath):
    """读取实际性能CSV，返回 dict {matrix: actual_gflops}"""
    actual_dict = {}
    if not os.path.isfile(filepath):
        print(f"⚠️ 实际性能文件 '{filepath}' 不存在，将跳过标注。")
        return actual_dict
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            header = next(reader, None)
            # 尝试自动识别列
            if header:
                # 如果第一行为表头，检查列名
                if 'matrix' in header and 'actual' in header:
                    idx_matrix = header.index('matrix')
                    idx_actual = header.index('actual')
                else:
                    # 假设第一列为矩阵名，第二列为actual
                    idx_matrix = 0
                    idx_actual = 1
                for row in reader:
                    if len(row) > max(idx_matrix, idx_actual):
                        mat = row[idx_matrix].strip()
                        try:
                            val = float(row[idx_actual])
                            actual_dict[mat] = val
                        except:
                            pass
            else:
                # 无表头，假设两列
                for row in reader:
                    if len(row) >= 2:
                        mat = row[0].strip()
                        try:
                            val = float(row[1])
                            actual_dict[mat] = val
                        except:
                            pass
        print(f"✅ 读取实际性能文件，共 {len(actual_dict)} 个矩阵。")
    except Exception as e:
        print(f"❌ 读取实际文件失败: {e}")
    return actual_dict

def main():
    # ----- 1. 获取日志文件夹 -----
    if len(sys.argv) > 1:
        folder = sys.argv[1]
    else:
        folder = input("请输入日志文件夹路径 (默认当前目录): ").strip() or "."

    if not os.path.isdir(folder):
        print(f"❌ 文件夹 '{folder}' 不存在")
        return

    log_files = glob.glob(os.path.join(folder, "*.log"))
    if not log_files:
        print(f"⚠️ 在 '{folder}' 中没有找到 .log 文件")
        ans = input("是否扫描所有文件（不限于 .log）？(y/n): ").strip().lower()
        if ans == 'y':
            log_files = glob.glob(os.path.join(folder, "*"))
        else:
            return

    if not log_files:
        print("没有找到任何文件。")
        return

    # ----- 2. 提取所有数据 -----
    all_data = []  # list of (matrix, nb, gflops)
    matrix_perf_dict = defaultdict(list)  # matrix -> list of gflops

    for file_path in sorted(log_files):
        file_name = os.path.basename(file_path)
        matrix_name = os.path.splitext(file_name)[0]  # 去扩展名
        matrix_name = re.sub(r'_\d+_\d+$', '', matrix_name)
        nb_vals, gflops_vals = extract_data(file_path)
#        if not nb_vals:
#            print(f"⚠️ {file_name} 未提取到数据，跳过")
#            continue
#        nb_vals = "4096"
        for gflops in gflops_vals:
            all_data.append((matrix_name, gflops))
            matrix_perf_dict[matrix_name].append(gflops)
        print(f"✅ {file_name}: 提取了 {len(nb_vals)} 个数据点")

#    if not all_data:
#        print("❌ 没有提取到任何有效数据")
#        return

    # 保存汇总 CSV
    csv_out = "perf_data.csv"
    with open(csv_out, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['matrix',  'gflops'])
        for row in sorted(all_data, key=lambda x: (x[0], x[1])):
            writer.writerow(row)
    print(f"✅ 汇总数据已保存至 {csv_out}")

    # ----- 3. 读取实际性能文件（可选） -----
    actual_file = input("请输入实际性能CSV文件路径 (无则直接回车跳过): ").strip()
    actual_dict = {}
    if actual_file:
        actual_dict = read_actual_file(actual_file)

    # ----- 4. 绘图：箱线图显示范围，红色星标实际值 -----
    matrices = sorted(matrix_perf_dict.keys())
    if not matrices:
        return

    # 准备箱线图数据
    data_for_box = [matrix_perf_dict[m] for m in matrices]

    # 实际值列表（若缺失则填 None）
    actual_vals = [actual_dict.get(m, None) for m in matrices]

    plt.figure(figsize=(max(8, len(matrices)*0.8), 6))
    plt.rcParams["font.family"] = "Times New Roman"

    # 绘制箱线图
    bp = plt.boxplot(data_for_box, positions=range(1, len(matrices)+1),
                     widths=0.6, patch_artist=True,
                     showmeans=False, showfliers=True,
                     boxprops=dict(alpha=0.7))
    # 填充颜色
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')

    # 标注实际性能（红色星号）
    x_pos = range(1, len(matrices)+1)
    actual_x = []
    actual_y = []
    for i, val in enumerate(actual_vals):
        if val is not None:
            actual_x.append(i+1)
            actual_y.append(val)
    if actual_x:
        plt.scatter(actual_x, actual_y, color='red', marker='*', s=200,
                    label='Actual performance', zorder=5)

    # 设置坐标轴
    plt.xticks(x_pos, matrices, rotation=45, ha='right')
    plt.xlabel('Matrix')
    plt.ylabel('GFLOPS')
    plt.title('GFLOPS Range across Configurations vs Matrix')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()

    # 保存图像
    img_out = "matrix_perf_range.png"
    plt.savefig(img_out, dpi=150)
    print(f"✅ 图表已保存至 {img_out}")

    # 显示图像（如果支持GUI）
    try:
        plt.show()
    except:
        pass

if __name__ == "__main__":
    main()
