import re
import csv
import os
import argparse
from collections import defaultdict

class LogMatrixAnalyzer:
    def __init__(self, matrix_pattern=None, time_pattern=None, max_lines_between=5):
        """
        初始化分析器
        matrix_pattern: 匹配矩阵名的正则表达式
        time_pattern: 匹配分解耗时的正则表达式
        max_lines_between: 矩阵名和耗时之间允许的最大行数
        """
        self.matrix_pattern = matrix_pattern or r'/([^/.]+)(?:\.[^./]+)?\.mtx'
        self.time_pattern = time_pattern or r'(\d+\.\d+)\s*GFLOPs'
        self.max_lines_between = max_lines_between

    def extract_matrix_data(self, log_content):
        """提取矩阵数据，处理矩阵名和耗时不在同一行的情况"""
        lines = log_content.split('\n')
        matrix_data = {}

        # 存储找到的矩阵名及其行号
        matrix_positions = []

        # 第一遍扫描：找到所有矩阵名
        for i, line in enumerate(lines):
            matrix_match = re.search(self.matrix_pattern, line, re.IGNORECASE)
            if matrix_match:
                matrix_name = matrix_match.group(1)
                matrix_positions.append((i, matrix_name))

        # 第二遍扫描：为每个矩阵名查找对应的耗时
        for matrix_line, matrix_name in matrix_positions:
            time_found = False

            # 在矩阵名后面的行中查找耗时
            for i in range(matrix_line, min(matrix_line + self.max_lines_between + 1, len(lines))):
                time_match = re.search(self.time_pattern, lines[i], re.IGNORECASE)
                if time_match:
                    matrix_data[matrix_name] = float(time_match.group(1))
                    time_found = True
                    break


        return matrix_data

    def process_log_files(self, log_files):
        """处理多个日志文件"""
        all_data = defaultdict(dict)
        file_names = []

        for i, log_file in enumerate(log_files):
            try:
                with open(log_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                    matrix_data = self.extract_matrix_data(content)

                    # 使用文件名作为标识
                    file_identifier = os.path.basename(log_file)
                    file_names.append(file_identifier)

                    for matrix_name, time in matrix_data.items():
                        all_data[matrix_name][file_identifier] = time

                print(f"✓ 成功处理: {log_file} (找到 {len(matrix_data)} 个矩阵)")

            except Exception as e:
                print(f"✗ 处理文件 {log_file} 时出错: {e}")

        return all_data, file_names

    def export_to_csv(self, all_data, file_names, output_file):
        """导出到CSV文件"""
        try:
            with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.writer(csvfile)

                # 写入表头
                header = ['Matrix Name'] + file_names
                writer.writerow(header)

                # 写入数据行
                for matrix_name in sorted(all_data.keys()):
                    row = [matrix_name]
                    for file_name in file_names:
                        row.append(all_data[matrix_name].get(file_name, 'N/A'))
                    writer.writerow(row)

            print(f"✓ 对比文件已生成: {output_file}")
            print(f"  共处理 {len(all_data)} 个矩阵")

        except Exception as e:
            print(f"✗ 导出CSV文件时出错: {e}")

def main():
    parser = argparse.ArgumentParser(description='分析多个日志文件中的矩阵分解耗时')
    parser.add_argument('log_files', nargs='+', help='日志文件路径')
    parser.add_argument('-o', '--output', default='matrix_comparison.csv',
                       help='输出CSV文件名 (默认: matrix_comparison.csv)')
    parser.add_argument('-mp', '--matrix-pattern',
                       help='匹配矩阵名的正则表达式模式 (默认: matrix[:\s]*([\w\-_]+))')
    parser.add_argument('-tp', '--time-pattern',
                       help='匹配分解耗时的正则表达式模式 (默认: decomposition.*?time.*?(\d+\.?\d*)\s*s)')
    parser.add_argument('-ml', '--max-lines', type=int, default=25,
                       help='矩阵名和耗时之间允许的最大行数 (默认: 5)')

    args = parser.parse_args()

    # 检查文件是否存在
    missing_files = [f for f in args.log_files if not os.path.exists(f)]
    if missing_files:
        print(f"错误: 以下文件不存在: {missing_files}")
        return

    # 创建分析器并处理文件
    analyzer = LogMatrixAnalyzer(
        matrix_pattern=args.matrix_pattern,
        time_pattern=args.time_pattern,
        max_lines_between=args.max_lines
    )

    all_data, file_names = analyzer.process_log_files(args.log_files)

    if not all_data:
        print("未找到任何矩阵分解耗时数据")
        print("提示: 请检查日志格式或使用 -mp 和 -tp 参数指定自定义正则表达式")
        return

    # 导出结果
    analyzer.export_to_csv(all_data, file_names, args.output)

if __name__ == "__main__":
    main()
