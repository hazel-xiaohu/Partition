import os
import sys
import csv

filename = "/hyperai/home/LBLU-main/matrix/matrix_taco.csv"
#logname = "./pangulu_perf_taco_h100_scalability_2048_5_np_2.log"

def find_string_in_log(file_path, target_string):
    """
    在指定的日志文件中查找目标字符串。

    参数:
        file_path (str): 日志文件的路径
        target_string (str): 要查找的字符串

    返回:
        int: 找到返回 1，否则返回 0
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            for line in file:
                if target_string in line:
                    return 1
        return 0
    except FileNotFoundError:
        # 如果文件不存在，根据需求可以返回 0 或抛出异常
        # 这里简单返回 0，也可以打印错误信息
        print(f"错误：文件 {file_path} 未找到。")
        return 0
    except Exception as e:
        # 其他异常处理
        print(f"读取文件时发生错误：{e}")
        return 0


total = sum(1 for line in open(filename))
print(total)

with open(filename) as csvfile:
    csv_reader = csv.reader(csvfile)
    header = next(csv_reader)
    for i in range(1, total):
        cur_row = next(csv_reader)
        matrix_group = "MM/" + cur_row[4]
        matrix_name = cur_row[5]

#        print(find_string_in_log(logname,"./"+matrix_name + ".mtx"))

#        if find_string_in_log(logname,"./"+matrix_name + ".mtx") == 0:
        if os.path.exists(matrix_name + ".mtx") == False:
            matrix_url = "http://sparse-files.engr.tamu.edu/MM/" + cur_row[4] + "/" + cur_row[5] + ".tar.gz"
            os.system("axel " + matrix_url)
            os.system("tar -zxvf " + matrix_name + ".tar.gz " + "-C " + "./")
            os.system("mv " + matrix_name+"/"+ matrix_name+".mtx ./")
            os.system("rm -rf " + matrix_name + ".tar.gz")
            os.system("rm -rf " + matrix_name)
            os.system("/hyperai/home/PanguLU-main/test/PanguLU -F ./"+matrix_name+".mtx >> pangulu_taco_pro6000_scalability_np_1.log")
            os.system("mpirun -n 2 /hyperai/home/PanguLU-main/test/PanguLU -F ./"+matrix_name+".mtx >> pangulu_taco_pro6000_scalability_np_2.log")
            os.system("mpirun -n 3 /hyperai/home/PanguLU-main/test/PanguLU -F ./"+matrix_name+".mtx >> pangulu_taco_pro6000_scalability_np_3.log")
            os.system("mpirun -n 4 /hyperai/home/PanguLU-main/test/PanguLU -F ./"+matrix_name+".mtx >> pangulu_taco_pro6000_scalability_np_4.log")
            os.system("../../PanguLU_struct_pro6000 -F ./"+matrix_name+".mtx >> pangulu_struct_taco_pro6000_scalability_np_1.log")
            os.system("mpirun -n 2 ../../PanguLU_struct_pro6000 -F ./"+matrix_name+".mtx >> pangulu_struct_taco_pro6000_scalability_np_2.log")
            os.system("mpirun -n 3 ../../PanguLU_struct_pro6000 -F ./"+matrix_name+".mtx >> pangulu_struct_taco_pro6000_scalability_np_3.log")
            os.system("mpirun -n 4 ../../PanguLU_struct_pro6000 -F ./"+matrix_name+".mtx >> pangulu_struct_taco_pro6000_scalability_np_4.log")
            os.system("../../PanguLU_2048_5_pro6000 -F ./"+matrix_name+".mtx >> pangulu_perf_taco_pro6000_scalability_2048_5_np_1.log")
            os.system("mpirun -n 2 ../../PanguLU_2048_5_pro6000 -F ./"+matrix_name+".mtx >> pangulu_perf_taco_pro6000_scalability_2048_5_np_2.log")
            os.system("mpirun -n 3 ../../PanguLU_2048_5_pro6000 -F ./"+matrix_name+".mtx >> pangulu_perf_taco_pro6000_scalability_2048_5_np_3.log")
            os.system("mpirun -n 4 ../../PanguLU_2048_5_pro6000 -F ./"+matrix_name+".mtx >> pangulu_perf_taco_pro6000_scalability_2048_5_np_4.log")
            os.system("rm " + matrix_name+".mtx")
