import os
import sys
import csv

filename = "/hyperai/home/LBLU-main/matrix/generality.csv"

total = sum(1 for line in open(filename))
print(total)

with open(filename) as csvfile:
    csv_reader = csv.reader(csvfile)
    header = next(csv_reader)
    for i in range(1, total):
        cur_row = next(csv_reader)
        matrix_group = "MM/" + cur_row[4]
        matrix_name = cur_row[5]
        if os.path.exists(matrix_name + ".mtx") == False:
            matrix_url = "http://sparse-files.engr.tamu.edu/MM/" + cur_row[4] + "/" + cur_row[5] + ".tar.gz"
            os.system("axel " + matrix_url)
            os.system("tar -zxvf " + matrix_name + ".tar.gz " + "-C " + "./")
            os.system("mv " + matrix_name+"/"+ matrix_name+".mtx ./")
            os.system("rm -rf " + matrix_name + ".tar.gz")
            os.system("rm -rf " + matrix_name)

        os.system("CUDA_VISIBLE_DEVICES=1 mpirun -n 1 ../../PanguLU_4096_4 -F ./"+matrix_name+".mtx >> pangulu_perf_h100_generality_4096_4.log")
        os.system("CUDA_VISIBLE_DEVICES=1 mpirun -n 1 ../../PanguLU_4096_5 -F ./"+matrix_name+".mtx >> pangulu_perf_h100_generality_4096_5.log")
        os.system("rm " + matrix_name+".mtx")
