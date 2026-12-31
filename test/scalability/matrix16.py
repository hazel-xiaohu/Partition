import os
import sys
import csv

filename = "matrix16.csv"

total = sum(1 for line in open(filename))
print(total)

with open(filename) as csvfile:
    csv_reader = csv.reader(csvfile)
    header = next(csv_reader)
    for i in range(1, total):
        cur_row = next(csv_reader)
        matrix_group = "MM/" + cur_row[1]
        matrix_name = cur_row[2]
        if os.path.exists(matrix_group + "/" + matrix_name + "/" + matrix_name + ".mtx") == False:
            matrix_url = "http://sparse-files.engr.tamu.edu/MM/" + cur_row[1] + "/" + cur_row[2] + ".tar.gz"
            os.system("wget " + matrix_url)
            os.system("tar -zxvf " + matrix_name + ".tar.gz " + "-C " + "./")
            os.system("mv " + matrix_name+"/"+ matrix_name+".mtx ./")
            os.system("rm -rf " + matrix_name + ".tar.gz")
            os.system("mpirun -n 1 ../PanguLU_struct -F ./"+matrix_name+".mtx >> baseline_salu_h100_np_1.log")
            os.system("mpirun -n 2 ../PanguLU_struct -F ./"+matrix_name+".mtx >> baseline_salu_h100_np_2.log")
            os.system("mpirun -n 3 ../PanguLU_struct -F ./"+matrix_name+".mtx >> baseline_salu_h100_np_3.log")
            os.system("mpirun -n 4 ../PanguLU_struct -F ./"+matrix_name+".mtx >> baseline_salu_h100_np_4.log")
            os.system("rm -rf " + matrix_name)
            os.system("rm " + matrix_name+".mtx")
