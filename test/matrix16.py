import os
import sys
import csv

filename1 = "../../LBLU-main/matrix/matrix/10e5.csv"
#filename2 = "matrix_10e5_perf_model_pro6000.log"

total = sum(1 for line in open(filename1))
print(total)

with open(filename1) as csvfile:
    csv_reader = csv.reader(csvfile)
    header = next(csv_reader)
    for i in range(1, total):
#        exist_log = 0
        cur_row = next(csv_reader)
        matrix_group = "MM/" + cur_row[4]
        matrix_name = cur_row[5]
        search_string = "/"+matrix_name+".mtx"
#        with open(filename2) as logfile:
#            content = logfile.read()
#        if search_string in content:
#            exist_log = 1
#        if (exist_log == 0):
        print(matrix_name)
        os.system("./PanguLU -F ../matrix/matrix/"+matrix_name+".mtx"+" >> matrix_perf_model_10e5_pro6000_prediction.log")
