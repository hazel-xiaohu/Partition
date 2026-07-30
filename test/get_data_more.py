import numpy as np
num = 16
matrix_name = ["apache2", "ASIC_680k", "audikw_1",
               "cage12", "CoupCons3D", "dielFilterV3real", "ecology1",
               "G3_circuit", "inline_1", 
               "ldoor", "offshore","BenElechi1","Emilia_923","ohne2","bones10","language"]

data0 =  ["0.0" for i in range(num)]
preprocess0 =  ["0.0" for i in range(num)]
index=-1
with open('../../PanguLU-main/test/log_1_2_4','r') as f:
     file_lines = f.readlines()
     words = [file_line.strip().split(' ') for file_line in file_lines]
     for word_ in words:
        if(word_[0] == "Matrix"):
            index=index+1
        if(len(word_)>=6):
            if(word_[3] == "numerical"):
                data0[index]=word_[6]
            if(word_[3] == "preprocess"):
                preprocess0[index]=word_[6]

print(data0)

data1 =  ["0.0" for i in range(num)]
preprocess1 =  ["0.0" for i in range(num)]
index=-1
with open('./gap_1_2_4.log','r') as f:
     file_lines = f.readlines()
     words = [file_line.strip().split(' ') for file_line in file_lines]
     for word_ in words:
        if(word_[0] == "Matrix"):
            index=index+1
        if(len(word_)>=6):
            if(word_[3] == "numerical"):
                data1[index]=word_[6]
            if(word_[3] == "preprocess"):
                preprocess1[index]=word_[6]

print(data1)


data2 =  ["0.0" for i in range(num)]
preprocess2 =  ["0.0" for i in range(num)]
index=-1
with open('./log_3_5','r') as f:
     file_lines = f.readlines()
     words = [file_line.strip().split(' ') for file_line in file_lines]
     for word_ in words:
        if(word_[0] == "Matrix"):
            index=index+1
        if(len(word_)>=6):
            if(word_[3] == "numerical"):
                data2[index]=word_[6]
            if(word_[3] == "preprocess"):
                preprocess2[index]=word_[6]

print(data2)

with open('numeric_time_right.csv', 'w') as f:
    f.write("matrix,pangu_artifact,lblu\n")
    for i in range(0, 11):
        f.write(matrix_name[i]+","+data0[i]+","+data1[i]+","+data2[i]+"\n")
with open('preprocess_time_right.csv', 'w') as f:
    f.write("matrix,pangu_artifact,lblu\n")
    for i in range(0, 11):
        f.write(matrix_name[i]+","+preprocess0[i]+","+preprocess1[i] +","+preprocess2[i]+"\n")
