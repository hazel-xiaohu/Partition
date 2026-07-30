import numpy as np
from scipy.sparse import coo_matrix
import matplotlib.pyplot as plt

filename = 'para-8_after_symbolic.csv'
rows, cols, data = [], [], []
with open(filename,'r') as file:
    for line in file:
        row, col, val = map(float, line.split(','))
        rows.append(int(row))
        cols.append(int(col))
        data.append(val)

sparse_matrix = coo_matrix((data, (rows,cols)),shape=(155924,155924))
plt.figure(figsize=(14,6))

plt.style.use("default")  # Reset to default style
plt.rcParams["font.family"] = "Times New Roman"  # Common Nature font
plt.subplot(1,3,1)
plt.spy(sparse_matrix,marker='o',markersize=0.1)
plt.ticklabel_format(axis='both', style='sci', scilimits=(0,0))
#plt.gca().invert_yaxis()
plt.xlabel("Column Index")
plt.ylabel("Row Index")
for i in range(int(155924/300)):
    plt.axhline(y=300*i,linestyle="--",color="green",linewidth=0.05)
    plt.axvline(x=300*i,linestyle="--",color="green",linewidth=0.05)

plt.subplot(1,3,2)
plt.spy(sparse_matrix,marker='o',markersize=0.1)
plt.ticklabel_format(axis='both', style='sci', scilimits=(0,0))
#plt.gca().invert_yaxis()
plt.xlabel("Column Index")
plt.ylabel("Row Index")
plt.axhline(y=20480,linestyle="--",color="green")
plt.axhline(y=40960,linestyle="--",color="green")
plt.axhline(y=61440,linestyle="--",color="green")
plt.axhline(y=81920,linestyle="--",color="green")
plt.axhline(y=102400,linestyle="--",color="green")
plt.axhline(y=110592,linestyle="--",color="green")
plt.axhline(y=131072,linestyle="--",color="green")
plt.axhline(y=151552,linestyle="--",color="green")
plt.axvline(x=20480,linestyle="--",color="green")
plt.axvline(x=40960,linestyle="--",color="green")
plt.axvline(x=61440,linestyle="--",color="green")
plt.axvline(x=81920,linestyle="--",color="green")
plt.axvline(x=102400,linestyle="--",color="green")
plt.axvline(x=110592,linestyle="--",color="green")
plt.axvline(x=131072,linestyle="--",color="green")
plt.axvline(x=151552,linestyle="--",color="green")


plt.subplot(1,3,3)
plt.spy(sparse_matrix,marker='o',markersize=0.1)
plt.ticklabel_format(axis='both', style='sci', scilimits=(0,0))
#plt.gca().invert_yaxis()
plt.xlabel("Column Index")
plt.ylabel("Row Index")
ptr=[0 for i in range(108)]
ptr[1]=1860
ptr[2]=3720
ptr[3]=5580
ptr[4]=7440
ptr[5]=9300
ptr[6]=11160
ptr[7]=13020
ptr[8]=14260
ptr[9]=14880
ptr[10]=16740
ptr[11]=18600
ptr[12]=20460
ptr[13]=22320
ptr[14]=24180
ptr[15]=24800
ptr[16]=26660
ptr[17]=28520
ptr[18]=29760
ptr[19]=31620
ptr[20]=33480
ptr[21]=34720
ptr[22]=35340
ptr[23]=35960
ptr[24]=36580
ptr[25]=38440
ptr[26]=40300
ptr[27]=42160
ptr[28]=44020
ptr[29]=44640
ptr[30]=46500
ptr[31]=48360
ptr[32]=50220
ptr[33]=52080
ptr[34]=53940
ptr[35]=55800
ptr[36]=57660
ptr[37]=59520
ptr[38]=61380
ptr[39]=62000
ptr[40]=62620
ptr[41]=63240
ptr[42]=63860
ptr[43]=64480
ptr[44]=66340
ptr[45]=68200
ptr[46]=70060
ptr[47]=71920
ptr[48]=73780
ptr[49]=75640
ptr[50]=77500
ptr[51]=79360
ptr[52]=81220
ptr[53]=83080
ptr[54]=83700
ptr[55]=85560
ptr[56]=87420
ptr[57]=89280
ptr[58]=91140
ptr[59]=91760
ptr[60]=93620
ptr[61]=95480
ptr[62]=97340
ptr[63]=97960
ptr[64]=98580
ptr[65]=100440
ptr[66]=102300
ptr[67]=104160
ptr[68]=106020
ptr[69]=107880
ptr[70]=108500
ptr[71]=109120
ptr[72]=109740
ptr[73]=110360
ptr[74]=112220
ptr[75]=114080
ptr[76]=114700
ptr[77]=116560
ptr[78]=117800
ptr[79]=119660
ptr[80]=121520
ptr[81]=123380
ptr[82]=125240
ptr[83]=127100
ptr[84]=128960
ptr[85]=129580
ptr[86]=130200
ptr[87]=132060
ptr[88]=133920
ptr[89]=135780
ptr[90]=137640
ptr[91]=139500
ptr[92]=140740
ptr[93]=142600
ptr[94]=144460
ptr[95]=146320
ptr[96]=148180
ptr[97]=148800
ptr[98]=149420
ptr[99]=150040
ptr[100]=150660
ptr[101]=151280
ptr[102]=151900
ptr[103]=152520
ptr[104]=153140
ptr[105]=153760
ptr[106]=154380
ptr[107]=155000

for i in range(108):
    plt.axhline(y=ptr[i],linestyle="--",color="green",linewidth=0.05)
    plt.axvline(x=ptr[i],linestyle="--",color="green",linewidth=0.05)

plt.savefig("para-8_coo.pdf",dpi=600)
