import os
import csv
import sys

"""
def generate_ptrs(N, P):

    # 可切位置
    positions = list(range(P, N, P))

    for mask in range(1 << len(positions)):

        cuts = []

        for i, pos in enumerate(positions):

            if mask & (1 << i):
                cuts.append(pos)

        # 转换为ptr
        # 增加起点0和终点N
        ptr = [0] + cuts + [N]

        yield ptr
"""

def generate_ptrs(N, P, MAX_NUM):

    max_block = P * MAX_NUM


    def dfs(last, cuts):

        # 到达结尾
        if N - last <= max_block:
            ptr = [0] + cuts + [N]
            yield ptr


        # 尝试下一个切点
        next_pos = last + P

        while next_pos < N:

            # 当前block长度满足限制
            if next_pos - last <= max_block:

                yield from dfs(
                    next_pos,
                    cuts + [next_pos]
                )

            next_pos += P


    yield from dfs(0, [])

import itertools
import numpy as np


def ptr_to_block_sizes(ptr):
    """
    ptr:
        [0,4096,8192,49153]

    return:
        [4096,4096,41081]
    """

    return np.diff(ptr)



def block_distance(block_a, block_b, N):

    if len(block_a) != len(block_b):
        return 1.0

    return np.sum(
        np.abs(block_a-block_b)
    ) / N



def prune_by_block_similarity(partitions,
                              N,
                              threshold=0.05):

    """
    Input:

    [
      [0,4096,8192,49153],
      [0,4096,12288,49153]
    ]

    Output:

    same format ptr
    """


    selected_ptrs = []

    selected_blocks = []


    for ptr in partitions:


        blocks = ptr_to_block_sizes(ptr)


        redundant = False


        for old_blocks in selected_blocks:

            if block_distance(
                blocks,
                old_blocks,
                N
            ) < threshold:

                redundant = True
                break


        if not redundant:

            selected_ptrs.append(ptr)

            selected_blocks.append(blocks)


    return selected_ptrs



def enumerate_partition(N,
                        P,
                        MAX_NUM,
                        threshold=0.05):


    positions = list(
        range(P,N,P)
    )


    all_partitions=[]


    # num_cut = 1 means:
    # [0, cut, N]

    for num_cut in range(1, MAX_NUM):

        for comb in itertools.combinations(
                positions,
                num_cut):


            ptr = [0]

            ptr.extend(comb)

            ptr.append(N)


            all_partitions.append(ptr)



    print(
        "Before pruning:",
        len(all_partitions)
    )


    filtered = prune_by_block_similarity(
        all_partitions,
        N,
        threshold
    )


    print(
        "After pruning:",
        len(filtered)
    )


    return filtered


P = 4096
MAX_NUM = 5
count = 0

filename = "matrix_taco.csv"

total = sum(1 for line in open(filename))
print(total)

with open(filename) as csvfile:
    csv_reader = csv.reader(csvfile)
    header = next(csv_reader)
    for i in range(1, total):
        cur_row = next(csv_reader)
        matrix_group = "MM/" + cur_row[4]
#        matrix_name = cur_row[5]
        matrix_name = "bayer01"
#        N = int(cur_row[6])
        N = 57735

        if os.path.exists(matrix_name + ".mtx") == False:
            matrix_url = "http://sparse-files.engr.tamu.edu/MM/" + cur_row[4] + "/" + cur_row[5] + ".tar.gz"
            os.system("wget " + matrix_url)
            os.system("tar -zxvf " + matrix_name + ".tar.gz " + "-C " + "./")
            os.system("mv " + matrix_name+"/"+ matrix_name+".mtx ./")
            os.system("rm -rf " + matrix_name + ".tar.gz")
            os.system("rm -rf " + matrix_name)
        if(N <  24526):
            for ptr in generate_ptrs(N, P, MAX_NUM):
                num_ptr = len(ptr)
                num_cuts = num_ptr-2
                ptr_str = "{" + ",".join(map(str, ptr)) + "}"
                cmd = (
                    f"../PanguLU_output_matrices "
                    f"-F {matrix_name}.mtx "
                    f"-N {num_cuts} "
                    f"-P {ptr_str} "
                    f" >> ./H100/{matrix_name}_4096_5_h100.log"
                )
                print(cmd)
#                os.system(cmd)
        else:
#            for ptr in enumerate_partition(N, P, MAX_NUM,0):
            for ptr in generate_ptrs(N, P, MAX_NUM):
                num_ptr = len(ptr)
                num_cuts = num_ptr-2
                ptr_str = "{" + ",".join(map(str, ptr)) + "}"
                cmd = (
                    f"../PanguLU_output_matrices "
                    f"-F {matrix_name}.mtx "
                    f"-N {num_cuts} "
                    f"-P {ptr_str} "
                    f" >> ./H100/{matrix_name}_4096_5_0.5_h100.log"
                )
                if(num_cuts == 5):
                    print(cmd)
#                os.system(cmd)
