#!/usr/bin/env python3
"""Ten-repeat H100 completion batch for P=4096, MAX_NUM=4."""
from pathlib import Path
import repeat10_p2048_maxnum_2_7 as study

root=Path('/output/Partition')
study.PARENT=root/'artifacts/h100_p4096_max_num4_stage16_cuda12_1_v1'
study.OUT=study.PARENT/'repeat10'
study.BASE_P=4096
study.MAX_NUMS=(4,)
study.BINARY_PATTERN='PanguLU_p4096_max_num4'
study.MATRIX_SOURCE=root/'artifacts/h100_p2048_maxnum_2_7_stage16_cuda12_1_v1/measurements.csv'

if __name__=='__main__':study.main()
