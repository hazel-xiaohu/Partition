#!/usr/bin/env python3
"""Ten-repeat H100 completion batch for P=8192, MAX_NUM=2."""
from pathlib import Path
import repeat10_p2048_maxnum_2_7 as study

root=Path('/output/Partition')
study.PARENT=root/'artifacts/h100_p8192_max_num2_stage16_cuda12_1_v1'
study.OUT=study.PARENT/'repeat10'
study.BASE_P=8192
study.MAX_NUMS=(2,)
study.BINARY_PATTERN='PanguLU_p8192_max_num2'
study.MATRIX_SOURCE=root/'artifacts/h100_p2048_maxnum_2_7_stage16_cuda12_1_v1/measurements.csv'

if __name__=='__main__':study.main()
