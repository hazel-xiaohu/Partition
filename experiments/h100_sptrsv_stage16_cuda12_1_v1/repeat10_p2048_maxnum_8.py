#!/usr/bin/env python3
"""Run the separately scheduled 10-repeat MAX_NUM=8 completion batch."""
import repeat10_p2048_maxnum_2_7 as study

study.OUT = study.PARENT / 'repeat10_max_num8'
study.MAX_NUMS = (8,)

if __name__ == '__main__':
    study.main()
