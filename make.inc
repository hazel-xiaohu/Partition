# Override on the make command line. Run make clean when switching toolchains.
CUDA_PATH ?= /usr/local/cuda
CUDA_ARCH ?= 90
NVCC ?= $(CUDA_PATH)/bin/nvcc
MPICPP ?= mpic++
# Match include/metis.h (64-bit idx_t and real_t).
METISFLAGS ?= -lmetis

LU_INC = -I../include
CUDA_INC = -I$(CUDA_PATH)/include
CUDA_LIB = -L$(CUDA_PATH)/lib64 -lcudart -lcusparse
MPICPPFLAGS = -O3 -Wall -std=c++11 -fopenmp $(LU_INC) $(CUDA_INC)
NVCCFLAGS = -O3 -Xptxas -dlcm=cg $(LU_INC) $(CUDA_INC) \
            -gencode=arch=compute_$(CUDA_ARCH),code=sm_$(CUDA_ARCH) \
            -gencode=arch=compute_$(CUDA_ARCH),code=compute_$(CUDA_ARCH)
