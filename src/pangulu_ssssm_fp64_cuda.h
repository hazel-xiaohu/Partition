#ifndef PANGULU_SSSSM_FP64_CUDA_H
#define PANGULU_SSSSM_FP64_CUDA_H

#include "pangulu_common.h"
#include "pangulu_cuda.h"

#ifndef PANGULU_SSSSM_DENSE_ONLY
#define PANGULU_SSSSM_DENSE_ONLY 1
#endif

void pangulu_ssssm_fp64_cuda(pangulu_Smatrix *A,
                                 pangulu_Smatrix *L,
                                 pangulu_Smatrix *U)
    {
#if !PANGULU_SSSSM_DENSE_ONLY
//    int n = A->row;
    int n = A->column;
    int nnz_a = A->columnpointer[n] - A->columnpointer[0];
//    double sparsity_A = (double)nnz_a / (double)(n * n);
    double sparsity_A = (double)nnz_a / (double)(n * A->row);
#endif

#if PANGULU_SSSSM_DENSE_ONLY

    pangulu_ssssm_dense_cuda_kernel(A->column,
                                    A->row,
                                    U->columnpointer[A->column],
                                    L->CUDA_rowpointer,
                                    L->CUDA_columnindex,
                                    L->CUDA_value,
                                    U->CUDA_rowpointer,
                                    U->CUDA_columnindex,
                                    U->CUDA_value,
                                    A->CUDA_rowpointer,
                                    A->CUDA_columnindex,
                                    A->CUDA_value);

#elif defined(ADAPTIVE_KERNEL_SELECTION)

    if(sparsity_A < 0.001){
//     pangulu_ssssm_cuda_kernel(A->row,
     pangulu_ssssm_cuda_kernel(A->column,
                                  A->bin_rowpointer,
                                  A->CUDA_bin_rowpointer,
                                  A->CUDA_bin_rowindex,
                                  U->CUDA_rowpointer,
                                  U->CUDA_columnindex,
                                  U->CUDA_value,
                                  L->CUDA_rowpointer,
                                  L->CUDA_columnindex,
                                  L->CUDA_value,
                                  A->CUDA_rowpointer,
                                  A->CUDA_columnindex,
                                  A->CUDA_value);
    }
    else{
//    pangulu_ssssm_dense_cuda_kernel(A->row,
//                                    A->columnpointer[A->row],
//                                    U->columnpointer[U->row],
    pangulu_ssssm_dense_cuda_kernel(A->column,
		    		    A->row,
//                                    A->columnpointer[A->column],
                                    U->columnpointer[A->column],
                                    L->CUDA_rowpointer,
                                    L->CUDA_columnindex,
                                    L->CUDA_value,
                                    U->CUDA_rowpointer,
                                    U->CUDA_columnindex,
                                    U->CUDA_value,
                                    A->CUDA_rowpointer,
                                    A->CUDA_columnindex,
                                    A->CUDA_value);
    }
#else
//        pangulu_ssssm_cuda_kernel(A->row,
        pangulu_ssssm_cuda_kernel(A->column,
                              A->bin_rowpointer,
                              A->CUDA_bin_rowpointer,
                              A->CUDA_bin_rowindex,
                              U->CUDA_rowpointer,
                              U->CUDA_columnindex,
                              U->CUDA_value,
                              L->CUDA_rowpointer,
                              L->CUDA_columnindex,
                              L->CUDA_value,
                              A->CUDA_rowpointer,
                              A->CUDA_columnindex,
                              A->CUDA_value);
#endif


    }


void pangulu_ssssm_interface_G_V1(pangulu_Smatrix *A,
                                    pangulu_Smatrix *L,
                                    pangulu_Smatrix *U)
{
//    pangulu_ssssm_cuda_kernel(A->row,
    pangulu_ssssm_cuda_kernel(A->column,
                              A->bin_rowpointer,
                              A->CUDA_bin_rowpointer,
                              A->CUDA_bin_rowindex,
                              U->CUDA_rowpointer,
                              U->CUDA_columnindex,
                              U->CUDA_value,
                              L->CUDA_rowpointer,
                              L->CUDA_columnindex,
                              L->CUDA_value,
                              A->CUDA_rowpointer,
                              A->CUDA_columnindex,
                              A->CUDA_value);
}
void pangulu_ssssm_interface_G_V2(pangulu_Smatrix *A,
                                  pangulu_Smatrix *L,
                                  pangulu_Smatrix *U)
{
//    pangulu_ssssm_dense_cuda_kernel(A->row,
//                                    A->columnpointer[A->row],
//                                    U->columnpointer[U->row],
    pangulu_ssssm_dense_cuda_kernel(A->column,
		                    A->row,
//                                    A->columnpointer[A->column],
                                    U->columnpointer[A->column],
                                    L->CUDA_rowpointer,
                                    L->CUDA_columnindex,
                                    L->CUDA_value,
                                    U->CUDA_rowpointer,
                                    U->CUDA_columnindex,
                                    U->CUDA_value,
                                    A->CUDA_rowpointer,
                                    A->CUDA_columnindex,
                                    A->CUDA_value);
}
#endif
