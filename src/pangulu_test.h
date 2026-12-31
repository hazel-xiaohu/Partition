#ifndef PANGULU_TEST_H
#define PANGULU_TEST_H


#include "pangulu_common.h"
#include "pangulu_utils.h"
#include "pangulu_preprocess.h"


#include "pangulu_numerical.h"

#include "pangulu_check.h"
#include "pangulu_destroy.h"
#include "pangulu_refactor.h"
#include "pangulu_sptrsv.h"


    void pangulu_test(pangulu_common *common,
                      pangulu_Smatrix *oringin_Smatrix)
    {



        
        int_32t rank = common->rank;
        int_32t P = common->P;
        int_32t Q = common->Q;
        int uniform_audit_only = 0;
        if (rank == 0)
        {
            const char *audit_only_env = getenv("PANGULU_PARTITION_UNIFORM_AUDIT_ONLY");
            uniform_audit_only = audit_only_env && audit_only_env[0] && strcmp(audit_only_env, "0") != 0;
        }
        MPI_Bcast(&uniform_audit_only, 1, MPI_INT, 0, MPI_COMM_WORLD);

        MPI_Barrier(MPI_COMM_WORLD);
        /* Pipeline starts after matrix input and includes device setup,
         * symbolic/partition, ptr broadcast, preprocessing and numerical. */
        const double pipeline_wall_start = MPI_Wtime();
        pangulu_time_start(common);
        common->N = pangulu_Bcast_N(oringin_Smatrix->row, 0);
        int_t N = common->N;
        if (rank == 0)
        {
#ifdef ADAPTIVE_KERNEL_SELECTION
        printf("ADAPTIVE_KERNEL_SELECTION -------------ON\n");
#else
        printf("ADAPTIVE_KERNEL_SELECTION ------------OFF\n");
#endif
#ifdef SYNCHRONIZE_FREE
        printf("SYNCHRONIZE_FREE ----------------------ON\n");
#else
        printf("SYNCHRONIZE_FREE ---------------------OFF\n");
#endif
                printf("N is %ld ,NNZ is %ld\n", N, oringin_Smatrix->rowpointer[N]);
                OMP_THREAD = common->omp_thread;
                // printf("OMP_THREAD: %d \n",OMP_THREAD);
        }

#ifdef GPU_OPEN
        if (!uniform_audit_only) pangulu_cuda_device_init(rank);
#endif

        

        pangulu_block_Smatrix *block_Smatrix=(pangulu_block_Smatrix *)pangulu_malloc(sizeof(pangulu_block_Smatrix));
        pangulu_block_common *block_common=(pangulu_block_common *)pangulu_malloc(sizeof(pangulu_block_common));

#ifdef SYMBOLIC
        if(rank==0){
                pangulu_symbolic(oringin_Smatrix,block_Smatrix,block_common,common);
  //              common->NB=pangulu_select_NB(N,SYMBOLIC_NNZ);
        printf("symbolic done\n");
        }
#endif

        if (uniform_audit_only)
        {
            if (rank == 0) printf("partition uniform audit only: symbolic candidate summaries complete; preprocessing and GPU numerical execution skipped\n");
            return;
        }

    int32_t block_length;
    if (rank == 0)
    {
      block_length = block_common->block_length;
    }
    MPI_Bcast(&block_length,1,MPI_UINT32_T,0,MPI_COMM_WORLD);
    block_common->block_length = block_length;
    
    int_t * ptr = (int_t *)pangulu_malloc(sizeof(int_t) * (block_common->block_length + 1));
    if (rank == 0)
    {
      ptr = block_common->ptr;
    }
    MPI_Bcast(ptr,block_length + 1, MPI_INT64_T,0,MPI_COMM_WORLD);
    block_common->ptr = ptr;
        
//        common->NB = pangulu_Bcast_N(common->NB, 0);
//        int_32t NB = common->NB;

#ifdef READ_BINARY_BLOCK

    if(rank!=0){
        int_t block_matrix_length = strlen(block_matrix_name);
        char matrix_location[10] = "_00000/";
        int_t now = 10000;
        int_t now_NB = NB;
        for (int_t i = 0; i < 4; i++)
        {
                matrix_location[i + 1] = (now_NB / now) + '0';
                now_NB = now_NB % now;
                now /= 10;
        }
        strcpy(block_matrix_name + block_matrix_length - 4, matrix_location);
    }
    
#endif

        block_common->rank=rank;
        block_common->P=P;
        block_common->Q=Q;
//        block_common->NB=NB;
        block_common->N=N;
//        block_common->block_length = pangulu_Calculate_Block(N, NB);
        block_common->sum_rank_size=common->sum_rank_size;
        block_common->max_PQ=PANGULU_MAX(P,Q);

        block_common->every_level_length=block_common->block_length;   


#ifdef SYNCHRONIZE_FREE
        block_common->every_level_length=20;
#else
        block_common->every_level_length=1;
#endif
        pangulu_init_heap_select(0);

        MPI_Barrier(MPI_COMM_WORLD);
        pangulu_time_start(common);
        pangulu_preprocess(block_common,
                           oringin_Smatrix,
                           block_Smatrix);
        
        MPI_Barrier(MPI_COMM_WORLD);
        pangulu_time_stop(common);
        
        
        if (rank==0)
        {
            printf("rank %d the preprocess time is %lf s\n", rank,pangulu_get_spend_time(common));
        }
        N = block_common->N;
        //return ;

        //printf("rank %d GPU MEMORY:%ld\n",rank,GPU_MEMORY);

        block_common->rank_row_length = (block_common->block_length / P + (((block_common->block_length % P) > (rank / Q)) ? 1 : 0));
        block_common->rank_col_length = (block_common->block_length / Q + (((block_common->block_length % Q) > (rank % Q)) ? 1 : 0));
        
        calculate_time=0;
        

        int_t vector_length = N;
        pangulu_vector *X_vector=(pangulu_vector *)pangulu_malloc(sizeof(pangulu_vector));
        pangulu_vector *B_vector=(pangulu_vector *)pangulu_malloc(sizeof(pangulu_vector));
        pangulu_vector *answer_vector=(pangulu_vector *)pangulu_malloc(sizeof(pangulu_vector));
        
        if(rank==0){           
            X_vector=(pangulu_vector *)pangulu_malloc(sizeof(pangulu_vector));
            B_vector=(pangulu_vector *)pangulu_malloc(sizeof(pangulu_vector));
            answer_vector=(pangulu_vector *)pangulu_malloc(sizeof(pangulu_vector));

            pangulu_read_pangulu_vector(X_vector, vector_length);
            pangulu_init_pangulu_vector(B_vector,vector_length);
            pangulu_init_pangulu_vector(answer_vector,vector_length);
            pangulu_pangulu_Smatrix_multiple_pangulu_vector_CSR(oringin_Smatrix, X_vector, B_vector);
            //pangulu_read_pangulu_vector(B_vector, vector_length);
            
        }        
        
        block_common->every_level_length=PANGULU_MIN(block_common->every_level_length,block_common->block_length);
        
        

        pangulu_sptrsv_preprocess(block_common,block_Smatrix,B_vector);
#ifdef CHECK_TIME
        pangulu_time_init();
#endif

        MPI_Barrier(MPI_COMM_WORLD);

        const int refactor_repeats = pangulu_refactor_repeat_count();
        const int refactor_enabled = refactor_repeats > 1;
        pangulu_refactor_snapshot refactor_snapshot;
        memset(&refactor_snapshot, 0, sizeof(refactor_snapshot));
        double refactor_snapshot_ms = 0.0;
        if (refactor_enabled) {
            const double snapshot_start = MPI_Wtime();
            if (!pangulu_refactor_snapshot_create(block_common, block_Smatrix, &refactor_snapshot)) {
                if (rank == 0) fprintf(stderr, "refactor snapshot allocation failed\n");
                MPI_Abort(MPI_COMM_WORLD, 91);
            }
            refactor_snapshot_ms = (MPI_Wtime() - snapshot_start) * 1000.0;
        }
        const double refactor_setup_ms = (MPI_Wtime() - pipeline_wall_start) * 1000.0;
        double refactor_numeric_sum_ms = 0.0, refactor_reset_sum_ms = 0.0;
        double first_pipeline_ms = 0.0;
        for (int refactor_iteration = 1; refactor_iteration <= refactor_repeats; ++refactor_iteration) {
            pangulu_refactor_iteration_active = refactor_iteration;
            double reset_ms = 0.0;
            if (refactor_iteration > 1) {
                MPI_Barrier(MPI_COMM_WORLD);
                const double reset_start = MPI_Wtime();
                if (!pangulu_refactor_restore(block_common, block_Smatrix, &refactor_snapshot)) {
                    if (rank == 0) fprintf(stderr, "refactor restore failed at iteration %d\n", refactor_iteration);
                    MPI_Abort(MPI_COMM_WORLD, 92);
                }
                MPI_Barrier(MPI_COMM_WORLD);
                reset_ms = (MPI_Wtime() - reset_start) * 1000.0;
            } else calculate_time = 0;

#ifdef OVERLAP
            /* The GPU worker exits after one factorization.  Recreate it for
             * every refactor iteration while reusing all symbolic/numeric
             * matrices and workspaces. */
            MPI_Barrier(MPI_COMM_WORLD);
            pangulu_create_pthread(block_common, block_Smatrix);
            MPI_Barrier(MPI_COMM_WORLD);
#endif

            pangulu_time_init();
            MPI_Barrier(MPI_COMM_WORLD);
            const double numerical_wall_start = MPI_Wtime();
            pangulu_time_start(common);
            pangulu_numerical(block_common, block_Smatrix);
#ifdef OVERLAP
            pangulu_join_pthread();
#endif
            MPI_Barrier(MPI_COMM_WORLD);
            pangulu_time_stop(common);
            const double numerical_ms = (MPI_Wtime() - numerical_wall_start) * 1000.0;
            refactor_numeric_sum_ms += numerical_ms;
            refactor_reset_sum_ms += reset_ms;
            if (refactor_iteration == 1) first_pipeline_ms = (MPI_Wtime() - pipeline_wall_start) * 1000.0;

            if (rank == 0) {
                int_t another_calculate_time = 0;
                for (int_t i = 1; i < block_common->sum_rank_size; ++i) {
                    pangulu_recv_vector_int(&another_calculate_time, 1, i, 0);
                    calculate_time += another_calculate_time;
                }
                FLOP = calculate_time * 2;
            } else pangulu_send_vector_int(&calculate_time, 1, 0, 0);

            if (rank == 0) {
                if (!refactor_enabled || pangulu_refactor_verbose())
                    printf("rank %d the numerical time is %lf s %lf GFLOPs\n", rank,
                           pangulu_get_spend_time(common), FLOP / pangulu_get_spend_time(common) / 1000000000.0);
                if (refactor_enabled && pangulu_refactor_verbose())
                    printf("refactor iteration=%d reset_ms=%.3f numerical_ms=%.3f total_ms=%.3f\n",
                           refactor_iteration, reset_ms, numerical_ms, reset_ms + numerical_ms);
                if (refactor_iteration == 1) printf("wall_clock pipeline_total_ms=%.3f\n", first_pipeline_ms);
            }
        }
        if (rank == 0 && refactor_enabled) {
            const double batch_ms = refactor_setup_ms + refactor_reset_sum_ms + refactor_numeric_sum_ms;
            printf("refactor summary: repeats=%d setup_ms=%.3f snapshot_ms=%.3f reset_sum_ms=%.3f numerical_sum_ms=%.3f batch_total_ms=%.3f amortized_ms=%.3f\n",
                   refactor_repeats, refactor_setup_ms, refactor_snapshot_ms,
                   refactor_reset_sum_ms, refactor_numeric_sum_ms, batch_ms,
                   batch_ms / refactor_repeats);
        }
        if (refactor_enabled) pangulu_refactor_snapshot_destroy(&refactor_snapshot);
        
        

        //return ;
        fflush(NULL);
        MPI_Barrier(MPI_COMM_WORLD);
#ifdef CHECK_ANS
        pangulu_check(block_common,block_Smatrix,oringin_Smatrix);
        MPI_Barrier(MPI_COMM_WORLD);
        pangulu_time_start(common);
        
        pangulu_sptrsv_L(block_common,block_Smatrix);

        pangulu_init_heap_select(4);
        pangulu_sptrsv_U(block_common,block_Smatrix);

        pangulu_time_stop(common);
        MPI_Barrier(MPI_COMM_WORLD);

        if (rank==0)
        {
            printf("rank %d the sptrsv time is %lf s\n", rank,pangulu_get_spend_time(common));
            
        }

        pangulu_sptrsv_vector_gather(block_common,block_Smatrix,answer_vector);

        if(rank==0){
            //pangulu_display_pangulu_vector(X_vector);
            //pangulu_display_pangulu_vector(answer_vector);
            pangulu_check_answer_vec2norm(X_vector, answer_vector, N);
        }
        
        MPI_Barrier(MPI_COMM_WORLD);
#endif
        MPI_Barrier(MPI_COMM_WORLD);


#ifdef CHECK_TIME
        if(rank==0)
        pangulu_time_output();
        fflush(NULL);
        MPI_Barrier(MPI_COMM_WORLD);
        fflush(NULL);
        MPI_Barrier(MPI_COMM_WORLD);
        fflush(NULL);
        pangulu_time_simple_output(rank);
        
#endif
        pangulu_destroy(block_common,block_Smatrix);
        if(rank == 0){
            printf("pangulu_test---------------------------finish\n");
        }
        free(block_Smatrix);
        block_Smatrix=NULL;
        return;
    }


#endif
