#ifndef PANGULU_REFACTOR_H
#define PANGULU_REFACTOR_H

/* Numeric-only refactor snapshot. The symbolic structure, partition, task
 * graph, block mappings and allocated workspaces stay resident. */
typedef struct
{
    int enabled;
    int_t matrix_count;
    int_t task_flag_count;
    int_t diagonal_count;
    int_t l_state_count;
    int_t u_state_count;
    pangulu_Smatrix *l_state;
    pangulu_Smatrix *u_state;
    int_32t **diagonal_nnzU;
    int_t *diagonal_rows;
    calculate_type **csc_value;
    calculate_type **csr_value;
    int_t *nnz;
    int_t *task_flag;
    int_t *sum_flag_block_num;
} pangulu_refactor_snapshot;

static inline int pangulu_refactor_verbose(void)
{
    const char *e = getenv("PANGULU_REFACTOR_VERBOSE");
    return e && *e && strcmp(e, "0") != 0;
}

static inline int pangulu_refactor_repeat_count(void)
{
    const char *e = getenv("PANGULU_REFACTOR_REPEATS");
    int n = e && *e ? atoi(e) : 1;
    return n > 0 ? n : 1;
}

static inline void pangulu_refactor_snapshot_destroy(pangulu_refactor_snapshot *s)
{
    if (!s)
        return;
    if (s->csc_value)
        for (int_t i = 0; i < s->matrix_count; ++i)
            free(s->csc_value[i]);
    if (s->csr_value)
        for (int_t i = 0; i < s->matrix_count; ++i)
            free(s->csr_value[i]);
    if (s->diagonal_nnzU)
        for (int_t i = 0; i < s->diagonal_count; ++i)
            free(s->diagonal_nnzU[i]);
    free(s->l_state);
    free(s->u_state);
    free(s->diagonal_nnzU);
    free(s->diagonal_rows);
    free(s->csc_value);
    free(s->csr_value);
    free(s->nnz);
    free(s->task_flag);
    free(s->sum_flag_block_num);
    memset(s, 0, sizeof(*s));
}

static inline int pangulu_refactor_snapshot_create(pangulu_block_common *common,
                                                   pangulu_block_Smatrix *blocks,
                                                   pangulu_refactor_snapshot *s)
{
    memset(s, 0, sizeof(*s));
    const int_t block_length = common->block_length;
    for (int_t i = 0; i < block_length * block_length; ++i)
    {
        int_t x = blocks->mapper_Big_pangulu_Smatrix[i];
        if (x >= s->matrix_count)
            s->matrix_count = x + 1;
    }
    for (int_t i = 0; i < block_length; ++i)
    {
        int_t x = blocks->mapper_diagonal[i];
        if (x >= s->diagonal_count)
            s->diagonal_count = x + 1;
    }
    s->task_flag_count = block_length * block_length;
    s->l_state_count = blocks->L_Smatrix_nzz * common->every_level_length;
    s->u_state_count = blocks->U_Smatrix_nzz * common->every_level_length;
    s->diagonal_nnzU = (int_32t **)calloc((size_t)s->diagonal_count, sizeof(*s->diagonal_nnzU));
    s->diagonal_rows = (int_t *)calloc((size_t)s->diagonal_count, sizeof(*s->diagonal_rows));
    s->l_state = (pangulu_Smatrix *)malloc((size_t)s->l_state_count * sizeof(*s->l_state));
    s->u_state = (pangulu_Smatrix *)malloc((size_t)s->u_state_count * sizeof(*s->u_state));
    s->csc_value = (calculate_type **)calloc((size_t)s->matrix_count, sizeof(*s->csc_value));
    s->csr_value = (calculate_type **)calloc((size_t)s->matrix_count, sizeof(*s->csr_value));
    s->nnz = (int_t *)calloc((size_t)s->matrix_count, sizeof(*s->nnz));
    s->task_flag = (int_t *)malloc((size_t)s->task_flag_count * sizeof(*s->task_flag));
    s->sum_flag_block_num = (int_t *)malloc((size_t)s->task_flag_count * sizeof(*s->sum_flag_block_num));
    if ((s->l_state_count && !s->l_state) || (s->u_state_count && !s->u_state) ||
        (s->diagonal_count && (!s->diagonal_nnzU || !s->diagonal_rows)) || !s->csc_value || !s->csr_value ||
        !s->nnz || !s->task_flag || !s->sum_flag_block_num)
        goto fail;
    for (int_t i = 0; i < s->l_state_count; ++i)
        s->l_state[i] = *blocks->L_pangulu_Smatrix_value[i];
    for (int_t i = 0; i < s->u_state_count; ++i)
        s->u_state[i] = *blocks->U_pangulu_Smatrix_value[i];
    for (int_t i = 0; i < s->diagonal_count; ++i)
    {
        pangulu_Smatrix *u = blocks->diagonal_Smatrix_U[i];
        if (!u || !u->nnzU || u->row <= 0)
            continue;
        s->diagonal_rows[i] = u->row;
        s->diagonal_nnzU[i] = (int_32t *)malloc((size_t)u->row * sizeof(int_32t));
        if (!s->diagonal_nnzU[i])
            goto fail;
        memcpy(s->diagonal_nnzU[i], u->nnzU, (size_t)u->row * sizeof(int_32t));
    }
    memcpy(s->task_flag, blocks->task_flag_id, (size_t)s->task_flag_count * sizeof(*s->task_flag));
    memcpy(s->sum_flag_block_num, blocks->sum_flag_block_num,
           (size_t)s->task_flag_count * sizeof(*s->sum_flag_block_num));
    for (int_t i = 0; i < s->matrix_count; ++i)
    {
        pangulu_Smatrix *a = blocks->Big_pangulu_Smatrix_value[i];
        if (!a || a->nnz <= 0)
            continue;
        s->nnz[i] = a->nnz;
        if (a->value_CSC)
        {
            s->csc_value[i] = (calculate_type *)malloc((size_t)a->nnz * sizeof(calculate_type));
            if (!s->csc_value[i])
                goto fail;
            memcpy(s->csc_value[i], a->value_CSC, (size_t)a->nnz * sizeof(calculate_type));
        }
        if (a->value)
        {
            s->csr_value[i] = (calculate_type *)malloc((size_t)a->nnz * sizeof(calculate_type));
            if (!s->csr_value[i])
                goto fail;
            memcpy(s->csr_value[i], a->value, (size_t)a->nnz * sizeof(calculate_type));
        }
    }
    s->enabled = 1;
    return 1;
fail:
    pangulu_refactor_snapshot_destroy(s);
    return 0;
}

static inline int pangulu_refactor_restore(pangulu_block_common *common, pangulu_block_Smatrix *blocks,
                                           const pangulu_refactor_snapshot *s)
{
    if (!s || !s->enabled)
        return 0;
    memcpy(blocks->task_flag_id, s->task_flag, (size_t)s->task_flag_count * sizeof(*s->task_flag));
    memcpy(blocks->sum_flag_block_num, s->sum_flag_block_num,
           (size_t)s->task_flag_count * sizeof(*s->sum_flag_block_num));
    /* GESSM/TSTRF temporarily alias staging-matrix pointers to A blocks.
     * Restore their original shallow descriptors before the next pass. */
    for (int_t i = 0; i < s->l_state_count; ++i)
        *blocks->L_pangulu_Smatrix_value[i] = s->l_state[i];
    for (int_t i = 0; i < s->u_state_count; ++i)
        *blocks->U_pangulu_Smatrix_value[i] = s->u_state[i];
    pangulu_zero_pangulu_heap(blocks->heap);
    for (int_t i = 0; i < s->matrix_count; ++i)
    {
        pangulu_Smatrix *a = blocks->Big_pangulu_Smatrix_value[i];
        if (!a || a->nnz != s->nnz[i])
            return 0;
        if (s->csc_value[i])
            memcpy(a->value_CSC, s->csc_value[i], (size_t)a->nnz * sizeof(calculate_type));
        if (s->csr_value[i])
            memcpy(a->value, s->csr_value[i], (size_t)a->nnz * sizeof(calculate_type));
#ifdef GPU_OPEN
        /* The current CUDA kernels may consume/update A-side auxiliary
         * structure and binning state. Restore the complete resident block;
         * value-only restoration is not numerically equivalent. */
        if (a->CUDA_value)
            pangulu_Smatrix_CUDA_memcpy_A(a);
#endif
        pangulu_Smatrix *scratch = blocks->Big_pangulu_Smatrix_copy_value[i];
        if (scratch)
        {
            if (scratch->value_CSC)
                memset(scratch->value_CSC, 0, (size_t)scratch->nnz * sizeof(calculate_type));
            if (scratch->value)
                memset(scratch->value, 0, (size_t)scratch->nnz * sizeof(calculate_type));
        }
    }
#ifdef GPU_OPEN
    /* GETRF consumes the device-side per-row U counters in place.  Their
     * host copies describe the immutable symbolic structure, so reload them
     * before every refactorization. */
    for (int_t i = 0; i < s->diagonal_count; ++i)
    {
        pangulu_Smatrix *l = blocks->diagonal_Smatrix_L[i];
        pangulu_Smatrix *u = blocks->diagonal_Smatrix_U[i];
        if (l && l->CUDA_rowpointer)
            pangulu_Smatrix_CUDA_memcpy_struct_CSC(l, l);
        if (u && s->diagonal_nnzU[i] && u->row == s->diagonal_rows[i])
        {
            memcpy(u->nnzU, s->diagonal_nnzU[i], (size_t)u->row * sizeof(int_32t));
            if (u->CUDA_rowpointer)
                pangulu_Smatrix_CUDA_memcpy_struct_CSC(u, u);
            if (u->CUDA_nnzU)
                pangulu_Smatrix_CUDA_memcpy_nnzU(u, u);
        }
    }
#endif
    if (blocks->flag_save_L)
        memset(blocks->flag_save_L, 0, (size_t)blocks->L_Smatrix_nzz * common->every_level_length);
    if (blocks->flag_save_U)
        memset(blocks->flag_save_U, 0, (size_t)blocks->U_Smatrix_nzz * common->every_level_length);
    if (blocks->now_level_L_length)
        memset(blocks->now_level_L_length, 0, (size_t)common->every_level_length * sizeof(int_t));
    if (blocks->now_level_U_length)
        memset(blocks->now_level_U_length, 0, (size_t)common->every_level_length * sizeof(int_t));
    if (blocks->flag_dignon_L)
        memset(blocks->flag_dignon_L, 0, (size_t)s->diagonal_count);
    if (blocks->flag_dignon_U)
        memset(blocks->flag_dignon_U, 0, (size_t)s->diagonal_count);
    calculate_time = 0;
    return 1;
}
#endif
