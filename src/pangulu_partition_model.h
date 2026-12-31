#ifndef PANGULU_PARTITION_MODEL_H
#define PANGULU_PARTITION_MODEL_H

/* Replaceable pre-kernel cost model. It has no dependency on ptr[]. */
#include <math.h>
#include <stdint.h>
#include <string.h>

#ifndef PANGULU_SSSSM_DENSE_ONLY
#define PANGULU_SSSSM_DENSE_ONLY 1
#endif

enum pangulu_partition_kernel
{
    PANGULU_PARTITION_GETRF = 0,
    PANGULU_PARTITION_GESSM = 1,
    PANGULU_PARTITION_TSTRF = 2,
    PANGULU_PARTITION_SSSSM_DENSE = 3,
    PANGULU_PARTITION_SSSSM_SPARSE = 4,
    PANGULU_PARTITION_KERNEL_COUNT = 5
};
/* Exact online-safe-v2 feature order used by the model exporter. */
enum pangulu_partition_feature
{
    PPF_BLOCK_SIZE = 0,
    PPF_BLOCK_ROWS,
    PPF_BLOCK_COLS,
    PPF_NNZ_INPUT_0,
    PPF_NNZ_INPUT_1,
    PPF_NNZ_INPUT_2,
    PPF_NNZ_OUTPUT_0,
    PPF_NNZ_OUTPUT_1,
    PPF_NUM_MACS,
    PPF_NUM_DIVISIONS,
    PPF_OPERATION_COUNT_V2,
    PPF_ROW_NNZ_MEAN,
    PPF_ROW_NNZ_MAX,
    PPF_ROW_NNZ_CV,
    PPF_ROW_NNZ_MAX_MEAN_RATIO,
    PPF_ROW_EMPTY_FRACTION,
    PPF_COL_NNZ_MEAN,
    PPF_COL_NNZ_MAX,
    PPF_COL_NNZ_CV,
    PPF_COL_NNZ_MAX_MEAN_RATIO,
    PPF_COL_EMPTY_FRACTION,
    PPF_WORK_MEAN,
    PPF_WORK_MAX,
    PPF_WORK_CV,
    PPF_WORK_MAX_MEAN_RATIO,
    PPF_ACTIVE_WORK_FRACTION,
    PPF_DENSITY_INPUT_0,
    PPF_DENSITY_INPUT_1,
    PPF_DENSITY_INPUT_2,
    PPF_VALUE_BYTES_EST,
    PPF_INDEX_BYTES_EST,
    PPF_POINTER_BYTES_EST,
    PPF_OUTPUT_WRITE_BYTES_EST,
    PPF_DENSE_WORKSPACE_BYTES_EST,
    PPF_BASE_BYTES_EST,
    PPF_INDEX_VALUE_BYTE_RATIO,
    PPF_REUSE_FACTOR_EST,
    PPF_BLOCK_CSC_INDEX_GAP_MEAN,
    PPF_BLOCK_CSC_INDEX_GAP_CV,
    PPF_BLOCK_CSC_CONSECUTIVE_FRACTION,
    PPF_DERIVED_CSR_INDEX_GAP_MEAN,
    PPF_DERIVED_CSR_INDEX_GAP_CV,
    PPF_DERIVED_CSR_CONSECUTIVE_FRACTION,
    PPF_ACTIVE_ROWS,
    PPF_ACTIVE_COLS,
    PPF_SSSSM_BIN_1,
    PPF_SSSSM_BIN_2,
    PPF_SSSSM_BIN_3,
    PPF_SSSSM_BIN_4,
    PPF_SSSSM_BIN_5,
    PPF_SSSSM_BIN_6,
    PPF_SSSSM_BIN_7,
    PPF_SSSSM_BIN_8,
    PPF_SSSSM_BIN_9,
    PPF_SSSSM_BIN_10,
    PPF_SSSSM_NONEMPTY_BINS,
    PPF_SSSSM_MAX_BIN_FRACTION,
    PPF_SSSSM_SPARSE_LAUNCHES_EST,
    PPF_ASPECT_RATIO,
    PPF_MIN_DIMENSION,
    PPF_MAX_DIMENSION,
    PPF_COUNT
};
enum pangulu_partition_input_stat
{
    PPIS_MEAN = 0,
    PPIS_MAX,
    PPIS_CV,
    PPIS_MAX_MEAN_RATIO,
    PPIS_EMPTY_FRACTION,
    PPIS_COUNT
};
typedef struct
{
    double value[PPF_COUNT];
    uint64_t available_mask;
    double input_col_stats[3][PPIS_COUNT];
    double input_row_stats[3][PPIS_COUNT];
    unsigned int input_col_mask, input_row_mask;
} pangulu_partition_features;
/* A kernel task over an explicit symbolic matrix interval. */
typedef struct
{
    int row_begin, row_end;
    int col_begin, col_end;
    const pangulu_partition_features *features;
} pangulu_partition_task_interval;
typedef struct
{
    double intercept_ms, ms_per_operation, ms_per_byte;
} pangulu_partition_roofline;
/* v3 within-matrix Roofline baselines paired with the exported residual trees. */
static const pangulu_partition_roofline pangulu_partition_roofline_v2[5] = {
    {1.4262729625939126, 2.036198405691020e-8, 1.254338363853750e-7},
    {0.2216071274722567, 5.083443866321769e-9, 4.976168898895326e-8},
    {0.2558779062798220, 5.077768745289075e-9, 6.002931327009347e-8},
    {0.0239411823095565, 5.607089053787713e-9, 0.0},
    {0.2776410056508246, 8.151661422036249e-9, 3.645705081038348e-9}};
static inline void pangulu_partition_set(pangulu_partition_features *f, int i, double v)
{
    f->value[i] = v;
    f->available_mask |= ((uint64_t)1 << i);
}
static inline double pangulu_partition_density(double z, double r, double c)
{
    return r > 0 && c > 0 ? z / (r * c) : 0;
}
static inline void pangulu_partition_make_summary_features(pangulu_partition_features *f, double bs,
                                                           double rows, double cols, double n0, double n1,
                                                           double n2, double o0, double o1, double mac,
                                                           double div, double rmean, double rmax, double rcv,
                                                           double active)
{
    double innz = n0 + n1 + n2, vb = innz * 8.0, ib = innz * 4.0;
    double pb = 3.0 * (rows + cols + 2.0) * 8.0, ob = (o0 + o1) * 8.0, bb = vb + ib + pb + ob;
    memset(f, 0, sizeof(*f));
    pangulu_partition_set(f, PPF_BLOCK_SIZE, bs);
    pangulu_partition_set(f, PPF_BLOCK_ROWS, rows);
    pangulu_partition_set(f, PPF_BLOCK_COLS, cols);
    pangulu_partition_set(f, PPF_NNZ_INPUT_0, n0);
    pangulu_partition_set(f, PPF_NNZ_INPUT_1, n1);
    pangulu_partition_set(f, PPF_NNZ_INPUT_2, n2);
    pangulu_partition_set(f, PPF_NNZ_OUTPUT_0, o0);
    pangulu_partition_set(f, PPF_NNZ_OUTPUT_1, o1);
    pangulu_partition_set(f, PPF_NUM_MACS, mac);
    pangulu_partition_set(f, PPF_NUM_DIVISIONS, div);
    pangulu_partition_set(f, PPF_OPERATION_COUNT_V2, 2 * mac + div);
    pangulu_partition_set(f, PPF_ROW_NNZ_MEAN, rmean);
    pangulu_partition_set(f, PPF_ROW_NNZ_MAX, rmax);
    pangulu_partition_set(f, PPF_ROW_NNZ_CV, rcv);
    pangulu_partition_set(f, PPF_ROW_NNZ_MAX_MEAN_RATIO, rmean > 0 ? rmax / rmean : 0);
    pangulu_partition_set(f, PPF_ROW_EMPTY_FRACTION, rows > 0 ? 1 - active / rows : 0);
    pangulu_partition_set(f, PPF_DENSITY_INPUT_0, pangulu_partition_density(n0, rows, cols));
    pangulu_partition_set(f, PPF_DENSITY_INPUT_1, pangulu_partition_density(n1, rows, cols));
    pangulu_partition_set(f, PPF_DENSITY_INPUT_2, pangulu_partition_density(n2, rows, cols));
    pangulu_partition_set(f, PPF_VALUE_BYTES_EST, vb);
    pangulu_partition_set(f, PPF_INDEX_BYTES_EST, ib);
    pangulu_partition_set(f, PPF_POINTER_BYTES_EST, pb);
    pangulu_partition_set(f, PPF_OUTPUT_WRITE_BYTES_EST, ob);
    pangulu_partition_set(f, PPF_BASE_BYTES_EST, bb);
    pangulu_partition_set(f, PPF_INDEX_VALUE_BYTE_RATIO, vb > 0 ? (ib + pb) / vb : 0);
    pangulu_partition_set(f, PPF_REUSE_FACTOR_EST, innz > 0 ? mac / innz : 0);
    pangulu_partition_set(f, PPF_ACTIVE_ROWS, active);
}
/* Complete the pre-kernel fields omitted by the old aggregate estimator. */
static inline void pangulu_partition_complete_features(pangulu_partition_features *f, double pointer_bytes,
                                                       double cmean, double cmax, double ccv, double cactive,
                                                       double wsum, double wsumsq, double wmax, double witems,
                                                       double wactive, double csc_mean, double csc_cv,
                                                       double csc_cons, double csr_mean, double csr_cv,
                                                       double csr_cons, const double bins[10],
                                                       double workspace)
{
    double wm = witems > 0 ? wsum / witems : 0, wv = witems > 0 ? wsumsq / witems - wm * wm : 0;
    double c = f->value[PPF_BLOCK_COLS];
    double inz = f->value[PPF_NNZ_INPUT_0] + f->value[PPF_NNZ_INPUT_1] + f->value[PPF_NNZ_INPUT_2];
    double vb = inz * 8.0, ib = inz * 4.0, pb = pointer_bytes;
    double ob = (f->value[PPF_NNZ_OUTPUT_0] + f->value[PPF_NNZ_OUTPUT_1]) * 8.0;
    pangulu_partition_set(f, PPF_COL_NNZ_MEAN, cmean);
    pangulu_partition_set(f, PPF_COL_NNZ_MAX, cmax);
    pangulu_partition_set(f, PPF_COL_NNZ_CV, ccv);
    pangulu_partition_set(f, PPF_COL_NNZ_MAX_MEAN_RATIO, cmean > 0 ? cmax / cmean : 0);
    pangulu_partition_set(f, PPF_COL_EMPTY_FRACTION, c > 0 ? 1 - cactive / c : 0);
    pangulu_partition_set(f, PPF_WORK_MEAN, wm);
    pangulu_partition_set(f, PPF_WORK_MAX, wmax);
    pangulu_partition_set(f, PPF_WORK_CV, wm > 0 ? sqrt(wv > 0 ? wv : 0) / wm : 0);
    pangulu_partition_set(f, PPF_WORK_MAX_MEAN_RATIO, wm > 0 ? wmax / wm : 0);
    pangulu_partition_set(f, PPF_ACTIVE_WORK_FRACTION, witems > 0 ? wactive / witems : 0);
    pangulu_partition_set(f, PPF_POINTER_BYTES_EST, pb);
    pangulu_partition_set(f, PPF_DENSE_WORKSPACE_BYTES_EST, workspace);
    pangulu_partition_set(f, PPF_BASE_BYTES_EST, vb + ib + pb + ob);
    pangulu_partition_set(f, PPF_INDEX_VALUE_BYTE_RATIO, vb > 0 ? (ib + pb) / vb : 0);
    pangulu_partition_set(f, PPF_BLOCK_CSC_INDEX_GAP_MEAN, csc_mean);
    pangulu_partition_set(f, PPF_BLOCK_CSC_INDEX_GAP_CV, csc_cv);
    pangulu_partition_set(f, PPF_BLOCK_CSC_CONSECUTIVE_FRACTION, csc_cons);
    pangulu_partition_set(f, PPF_DERIVED_CSR_INDEX_GAP_MEAN, csr_mean);
    pangulu_partition_set(f, PPF_DERIVED_CSR_INDEX_GAP_CV, csr_cv);
    pangulu_partition_set(f, PPF_DERIVED_CSR_CONSECUTIVE_FRACTION, csr_cons);
    pangulu_partition_set(f, PPF_ACTIVE_COLS, cactive);
    double total = 0, maximum = 0, nonempty = 0;
    for (int i = 0; i < 10; i++)
    {
        double z = bins ? bins[i] : 0;
        pangulu_partition_set(f, PPF_SSSSM_BIN_1 + i, z);
        total += z;
        if (z > maximum)
            maximum = z;
        if (z > 0)
            nonempty++;
    }
    pangulu_partition_set(f, PPF_SSSSM_NONEMPTY_BINS, nonempty);
    pangulu_partition_set(f, PPF_SSSSM_MAX_BIN_FRACTION, total > 0 ? maximum / total : 0);
    pangulu_partition_set(f, PPF_SSSSM_SPARSE_LAUNCHES_EST, nonempty);
}
#ifndef PANGULU_PARTITION_HGB_HEADER
#define PANGULU_PARTITION_HGB_HEADER "pangulu_partition_hgb_v3_light_generated.h"
#endif
#ifdef PANGULU_PARTITION_HGB_HEADER
#include PANGULU_PARTITION_HGB_HEADER
#endif
#ifndef PANGULU_PARTITION_HGB_AVAILABLE
#define PANGULU_PARTITION_HGB_AVAILABLE 0
static inline int pangulu_partition_hgb_ready(int k, uint64_t m)
{
    (void)k;
    (void)m;
    return 0;
}
static inline double pangulu_partition_hgb_predict(int k, const double *x)
{
    (void)k;
    (void)x;
    return 0;
}
#endif
#include "pangulu_partition_xgboost_v4_1_generated.h"
#include "pangulu_partition_xgboost_v4_2_direct_log_generated.h"
static inline int pangulu_partition_model_v4_1_enabled(void)
{
    const char *mode = getenv("PANGULU_PARTITION_MODEL_MODE");
    return mode && (strcmp(mode, "v4_1") == 0 || strcmp(mode, "exact") == 0);
}
static inline int pangulu_partition_v4_1_features(enum pangulu_partition_kernel k,
                                                  const pangulu_partition_features *f, double *x)
{
    int q = 0, required = 0;
    unsigned int mask = 0;
    if (k == PANGULU_PARTITION_GETRF)
    {
        required = 1;
        mask = f->input_col_mask;
        x[q++] = f->value[PPF_BLOCK_SIZE];
        x[q++] = f->value[PPF_NNZ_INPUT_0];
        x[q++] = f->value[PPF_NNZ_OUTPUT_0];
        x[q++] = f->value[PPF_NNZ_OUTPUT_1];
        for (int s = 0; s < PPIS_COUNT; s++)
            x[q++] = f->input_col_stats[0][s];
    }
    else if (k == PANGULU_PARTITION_GESSM)
    {
        required = 3;
        mask = f->input_col_mask;
        x[q++] = f->value[PPF_BLOCK_SIZE];
        x[q++] = f->value[PPF_NNZ_INPUT_0];
        x[q++] = f->value[PPF_NNZ_INPUT_1];
        x[q++] = f->value[PPF_NNZ_OUTPUT_0];
        for (int i = 0; i < 2; i++)
            for (int s = 0; s < PPIS_COUNT; s++)
                x[q++] = f->input_col_stats[i][s];
    }
    else if (k == PANGULU_PARTITION_TSTRF)
    {
        required = 3;
        mask = f->input_row_mask;
        x[q++] = f->value[PPF_BLOCK_SIZE];
        x[q++] = f->value[PPF_NNZ_INPUT_0];
        x[q++] = f->value[PPF_NNZ_INPUT_1];
        x[q++] = f->value[PPF_NNZ_OUTPUT_0];
        for (int i = 0; i < 2; i++)
            for (int s = 0; s < PPIS_COUNT; s++)
                x[q++] = f->input_row_stats[i][s];
    }
    else if (k == PANGULU_PARTITION_SSSSM_DENSE)
    {
        required = 7;
        mask = f->input_col_mask;
        x[q++] = f->value[PPF_BLOCK_SIZE];
        x[q++] = f->value[PPF_NNZ_INPUT_0];
        x[q++] = f->value[PPF_NNZ_INPUT_1];
        x[q++] = f->value[PPF_NNZ_INPUT_2];
        for (int i = 0; i < 3; i++)
            for (int s = 0; s < PPIS_COUNT; s++)
                x[q++] = f->input_col_stats[i][s];
    }
    else
        return 0;
    return (mask & (unsigned int)required) == (unsigned int)required &&
           q == pangulu_partition_xgb_v4_1_feature_count[(int)k];
}
static inline double pangulu_partition_predict_v4_1(enum pangulu_partition_kernel k,
                                                    const pangulu_partition_features *f)
{
    double x[19];
    if (!pangulu_partition_v4_1_features(k, f, x))
        return -1;
    const double *m = pangulu_partition_xgb_v4_1_roofline[(int)k];
    double base = m[0] + m[1] * f->value[PPF_OPERATION_COUNT_V2] + m[2] * f->value[PPF_BASE_BYTES_EST];
    if (base < 1e-9)
        base = 1e-9;
    double residual = pangulu_partition_xgb_v4_1_residual((int)k, x);
    double result = expm1(log1p(base) + residual);
    return result > 0 ? result : 0;
}
static inline int pangulu_partition_model_v4_2_direct_log_enabled(void)
{
    const char *mode = getenv("PANGULU_PARTITION_MODEL_MODE");
    return mode &&
           (strcmp(mode, "v4_2") == 0 || strcmp(mode, "direct_log") == 0 || strcmp(mode, "exact") == 0);
}
static inline double pangulu_partition_xgb_v4_2_feature_log(double v)
{
    return log1p(v > 0.0 ? v : 0.0);
}
static inline int pangulu_partition_v4_2_direct_log_features(enum pangulu_partition_kernel k,
                                                             const pangulu_partition_features *f, double *x)
{
    int q = 0, required = 0;
    unsigned int mask = 0;
    if (k == PANGULU_PARTITION_GETRF)
    {
        required = 1;
        mask = f->input_col_mask;
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->value[PPF_BLOCK_SIZE]);
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->value[PPF_NNZ_INPUT_0]);
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->value[PPF_OPERATION_COUNT_V2]);
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->input_col_stats[0][PPIS_MAX]);
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->input_col_stats[0][PPIS_MEAN]);
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->input_col_stats[0][PPIS_MEAN] *
                                                        f->input_col_stats[0][PPIS_CV]);
    }
    else if (k == PANGULU_PARTITION_GESSM)
    {
        required = 3;
        mask = f->input_col_mask;
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->value[PPF_BLOCK_SIZE]);
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->value[PPF_NNZ_INPUT_0]);
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->value[PPF_NNZ_INPUT_1]);
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->value[PPF_OPERATION_COUNT_V2]);
        for (int i = 0; i < 2; i++)
            x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->input_col_stats[i][PPIS_MAX]);
        for (int i = 0; i < 2; i++)
            x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->input_col_stats[i][PPIS_MEAN]);
        for (int i = 0; i < 2; i++)
            x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->input_col_stats[i][PPIS_MEAN] *
                                                            f->input_col_stats[i][PPIS_CV]);
    }
    else if (k == PANGULU_PARTITION_TSTRF)
    {
        required = 3;
        mask = f->input_row_mask;
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->value[PPF_BLOCK_SIZE]);
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->value[PPF_NNZ_INPUT_0]);
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->value[PPF_NNZ_INPUT_1]);
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->value[PPF_OPERATION_COUNT_V2]);
        for (int i = 0; i < 2; i++)
            x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->input_row_stats[i][PPIS_MAX]);
        for (int i = 0; i < 2; i++)
            x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->input_row_stats[i][PPIS_MEAN]);
        for (int i = 0; i < 2; i++)
            x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->input_row_stats[i][PPIS_MEAN] *
                                                            f->input_row_stats[i][PPIS_CV]);
    }
    else if (k == PANGULU_PARTITION_SSSSM_DENSE)
    {
        required = 7;
        mask = f->input_col_mask;
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->value[PPF_BLOCK_SIZE]);
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->value[PPF_NNZ_INPUT_0]);
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->value[PPF_NNZ_INPUT_1]);
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->value[PPF_NNZ_INPUT_2]);
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->value[PPF_OPERATION_COUNT_V2]);
        for (int i = 0; i < 3; i++)
            x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->input_col_stats[i][PPIS_MAX]);
        for (int i = 0; i < 3; i++)
            x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->input_col_stats[i][PPIS_MEAN]);
        for (int i = 0; i < 3; i++)
            x[q++] = pangulu_partition_xgb_v4_2_feature_log(f->input_col_stats[i][PPIS_MEAN] *
                                                            f->input_col_stats[i][PPIS_CV]);
    }
    else
        return 0;
    return (mask & (unsigned int)required) == (unsigned int)required &&
           q == pangulu_partition_xgb_v4_2_feature_count[(int)k];
}
static inline double pangulu_partition_predict_v4_2_direct_log(enum pangulu_partition_kernel k,
                                                               const pangulu_partition_features *f)
{
    double x[14];
    if (!pangulu_partition_v4_2_direct_log_features(k, f, x))
        return -1;
    double raw = pangulu_partition_xgb_v4_2_direct_log_raw((int)k, x);
    if (raw < 0.0 && raw < -700.0)
        return 0.0;
    double result = expm1(raw);
    return result > 0 ? result : 0;
}
/* Explicit mixed-suffix model selection.  Keep v4.1 as the default so an
 * unset variable preserves the historical greedy_backward ptr[] exactly. */
enum pangulu_partition_exact_model
{
    PANGULU_PARTITION_EXACT_V4_1 = 1,
    PANGULU_PARTITION_EXACT_V4_2_ABCD = 2
};
static inline enum pangulu_partition_exact_model pangulu_partition_backward_model_from_env(int *selection)
{
    const char *v = getenv("PANGULU_PARTITION_BACKWARD_MODEL");
    if (selection)
        *selection = 0;
    if (!v || !*v)
        return PANGULU_PARTITION_EXACT_V4_1;
    if (strcmp(v, "v4_1") == 0)
    {
        if (selection)
            *selection = 1;
        return PANGULU_PARTITION_EXACT_V4_1;
    }
    if (strcmp(v, "v4_2") == 0 || strcmp(v, "v4_2_abcd") == 0 || strcmp(v, "direct_log") == 0)
    {
        if (selection)
            *selection = 1;
        return PANGULU_PARTITION_EXACT_V4_2_ABCD;
    }
    if (selection)
        *selection = -1;
    return PANGULU_PARTITION_EXACT_V4_1;
}
static inline const char *pangulu_partition_exact_model_name(enum pangulu_partition_exact_model model)
{
    return model == PANGULU_PARTITION_EXACT_V4_2_ABCD ? "v4_2_abcd_direct_log" : "v4_1_roofline_residual";
}
static inline double pangulu_partition_predict_exact_model(enum pangulu_partition_exact_model model,
                                                           enum pangulu_partition_kernel k,
                                                           const pangulu_partition_features *f)
{
    return model == PANGULU_PARTITION_EXACT_V4_2_ABCD ? pangulu_partition_predict_v4_2_direct_log(k, f)
                                                      : pangulu_partition_predict_v4_1(k, f);
}
static inline pangulu_partition_task_interval pangulu_partition_interval(
    int row_begin, int row_end, int col_begin, int col_end, const pangulu_partition_features *features)
{
    pangulu_partition_task_interval interval;
    interval.row_begin = row_begin;
    interval.row_end = row_end;
    interval.col_begin = col_begin;
    interval.col_end = col_end;
    interval.features = features;
    return interval;
}
/* Stable task-level API used by interval-based partition optimization. */
static inline double predict_task(enum pangulu_partition_kernel k,
                                  const pangulu_partition_task_interval *interval)
{
    if ((int)k < 0 || (int)k >= PANGULU_PARTITION_KERNEL_COUNT || interval == 0 || interval->features == 0)
        return 0;
    const pangulu_partition_features *f = interval->features;
    if (pangulu_partition_model_v4_2_direct_log_enabled())
    {
        double exact = pangulu_partition_predict_v4_2_direct_log(k, f);
        if (exact >= 0)
            return exact;
    }
    if (pangulu_partition_model_v4_1_enabled())
    {
        double exact = pangulu_partition_predict_v4_1(k, f);
        if (exact >= 0)
            return exact;
    }
    const pangulu_partition_roofline *m = &pangulu_partition_roofline_v2[(int)k];
    double b = m->intercept_ms + m->ms_per_operation * f->value[PPF_OPERATION_COUNT_V2] +
               m->ms_per_byte * f->value[PPF_BASE_BYTES_EST],
           r = 0;
    if (b < 1e-9)
        b = 1e-9;
    if (PANGULU_PARTITION_HGB_AVAILABLE && pangulu_partition_hgb_ready((int)k, f->available_mask))
        r = pangulu_partition_hgb_predict((int)k, f->value);
    b = (1 + b) * exp(r) - 1;
    return b > 0 ? b : 0;
}
/* Compatibility bridge for code that still supplies raw feature vectors. */
static inline double pangulu_partition_predict_ms(enum pangulu_partition_kernel k,
                                                  const pangulu_partition_features *f)
{
    pangulu_partition_task_interval interval =
        pangulu_partition_interval(0, (int)f->value[PPF_BLOCK_ROWS], 0, (int)f->value[PPF_BLOCK_COLS], f);
    return predict_task(k, &interval);
}
#include "pangulu_partition_decision.h"
#endif
