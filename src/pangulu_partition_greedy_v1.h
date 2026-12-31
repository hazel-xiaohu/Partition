#ifndef PANGULU_PARTITION_GREEDY_V1_H
#define PANGULU_PARTITION_GREEDY_V1_H
/* Low-overhead forward greedy mixed-size partitioner. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifndef PANGULU_PARTITION_GREEDY_MIN_BENEFIT_RATIO
#define PANGULU_PARTITION_GREEDY_MIN_BENEFIT_RATIO 0.05
#endif
#ifndef PANGULU_PARTITION_UNIFORM_MAX_TRAINED_NB
#define PANGULU_PARTITION_UNIFORM_MAX_TRAINED_NB 16384
#endif

typedef struct
{
    double count[PANGULU_PARTITION_KERNEL_COUNT], operations[PANGULU_PARTITION_KERNEL_COUNT],
        bytes[PANGULU_PARTITION_KERNEL_COUNT], rows_sum[PANGULU_PARTITION_KERNEL_COUNT],
        cols_sum[PANGULU_PARTITION_KERNEL_COUNT];
    int ssssm_kernel;
} pangulu_partition_layer_summary;
typedef struct
{
    int block_count, levels;
    double task_count, launch_count, avg_tasks_per_level, max_tasks_per_level, effective_parallelism,
        l_nonzero_blocks, u_nonzero_blocks, lu_nonzero_blocks;
} pangulu_partition_uniform_features;
typedef struct
{
    int base_blocks, base_size, max_width, selected_blocks;
    int selected_uniform_width, selected_nb, uniform_max_nb;
    long candidates, coarse_candidates, coarse_survivors, gate_steps;
    long coarse_top1_hits, coarse_top2_hits, coarse_top4_hits;
    long binary_boundaries, binary_direct_merge, binary_direct_cut, binary_refine_calls, binary_refine_merge,
        binary_refine_cut, binary_hard_cap;
    long v4_refine_success, v4_refine_fallback;
    double build_seconds, search_seconds, predicted_ms;
    double summary_build_seconds, base_predict_seconds, candidate_summary_seconds;
    double cheap_feature_seconds, cheap_predict_seconds, exact_predict_seconds;
    double gate_seconds, search_control_seconds, coarse_top1_regret_sum, coarse_top2_regret_sum,
        coarse_top4_regret_sum;
    double coarse_top1_regret_max;
    double coarse_top2_regret_max, coarse_top4_regret_max;
    int gate_topk;
    double gate_epsilon, binary_low_ratio, binary_high_ratio;
    double uniform_baseline_ms, uniform_best_ms, uniform_benefit_ratio;
    long interval_cache_hits, interval_cache_misses, interval_cell_queries;
    double interval_cache_build_seconds;
    int backward_optimized, backward_model_id, backward_model_explicit;
} pangulu_partition_greedy_stats;
typedef struct
{
    int n, p, blocks;
    int_t *lcell, *ucell, *lgptr, *ugptr, *lgcount, *ugcount;
    int *lgblock, *ugblock;
    int_t lng, ung, capacity;
} pangulu_partition_symbolic_cache;

static inline void pangulu_partition_symbolic_cache_destroy(pangulu_partition_symbolic_cache *c)
{
    if (!c)
        return;
    free(c->lcell);
    free(c->ucell);
    free(c->lgptr);
    free(c->ugptr);
    free(c->lgblock);
    free(c->ugblock);
    free(c->lgcount);
    free(c->ugcount);
    memset(c, 0, sizeof(*c));
}
static inline int pangulu_partition_symbolic_cache_init(pangulu_partition_symbolic_cache *c, int n, int p,
                                                        int_t capacity)
{
    if (!c || n <= 0 || p <= 0 || capacity < 0)
        return 0;
    memset(c, 0, sizeof(*c));
    c->n = n;
    c->p = p;
    c->blocks = (n + p - 1) / p;
    c->capacity = capacity;
    size_t cells = (size_t)c->blocks * c->blocks, cap = (size_t)(capacity > 0 ? capacity : 1);
    c->lcell = (int_t *)calloc(cells, sizeof(int_t));
    c->ucell = (int_t *)calloc(cells, sizeof(int_t));
    c->lgptr = (int_t *)calloc((size_t)n + 1, sizeof(int_t));
    c->ugptr = (int_t *)calloc((size_t)n + 1, sizeof(int_t));
    c->lgblock = (int *)malloc(cap * sizeof(int));
    c->ugblock = (int *)malloc(cap * sizeof(int));
    c->lgcount = (int_t *)malloc(cap * sizeof(int_t));
    c->ugcount = (int_t *)malloc(cap * sizeof(int_t));
    if (!c->lcell || !c->ucell || !c->lgptr || !c->ugptr || !c->lgblock || !c->ugblock || !c->lgcount ||
        !c->ugcount)
    {
        pangulu_partition_symbolic_cache_destroy(c);
        return 0;
    }
    return 1;
}
/* Consume final sorted L(row,col) while symbolic U=L^T is constructed. */
static inline void pangulu_partition_symbolic_cache_add_l_entry(pangulu_partition_symbolic_cache *c, int col,
                                                                int row)
{
    if (!c || !c->lcell || col < 0 || col >= c->n || row < 0 || row >= c->n)
        return;
    int bc = col / c->p, br = row / c->p;
    c->lcell[(size_t)br * c->blocks + bc]++;
    if (c->lng == c->lgptr[col] || c->lgblock[c->lng - 1] != br)
    {
        c->lgblock[c->lng] = br;
        c->lgcount[c->lng] = 1;
        c->lng++;
    }
    else
        c->lgcount[c->lng - 1]++;
    /* fill_in_sym_prune omits the diagonal from U. */
    if (row != col)
    {
        c->ucell[(size_t)bc * c->blocks + br]++;
        if (c->ung == c->ugptr[col] || c->ugblock[c->ung - 1] != br)
        {
            c->ugblock[c->ung] = br;
            c->ugcount[c->ung] = 1;
            c->ung++;
        }
        else
            c->ugcount[c->ung - 1]++;
    }
}
static inline void pangulu_partition_symbolic_cache_finish_column(pangulu_partition_symbolic_cache *c,
                                                                  int col)
{
    if (!c || col < 0 || col >= c->n)
        return;
    c->lgptr[col + 1] = c->lng;
    c->ugptr[col + 1] = c->ung;
}
static inline double pangulu_partition_greedy_clock(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
static inline int pangulu_partition_cpu_threads(int work)
{
    const char *e = getenv("PANGULU_PARTITION_CPU_THREADS");
    int t;
    if (e && *e)
        t = atoi(e);
    else
    {
        t = work >= 32 ? omp_get_max_threads() : 1;
        if (t > 8)
            t = 8;
    }
    if (t < 1)
        t = 1;
    if (work > 0 && t > work)
        t = work;
    return t;
}
static inline int pangulu_partition_gate_topk(void)
{
    const char *e = getenv("PANGULU_PARTITION_GATE_TOPK");
    int k = e && *e ? atoi(e) : 6;
    return k > 0 ? k : 1;
}
static inline double pangulu_partition_gate_epsilon(void)
{
    const char *e = getenv("PANGULU_PARTITION_GATE_EPSILON");
    double x = e && *e ? atof(e) : 0.02;
    if (x < 0)
        x = 0;
    return x;
}
static inline double pangulu_partition_binary_low_ratio(void)
{
    const char *e = getenv("PANGULU_PARTITION_BINARY_LOW_RATIO");
    return e && *e ? atof(e) : 0.04;
}
static inline double pangulu_partition_binary_high_ratio(void)
{
    const char *e = getenv("PANGULU_PARTITION_BINARY_HIGH_RATIO");
    return e && *e ? atof(e) : 0.06;
}
/* Experiment-only hook for strict boundary keep/merge validation.
 * Default return -1 means "do not override".  A return value of 0 forces keep,
 * and 1 forces merge for exactly one base-block boundary. */
static inline int pangulu_partition_greedy_forced_action(int base_block)
{
    const char *b = getenv("PANGULU_PARTITION_GREEDY_FORCE_BLOCK");
    const char *a = getenv("PANGULU_PARTITION_GREEDY_FORCE_ACTION");
    if (!b || !a || atoi(b) != base_block)
        return -1;
    if (strcmp(a, "merge") == 0 || strcmp(a, "cut") == 0)
        return 1;
    if (strcmp(a, "keep") == 0 || strcmp(a, "no_merge") == 0 || strcmp(a, "no_cut") == 0)
        return 0;
    return -1;
}
static inline int pangulu_partition_greedy_block_dim(int b, int blocks, int p, int n)
{
    return b + 1 < blocks ? p : n - b * p;
}
#include "pangulu_partition_hgb_v3_aggregate_generated.h"
static inline double pangulu_partition_greedy_kernel_cost(enum pangulu_partition_kernel k, double count,
                                                          double operations, double bytes, double rows_sum,
                                                          double cols_sum)
{
    if (count <= 0)
        return 0;
    const pangulu_partition_roofline *m = &pangulu_partition_roofline_v2[(int)k];
    const double op = operations / count, by = bytes / count, rows = rows_sum / count,
                 cols = cols_sum / count;
    double base = m->intercept_ms + m->ms_per_operation * op + m->ms_per_byte * by, residual = 0;
    if (base < 1e-9)
        base = 1e-9;
    pangulu_partition_features f;
    memset(&f, 0, sizeof(f));
    pangulu_partition_set(&f, PPF_BLOCK_SIZE, rows);
    pangulu_partition_set(&f, PPF_BLOCK_ROWS, rows);
    pangulu_partition_set(&f, PPF_BLOCK_COLS, cols);
    pangulu_partition_set(&f, PPF_OPERATION_COUNT_V2, op);
    pangulu_partition_set(&f, PPF_BASE_BYTES_EST, by);
    pangulu_partition_set(&f, PPF_ASPECT_RATIO, cols > 0 ? rows / cols : 0);
    pangulu_partition_set(&f, PPF_MIN_DIMENSION, rows < cols ? rows : cols);
    pangulu_partition_set(&f, PPF_MAX_DIMENSION, rows > cols ? rows : cols);
    if (PANGULU_PARTITION_AGGREGATE_HGB_AVAILABLE &&
        pangulu_partition_aggregate_hgb_ready((int)k, f.available_mask))
        residual = pangulu_partition_aggregate_hgb_predict((int)k, f.value);
    double each = (1 + base) * exp(residual) - 1;
    return count * (each > 0 ? each : 0);
}
static inline double pangulu_partition_greedy_layer_cost(const pangulu_partition_layer_summary *s)
{
    double result = 0;
    for (int k = 0; k < 3; k++)
        result += pangulu_partition_greedy_kernel_cost((enum pangulu_partition_kernel)k, s->count[k],
                                                       s->operations[k], s->bytes[k], s->rows_sum[k],
                                                       s->cols_sum[k]);
    int k = s->ssssm_kernel;
    result +=
        pangulu_partition_greedy_kernel_cost((enum pangulu_partition_kernel)k, s->count[k], s->operations[k],
                                             s->bytes[k], s->rows_sum[k], s->cols_sum[k]);
    return result;
}
/* Refinement hook: exact summarize_layer input today; replace only this model when the frozen multi-feature C
 * predictor is ready. */
static inline double pangulu_partition_greedy_refine_layer_cost(const pangulu_partition_layer_summary *s)
{
    return pangulu_partition_greedy_layer_cost(s);
}
/* Exact H100-v4.1 task sum for one fused level.  This is deliberately called
 * only by the binary gate's uncertainty band, never by the coarse scorer. */
static inline double pangulu_partition_greedy_exact_v4_1_layer_cost(int begin, int width, int blocks, int p,
                                                                    int n, const int_t *lp, const idx_int *li,
                                                                    const int_t *up, const idx_int *ui,
                                                                    const int_t *lcell, const int_t *ucell)
{
    if (!lp || !li || !up || !ui)
        return -1;
    const int end = begin + width, first = begin * p, last = end < blocks ? end * p : n;
    pangulu_partition_view ad, ld, ud;
    memset(&ad, 0, sizeof(ad));
    memset(&ld, 0, sizeof(ld));
    memset(&ud, 0, sizeof(ud));
    if (!ppv_build_lu3(&ad, &ld, &ud, first, last, first, last, lp, li, up, ui))
        return -1;
    pangulu_partition_features f;
    pp_capture(PANGULU_PARTITION_GETRF, &ad, 0, 0, &ld, &ud, &f);
    double total = pangulu_partition_predict_v4_1(PANGULU_PARTITION_GETRF, &f);
    if (total < 0)
    {
        ppv_free(&ad);
        ppv_free(&ld);
        ppv_free(&ud);
        return -1;
    }
    const int tails = blocks - end;
    pangulu_partition_view *lv = (pangulu_partition_view *)calloc((size_t)(tails ? tails : 1), sizeof(*lv));
    pangulu_partition_view *uv = (pangulu_partition_view *)calloc((size_t)(tails ? tails : 1), sizeof(*uv));
    unsigned char *lh = (unsigned char *)calloc((size_t)(tails ? tails : 1), 1),
                  *uh = (unsigned char *)calloc((size_t)(tails ? tails : 1), 1);
    int ok = lv && uv && lh && uh;
    for (int q = 0; ok && q < tails; q++)
    {
        int b = end + q, b0 = b * p, b1 = b + 1 < blocks ? b0 + p : n;
        double ln = 0, un = 0;
        for (int d = begin; d < end; d++)
        {
            ln += lcell[(size_t)b * blocks + d];
            un += ucell[(size_t)d * blocks + b];
        }
        if (ln > 0)
        {
            ok = ppv_build(&lv[q], b0, b1, first, last, lp, li, 0, 0, 0);
            lh[q] = ok;
        }
        if (ok && un > 0)
        {
            ok = ppv_build(&uv[q], first, last, b0, b1, up, ui, 0, 0, 0);
            uh[q] = ok;
        }
        if (ok && uh[q])
        {
            pp_capture(PANGULU_PARTITION_GESSM, &uv[q], &ld, 0, &uv[q], 0, &f);
            double z = pangulu_partition_predict_v4_1(PANGULU_PARTITION_GESSM, &f);
            if (z < 0)
                ok = 0;
            else
                total += z;
        }
        if (ok && lh[q])
        {
            pp_capture(PANGULU_PARTITION_TSTRF, &lv[q], &ud, 0, &lv[q], 0, &f);
            double z = pangulu_partition_predict_v4_1(PANGULU_PARTITION_TSTRF, &f);
            if (z < 0)
                ok = 0;
            else
                total += z;
        }
    }
    for (int r = 0; ok && r < tails; r++)
        if (lh[r])
            for (int c = 0; ok && c < tails; c++)
                if (uh[c])
                {
                    int br = end + r, bc = end + c;
                    if (lcell[(size_t)br * blocks + bc] + ucell[(size_t)br * blocks + bc] <= 0)
                        continue;
                    int r0 = br * p, r1 = br + 1 < blocks ? r0 + p : n, c0 = bc * p,
                        c1 = bc + 1 < blocks ? c0 + p : n;
                    pangulu_partition_view av;
                    memset(&av, 0, sizeof(av));
                    if (!ppv_build(&av, r0, r1, c0, c1, lp, li, up, ui, 0))
                    {
                        ok = 0;
                        break;
                    }
                    pp_capture(PANGULU_PARTITION_SSSSM_DENSE, &av, &lv[r], &uv[c], &av, 0, &f);
                    double z = pangulu_partition_predict_v4_1(PANGULU_PARTITION_SSSSM_DENSE, &f);
                    ppv_free(&av);
                    if (z < 0)
                    {
                        ok = 0;
                        break;
                    }
                    total += z;
                }
    for (int q = 0; q < tails; q++)
    {
        ppv_free(&lv[q]);
        ppv_free(&uv[q]);
    }
    free(lv);
    free(uv);
    free(lh);
    free(uh);
    ppv_free(&ad);
    ppv_free(&ld);
    ppv_free(&ud);
    return ok ? total : -1;
}

/* Exact zero test on the base-P block occupancy cache. Mixed boundaries stay
 * on the base lattice, so this cannot discard a nonempty scalar submatrix. */
static inline int_t pangulu_partition_mixed_cell_sum(const int_t *cell, int blocks, int p, int n, int r0,
                                                     int r1, int c0, int c1)
{
    if (!cell || blocks <= 0 || p <= 0 || n <= 0 || r0 < 0 || c0 < 0 || r1 <= r0 || c1 <= c0)
        return 0;
    int rb0 = r0 / p, rb1 = (r1 + p - 1) / p, cb0 = c0 / p, cb1 = (c1 + p - 1) / p;
    if (rb1 > blocks)
        rb1 = blocks;
    if (cb1 > blocks)
        cb1 = blocks;
    int_t z = 0;
    for (int r = rb0; r < rb1; r++)
        for (int c = cb0; c < cb1; c++)
            z += cell[(size_t)r * blocks + c];
    return z;
}

typedef struct
{
    pangulu_partition_view *lv, *uv;
    unsigned char *lh, *uh;
    pp_stat *lrow, *lcol, *urow, *ucol;
    ppv_workspace_slot *lws, *uws, diag[3], av;
    pangulu_partition_view diag_view[3];
    int cap;
    double *task_pred;
    size_t task_cap;
    double *g_features, *t_features, *g_predictions, *t_predictions;
} pangulu_partition_mixed_workspace;
static inline int pangulu_partition_mixed_workspace_init(pangulu_partition_mixed_workspace *w, int cap)
{
    memset(w, 0, sizeof(*w));
    w->cap = cap > 0 ? cap : 1;
    w->lv = (pangulu_partition_view *)calloc((size_t)w->cap, sizeof(*w->lv));
    w->uv = (pangulu_partition_view *)calloc((size_t)w->cap, sizeof(*w->uv));
    w->lh = (unsigned char *)calloc((size_t)w->cap, 1);
    w->uh = (unsigned char *)calloc((size_t)w->cap, 1);
    w->lrow = (pp_stat *)calloc((size_t)w->cap, sizeof(*w->lrow));
    w->lcol = (pp_stat *)calloc((size_t)w->cap, sizeof(*w->lcol));
    w->urow = (pp_stat *)calloc((size_t)w->cap, sizeof(*w->urow));
    w->ucol = (pp_stat *)calloc((size_t)w->cap, sizeof(*w->ucol));
    w->lws = (ppv_workspace_slot *)calloc((size_t)w->cap, sizeof(*w->lws));
    w->uws = (ppv_workspace_slot *)calloc((size_t)w->cap, sizeof(*w->uws));
    w->g_features = (double *)calloc((size_t)w->cap * 10, sizeof(*w->g_features));
    w->t_features = (double *)calloc((size_t)w->cap * 10, sizeof(*w->t_features));
    w->g_predictions = (double *)calloc((size_t)w->cap, sizeof(*w->g_predictions));
    w->t_predictions = (double *)calloc((size_t)w->cap, sizeof(*w->t_predictions));
    return w->lv && w->uv && w->lh && w->uh && w->lrow && w->lcol && w->urow && w->ucol && w->lws && w->uws &&
           w->g_features && w->t_features && w->g_predictions && w->t_predictions;
}
static inline void pangulu_partition_mixed_workspace_release(pangulu_partition_mixed_workspace *w)
{
    if (!w)
        return;
    for (int q = 0; q < w->cap; q++)
    {
        ppv_workspace_slot_release(&w->lws[q]);
        ppv_workspace_slot_release(&w->uws[q]);
    }
    for (int q = 0; q < 3; q++)
        ppv_workspace_slot_release(&w->diag[q]);
    ppv_workspace_slot_release(&w->av);
    free(w->lv);
    free(w->uv);
    free(w->lh);
    free(w->uh);
    free(w->lrow);
    free(w->lcol);
    free(w->urow);
    free(w->ucol);
    free(w->lws);
    free(w->uws);
    free(w->task_pred);
    free(w->g_features);
    free(w->t_features);
    free(w->g_predictions);
    free(w->t_predictions);
    memset(w, 0, sizeof(*w));
}

typedef struct
{
    uint64_t hash[PANGULU_PARTITION_KERNEL_COUNT], full_hash[PANGULU_PARTITION_KERNEL_COUNT];
    long count[PANGULU_PARTITION_KERNEL_COUNT];
    int model_id;
} pangulu_partition_feature_trace;
static inline uint64_t pangulu_partition_trace_mix(uint64_t h, uint64_t x)
{
    h ^= x;
    return h * 1099511628211ULL;
}
static inline uint64_t pangulu_partition_trace_double(uint64_t h, double x)
{
    uint64_t bits = 0;
    memcpy(&bits, &x, sizeof(bits));
    return pangulu_partition_trace_mix(h, bits);
}
static inline double pangulu_partition_trace_predict(enum pangulu_partition_exact_model model,
                                                     enum pangulu_partition_kernel k,
                                                     const pangulu_partition_features *f,
                                                     pangulu_partition_feature_trace *t)
{
    if (t)
    {
        double x[19];
        int ready = model == PANGULU_PARTITION_EXACT_V4_2_ABCD
                        ? pangulu_partition_v4_2_direct_log_features(k, f, x)
                        : pangulu_partition_v4_1_features(k, f, x);
        int feature_count = model == PANGULU_PARTITION_EXACT_V4_2_ABCD
                                ? pangulu_partition_xgb_v4_2_feature_count[(int)k]
                                : pangulu_partition_xgb_v4_1_feature_count[(int)k];
        uint64_t h = t->hash[(int)k];
        if (!h)
            h = 1469598103934665603ULL;
        h = pangulu_partition_trace_mix(h, (uint64_t)model);
        h = pangulu_partition_trace_mix(h, (uint64_t)k);
        h = pangulu_partition_trace_mix(h, (uint64_t)ready);
        if (ready)
        {
            for (int q = 0; q < feature_count; q++)
                h = pangulu_partition_trace_double(h, x[q]);
        }
        t->hash[(int)k] = h;
        uint64_t a = t->full_hash[(int)k];
        if (!a)
            a = 1469598103934665603ULL;
        a = pangulu_partition_trace_mix(a, (uint64_t)k);
        a = pangulu_partition_trace_mix(a, (uint64_t)model);
        a = pangulu_partition_trace_mix(a, f->available_mask);
        a = pangulu_partition_trace_mix(a, f->input_col_mask);
        a = pangulu_partition_trace_mix(a, f->input_row_mask);
        for (int q = 0; q < PPF_COUNT; q++)
            a = pangulu_partition_trace_double(a, f->value[q]);
        for (int input = 0; input < 3; input++)
            for (int q = 0; q < PPIS_COUNT; q++)
            {
                a = pangulu_partition_trace_double(a, f->input_col_stats[input][q]);
                a = pangulu_partition_trace_double(a, f->input_row_stats[input][q]);
            }
        t->full_hash[(int)k] = a;
        t->count[(int)k]++;
        t->model_id = (int)model;
    }
    return pangulu_partition_predict_exact_model(model, k, f);
}
static inline double pangulu_partition_trace_predict(enum pangulu_partition_kernel k,
                                                     const pangulu_partition_features *f,
                                                     pangulu_partition_feature_trace *t)
{
    return pangulu_partition_trace_predict(PANGULU_PARTITION_EXACT_V4_1, k, f, t);
}
static inline int pangulu_partition_trace_equal(const pangulu_partition_feature_trace *a,
                                                const pangulu_partition_feature_trace *b)
{
    if (a->model_id != b->model_id)
        return 0;
    for (int k = 0; k < PANGULU_PARTITION_KERNEL_COUNT; k++)
        if (a->hash[k] != b->hash[k] || a->full_hash[k] != b->full_hash[k] || a->count[k] != b->count[k])
            return 0;
    return 1;
}

/* Exact task sum for one diagonal interval followed by an already finalized
 * mixed-size suffix. suffix_ptr has suffix_blocks+1 monotonically increasing
 * scalar boundaries. Unlike the base-lattice evaluator above, every panel and
 * update view is built with the final suffix block dimensions. */
static inline double pangulu_partition_greedy_exact_mixed_layer_cost_model(
    enum pangulu_partition_exact_model model, int first, int last, const int_t *suffix_ptr, int suffix_blocks,
    int blocks, int p, int n, const int_t *lp, const idx_int *li, const int_t *up, const idx_int *ui,
    const int_t *lcell, const int_t *ucell, pangulu_partition_mixed_workspace *w,
    pangulu_partition_feature_trace *trace)
{
    if (first < 0 || last <= first || suffix_blocks < 0 || (suffix_blocks > 0 && !suffix_ptr) || !lp || !li ||
        !up || !ui || !w || suffix_blocks > w->cap)
        return -1;
    pangulu_partition_view ad, ld, ud;
    memset(&ad, 0, sizeof(ad));
    memset(&ld, 0, sizeof(ld));
    memset(&ud, 0, sizeof(ud));
    if (!ppv_build_lu3_workspace(&ad, &ld, &ud, &w->diag[0], &w->diag[1], &w->diag[2], first, last, first,
                                 last, lp, li, up, ui))
        return -1;
    pangulu_partition_features f;
    pp_capture(PANGULU_PARTITION_GETRF, &ad, 0, 0, &ld, &ud, &f);
    double total = pangulu_partition_trace_predict(model, PANGULU_PARTITION_GETRF, &f, trace);
    if (total < 0)
        return -1;
    pangulu_partition_view *lv = w->lv, *uv = w->uv;
    unsigned char *lh = w->lh, *uh = w->uh;
    memset(lv, 0, (size_t)suffix_blocks * sizeof(*lv));
    memset(uv, 0, (size_t)suffix_blocks * sizeof(*uv));
    memset(lh, 0, (size_t)suffix_blocks);
    memset(uh, 0, (size_t)suffix_blocks);
    int ok = 1;
    for (int q = 0; ok && q < suffix_blocks; q++)
    {
        const int b0 = (int)suffix_ptr[q], b1 = (int)suffix_ptr[q + 1];
        if (b0 < last || b1 <= b0)
        {
            ok = 0;
            break;
        }
        const int_t ln = pangulu_partition_mixed_cell_sum(lcell, blocks, p, n, b0, b1, first, last);
        const int_t un = pangulu_partition_mixed_cell_sum(ucell, blocks, p, n, first, last, b0, b1);
        if (ln > 0)
            ok = ppv_build_workspace(&lv[q], &w->lws[q], b0, b1, first, last, lp, li, 0, 0, 0);
        else
            memset(&lv[q], 0, sizeof(lv[q]));
        if (ok)
            lh[q] = lv[q].nnz > 0;
        if (ok && un > 0)
            ok = ppv_build_workspace(&uv[q], &w->uws[q], first, last, b0, b1, up, ui, 0, 0, 0);
        else if (ok)
            memset(&uv[q], 0, sizeof(uv[q]));
        if (ok)
            uh[q] = uv[q].nnz > 0;
        if (ok && uh[q])
        {
            pp_capture(PANGULU_PARTITION_GESSM, &uv[q], &ld, 0, &uv[q], 0, &f);
            double z = pangulu_partition_trace_predict(model, PANGULU_PARTITION_GESSM, &f, trace);
            if (z < 0)
                ok = 0;
            else
                total += z;
        }
        if (ok && lh[q])
        {
            pp_capture(PANGULU_PARTITION_TSTRF, &lv[q], &ud, 0, &lv[q], 0, &f);
            double z = pangulu_partition_trace_predict(model, PANGULU_PARTITION_TSTRF, &f, trace);
            if (z < 0)
                ok = 0;
            else
                total += z;
        }
    }
    for (int r = 0; ok && r < suffix_blocks; r++)
        if (lh[r])
            for (int c = 0; ok && c < suffix_blocks; c++)
                if (uh[c])
                {
                    pangulu_partition_view av;
                    memset(&av, 0, sizeof(av));
                    const int r0 = (int)suffix_ptr[r], r1 = (int)suffix_ptr[r + 1];
                    const int c0 = (int)suffix_ptr[c], c1 = (int)suffix_ptr[c + 1];
                    const int_t an = pangulu_partition_mixed_cell_sum(lcell, blocks, p, n, r0, r1, c0, c1) +
                                     pangulu_partition_mixed_cell_sum(ucell, blocks, p, n, r0, r1, c0, c1);
                    if (an <= 0)
                        continue;
                    if (!ppv_build_workspace(&av, &w->av, r0, r1, c0, c1, lp, li, up, ui, 0))
                    {
                        ok = 0;
                        break;
                    }
                    if (av.nnz > 0)
                    {
                        pp_capture(PANGULU_PARTITION_SSSSM_DENSE, &av, &lv[r], &uv[c], &av, 0, &f);
                        double z =
                            pangulu_partition_trace_predict(model, PANGULU_PARTITION_SSSSM_DENSE, &f, trace);
                        if (z < 0)
                            ok = 0;
                        else
                            total += z;
                    }
                }
    return ok ? total : -1;
}
/* Compatibility wrapper for exhaustive/reference callers frozen to v4.1. */
static inline double pangulu_partition_greedy_exact_v4_1_mixed_layer_cost(
    int first, int last, const int_t *suffix_ptr, int suffix_blocks, int blocks, int p, int n,
    const int_t *lp, const idx_int *li, const int_t *up, const idx_int *ui, const int_t *lcell,
    const int_t *ucell, pangulu_partition_mixed_workspace *w, pangulu_partition_feature_trace *trace)
{
    return pangulu_partition_greedy_exact_mixed_layer_cost_model(PANGULU_PARTITION_EXACT_V4_1, first, last,
                                                                 suffix_ptr, suffix_blocks, blocks, p, n, lp,
                                                                 li, up, ui, lcell, ucell, w, trace);
}
#include "pangulu_partition_joint_shadow.h"

typedef struct
{
    int n, p, blocks, max_width;
    enum pangulu_partition_exact_model model;
    const int_t *raw_lp;
    const idx_int *raw_li;
    const int_t *raw_up;
    const idx_int *raw_ui;
    const int_t *lcell;
    const int_t *ucell;
    long schemes, max_schemes, invalid_schemes, stopped;
    double best_cost;
    int best_groups;
    int_t *cur_ptr;
    int_t *best_ptr;
    pangulu_partition_mixed_workspace *ws;
    pangulu_partition_interval_cache *cache;
    FILE *audit;
} pangulu_partition_exhaustive_state;

typedef struct
{
    double total_cost, first_layer_cost;
    int groups;
    int_t *ptr;
} pangulu_partition_beam_state;

static inline int pangulu_partition_beam_width(void)
{
    const char *e = getenv("PANGULU_PARTITION_BEAM_WIDTH");
    int v = e && *e ? atoi(e) : 64;
    return v > 0 ? v : 64;
}
static inline int pangulu_partition_beam_state_less(const pangulu_partition_beam_state *a,
                                                    const pangulu_partition_beam_state *b)
{
    if (a->total_cost < b->total_cost)
        return 1;
    if (a->total_cost > b->total_cost)
        return 0;
    if (a->groups < b->groups)
        return 1;
    if (a->groups > b->groups)
        return 0;
    for (int q = 0; q <= a->groups; q++)
    {
        if (a->ptr[q] < b->ptr[q])
            return 1;
        if (a->ptr[q] > b->ptr[q])
            return 0;
    }
    return 0;
}
static inline void pangulu_partition_beam_sort(pangulu_partition_beam_state *x, int count)
{
    for (int i = 1; i < count; i++)
    {
        pangulu_partition_beam_state key = x[i];
        int j = i;
        while (j > 0 && pangulu_partition_beam_state_less(&key, &x[j - 1]))
        {
            x[j] = x[j - 1];
            j--;
        }
        x[j] = key;
    }
}
static inline int pangulu_partition_beam_same_ptr(const pangulu_partition_beam_state *a,
                                                  const pangulu_partition_beam_state *b)
{
    return a->groups == b->groups && memcmp(a->ptr, b->ptr, ((size_t)a->groups + 1) * sizeof(*a->ptr)) == 0;
}

static inline long pangulu_partition_exhaustive_max_schemes(void)
{
    const char *e = getenv("PANGULU_PARTITION_EXHAUSTIVE_MAX_SCHEMES");
    long v = e && *e ? atol(e) : 200000L;
    return v > 0 ? v : 1;
}

static inline double pangulu_partition_exhaustive_mixed_scheme_cost(pangulu_partition_exhaustive_state *st,
                                                                    int groups)
{
    if (!st || groups <= 0)
        return -1;
    double total = 0;
    for (int g = groups - 1; g >= 0; g--)
    {
        double z = pangulu_partition_greedy_cached_layer_cost(
            st->model, (int)st->cur_ptr[g], (int)st->cur_ptr[g + 1], st->cur_ptr + g + 1, groups - g - 1,
            st->blocks, st->p, st->n, st->raw_lp, st->raw_li, st->raw_up, st->raw_ui, st->cache, st->ws,
            NULL);
        if (z < 0)
            return -1;
        total += z;
    }
    return total;
}

static inline void pangulu_partition_exhaustive_print_ptr(FILE *f, const int_t *ptr, int groups)
{
    fprintf(f, "\"");
    for (int i = 0; i <= groups; i++)
    {
        if (i)
            fprintf(f, ";");
        fprintf(f, "%ld", (long)ptr[i]);
    }
    fprintf(f, "\"");
}

static inline void pangulu_partition_exhaustive_dfs(pangulu_partition_exhaustive_state *st, int begin_block,
                                                    int depth)
{
    if (!st || st->stopped)
        return;
    if (st->schemes >= st->max_schemes)
    {
        st->stopped = 1;
        return;
    }
    if (begin_block >= st->blocks)
    {
        st->schemes++;
        double cost = pangulu_partition_exhaustive_mixed_scheme_cost(st, depth);
        if (cost < 0)
        {
            st->invalid_schemes++;
            return;
        }
        if (st->audit)
        {
            fprintf(st->audit, "%ld,%d,%.17g,", st->schemes, depth, cost);
            pangulu_partition_exhaustive_print_ptr(st->audit, st->cur_ptr, depth);
            fprintf(st->audit, "\n");
        }
        if (cost < st->best_cost)
        {
            st->best_cost = cost;
            st->best_groups = depth;
            memcpy(st->best_ptr, st->cur_ptr, ((size_t)depth + 1) * sizeof(*st->best_ptr));
        }
        return;
    }
    int remaining = st->blocks - begin_block;
    int limit = remaining < st->max_width ? remaining : st->max_width;
    for (int width = 1; width <= limit && !st->stopped; width++)
    {
        int end = begin_block + width;
        st->cur_ptr[depth + 1] = end < st->blocks ? (int_t)end * st->p : st->n;
        pangulu_partition_exhaustive_dfs(st, end, depth + 1);
    }
}

/* Exact right-to-left branch-and-bound for the mixed-suffix model.  Once a
 * suffix layer has been formed, its cost is independent of choices to its
 * left.  Accepted model contributions are non-negative, so suffix_cost is
 * an admissible lower bound for every descendant. */
typedef struct
{
    int n, p, blocks, max_width;
    enum pangulu_partition_exact_model model;
    const int_t *raw_lp;
    const idx_int *raw_li;
    const int_t *raw_up;
    const idx_int *raw_ui;
    const int_t *lcell;
    const int_t *ucell;
    unsigned long long nodes, leaves, pruned, invalid;
    double best_cost;
    int best_groups;
    const double *prefix_lb;
    const double *pair_lb;
    double root_pair_lb;
    int_t *ptr;
    int_t *best_ptr;
    pangulu_partition_mixed_workspace *ws;
    pangulu_partition_interval_cache *cache;
} pangulu_partition_bnb_state;

static inline void pangulu_partition_bnb_backward_dfs(pangulu_partition_bnb_state *st, int end_block,
                                                      int head, int suffix_groups, double suffix_cost)
{
    st->nodes++;
    double remaining_lb = st->prefix_lb[end_block];
    if (end_block > 0 && suffix_groups > 0)
    {
        int next_end =
            st->ptr[head + 1] >= st->n ? st->blocks : (int)((st->ptr[head + 1] + st->p - 1) / st->p);
        remaining_lb = st->pair_lb[(size_t)end_block * (st->blocks + 1) + next_end];
    }
    else if (end_block == st->blocks && suffix_groups == 0)
        remaining_lb = st->root_pair_lb;
    if (suffix_cost + remaining_lb >= st->best_cost)
    {
        st->pruned++;
        return;
    }
    if (end_block <= 0)
    {
        st->leaves++;
        st->best_cost = suffix_cost;
        st->best_groups = suffix_groups;
        memcpy(st->best_ptr, st->ptr + head, ((size_t)suffix_groups + 1) * sizeof(*st->best_ptr));
        return;
    }
    const int limit = end_block < st->max_width ? end_block : st->max_width;
    for (int width = 1; width <= limit; width++)
    {
        const int begin_block = end_block - width, first = begin_block * st->p;
        const int last = end_block < st->blocks ? end_block * st->p : st->n;
        st->ptr[head - 1] = first;
        double z = pangulu_partition_greedy_cached_layer_cost(
            st->model, first, last, st->ptr + head, suffix_groups, st->blocks, st->p, st->n, st->raw_lp,
            st->raw_li, st->raw_up, st->raw_ui, st->cache, st->ws, NULL);
        if (z < 0)
        {
            st->invalid++;
            continue;
        }
        pangulu_partition_bnb_backward_dfs(st, begin_block, head - 1, suffix_groups + 1, suffix_cost + z);
    }
}

static inline void pangulu_partition_layer_summary_add(pangulu_partition_layer_summary *dst,
                                                       const pangulu_partition_layer_summary *src)
{
    for (int k = 0; k < PANGULU_PARTITION_KERNEL_COUNT; k++)
    {
        dst->count[k] += src->count[k];
        dst->operations[k] += src->operations[k];
        dst->bytes[k] += src->bytes[k];
        dst->rows_sum[k] += src->rows_sum[k];
        dst->cols_sum[k] += src->cols_sum[k];
    }
    dst->ssssm_kernel = src->ssssm_kernel;
}
static inline pangulu_partition_layer_summary pangulu_partition_layer_summary_interval(
    const pangulu_partition_layer_summary *prefix, int begin, int end)
{
    pangulu_partition_layer_summary result;
    memset(&result, 0, sizeof(result));
    for (int k = 0; k < PANGULU_PARTITION_KERNEL_COUNT; k++)
    {
        result.count[k] = prefix[end].count[k] - prefix[begin].count[k];
        result.operations[k] = prefix[end].operations[k] - prefix[begin].operations[k];
        result.bytes[k] = prefix[end].bytes[k] - prefix[begin].bytes[k];
        result.rows_sum[k] = prefix[end].rows_sum[k] - prefix[begin].rows_sum[k];
        result.cols_sum[k] = prefix[end].cols_sum[k] - prefix[begin].cols_sum[k];
    }
    result.ssssm_kernel = PANGULU_PARTITION_SSSSM_DENSE;
    return result;
}
static inline void pangulu_partition_uniform_block_features(int blocks, int width, const int_t *lcell,
                                                            const int_t *ucell,
                                                            pangulu_partition_uniform_features *f)
{
    int groups = (blocks + width - 1) / width;
    f->block_count = groups;
    f->levels = groups;
    f->effective_parallelism = 1;
    for (int gr = 0; gr < groups; gr++)
        for (int gc = 0; gc < groups; gc++)
        {
            int r0 = gr * width, r1 = r0 + width < blocks ? r0 + width : blocks, c0 = gc * width,
                c1 = c0 + width < blocks ? c0 + width : blocks;
            int has_l = 0, has_u = 0;
            for (int r = r0; r < r1 && !(has_l && has_u); r++)
                for (int c = c0; c < c1; c++)
                {
                    if (lcell[(size_t)r * blocks + c] > 0)
                        has_l = 1;
                    if (ucell[(size_t)r * blocks + c] > 0)
                        has_u = 1;
                }
            f->l_nonzero_blocks += has_l;
            f->u_nonzero_blocks += has_u;
            f->lu_nonzero_blocks += (has_l || has_u);
        }
}
static inline void pangulu_partition_print_uniform_summary(int candidate_p, int width,
                                                           const pangulu_partition_layer_summary *sum,
                                                           const double *kernel_ms, double total_ms,
                                                           const pangulu_partition_uniform_features *f,
                                                           FILE *csv)
{
    const char *names[PANGULU_PARTITION_KERNEL_COUNT] = {"GETRF", "GESSM", "TSTRF", "SSSSM_dense",
                                                         "SSSSM_sparse"};
    for (int k = 0; k < PANGULU_PARTITION_KERNEL_COUNT; k++)
    {
        if (k == PANGULU_PARTITION_SSSSM_SPARSE && sum->ssssm_kernel != k)
            continue;
        double count = sum->count[k], avg_rows = count > 0 ? sum->rows_sum[k] / count : 0,
               avg_cols = count > 0 ? sum->cols_sum[k] / count : 0;
        printf(
            "partition uniform P summary: P=%d width=%d kernel=%s tasks=%.0f operations=%.17g bytes=%.17g avg_rows=%.6f avg_cols=%.6f predicted_ms=%.6f\n",
            candidate_p, width, names[k], count, sum->operations[k], sum->bytes[k], avg_rows, avg_cols,
            kernel_ms[k]);
        if (csv)
            fprintf(csv, "%d,%d,%s,%.0f,%.17g,%.17g,%.17g,%.17g,%.17g,,,,,,,,,,,\n", candidate_p, width,
                    names[k], count, sum->operations[k], sum->bytes[k], avg_rows, avg_cols, kernel_ms[k]);
    }
    printf(
        "partition uniform P candidate: P=%d width=%d raw_predicted_ms=%.6f block_count=%d task_count=%.0f launch_count=%.0f lu_nonzero_blocks=%.0f l_nonzero_blocks=%.0f u_nonzero_blocks=%.0f levels=%d avg_tasks_per_level=%.6f max_tasks_per_level=%.0f effective_parallelism=%.0f aggregation=serial_sum\n",
        candidate_p, width, total_ms, f->block_count, f->task_count, f->launch_count, f->lu_nonzero_blocks,
        f->l_nonzero_blocks, f->u_nonzero_blocks, f->levels, f->avg_tasks_per_level, f->max_tasks_per_level,
        f->effective_parallelism);
    if (csv)
        fprintf(csv,
                "%d,%d,TOTAL,,,,,,%.17g,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%d,%.17g,%.17g,%.17g,serial_sum\n",
                candidate_p, width, total_ms, f->block_count, f->task_count, f->launch_count,
                f->lu_nonzero_blocks, f->l_nonzero_blocks, f->u_nonzero_blocks, f->levels,
                f->avg_tasks_per_level, f->max_tasks_per_level, f->effective_parallelism);
}

/*
 * Exact replay formulas over losslessly compressed (pivot, base-block) counts.
 * lg*: L column pivot -> row-block counts; ug*: U row pivot -> col-block counts.
 */
static inline pangulu_partition_layer_summary pangulu_partition_greedy_summarize_layer(
    int begin, int width, int blocks, int p, int n, const int_t *lgptr, const int *lgblock,
    const int_t *lgcount, const int_t *ugptr, const int *ugblock, const int_t *ugcount, const int_t *lcell,
    const int_t *ucell, double *lower, double *upper, int_t *lwork, int_t *uwork, int *ltouched,
    int *utouched)
{
    pangulu_partition_layer_summary s;
    memset(&s, 0, sizeof(s));
    s.ssssm_kernel = PANGULU_PARTITION_SSSSM_DENSE;
    const int end = begin + width, first = begin * p, last = end < blocks ? end * p : n, dim = last - first;
    memset(lower, 0, (size_t)blocks * sizeof(double));
    memset(upper, 0, (size_t)blocks * sizeof(double));
    double ldiag = 0, udiag = 0;
    for (int r = begin; r < end; r++)
        for (int c = begin; c < end; c++)
        {
            ldiag += (double)lcell[(size_t)r * blocks + c];
            udiag += (double)ucell[(size_t)r * blocks + c];
        }
    for (int tail = end; tail < blocks; tail++)
        for (int d = begin; d < end; d++)
        {
            lower[tail] += (double)lcell[(size_t)tail * blocks + d];
            upper[tail] += (double)ucell[(size_t)d * blocks + tail];
        }
    double getrf_macs = 0, getrf_div = 0, g_macs = 0, t_macs = 0, s_macs = 0;
    for (int k = first; k < last; k++)
    {
        int nl = 0, nu = 0;
        int_t lc = 0, ur = 0;
        for (int_t z = lgptr[k]; z < lgptr[k + 1]; z++)
        {
            int b = lgblock[z];
            int_t q = lgcount[z];
            if (b >= begin && b < end)
                lc += q;
            else if (b >= end)
            {
                lwork[b] = q;
                ltouched[nl++] = b;
            }
        }
        for (int_t z = ugptr[k]; z < ugptr[k + 1]; z++)
        {
            int b = ugblock[z];
            int_t q = ugcount[z];
            if (b >= begin && b < end)
                ur += q;
            else if (b >= end)
            {
                uwork[b] = q;
                utouched[nu++] = b;
            }
        }
        double lw = lc > 0 ? (double)lc - 1 : 0, uw = ur > 0 ? (double)ur - 1 : 0;
        getrf_macs += lw * uw;
        getrf_div += lw;
        for (int a = 0; a < nl; a++)
            t_macs += (double)lwork[ltouched[a]] * uw;
        for (int b = 0; b < nu; b++)
            g_macs += (double)uwork[utouched[b]] * lw;
        for (int a = 0; a < nl; a++)
        {
            int r = ltouched[a];
            for (int b = 0; b < nu; b++)
            {
                int c = utouched[b];
                if (lcell[(size_t)r * blocks + c] + ucell[(size_t)r * blocks + c] > 0)
                    s_macs += (double)lwork[r] * (double)uwork[c];
            }
        }
        for (int a = 0; a < nl; a++)
            lwork[ltouched[a]] = 0;
        for (int b = 0; b < nu; b++)
            uwork[utouched[b]] = 0;
    }
    double annz = ldiag + udiag - dim;
    if (annz < 0)
        annz = 0;
    s.count[PANGULU_PARTITION_GETRF] = 1;
    s.rows_sum[PANGULU_PARTITION_GETRF] = dim;
    s.cols_sum[PANGULU_PARTITION_GETRF] = dim;
    s.operations[PANGULU_PARTITION_GETRF] = 2 * getrf_macs + getrf_div;
    s.bytes[PANGULU_PARTITION_GETRF] = 12 * annz + 8 * (2.0 * dim + 2) + 8 * (ldiag + udiag);
    double t_div = 0;
    for (int tail = end; tail < blocks; tail++)
    {
        int td = pangulu_partition_greedy_block_dim(tail, blocks, p, n);
        double un = upper[tail], ln = lower[tail];
        if (un > 0)
        {
            s.count[PANGULU_PARTITION_GESSM]++;
            s.rows_sum[PANGULU_PARTITION_GESSM] += dim;
            s.cols_sum[PANGULU_PARTITION_GESSM] += td;
            s.bytes[PANGULU_PARTITION_GESSM] +=
                12 * (un + ldiag) + 8 * ((dim + td + 2) + (2.0 * dim + 2)) + 8 * un;
        }
        if (ln > 0)
        {
            s.count[PANGULU_PARTITION_TSTRF]++;
            s.rows_sum[PANGULU_PARTITION_TSTRF] += td;
            s.cols_sum[PANGULU_PARTITION_TSTRF] += dim;
            s.bytes[PANGULU_PARTITION_TSTRF] +=
                12 * (ln + udiag) + 8 * ((td + dim + 2) + (2.0 * dim + 2)) + 8 * ln;
            t_div += ln;
        }
    }
    s.operations[PANGULU_PARTITION_GESSM] = 2 * g_macs;
    s.operations[PANGULU_PARTITION_TSTRF] = 2 * t_macs + t_div;
    s.operations[PANGULU_PARTITION_SSSSM_DENSE] = 2 * s_macs;
    for (int r = end; r < blocks; r++)
        if (lower[r] > 0)
            for (int c = end; c < blocks; c++)
                if (upper[c] > 0)
                {
                    double an = (double)lcell[(size_t)r * blocks + c] + (double)ucell[(size_t)r * blocks + c];
                    if (an <= 0)
                        continue;
                    int rd = pangulu_partition_greedy_block_dim(r, blocks, p, n),
                        cd = pangulu_partition_greedy_block_dim(c, blocks, p, n);
                    s.count[PANGULU_PARTITION_SSSSM_DENSE]++;
                    s.rows_sum[PANGULU_PARTITION_SSSSM_DENSE] += rd;
                    s.cols_sum[PANGULU_PARTITION_SSSSM_DENSE] += cd;
                    s.bytes[PANGULU_PARTITION_SSSSM_DENSE] +=
                        12 * (an + lower[r] + upper[c]) +
                        8 * ((rd + cd + 2) + (rd + dim + 2) + (dim + cd + 2)) + 8 * an;
                }
    return s;
}

typedef struct
{
    int n, p, blocks, max_width, window_end, prefix_groups, suffix_begin, current_groups, best_groups;
    int_t *current_ptr, *candidate_ptr, *local_ptr, *best_ptr;
    const int_t *raw_lp, *raw_up;
    const idx_int *raw_li, *raw_ui;
    pangulu_partition_interval_cache *cache;
    pangulu_partition_mixed_workspace *ws;
    enum pangulu_partition_exact_model model;
    double best_cost, deadline;
    long candidates;
    int timed_out;
} pangulu_partition_wels_state;
static inline double pangulu_partition_wels_score(pangulu_partition_wels_state *s, const int_t *ptr,
                                                  int groups)
{
    double total = 0;
    for (int g = groups - 1; g >= 0; g--)
    {
        double z = pangulu_partition_greedy_cached_layer_cost(
            s->model, (int)ptr[g], (int)ptr[g + 1], ptr + g + 1, groups - g - 1, s->blocks, s->p, s->n,
            s->raw_lp, s->raw_li, s->raw_up, s->raw_ui, s->cache, s->ws, NULL);
        if (z < 0)
            return -1;
        total += z;
    }
    return total;
}
static inline void pangulu_partition_wels_dfs(pangulu_partition_wels_state *s, int pos, int depth)
{
    if (s->timed_out)
        return;
    if (s->deadline > 0 && pangulu_partition_greedy_clock() >= s->deadline)
    {
        s->timed_out = 1;
        return;
    }
    if (pos == s->window_end)
    {
        int q = 0;
        for (int i = 0; i <= s->prefix_groups; i++)
            s->candidate_ptr[q++] = s->current_ptr[i];
        for (int i = 1; i <= depth; i++)
            s->candidate_ptr[q++] = s->local_ptr[i];
        for (int i = s->suffix_begin + 1; i <= s->current_groups; i++)
            s->candidate_ptr[q++] = s->current_ptr[i];
        int groups = q - 1;
        double cost = pangulu_partition_wels_score(s, s->candidate_ptr, groups);
        s->candidates++;
        if (cost >= 0 && cost < s->best_cost - 1e-12 * (1.0 + fabs(s->best_cost)))
        {
            s->best_cost = cost;
            s->best_groups = groups;
            memcpy(s->best_ptr, s->candidate_ptr, (size_t)q * sizeof(*s->best_ptr));
        }
        return;
    }
    int remain = s->window_end - pos, limit = remain < s->max_width ? remain : s->max_width;
    for (int w = 1; w <= limit && !s->timed_out; w++)
    {
        int end = pos + w;
        s->local_ptr[depth + 1] = end < s->blocks ? (int_t)end * s->p : s->n;
        pangulu_partition_wels_dfs(s, end, depth + 1);
    }
}
static inline int pangulu_partition_window_exact_global_optimize(int n, int p, int max_width,
                                                                 const pangulu_partition_symbolic_cache *sym,
                                                                 const int_t *lp, const idx_int *li,
                                                                 const int_t *up, const idx_int *ui,
                                                                 int_t **ptr_io, int *groups_io,
                                                                 pangulu_partition_greedy_stats *stats)
{
    int blocks = sym->blocks, groups = *groups_io;
    int_t *seed = *ptr_io, *cur = (int_t *)malloc(((size_t)blocks + 1) * sizeof(*cur));
    if (!cur)
        return 0;
    memcpy(cur, seed, ((size_t)groups + 1) * sizeof(*cur));
    free(seed);
    *ptr_io = cur;
    int window = 12, stride = 4, passes = 5;
    double limit_s = 600.0;
    const char *v = getenv("PANGULU_PARTITION_WINDOW_SIZE");
    if (v && atoi(v) > 1)
        window = atoi(v);
    v = getenv("PANGULU_PARTITION_WINDOW_STRIDE");
    if (v && atoi(v) > 0)
        stride = atoi(v);
    v = getenv("PANGULU_PARTITION_WINDOW_PASSES");
    if (v && atoi(v) > 0)
        passes = atoi(v);
    v = getenv("PANGULU_PARTITION_TIME_LIMIT_SECONDS");
    if (v && atof(v) >= 0)
        limit_s = atof(v);
    if (window > blocks)
        window = blocks;
    int_t *cand = (int_t *)malloc(((size_t)blocks + 1) * sizeof(*cand)),
          *local = (int_t *)malloc(((size_t)window + 1) * sizeof(*local)),
          *best = (int_t *)malloc(((size_t)blocks + 1) * sizeof(*best));
    pangulu_partition_interval_cache ic;
    memset(&ic, 0, sizeof(ic));
    pangulu_partition_mixed_workspace ws;
    memset(&ws, 0, sizeof(ws));
    if (!cand || !local || !best ||
        !pangulu_partition_interval_cache_init(&ic, blocks, p, n, sym->lcell, sym->ucell) ||
        !pangulu_partition_mixed_workspace_init(&ws, blocks))
    {
        free(cand);
        free(local);
        free(best);
        pangulu_partition_interval_cache_release(&ic);
        pangulu_partition_mixed_workspace_release(&ws);
        return 0;
    }
    pangulu_partition_wels_state s;
    memset(&s, 0, sizeof(s));
    s.n = n;
    s.p = p;
    s.blocks = blocks;
    s.max_width = max_width;
    s.current_ptr = cur;
    s.candidate_ptr = cand;
    s.local_ptr = local;
    s.best_ptr = best;
    s.raw_lp = lp;
    s.raw_li = li;
    s.raw_up = up;
    s.raw_ui = ui;
    s.cache = &ic;
    s.ws = &ws;
    int sel = 0;
    s.model = pangulu_partition_backward_model_from_env(&sel);
    double started = pangulu_partition_greedy_clock();
    s.deadline = limit_s > 0 ? started + limit_s : 0;
    s.current_groups = groups;
    double initial = pangulu_partition_wels_score(&s, cur, groups), cost = initial;
    long improvements = 0;
    for (int pass = 0; pass < passes && !s.timed_out; pass++)
    {
        int changed = 0;
        for (int bi = 0; bi < groups && !s.timed_out;)
        {
            int wb = cur[bi] >= n ? blocks : (int)(cur[bi] / p), ei = bi + 1;
            while (ei + 1 <= groups)
            {
                int nb = cur[ei + 1] >= n ? blocks : (int)(cur[ei + 1] / p);
                if (nb - wb > window)
                    break;
                ei++;
            }
            int we = cur[ei] >= n ? blocks : (int)(cur[ei] / p);
            if (ei <= bi || we <= wb)
            {
                bi++;
                continue;
            }
            s.current_ptr = cur;
            s.current_groups = groups;
            s.window_end = we;
            s.prefix_groups = bi;
            s.suffix_begin = ei;
            s.best_cost = cost;
            s.best_groups = groups;
            memcpy(best, cur, ((size_t)groups + 1) * sizeof(*best));
            local[0] = cur[bi];
            pangulu_partition_wels_dfs(&s, wb, 0);
            if (s.best_cost < cost - 1e-12 * (1.0 + fabs(cost)))
            {
                groups = s.best_groups;
                memcpy(cur, best, ((size_t)groups + 1) * sizeof(*cur));
                cost = s.best_cost;
                changed = 1;
                improvements++;
            }
            int target = wb + stride;
            do
            {
                bi++;
            } while (bi < groups && ((cur[bi] >= n ? blocks : (int)(cur[bi] / p)) < target));
        }
        if (!changed)
            break;
    }
    int_t *small = (int_t *)realloc(cur, ((size_t)groups + 1) * sizeof(*cur));
    if (small)
        cur = small;
    *ptr_io = cur;
    *groups_io = groups;
    double elapsed = pangulu_partition_greedy_clock() - started;
    if (stats)
    {
        stats->selected_blocks = groups;
        stats->candidates += s.candidates;
        stats->search_seconds += elapsed;
        stats->predicted_ms = cost;
        stats->interval_cache_hits += ic.hits;
        stats->interval_cache_misses += ic.misses;
        stats->interval_cell_queries += ic.cell_queries;
        stats->interval_cache_build_seconds += ic.build_seconds;
    }
    printf(
        "partition window exact global: window=%d stride=%d passes=%d candidates=%ld improvements=%ld timed_out=%d initial_ms=%.6f best_ms=%.6f groups=%d elapsed_ms=%.3f\n",
        window, stride, passes, s.candidates, improvements, s.timed_out, initial, cost, groups,
        elapsed * 1000.0);
    free(cand);
    free(local);
    free(best);
    pangulu_partition_interval_cache_release(&ic);
    pangulu_partition_mixed_workspace_release(&ws);
    return initial >= 0 && cost >= 0;
}

static inline int pangulu_partition_build_greedy_v1(int n, int p, int max_width,
                                                    const pangulu_partition_symbolic_cache *cache,
                                                    const int_t *raw_lp, const idx_int *raw_li,
                                                    const int_t *raw_up, const idx_int *raw_ui,
                                                    int_t **ptr_out, int *block_count_out,
                                                    pangulu_partition_greedy_stats *stats)
{

    if (!ptr_out || !block_count_out || n <= 0 || p <= 0 || max_width <= 0 || !cache || cache->n != n ||
        cache->p != p || !cache->lcell || !cache->ucell || !cache->lgptr || !cache->ugptr)
        return 0;
    const char *entry_algorithm = getenv("PANGULU_PARTITION_ALGORITHM");
    if (entry_algorithm && strcmp(entry_algorithm, "window_exact_global") == 0)
    {
        pangulu_partition_greedy_stats seed_stats;
        memset(&seed_stats, 0, sizeof(seed_stats));
        if (setenv("PANGULU_PARTITION_ALGORITHM", "greedy_backward_cached", 1) != 0)
            return 0;
        int seed_ok = pangulu_partition_build_greedy_v1(n, p, max_width, cache, raw_lp, raw_li, raw_up,
                                                        raw_ui, ptr_out, block_count_out, &seed_stats);
        (void)setenv("PANGULU_PARTITION_ALGORITHM", "window_exact_global", 1);
        if (!seed_ok)
            return 0;
        if (!pangulu_partition_window_exact_global_optimize(n, p, max_width, cache, raw_lp, raw_li, raw_up,
                                                            raw_ui, ptr_out, block_count_out, &seed_stats))
        {
            free(*ptr_out);
            *ptr_out = NULL;
            *block_count_out = 0;
            return 0;
        }
        if (stats)
            *stats = seed_stats;
        return 1;
    }
    const int blocks = cache->blocks;
    const int_t *lcell = cache->lcell, *ucell = cache->ucell, *lgptr = cache->lgptr, *ugptr = cache->ugptr,
                *lgcount = cache->lgcount, *ugcount = cache->ugcount;
    const int *lgblock = cache->lgblock, *ugblock = cache->ugblock;
    double *base_cost = (double *)calloc((size_t)blocks, sizeof(double)),
           *prefix = (double *)calloc((size_t)blocks + 1, sizeof(double)),
           *lower = (double *)calloc((size_t)blocks, sizeof(double)),
           *upper = (double *)calloc((size_t)blocks, sizeof(double));
    int_t *lwork = (int_t *)calloc((size_t)blocks, sizeof(int_t)),
          *uwork = (int_t *)calloc((size_t)blocks, sizeof(int_t));
    int *lt = (int *)malloc((size_t)blocks * sizeof(int)), *ut = (int *)malloc((size_t)blocks * sizeof(int));
    int_t *ptr = (int_t *)malloc(((size_t)blocks + 1) * sizeof(int_t));
    pangulu_partition_layer_summary *base_summary =
        (pangulu_partition_layer_summary *)calloc((size_t)blocks, sizeof(*base_summary));
    pangulu_partition_layer_summary *prefix_summary =
        (pangulu_partition_layer_summary *)calloc((size_t)blocks + 1, sizeof(*prefix_summary));
    if (!base_cost || !prefix || !lower || !upper || !lwork || !uwork || !lt || !ut || !ptr ||
        !base_summary || !prefix_summary)
    {
        free(base_cost);
        free(prefix);
        free(lower);
        free(upper);
        free(lwork);
        free(uwork);
        free(lt);
        free(ut);
        free(ptr);
        free(base_summary);
        free(prefix_summary);
        return 0;
    }
    double started = pangulu_partition_greedy_clock();
    const int decision_threads = pangulu_partition_cpu_threads(blocks);
#pragma omp parallel num_threads(decision_threads)
    {
        double *tlower = (double *)calloc((size_t)blocks, sizeof(double)),
               *tupper = (double *)calloc((size_t)blocks, sizeof(double));
        int_t *tlwork = (int_t *)calloc((size_t)blocks, sizeof(int_t)),
              *tuwork = (int_t *)calloc((size_t)blocks, sizeof(int_t));
        int *tlt = (int *)malloc((size_t)blocks * sizeof(int)),
            *tut = (int *)malloc((size_t)blocks * sizeof(int));
#pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < blocks; i++)
            if (tlower && tupper && tlwork && tuwork && tlt && tut)
                base_summary[i] = pangulu_partition_greedy_summarize_layer(
                    i, 1, blocks, p, n, lgptr, lgblock, lgcount, ugptr, ugblock, ugcount, lcell, ucell,
                    tlower, tupper, tlwork, tuwork, tlt, tut);
        free(tlower);
        free(tupper);
        free(tlwork);
        free(tuwork);
        free(tlt);
        free(tut);
    }
    double base_summarized = pangulu_partition_greedy_clock();
#pragma omp parallel for num_threads(decision_threads) schedule(static)
    for (int i = 0; i < blocks; i++)
        base_cost[i] = pangulu_partition_greedy_layer_cost(&base_summary[i]);
    double base_predicted = pangulu_partition_greedy_clock();
    for (int i = 0; i < blocks; i++)
    {
        prefix[i + 1] = prefix[i] + base_cost[i];
        prefix_summary[i + 1] = prefix_summary[i];
        pangulu_partition_layer_summary_add(&prefix_summary[i + 1], &base_summary[i]);
    }
    const char *audit_path = getenv("PANGULU_PARTITION_GREEDY_AUDIT");
    FILE *audit = audit_path && *audit_path ? fopen(audit_path, "w") : NULL;
    if (audit)
    {
        fprintf(audit, "level,kernel,count,operation_count_v2,base_bytes_est\n");
        const char *names[5] = {"GETRF", "GESSM", "TSTRF", "SSSSM_dense", "SSSSM_sparse"};
        for (int i = 0; i < blocks; i++)
            for (int k = 0; k < 5; k++)
                if (base_summary[i].count[k] > 0 || k < 3)
                    fprintf(audit, "%d,%s,%.0f,%.17g,%.17g\n", i, names[k], base_summary[i].count[k],
                            base_summary[i].operations[k], base_summary[i].bytes[k]);
        fclose(audit);
    }
    double built = pangulu_partition_greedy_clock();
    int selected = 0;
    long candidates = 0, coarse_candidates = 0, coarse_survivors = 0, gate_steps = 0;
    double predicted = 0;
    int uniform_width = 0, selected_nb = 0, uniform_max_nb = PANGULU_PARTITION_UNIFORM_MAX_TRAINED_NB;
    double uniform_baseline = 0, uniform_best = 0, uniform_benefit = 0;
    double candidate_summary_seconds = 0, cheap_feature_seconds = 0, cheap_predict_seconds = 0,
           exact_predict_seconds = 0, gate_seconds = 0;
    long coarse_top1_hits = 0, coarse_top2_hits = 0, coarse_top4_hits = 0;
    double coarse_top1_regret_sum = 0, coarse_top2_regret_sum = 0, coarse_top4_regret_sum = 0,
           coarse_top1_regret_max = 0, coarse_top2_regret_max = 0, coarse_top4_regret_max = 0;
    const int gate_topk = pangulu_partition_gate_topk();
    const double gate_epsilon = pangulu_partition_gate_epsilon();
    double binary_low_ratio = pangulu_partition_binary_low_ratio(),
           binary_high_ratio = pangulu_partition_binary_high_ratio();
    if (binary_high_ratio < binary_low_ratio)
    {
        double swap = binary_low_ratio;
        binary_low_ratio = binary_high_ratio;
        binary_high_ratio = swap;
    }
    long binary_boundaries = 0, binary_direct_merge = 0, binary_direct_cut = 0, binary_refine_calls = 0,
         binary_refine_merge = 0, binary_refine_cut = 0, binary_hard_cap = 0, v4_refine_success = 0,
         v4_refine_fallback = 0;
    long interval_cache_hits = 0, interval_cache_misses = 0, interval_cell_queries = 0;
    double interval_cache_build_seconds = 0;
    int backward_optimized = 0, backward_model_id = 0, backward_model_explicit = 0;
    ptr[0] = 0;
    const char *algorithm = getenv("PANGULU_PARTITION_ALGORITHM");
    if (!algorithm || !*algorithm)
        algorithm = "greedy";
    if (strcmp(algorithm, "no_merge") == 0)
    {
        for (int b = 0; b < blocks; b++)
        {
            ptr[b + 1] = (b + 1 < blocks) ? (b + 1) * p : n;
            predicted += base_cost[b];
        }
        selected = blocks;
    }
    else if (strcmp(algorithm, "uniform_nb") == 0)
    {
        /* Select one rule-based NB for the whole matrix. Candidate widths are
         * P,2P,...,max_width*P and use the audited replay/Roofline cost. */
        const char *max_nb_env = getenv("PANGULU_PARTITION_UNIFORM_MAX_NB");
        if (max_nb_env && *max_nb_env)
        {
            int parsed = atoi(max_nb_env);
            if (parsed >= p)
                uniform_max_nb = parsed;
        }
        /* Uniform-P auditing is independent of the mixed-partition merge cap.
         * It may evaluate wider rule-based candidates (for example width=8 for
         * P=16384 on a 2048 lattice) without allowing greedy merges that wide. */
        int uniform_width_limit = uniform_max_nb / p;
        if (uniform_width_limit < 1)
            uniform_width_limit = 1;
        const char *uniform_audit_path = getenv("PANGULU_PARTITION_UNIFORM_AUDIT");
        FILE *uniform_audit =
            uniform_audit_path && *uniform_audit_path ? fopen(uniform_audit_path, "w") : NULL;
        if (uniform_audit)
            fprintf(
                uniform_audit,
                "candidate_p,width,kernel,tasks,operations,bytes,avg_rows,avg_cols,predicted_ms,block_count,task_count,launch_count,lu_nonzero_blocks,l_nonzero_blocks,u_nonzero_blocks,levels,avg_tasks_per_level,max_tasks_per_level,effective_parallelism,aggregation\n");
        uniform_baseline = prefix[blocks];
        uniform_best = uniform_baseline;
        uniform_width = 1;
        for (int width = 1; width <= uniform_width_limit; width++)
        {
            double total = 0, kernel_ms[PANGULU_PARTITION_KERNEL_COUNT] = {0, 0, 0, 0, 0};
            pangulu_partition_layer_summary aggregate;
            memset(&aggregate, 0, sizeof(aggregate));
            aggregate.ssssm_kernel = PANGULU_PARTITION_SSSSM_DENSE;
            pangulu_partition_uniform_features features;
            memset(&features, 0, sizeof(features));
            pangulu_partition_uniform_block_features(blocks, width, lcell, ucell, &features);
            for (int begin = 0; begin < blocks; begin += width)
            {
                int actual_width = blocks - begin < width ? blocks - begin : width;
                pangulu_partition_layer_summary x = pangulu_partition_greedy_summarize_layer(
                    begin, actual_width, blocks, p, n, lgptr, lgblock, lgcount, ugptr, ugblock, ugcount,
                    lcell, ucell, lower, upper, lwork, uwork, lt, ut);
                pangulu_partition_layer_summary_add(&aggregate, &x);
                double layer_tasks = 0;
                for (int k = 0; k < PANGULU_PARTITION_KERNEL_COUNT; k++)
                    layer_tasks += x.count[k];
                if (layer_tasks > features.max_tasks_per_level)
                    features.max_tasks_per_level = layer_tasks;
                for (int k = 0; k < 3; k++)
                    kernel_ms[k] += pangulu_partition_greedy_kernel_cost(
                        (enum pangulu_partition_kernel)k, x.count[k], x.operations[k], x.bytes[k],
                        x.rows_sum[k], x.cols_sum[k]);
                int sk = x.ssssm_kernel;
                kernel_ms[sk] += pangulu_partition_greedy_kernel_cost(
                    (enum pangulu_partition_kernel)sk, x.count[sk], x.operations[sk], x.bytes[sk],
                    x.rows_sum[sk], x.cols_sum[sk]);
                if (actual_width > 1)
                    candidates++;
            }
            for (int k = 0; k < PANGULU_PARTITION_KERNEL_COUNT; k++)
                features.task_count += aggregate.count[k];
            features.launch_count = features.task_count;
            features.avg_tasks_per_level = features.levels > 0 ? features.task_count / features.levels : 0;
            for (int k = 0; k < PANGULU_PARTITION_KERNEL_COUNT; k++)
                total += kernel_ms[k];
            pangulu_partition_print_uniform_summary(width * p, width, &aggregate, kernel_ms, total, &features,
                                                    uniform_audit);
            if (total < uniform_best)
            {
                uniform_best = total;
                uniform_width = width;
            }
        }
        int raw_uniform_width = uniform_width;
        double raw_uniform_best = uniform_best;
        uniform_benefit = uniform_baseline > 0 ? (uniform_baseline - uniform_best) / uniform_baseline : 0;
        printf(
            "partition uniform P raw selection: selected_P=%d width=%d raw_predicted_ms=%.6f baseline_P=%d baseline_predicted_ms=%.6f benefit=%.3f%%\n",
            raw_uniform_width * p, raw_uniform_width, raw_uniform_best, p, uniform_baseline,
            100.0 * uniform_benefit);
        if (uniform_benefit < PANGULU_PARTITION_GREEDY_MIN_BENEFIT_RATIO)
        {
            uniform_width = 1;
            uniform_best = uniform_baseline;
            uniform_benefit = 0;
        }
        printf(
            "partition uniform P threshold selection: selected_P=%d width=%d predicted_ms=%.6f threshold=%.3f%%\n",
            uniform_width * p, uniform_width, uniform_best,
            100.0 * PANGULU_PARTITION_GREEDY_MIN_BENEFIT_RATIO);
        if (uniform_audit)
            fclose(uniform_audit);
        selected_nb = uniform_width * p;
        for (int begin = 0; begin < blocks; begin += uniform_width)
        {
            int end = begin + uniform_width < blocks ? begin + uniform_width : blocks;
            ptr[++selected] = end < blocks ? end * p : n;
        }
        predicted = uniform_best;
    }
    else if (strcmp(algorithm, "branch_bound_backward") == 0)
    {
        int model_selection = 0;
        enum pangulu_partition_exact_model bnb_model =
            pangulu_partition_backward_model_from_env(&model_selection);
        pangulu_partition_mixed_workspace bnb_ws;
        memset(&bnb_ws, 0, sizeof(bnb_ws));
        pangulu_partition_interval_cache bnb_cache;
        memset(&bnb_cache, 0, sizeof(bnb_cache));
        int_t *bnb_ptr = (int_t *)malloc(((size_t)blocks + 1) * sizeof(*bnb_ptr));
        int_t *bnb_best = (int_t *)malloc(((size_t)blocks + 1) * sizeof(*bnb_best));
        double *bnb_lb = (double *)malloc(((size_t)blocks + 1) * sizeof(*bnb_lb));
        double *bnb_pair = (double *)malloc((size_t)(blocks + 1) * (blocks + 1) * sizeof(*bnb_pair));
        if (!bnb_ptr || !bnb_best || !bnb_lb || !bnb_pair ||
            !pangulu_partition_mixed_workspace_init(&bnb_ws, blocks) ||
            !pangulu_partition_interval_cache_init(&bnb_cache, blocks, p, n, lcell, ucell))
        {
            free(bnb_ptr);
            free(bnb_best);
            free(bnb_lb);
            free(bnb_pair);
            free(base_cost);
            free(prefix);
            free(lower);
            free(upper);
            free(lwork);
            free(uwork);
            free(lt);
            free(ut);
            free(ptr);
            free(base_summary);
            free(prefix_summary);
            return 0;
        }
        pangulu_partition_bnb_state bst;
        memset(&bst, 0, sizeof(bst));
        bst.n = n;
        bst.p = p;
        bst.blocks = blocks;
        bst.max_width = max_width;
        bst.model = bnb_model;
        bst.raw_lp = raw_lp;
        bst.raw_li = raw_li;
        bst.raw_up = raw_up;
        bst.raw_ui = raw_ui;
        bst.lcell = lcell;
        bst.ucell = ucell;
        const char *bnb_ub_env = getenv("PANGULU_PARTITION_BNB_UPPER_BOUND");
        bst.best_cost = bnb_ub_env && *bnb_ub_env ? strtod(bnb_ub_env, NULL) : HUGE_VAL;
        bst.ptr = bnb_ptr;
        bst.best_ptr = bnb_best;
        bst.ws = &bnb_ws;
        bst.cache = &bnb_cache;
        bst.prefix_lb = bnb_lb;
        bnb_ptr[blocks] = n;
        bnb_lb[0] = 0.0;
        for (int e = 1; e <= blocks; e++)
        {
            bnb_lb[e] = HUGE_VAL;
            int lim = e < max_width ? e : max_width;
            for (int w = 1; w <= lim; w++)
            {
                int b = e - w, first = b * p, last = e < blocks ? e * p : n;
                double z = pangulu_partition_greedy_cached_layer_cost(bnb_model, first, last, NULL, 0, blocks,
                                                                      p, n, raw_lp, raw_li, raw_up, raw_ui,
                                                                      &bnb_cache, &bnb_ws, NULL);
                if (z >= 0 && bnb_lb[b] + z < bnb_lb[e])
                    bnb_lb[e] = bnb_lb[b] + z;
            }
        }
        const size_t bnb_stride = (size_t)blocks + 1;
        for (size_t q = 0; q < bnb_stride * bnb_stride; q++)
            bnb_pair[q] = HUGE_VAL;
        for (int e = 1; e <= blocks && e <= max_width; e++)
            bnb_pair[e] = 0.0; /* state [0,e], last layer not charged */
        int_t one_suffix[2];
        for (int e = 1; e < blocks; e++)
        {
            int fmax = e + max_width < blocks ? e + max_width : blocks;
            for (int f = e + 1; f <= fmax; f++)
            {
                one_suffix[0] = (int_t)e * p;
                one_suffix[1] = f < blocks ? (int_t)f * p : n;
                double best = HUGE_VAL;
                int bmin = e - max_width > 0 ? e - max_width : 0;
                for (int b = bmin; b < e; b++)
                {
                    double prior = bnb_pair[(size_t)b * bnb_stride + e];
                    if (!isfinite(prior))
                        continue;
                    double z = pangulu_partition_greedy_cached_layer_cost(
                        bnb_model, b * p, e * p, one_suffix, 1, blocks, p, n, raw_lp, raw_li, raw_up, raw_ui,
                        &bnb_cache, &bnb_ws, NULL);
                    if (z >= 0 && prior + z < best)
                        best = prior + z;
                }
                bnb_pair[(size_t)e * bnb_stride + f] = best;
            }
        }
        double root_pair_lb = HUGE_VAL;
        int bmin = blocks - max_width > 0 ? blocks - max_width : 0;
        for (int b = bmin; b < blocks; b++)
        {
            double prior = bnb_pair[(size_t)b * bnb_stride + blocks];
            if (!isfinite(prior))
                continue;
            double z =
                pangulu_partition_greedy_cached_layer_cost(bnb_model, b * p, n, NULL, 0, blocks, p, n, raw_lp,
                                                           raw_li, raw_up, raw_ui, &bnb_cache, &bnb_ws, NULL);
            if (z >= 0 && prior + z < root_pair_lb)
                root_pair_lb = prior + z;
        }
        bst.pair_lb = bnb_pair;
        bst.root_pair_lb = root_pair_lb;
        printf(
            "partition branch-bound lower: model=%s diagonal_lower_ms=%.17g adjacent_lower_ms=%.17g upper_bound_ms=%.17g\n",
            pangulu_partition_exact_model_name(bnb_model), bnb_lb[blocks], root_pair_lb, bst.best_cost);
        fflush(stdout);
        const char *bound_only_env = getenv("PANGULU_PARTITION_BNB_BOUND_ONLY");
        int bound_only = bound_only_env && *bound_only_env && strcmp(bound_only_env, "0") != 0;
        double bnb0 = pangulu_partition_greedy_clock();
        const char *root_env = getenv("PANGULU_PARTITION_BNB_ROOT_WIDTH");
        int root_width = root_env && *root_env ? atoi(root_env) : 0;
        if (bound_only)
        {
            bst.nodes = 1;
            bst.pruned = 1;
        }
        else if (root_width > 0)
        {
            if (root_width > max_width || root_width > blocks)
            {
                pangulu_partition_interval_cache_release(&bnb_cache);
                pangulu_partition_mixed_workspace_release(&bnb_ws);
                free(bnb_ptr);
                free(bnb_best);
                free(bnb_lb);
                return 0;
            }
            int be = blocks - root_width, first = be * p;
            bnb_ptr[blocks - 1] = first;
            double rz =
                pangulu_partition_greedy_cached_layer_cost(bnb_model, first, n, NULL, 0, blocks, p, n, raw_lp,
                                                           raw_li, raw_up, raw_ui, &bnb_cache, &bnb_ws, NULL);
            if (rz >= 0)
                pangulu_partition_bnb_backward_dfs(&bst, be, blocks - 1, 1, rz);
            else
                bst.invalid++;
        }
        else
            pangulu_partition_bnb_backward_dfs(&bst, blocks, blocks, 0, 0.0);
        exact_predict_seconds += pangulu_partition_greedy_clock() - bnb0;
        if (!isfinite(bst.best_cost))
        {
            pangulu_partition_interval_cache_release(&bnb_cache);
            pangulu_partition_mixed_workspace_release(&bnb_ws);
            free(bnb_ptr);
            free(bnb_best);
            free(bnb_lb);
            free(bnb_pair);
            free(base_cost);
            free(prefix);
            free(lower);
            free(upper);
            free(lwork);
            free(uwork);
            free(lt);
            free(ut);
            free(ptr);
            free(base_summary);
            free(prefix_summary);
            return 0;
        }
        int improved = bst.best_groups > 0;
        if (improved)
        {
            selected = bst.best_groups;
            memcpy(ptr, bst.best_ptr, ((size_t)selected + 1) * sizeof(*ptr));
        }
        else
        {
            selected = blocks;
            for (int q = 0; q <= blocks; q++)
                ptr[q] = q < blocks ? (int_t)q * p : n;
        }
        predicted = bst.best_cost;
        printf(
            "partition branch-bound backward: proved=1 root_width=%d improved=%d model=%s nodes=%llu leaves=%llu pruned=%llu invalid=%llu best_bound_ms=%.17g groups=%d",
            root_width, improved, pangulu_partition_exact_model_name(bnb_model), bst.nodes, bst.leaves,
            bst.pruned, bst.invalid, bst.best_cost, bst.best_groups);
        if (improved)
        {
            printf(" ptr=");
            pangulu_partition_exhaustive_print_ptr(stdout, bst.best_ptr, bst.best_groups);
        }
        printf("\n");
        pangulu_partition_interval_cache_release(&bnb_cache);
        pangulu_partition_mixed_workspace_release(&bnb_ws);
        free(bnb_ptr);
        free(bnb_best);
        free(bnb_lb);
        free(bnb_pair);
    }
    else if (strcmp(algorithm, "beam_backward") == 0)
    {
        const int beam_width = pangulu_partition_beam_width();
        int model_selection = 0;
        enum pangulu_partition_exact_model beam_model =
            pangulu_partition_backward_model_from_env(&model_selection);
        backward_model_id = (int)beam_model;
        backward_model_explicit = model_selection > 0;
        backward_optimized = 1;
        const size_t stride = (size_t)blocks + 1;
        pangulu_partition_beam_state *cur =
            (pangulu_partition_beam_state *)calloc((size_t)beam_width, sizeof(*cur));
        pangulu_partition_beam_state *next =
            (pangulu_partition_beam_state *)calloc((size_t)beam_width * 2, sizeof(*next));
        int_t *cur_mem = (int_t *)malloc((size_t)beam_width * stride * sizeof(*cur_mem));
        int_t *next_mem = (int_t *)malloc((size_t)beam_width * 2 * stride * sizeof(*next_mem));
        pangulu_partition_mixed_workspace bws[2];
        memset(bws, 0, sizeof(bws));
        pangulu_partition_interval_cache bic;
        memset(&bic, 0, sizeof(bic));
        int ok = cur && next && cur_mem && next_mem &&
                 pangulu_partition_mixed_workspace_init(&bws[0], blocks) &&
                 pangulu_partition_mixed_workspace_init(&bws[1], blocks) &&
                 pangulu_partition_interval_cache_init(&bic, blocks, p, n, lcell, ucell);
        for (int q = 0; q < beam_width; q++)
            cur[q].ptr = cur_mem + (size_t)q * stride;
        for (int q = 0; q < beam_width * 2; q++)
            next[q].ptr = next_mem + (size_t)q * stride;
        const int two_stage = blocks > 128;
        int cur_count = 0;
        double bt0 = pangulu_partition_greedy_clock();
        if (ok)
        {
            const int last_begin = (blocks - 1) * p;
            cur[0].groups = 1;
            cur[0].ptr[0] = last_begin;
            cur[0].ptr[1] = n;
            cur[0].first_layer_cost = two_stage ? base_cost[blocks - 1]
                                                : pangulu_partition_greedy_cached_layer_cost(
                                                      beam_model, last_begin, n, 0, 0, blocks, p, n, raw_lp,
                                                      raw_li, raw_up, raw_ui, &bic, &bws[0], NULL);
            cur[0].total_cost = cur[0].first_layer_cost;
            ok = cur[0].first_layer_cost >= 0;
            cur_count = ok ? 1 : 0;
        }
        for (int i = blocks - 2; ok && i >= 0; i--)
        {
            int next_count = 0;
            const int first = i * p, last = (i + 1) * p;
            for (int s = 0; s < cur_count; s++)
            {
                pangulu_partition_beam_state *old = &cur[s];
                const int first_suffix_end = (int)old->ptr[1];
                const int can_merge = (first_suffix_end - first + p - 1) / p <= max_width;
                double keep = -1, merge = -1;
                int eval_ok = 1;
                if (two_stage)
                {
                    keep = base_cost[i];
                    if (can_merge)
                    {
                        int w = (first_suffix_end - first + p - 1) / p;
                        pangulu_partition_layer_summary sx =
                            pangulu_partition_layer_summary_interval(prefix_summary, i, i + w);
                        merge = pangulu_partition_greedy_layer_cost(&sx);
                    }
                }
                else if (can_merge)
                    eval_ok = pangulu_partition_greedy_joint_cached_cost(
                        beam_model, first, last, first_suffix_end, old->ptr, old->groups, blocks, p, n,
                        raw_lp, raw_li, raw_up, raw_ui, &bic, &bws[0], &bws[1], NULL, NULL, &keep, &merge);
                else
                {
                    keep = pangulu_partition_greedy_cached_layer_cost(
                        beam_model, first, last, old->ptr, old->groups, blocks, p, n, raw_lp, raw_li, raw_up,
                        raw_ui, &bic, &bws[0], NULL);
                    eval_ok = keep >= 0;
                }
                if (!eval_ok || keep < 0 || (can_merge && merge < 0))
                {
                    ok = 0;
                    break;
                }
                pangulu_partition_beam_state *x = &next[next_count++];
                x->groups = old->groups + 1;
                x->ptr[0] = first;
                memcpy(x->ptr + 1, old->ptr, ((size_t)old->groups + 1) * sizeof(*x->ptr));
                x->first_layer_cost = keep;
                x->total_cost = old->total_cost + keep;
                if (can_merge)
                {
                    x = &next[next_count++];
                    x->groups = old->groups;
                    x->ptr[0] = first;
                    memcpy(x->ptr + 1, old->ptr + 1, (size_t)old->groups * sizeof(*x->ptr));
                    x->first_layer_cost = merge;
                    x->total_cost = old->total_cost - old->first_layer_cost + merge;
                }
            }
            if (!ok)
                break;
            candidates += next_count;
            coarse_candidates += next_count;
            pangulu_partition_beam_sort(next, next_count);
            cur_count = 0;
            for (int q = 0; q < next_count && cur_count < beam_width; q++)
            {
                int duplicate = 0;
                for (int z = 0; z < cur_count; z++)
                    if (pangulu_partition_beam_same_ptr(&next[q], &cur[z]))
                    {
                        duplicate = 1;
                        break;
                    }
                if (duplicate)
                    continue;
                int_t *dst = cur[cur_count].ptr;
                cur[cur_count] = next[q];
                cur[cur_count].ptr = dst;
                memcpy(dst, next[q].ptr, ((size_t)next[q].groups + 1) * sizeof(*dst));
                cur_count++;
            }
        }
        if (two_stage && ok)
        {
            for (int s = 0; s < cur_count; s++)
            {
                double full = 0, first_cost = 0;
                for (int g = cur[s].groups - 1; g >= 0; g--)
                {
                    double z = pangulu_partition_greedy_cached_layer_cost(
                        beam_model, (int)cur[s].ptr[g], (int)cur[s].ptr[g + 1], cur[s].ptr + g + 1,
                        cur[s].groups - g - 1, blocks, p, n, raw_lp, raw_li, raw_up, raw_ui, &bic, &bws[0],
                        NULL);
                    if (z < 0)
                    {
                        ok = 0;
                        break;
                    }
                    full += z;
                    if (g == 0)
                        first_cost = z;
                }
                if (!ok)
                    break;
                cur[s].total_cost = full;
                cur[s].first_layer_cost = first_cost;
            }
            if (ok)
                pangulu_partition_beam_sort(cur, cur_count);
        }
        exact_predict_seconds += pangulu_partition_greedy_clock() - bt0;
        const char *beam_audit_path = getenv("PANGULU_PARTITION_BEAM_AUDIT");
        FILE *beam_audit = beam_audit_path && *beam_audit_path ? fopen(beam_audit_path, "w") : NULL;
        if (beam_audit)
        {
            fprintf(beam_audit, "rank,groups,predicted_ms,ptr\n");
            for (int q = 0; q < cur_count; q++)
            {
                fprintf(beam_audit, "%d,%d,%.17g,", q + 1, cur[q].groups, cur[q].total_cost);
                pangulu_partition_exhaustive_print_ptr(beam_audit, cur[q].ptr, cur[q].groups);
                fprintf(beam_audit, "\n");
            }
            fclose(beam_audit);
        }
        if (ok && cur_count > 0)
        {
            selected = cur[0].groups;
            predicted = cur[0].total_cost;
            memcpy(ptr, cur[0].ptr, ((size_t)selected + 1) * sizeof(*ptr));
            coarse_survivors = cur_count;
        }
        interval_cache_hits = bic.hits;
        interval_cache_misses = bic.misses;
        interval_cell_queries = bic.cell_queries;
        interval_cache_build_seconds = bic.build_seconds;
        pangulu_partition_interval_cache_release(&bic);
        pangulu_partition_mixed_workspace_release(&bws[0]);
        pangulu_partition_mixed_workspace_release(&bws[1]);
        free(cur);
        free(next);
        free(cur_mem);
        free(next_mem);
        if (!ok || selected <= 0)
        {
            free(base_cost);
            free(prefix);
            free(lower);
            free(upper);
            free(lwork);
            free(uwork);
            free(lt);
            free(ut);
            free(ptr);
            free(base_summary);
            free(prefix_summary);
            return 0;
        }
        printf(
            "partition beam backward: width=%d finalists=%d model=%s two_stage=%d predicted_ms=%.6f groups=%d\n",
            beam_width, cur_count, pangulu_partition_exact_model_name(beam_model), two_stage, predicted,
            selected);
    }
    else if (strcmp(algorithm, "exhaustive_mixed_oracle") == 0)
    {
        int_t *cur_ptr = (int_t *)malloc(((size_t)blocks + 1) * sizeof(*cur_ptr));
        int_t *best_ptr = (int_t *)malloc(((size_t)blocks + 1) * sizeof(*best_ptr));
        pangulu_partition_mixed_workspace ws;
        memset(&ws, 0, sizeof(ws));
        pangulu_partition_interval_cache exhaustive_cache;
        memset(&exhaustive_cache, 0, sizeof(exhaustive_cache));
        int ws_ok = pangulu_partition_mixed_workspace_init(&ws, blocks);
        int exhaustive_cache_ok =
            pangulu_partition_interval_cache_init(&exhaustive_cache, blocks, p, n, lcell, ucell);
        const char *exhaustive_audit_path = getenv("PANGULU_PARTITION_EXHAUSTIVE_AUDIT");
        FILE *exhaustive_audit =
            exhaustive_audit_path && *exhaustive_audit_path ? fopen(exhaustive_audit_path, "w") : NULL;
        if (exhaustive_audit)
            fprintf(exhaustive_audit, "scheme_id,groups,predicted_ms,ptr\n");
        if (!cur_ptr || !best_ptr || !ws_ok || !exhaustive_cache_ok)
        {
            if (exhaustive_audit)
                fclose(exhaustive_audit);
            pangulu_partition_interval_cache_release(&exhaustive_cache);
            pangulu_partition_mixed_workspace_release(&ws);
            free(cur_ptr);
            free(best_ptr);
            free(base_cost);
            free(prefix);
            free(lower);
            free(upper);
            free(lwork);
            free(uwork);
            free(lt);
            free(ut);
            free(ptr);
            free(base_summary);
            free(prefix_summary);
            return 0;
        }
        int exhaustive_model_selection = 0;
        enum pangulu_partition_exact_model exhaustive_model =
            pangulu_partition_backward_model_from_env(&exhaustive_model_selection);
        backward_model_id = (int)exhaustive_model;
        backward_model_explicit = exhaustive_model_selection > 0;
        backward_optimized = 1;
        pangulu_partition_exhaustive_state st;
        memset(&st, 0, sizeof(st));
        st.model = exhaustive_model;
        st.n = n;
        st.p = p;
        st.blocks = blocks;
        st.max_width = max_width;
        st.raw_lp = raw_lp;
        st.raw_li = raw_li;
        st.raw_up = raw_up;
        st.raw_ui = raw_ui;
        st.lcell = lcell;
        st.ucell = ucell;
        st.max_schemes = pangulu_partition_exhaustive_max_schemes();
        st.best_cost = HUGE_VAL;
        st.best_groups = 0;
        st.cur_ptr = cur_ptr;
        st.best_ptr = best_ptr;
        st.ws = &ws;
        st.cache = &exhaustive_cache;
        st.audit = exhaustive_audit;
        cur_ptr[0] = 0;
        double ex0 = pangulu_partition_greedy_clock();
        pangulu_partition_exhaustive_dfs(&st, 0, 0);
        exact_predict_seconds += pangulu_partition_greedy_clock() - ex0;
        if (exhaustive_audit)
            fclose(exhaustive_audit);
        interval_cache_hits = exhaustive_cache.hits;
        interval_cache_misses = exhaustive_cache.misses;
        interval_cell_queries = exhaustive_cache.cell_queries;
        interval_cache_build_seconds = exhaustive_cache.build_seconds;
        pangulu_partition_interval_cache_release(&exhaustive_cache);
        pangulu_partition_mixed_workspace_release(&ws);
        if (st.best_groups <= 0 || !isfinite(st.best_cost))
        {
            free(cur_ptr);
            free(best_ptr);
            free(base_cost);
            free(prefix);
            free(lower);
            free(upper);
            free(lwork);
            free(uwork);
            free(lt);
            free(ut);
            free(ptr);
            free(base_summary);
            free(prefix_summary);
            return 0;
        }
        memcpy(ptr, best_ptr, ((size_t)st.best_groups + 1) * sizeof(*ptr));
        selected = st.best_groups;
        predicted = st.best_cost;
        candidates = st.schemes;
        coarse_candidates = st.schemes;
        coarse_survivors = st.schemes - st.invalid_schemes;
        gate_steps = blocks;
        v4_refine_success = st.schemes - st.invalid_schemes;
        v4_refine_fallback = st.invalid_schemes;
        if (st.stopped)
            printf(
                "partition exhaustive mixed oracle: stopped=1 schemes=%ld max_schemes=%ld best_ms=%.6f best_groups=%d model=%s\n",
                st.schemes, st.max_schemes, st.best_cost, st.best_groups,
                pangulu_partition_exact_model_name(exhaustive_model));
        else
            printf(
                "partition exhaustive mixed oracle: stopped=0 schemes=%ld invalid=%ld best_ms=%.6f best_groups=%d model=%s\n",
                st.schemes, st.invalid_schemes, st.best_cost, st.best_groups,
                pangulu_partition_exact_model_name(exhaustive_model));
        free(cur_ptr);
        free(best_ptr);
    }
    else if (strcmp(algorithm, "dp") == 0)
    {
        double *dp = (double *)malloc(((size_t)blocks + 1) * sizeof(double));
        int *choice = (int *)malloc(((size_t)blocks + 1) * sizeof(int));
        int *reverse_width = (int *)malloc((size_t)blocks * sizeof(int));
        if (!dp || !choice || !reverse_width)
        {
            free(dp);
            free(choice);
            free(reverse_width);
            free(base_cost);
            free(prefix);
            free(lower);
            free(upper);
            free(lwork);
            free(uwork);
            free(lt);
            free(ut);
            free(ptr);
            free(prefix_summary);
            return 0;
        }
        dp[0] = 0;
        choice[0] = 0;
        for (int end = 1; end <= blocks; end++)
        {
            dp[end] = HUGE_VAL;
            choice[end] = 1;
            int limit = end < max_width ? end : max_width;
            for (int width = 1; width <= limit; width++)
            {
                int begin = end - width;
                double cost;
                if (width == 1)
                    cost = base_cost[begin];
                else
                {
                    pangulu_partition_layer_summary x = pangulu_partition_greedy_summarize_layer(
                        begin, width, blocks, p, n, lgptr, lgblock, lgcount, ugptr, ugblock, ugcount, lcell,
                        ucell, lower, upper, lwork, uwork, lt, ut);
                    cost = pangulu_partition_greedy_layer_cost(&x);
                    candidates++;
                }
                if (dp[begin] + cost < dp[end])
                {
                    dp[end] = dp[begin] + cost;
                    choice[end] = width;
                }
            }
        }
        int count = 0, end = blocks;
        while (end > 0)
        {
            int width = choice[end];
            reverse_width[count++] = width;
            end -= width;
        }
        int pos = 0;
        for (int q = count - 1; q >= 0; q--)
        {
            pos += reverse_width[q];
            ptr[++selected] = pos < blocks ? pos * p : n;
        }
        predicted = dp[blocks];
        free(dp);
        free(choice);
        free(reverse_width);
    }
    else if (strcmp(algorithm, "greedy_forward_exact") == 0)
    {
        /* Exact left-to-right adjacent expansion.  Base-layer costs and every
         * fused candidate use the same H100-v4.1 task-level evaluator; there is no
         * aggregate-light gate.  The unresolved trailing region remains on the
         * base-P lattice, which is the intentional forward counterpart to the
         * backward mixed-suffix experiment. */
        double *exact_base = (double *)malloc((size_t)blocks * sizeof(*exact_base));
        const char *forward_audit_path = getenv("PANGULU_PARTITION_FORWARD_EXACT_AUDIT");
        FILE *forward_audit =
            forward_audit_path && *forward_audit_path ? fopen(forward_audit_path, "w") : NULL;
        if (forward_audit)
            fprintf(
                forward_audit,
                "begin,current_width,merged_width,current_layer_ms,next_base_layer_ms,split_affected_ms,merged_layer_ms,benefit_ratio,action,forced_action\n");
        if (!exact_base)
        {
            if (forward_audit)
                fclose(forward_audit);
            free(base_cost);
            free(prefix);
            free(lower);
            free(upper);
            free(lwork);
            free(uwork);
            free(lt);
            free(ut);
            free(ptr);
            free(base_summary);
            free(prefix_summary);
            return 0;
        }
        int ok = 1;
#pragma omp parallel for num_threads(decision_threads) schedule(dynamic, 1)
        for (int i = 0; i < blocks; i++)
        {
            double z = pangulu_partition_greedy_exact_v4_1_layer_cost(i, 1, blocks, p, n, raw_lp, raw_li,
                                                                      raw_up, raw_ui, lcell, ucell);
            exact_base[i] = z;
        }
        for (int i = 0; i < blocks; i++)
            if (exact_base[i] < 0)
            {
                ok = 0;
                break;
            }
        /* Parallel exact-base wall time is charged as exact prediction work. */
        exact_predict_seconds += pangulu_partition_greedy_clock() - built;
        for (int begin = 0; ok && begin < blocks;)
        {
            int width = 1;
            double current_cost = exact_base[begin];
            int finished = 0;
            while (!finished && begin + width < blocks && width < max_width)
            {
                const int merged_width = width + 1, next = begin + width;
                const double split_affected = current_cost + exact_base[next];
                double t0 = pangulu_partition_greedy_clock();
                double merged = pangulu_partition_greedy_exact_v4_1_layer_cost(
                    begin, merged_width, blocks, p, n, raw_lp, raw_li, raw_up, raw_ui, lcell, ucell);
                exact_predict_seconds += pangulu_partition_greedy_clock() - t0;
                if (merged < 0)
                {
                    ok = 0;
                    break;
                }
                const double ratio =
                    split_affected > 0 ? (split_affected - merged) / split_affected : -HUGE_VAL;
                int forced_action = pangulu_partition_greedy_forced_action(begin);
                int do_merge = ratio >= PANGULU_PARTITION_GREEDY_MIN_BENEFIT_RATIO;
                if (forced_action == 1)
                    do_merge = 1;
                else if (forced_action == 0)
                    do_merge = 0;
                candidates++;
                binary_boundaries++;
                binary_refine_calls++;
                v4_refine_success++;
                if (do_merge)
                {
                    width = merged_width;
                    current_cost = merged;
                    binary_refine_merge++;
                }
                else
                {
                    finished = 1;
                    binary_refine_cut++;
                }
                if (forward_audit)
                    fprintf(forward_audit, "%d,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%s,%s\n", begin,
                            merged_width - 1, merged_width,
                            do_merge ? split_affected - exact_base[next] : current_cost, exact_base[next],
                            split_affected, merged, ratio, do_merge ? "merge" : "keep",
                            forced_action == 1 ? "merge" : (forced_action == 0 ? "keep" : ""));
            }
            if (!ok)
                break;
            if (width >= max_width && begin + width < blocks)
                binary_hard_cap++;
            begin += width;
            ptr[++selected] = begin < blocks ? begin * p : n;
            predicted += current_cost;
        }
        if (forward_audit)
            fclose(forward_audit);
        free(exact_base);
        if (!ok)
        {
            free(base_cost);
            free(prefix);
            free(lower);
            free(upper);
            free(lwork);
            free(uwork);
            free(lt);
            free(ut);
            free(ptr);
            free(base_summary);
            free(prefix_summary);
            return 0;
        }
        coarse_survivors = binary_refine_calls;
    }
    else if (strcmp(algorithm, "greedy_backward") == 0 || strcmp(algorithm, "greedy_backward_cached") == 0)
    {
        /* Right-to-left adjacent expansion.  bcost[] and suffix_total retain exact
         * costs for finalized suffix layers.  The cached variant additionally
         * keeps invariant suffix/suffix interval summaries across boundaries. */
        int model_selection = 0;
        enum pangulu_partition_exact_model backward_model =
            pangulu_partition_backward_model_from_env(&model_selection);
        backward_model_id = (int)backward_model;
        backward_model_explicit = model_selection > 0;
        if (model_selection < 0)
            fprintf(stderr,
                    "partition backward model: invalid PANGULU_PARTITION_BACKWARD_MODEL='%s'; using v4_1\n",
                    getenv("PANGULU_PARTITION_BACKWARD_MODEL"));
        int_t *bptr_store = (int_t *)malloc(((size_t)blocks + 1) * sizeof(*bptr_store));
        double *bcost_store = (double *)malloc((size_t)blocks * sizeof(*bcost_store));
        const char *backward_audit_path = getenv("PANGULU_PARTITION_BACKWARD_AUDIT");
        FILE *backward_audit =
            backward_audit_path && *backward_audit_path ? fopen(backward_audit_path, "w") : NULL;
        if (backward_audit)
            fprintf(
                backward_audit,
                "base_block,first,last,first_suffix_end,keep_layer_ms,first_suffix_layer_ms,split_affected_ms,merged_layer_ms,benefit_ratio,merged_width,action,forced_action,suffix_total_ms\n");
        if (!bptr_store || !bcost_store)
        {
            if (backward_audit)
                fclose(backward_audit);
            free(bptr_store);
            free(bcost_store);
            free(base_cost);
            free(prefix);
            free(lower);
            free(upper);
            free(lwork);
            free(uwork);
            free(lt);
            free(ut);
            free(ptr);
            free(base_summary);
            free(prefix_summary);
            return 0;
        }
        pangulu_partition_mixed_workspace mixed_ws[3];
        memset(mixed_ws, 0, sizeof(mixed_ws));
        int ws_ok = pangulu_partition_mixed_workspace_init(&mixed_ws[0], blocks);
        if (ws_ok)
            ws_ok = pangulu_partition_mixed_workspace_init(&mixed_ws[1], blocks);
        if (ws_ok)
            ws_ok = pangulu_partition_mixed_workspace_init(&mixed_ws[2], blocks);
        if (!ws_ok)
        {
            for (int q = 0; q < 3; q++)
                pangulu_partition_mixed_workspace_release(&mixed_ws[q]);
            free(bptr_store);
            free(bcost_store);
            free(base_cost);
            free(prefix);
            free(lower);
            free(upper);
            free(lwork);
            free(uwork);
            free(lt);
            free(ut);
            free(ptr);
            free(base_summary);
            free(prefix_summary);
            if (backward_audit)
                fclose(backward_audit);
            return 0;
        }
        const char *optimized_env = getenv("PANGULU_PARTITION_BACKWARD_OPTIMIZED");
        int optimized_requested = strcmp(algorithm, "greedy_backward_cached") == 0 ||
                                  (optimized_env && *optimized_env && strcmp(optimized_env, "0") != 0);
        const char *shadow_env = getenv("PANGULU_PARTITION_INTERVAL_CACHE_SHADOW");
        int cache_shadow = shadow_env && *shadow_env && strcmp(shadow_env, "0") != 0;
        /* Retain the historical switch as an alias for the stronger cache shadow. */
        const char *joint_shadow_env = getenv("PANGULU_PARTITION_JOINT_SHADOW");
        if (joint_shadow_env && *joint_shadow_env && strcmp(joint_shadow_env, "0") != 0)
            cache_shadow = 1;
        pangulu_partition_interval_cache interval_cache;
        memset(&interval_cache, 0, sizeof(interval_cache));
        int cache_ok =
            (optimized_requested || cache_shadow)
                ? pangulu_partition_interval_cache_init(&interval_cache, blocks, p, n, lcell, ucell)
                : 0;
        int optimized = optimized_requested && cache_ok;
        backward_optimized = optimized;
        int state_reuse = optimized && pangulu_partition_symmetry_reuse_enabled() &&
                          pangulu_partition_suffix_state_reuse_enabled();
        pangulu_partition_mixed_workspace *keep_ws = &mixed_ws[0];
        pangulu_partition_mixed_workspace *merge_ws = &mixed_ws[1];
        pangulu_partition_mixed_workspace *state_ws = &mixed_ws[2];
        if (optimized_requested && !cache_ok)
            fprintf(stderr, "partition backward cache: initialization failed; using reference evaluator\n");
        int groups = 1, ok = 1, head = blocks - 1, last_begin = (blocks - 1) * p;
        int_t *bptr = bptr_store + head;
        double *bcost = bcost_store + head;
        bptr[0] = last_begin;
        bptr[1] = n;
        double t0 = pangulu_partition_greedy_clock();
        bcost[0] = optimized ? pangulu_partition_greedy_cached_layer_cost(
                                   backward_model, last_begin, n, 0, 0, blocks, p, n, raw_lp, raw_li, raw_up,
                                   raw_ui, &interval_cache, state_reuse ? state_ws : keep_ws, NULL)
                             : pangulu_partition_greedy_exact_mixed_layer_cost_model(
                                   backward_model, last_begin, n, 0, 0, blocks, p, n, raw_lp, raw_li, raw_up,
                                   raw_ui, lcell, ucell, keep_ws, NULL);
        exact_predict_seconds += pangulu_partition_greedy_clock() - t0;
        if (bcost[0] < 0)
            ok = 0;
        double suffix_total = ok ? bcost[0] : 0;
        long shadow_checks = 0, shadow_cost_mismatches = 0, shadow_feature_mismatches = 0,
             shadow_action_mismatches = 0, shadow_ptr_mismatches = 0;
        double shadow_seconds = 0;
        int_t *shadow_ptr = cache_shadow ? (int_t *)malloc(((size_t)blocks + 1) * sizeof(*shadow_ptr)) : NULL;
        int shadow_groups = 1;
        if (cache_shadow && !shadow_ptr)
        {
            pangulu_partition_interval_cache_release(&interval_cache);
            for (int q = 0; q < 3; q++)
                pangulu_partition_mixed_workspace_release(&mixed_ws[q]);
            free(bptr_store);
            free(bcost_store);
            free(base_cost);
            free(prefix);
            free(lower);
            free(upper);
            free(lwork);
            free(uwork);
            free(lt);
            free(ut);
            free(ptr);
            free(base_summary);
            free(prefix_summary);
            if (backward_audit)
                fclose(backward_audit);
            return 0;
        }
        if (cache_shadow)
        {
            shadow_ptr[0] = last_begin;
            shadow_ptr[1] = n;
        }
        for (int i = blocks - 2; ok && i >= 0; i--)
        {
            const int first = i * p, last = (i + 1) * p, first_suffix_end = (int)bptr[1];
            const int merged_width = (first_suffix_end - first + p - 1) / p,
                      can_merge = merged_width <= max_width;
            double ref_keep = -1, ref_merge = -1, opt_keep = -1, opt_merge = -1;
            pangulu_partition_feature_trace ref_keep_trace, ref_merge_trace, opt_keep_trace, opt_merge_trace;
            if (cache_shadow)
            {
                memset(&ref_keep_trace, 0, sizeof(ref_keep_trace));
                memset(&ref_merge_trace, 0, sizeof(ref_merge_trace));
                memset(&opt_keep_trace, 0, sizeof(opt_keep_trace));
                memset(&opt_merge_trace, 0, sizeof(opt_merge_trace));
            }
            t0 = pangulu_partition_greedy_clock();
            if (!optimized || cache_shadow)
            {
                if (can_merge)
                {
#pragma omp parallel sections num_threads(2)
                    {
#pragma omp section
                        ref_keep = pangulu_partition_greedy_exact_mixed_layer_cost_model(
                            backward_model, first, last, bptr, groups, blocks, p, n, raw_lp, raw_li, raw_up,
                            raw_ui, lcell, ucell, keep_ws, cache_shadow ? &ref_keep_trace : NULL);
#pragma omp section
                        ref_merge = pangulu_partition_greedy_exact_mixed_layer_cost_model(
                            backward_model, first, first_suffix_end, bptr + 1, groups - 1, blocks, p, n,
                            raw_lp, raw_li, raw_up, raw_ui, lcell, ucell, merge_ws,
                            cache_shadow ? &ref_merge_trace : NULL);
                    }
                }
                else
                    ref_keep = pangulu_partition_greedy_exact_mixed_layer_cost_model(
                        backward_model, first, last, bptr, groups, blocks, p, n, raw_lp, raw_li, raw_up,
                        raw_ui, lcell, ucell, keep_ws, cache_shadow ? &ref_keep_trace : NULL);
            }
            if ((optimized || cache_shadow) && cache_ok)
            {
                int opt_ok;
                if (can_merge && state_reuse)
                    opt_ok = pangulu_partition_greedy_joint_state_cost(
                        backward_model, first, last, bptr, groups, blocks, p, n, raw_lp, raw_li, raw_up,
                        raw_ui, &interval_cache, state_ws, keep_ws, merge_ws,
                        cache_shadow ? &opt_keep_trace : NULL, cache_shadow ? &opt_merge_trace : NULL,
                        &opt_keep, &opt_merge);
                else if (can_merge)
                    opt_ok = pangulu_partition_greedy_joint_cached_cost(
                        backward_model, first, last, first_suffix_end, bptr, groups, blocks, p, n, raw_lp,
                        raw_li, raw_up, raw_ui, &interval_cache, keep_ws, merge_ws,
                        cache_shadow ? &opt_keep_trace : NULL, cache_shadow ? &opt_merge_trace : NULL,
                        &opt_keep, &opt_merge);
                else
                {
                    opt_keep = pangulu_partition_greedy_cached_layer_cost(
                        backward_model, first, last, bptr, groups, blocks, p, n, raw_lp, raw_li, raw_up,
                        raw_ui, &interval_cache, keep_ws, cache_shadow ? &opt_keep_trace : NULL);
                    opt_ok = opt_keep >= 0;
                }
                if (!opt_ok && optimized)
                {
                    optimized = 0;
                    state_reuse = 0;
                    backward_optimized = 0;
                    fprintf(
                        stderr,
                        "partition backward cache: evaluator failed at base block %d; reverting to reference\n",
                        i);
                    if (ref_keep < 0)
                    {
                        ref_keep = pangulu_partition_greedy_exact_mixed_layer_cost_model(
                            backward_model, first, last, bptr, groups, blocks, p, n, raw_lp, raw_li, raw_up,
                            raw_ui, lcell, ucell, keep_ws, NULL);
                        if (can_merge)
                            ref_merge = pangulu_partition_greedy_exact_mixed_layer_cost_model(
                                backward_model, first, first_suffix_end, bptr + 1, groups - 1, blocks, p, n,
                                raw_lp, raw_li, raw_up, raw_ui, lcell, ucell, merge_ws, NULL);
                    }
                }
            }
            exact_predict_seconds += pangulu_partition_greedy_clock() - t0;
            if (cache_shadow)
            {
                double ss0 = pangulu_partition_greedy_clock();
                shadow_checks++;
                int cost_same = cache_ok && ref_keep >= 0 && opt_keep >= 0 &&
                                fabs(opt_keep - ref_keep) <= 1e-12 * (1 + fabs(ref_keep));
                int feature_same =
                    cache_ok && pangulu_partition_trace_equal(&ref_keep_trace, &opt_keep_trace);
                if (can_merge)
                {
                    cost_same = cost_same && ref_merge >= 0 && opt_merge >= 0 &&
                                fabs(opt_merge - ref_merge) <= 1e-12 * (1 + fabs(ref_merge));
                    feature_same =
                        feature_same && pangulu_partition_trace_equal(&ref_merge_trace, &opt_merge_trace);
                }
                const double ref_split = ref_keep + bcost[0], opt_split = opt_keep + bcost[0];
                const double ref_ratio =
                    can_merge && ref_split > 0 ? (ref_split - ref_merge) / ref_split : -HUGE_VAL;
                const double opt_ratio =
                    can_merge && opt_split > 0 ? (opt_split - opt_merge) / opt_split : -HUGE_VAL;
                int forced = pangulu_partition_greedy_forced_action(i);
                int ref_action = can_merge && ref_ratio >= PANGULU_PARTITION_GREEDY_MIN_BENEFIT_RATIO,
                    opt_action = can_merge && opt_ratio >= PANGULU_PARTITION_GREEDY_MIN_BENEFIT_RATIO;
                if (forced == 1 && can_merge)
                    ref_action = opt_action = 1;
                else if (forced == 0)
                    ref_action = opt_action = 0;
                if (!cost_same)
                    shadow_cost_mismatches++;
                if (!feature_same)
                    shadow_feature_mismatches++;
                if (!cache_ok || ref_action != opt_action)
                    shadow_action_mismatches++;
                int alt_action = optimized ? ref_action : opt_action;
                if (alt_action)
                    shadow_ptr[0] = first;
                else
                {
                    memmove(shadow_ptr + 1, shadow_ptr, ((size_t)shadow_groups + 1) * sizeof(*shadow_ptr));
                    shadow_ptr[0] = first;
                    shadow_groups++;
                }
                shadow_seconds += pangulu_partition_greedy_clock() - ss0;
            }
            double keep_layer = optimized ? opt_keep : ref_keep,
                   merged_layer = optimized ? opt_merge : ref_merge;
            if (keep_layer < 0 || (can_merge && merged_layer < 0))
            {
                ok = 0;
                break;
            }
            const double first_suffix_cost = bcost[0], split_affected = keep_layer + first_suffix_cost;
            const double ratio = can_merge && split_affected > 0
                                     ? (split_affected - merged_layer) / split_affected
                                     : -HUGE_VAL;
            int forced_action = pangulu_partition_greedy_forced_action(i);
            int do_merge = can_merge && ratio >= PANGULU_PARTITION_GREEDY_MIN_BENEFIT_RATIO;
            if (forced_action == 1 && can_merge)
                do_merge = 1;
            else if (forced_action == 0)
                do_merge = 0;
            candidates++;
            binary_boundaries++;
            binary_refine_calls++;
            v4_refine_success++;
            if (do_merge)
            {
                const double suffix_after_first = suffix_total - first_suffix_cost;
                bptr[0] = first;
                bcost[0] = merged_layer;
                suffix_total = merged_layer + suffix_after_first;
                binary_refine_merge++;
            }
            else
            {
                head--;
                bptr = bptr_store + head;
                bcost = bcost_store + head;
                bptr[0] = first;
                bcost[0] = keep_layer;
                groups++;
                suffix_total += keep_layer;
                binary_refine_cut++;
                if (!can_merge)
                    binary_hard_cap++;
            }
            if (optimized && state_reuse)
            {
                pangulu_partition_mixed_workspace *old_state = state_ws;
                if (do_merge)
                {
                    state_ws = merge_ws;
                    merge_ws = old_state;
                }
                else
                {
                    state_ws = keep_ws;
                    keep_ws = old_state;
                }
            }
            if (backward_audit)
                fprintf(backward_audit, "%d,%d,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%d,%s,%s,%.17g\n", i,
                        first, last, first_suffix_end, keep_layer, first_suffix_cost, split_affected,
                        merged_layer, ratio, merged_width, do_merge ? "merge" : "keep",
                        forced_action == 1 ? "merge" : (forced_action == 0 ? "keep" : ""), suffix_total);
        }
        if (cache_shadow)
        {
            if (shadow_groups != groups)
                shadow_ptr_mismatches++;
            else
                for (int q = 0; q <= groups; q++)
                    if (shadow_ptr[q] != bptr[q])
                        shadow_ptr_mismatches++;
        }
        if (cache_shadow)
            printf(
                "partition backward interval shadow: checks=%ld cost_mismatches=%ld feature_mismatches=%ld action_mismatches=%ld ptr_mismatches=%ld elapsed=%.3f ms\n",
                shadow_checks, shadow_cost_mismatches, shadow_feature_mismatches, shadow_action_mismatches,
                shadow_ptr_mismatches, shadow_seconds * 1000.0);
        interval_cache_hits = interval_cache.hits;
        interval_cache_misses = interval_cache.misses;
        interval_cell_queries = interval_cache.cell_queries;
        interval_cache_build_seconds = interval_cache.build_seconds;
        free(shadow_ptr);
        if (backward_audit)
            fclose(backward_audit);
        if (ok)
        {
            memcpy(ptr, bptr, ((size_t)groups + 1) * sizeof(*ptr));
            selected = groups;
            predicted = suffix_total;
            coarse_survivors = binary_refine_calls;
        }
        pangulu_partition_interval_cache_release(&interval_cache);
        for (int q = 0; q < 3; q++)
            pangulu_partition_mixed_workspace_release(&mixed_ws[q]);
        free(bptr_store);
        free(bcost_store);
        if (!ok)
        {
            free(base_cost);
            free(prefix);
            free(lower);
            free(upper);
            free(lwork);
            free(uwork);
            free(lt);
            free(ut);
            free(ptr);
            free(base_summary);
            free(prefix_summary);
            return 0;
        }
    }
    else if (strcmp(algorithm, "greedy_gated") == 0)
    {
        double *coarse_ratio = (double *)malloc(((size_t)max_width + 1) * sizeof(double));
        unsigned char *survivor = (unsigned char *)malloc(((size_t)max_width + 1) * sizeof(unsigned char));
        if (!coarse_ratio || !survivor)
        {
            free(coarse_ratio);
            free(survivor);
            free(base_cost);
            free(prefix);
            free(lower);
            free(upper);
            free(lwork);
            free(uwork);
            free(lt);
            free(ut);
            free(ptr);
            free(base_summary);
            free(prefix_summary);
            return 0;
        }
        for (int begin = 0; begin < blocks;)
        {
            int limit = blocks - begin < max_width ? blocks - begin : max_width, best_width = 1;
            double best_cost = base_cost[begin], best_ratio = 0, coarse_best = -HUGE_VAL;
            memset(survivor, 0, ((size_t)max_width + 1) * sizeof(unsigned char));
            for (int width = 2; width <= limit; width++)
            {
                double split = prefix[begin + width] - prefix[begin], t0 = pangulu_partition_greedy_clock();
                pangulu_partition_layer_summary cheap =
                    pangulu_partition_layer_summary_interval(prefix_summary, begin, begin + width);
                double t1 = pangulu_partition_greedy_clock(),
                       cheap_fused = pangulu_partition_greedy_layer_cost(&cheap),
                       t2 = pangulu_partition_greedy_clock();
                cheap_feature_seconds += t1 - t0;
                cheap_predict_seconds += t2 - t1;
                coarse_ratio[width] = split > 0 ? (split - cheap_fused) / split : -HUGE_VAL;
                if (coarse_ratio[width] > coarse_best)
                    coarse_best = coarse_ratio[width];
                coarse_candidates++;
            }
            double gate_started = pangulu_partition_greedy_clock();
            gate_steps++;
            for (int width = 2; width <= limit; width++)
            {
                int rank = 0;
                for (int other = 2; other <= limit; other++)
                    if (coarse_ratio[other] > coarse_ratio[width])
                        rank++;
                if (rank < gate_topk || coarse_best - coarse_ratio[width] <= gate_epsilon || width == 2)
                    survivor[width] = 1;
            }
            gate_seconds += pangulu_partition_greedy_clock() - gate_started;
            for (int width = 2; width <= limit; width++)
                if (survivor[width])
                {
                    coarse_survivors++;
                    candidates++;
                    double split = prefix[begin + width] - prefix[begin],
                           t0 = pangulu_partition_greedy_clock();
                    pangulu_partition_layer_summary exact = pangulu_partition_greedy_summarize_layer(
                        begin, width, blocks, p, n, lgptr, lgblock, lgcount, ugptr, ugblock, ugcount, lcell,
                        ucell, lower, upper, lwork, uwork, lt, ut);
                    double t1 = pangulu_partition_greedy_clock(),
                           fused = pangulu_partition_greedy_refine_layer_cost(&exact),
                           t2 = pangulu_partition_greedy_clock();
                    candidate_summary_seconds += t1 - t0;
                    exact_predict_seconds += t2 - t1;
                    double ratio = split > 0 ? (split - fused) / split : -HUGE_VAL;
                    if (ratio > best_ratio)
                    {
                        best_ratio = ratio;
                        best_width = width;
                        best_cost = fused;
                    }
                }
            if (best_ratio < PANGULU_PARTITION_GREEDY_MIN_BENEFIT_RATIO)
            {
                best_width = 1;
                best_cost = base_cost[begin];
                best_ratio = 0;
            }
            begin += best_width;
            ptr[++selected] = begin < blocks ? begin * p : n;
            predicted += best_cost;
        }
        free(coarse_ratio);
        free(survivor);
    }
    else if (strcmp(algorithm, "greedy_enum") == 0)
    {
        double *coarse_ratio = (double *)malloc(((size_t)max_width + 1) * sizeof(double));
        double *exact_ratio = (double *)malloc(((size_t)max_width + 1) * sizeof(double));
        double *exact_cost = (double *)malloc(((size_t)max_width + 1) * sizeof(double));
        double *exact_prefix = (double *)calloc((size_t)blocks + 1, sizeof(double));
        if (!coarse_ratio || !exact_ratio || !exact_cost || !exact_prefix)
        {
            free(coarse_ratio);
            free(exact_ratio);
            free(exact_cost);
            free(exact_prefix);
            free(base_cost);
            free(prefix);
            free(lower);
            free(upper);
            free(lwork);
            free(uwork);
            free(lt);
            free(ut);
            free(ptr);
            free(base_summary);
            free(prefix_summary);
            return 0;
        }
        for (int i = 0; i < blocks; i++)
        {
            double t0 = pangulu_partition_greedy_clock();
            double z = pangulu_partition_greedy_exact_v4_1_layer_cost(i, 1, blocks, p, n, raw_lp, raw_li,
                                                                      raw_up, raw_ui, lcell, ucell);
            exact_predict_seconds += pangulu_partition_greedy_clock() - t0;
            if (z < 0)
                z = base_cost[i];
            exact_prefix[i + 1] = exact_prefix[i] + z;
        }
        const char *coarse_audit_path = getenv("PANGULU_PARTITION_COARSE_AUDIT");
        FILE *coarse_audit = coarse_audit_path && *coarse_audit_path ? fopen(coarse_audit_path, "w") : NULL;
        if (coarse_audit)
            fprintf(
                coarse_audit,
                "begin,width,rows,coarse_split_ms,coarse_fused_ms,coarse_ratio,exact_split_ms,exact_fused_ms,exact_ratio,coarse_rank,coarse_top1,coarse_top2,coarse_top4,exact_best\n");
        for (int begin = 0; begin < blocks;)
        {
            int limit = blocks - begin < max_width ? blocks - begin : max_width, best_width = 1;
            double best_cost = exact_prefix[begin + 1] - exact_prefix[begin], best_ratio = 0;
            for (int width = 2; width <= limit; width++)
            {
                double split = prefix[begin + width] - prefix[begin], t0 = pangulu_partition_greedy_clock();
                pangulu_partition_layer_summary cheap =
                    pangulu_partition_layer_summary_interval(prefix_summary, begin, begin + width);
                double t1 = pangulu_partition_greedy_clock(),
                       cheap_fused = pangulu_partition_greedy_layer_cost(&cheap),
                       t2 = pangulu_partition_greedy_clock();
                cheap_feature_seconds += t1 - t0;
                cheap_predict_seconds += t2 - t1;
                coarse_ratio[width] = split > 0 ? (split - cheap_fused) / split : -HUGE_VAL;
            }
            for (int width = 2; width <= limit; width++)
            {
                double split = exact_prefix[begin + width] - exact_prefix[begin],
                       t0 = pangulu_partition_greedy_clock();
                double fused = pangulu_partition_greedy_exact_v4_1_layer_cost(
                    begin, width, blocks, p, n, raw_lp, raw_li, raw_up, raw_ui, lcell, ucell);
                exact_predict_seconds += pangulu_partition_greedy_clock() - t0;
                if (fused < 0)
                    fused = HUGE_VAL;
                double ratio = split > 0 ? (split - fused) / split : -HUGE_VAL;
                exact_ratio[width] = ratio;
                exact_cost[width] = fused;
                candidates++;
                coarse_candidates++;
                if (ratio > best_ratio)
                {
                    best_ratio = ratio;
                    best_width = width;
                    best_cost = fused;
                }
            }
            double gate_started = pangulu_partition_greedy_clock();
            if (limit >= 2)
            {
                gate_steps++;
                int exact_best_width = 2;
                double exact_best_ratio = exact_ratio[2], coarse_best_ratio = coarse_ratio[2];
                for (int width = 3; width <= limit; width++)
                {
                    if (exact_ratio[width] > exact_best_ratio)
                    {
                        exact_best_ratio = exact_ratio[width];
                        exact_best_width = width;
                    }
                    if (coarse_ratio[width] > coarse_best_ratio)
                        coarse_best_ratio = coarse_ratio[width];
                }
                int exact_rank = 0;
                for (int other = 2; other <= limit; other++)
                    if (coarse_ratio[other] > coarse_ratio[exact_best_width])
                        exact_rank++;
                coarse_top1_hits += exact_rank < 1;
                coarse_top2_hits += exact_rank < 2;
                coarse_top4_hits += exact_rank < 4;
                double top1_exact = -HUGE_VAL, top2_exact = -HUGE_VAL, top4_exact = -HUGE_VAL;
                for (int width = 2; width <= limit; width++)
                {
                    int rank = 0;
                    for (int other = 2; other <= limit; other++)
                        if (coarse_ratio[other] > coarse_ratio[width])
                            rank++;
                    if (rank < 1 && exact_ratio[width] > top1_exact)
                        top1_exact = exact_ratio[width];
                    if (rank < 2 && exact_ratio[width] > top2_exact)
                        top2_exact = exact_ratio[width];
                    if (rank < 4 && exact_ratio[width] > top4_exact)
                        top4_exact = exact_ratio[width];
                    coarse_survivors +=
                        (rank < gate_topk || coarse_ratio[width] >= coarse_best_ratio - gate_epsilon);
                    if (coarse_audit)
                        fprintf(coarse_audit, "%d,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%d,%d,%d,%d,%d\n",
                                begin, width, ((begin + width) < blocks ? width * p : n - begin * p),
                                prefix[begin + width] - prefix[begin],
                                (prefix[begin + width] - prefix[begin]) * (1.0 - coarse_ratio[width]),
                                coarse_ratio[width], exact_prefix[begin + width] - exact_prefix[begin],
                                exact_cost[width], exact_ratio[width], rank, rank < 1, rank < 2, rank < 4,
                                width == exact_best_width);
                }
                double r1 = exact_best_ratio - top1_exact, r2 = exact_best_ratio - top2_exact,
                       r4 = exact_best_ratio - top4_exact;
                if (r1 < 0)
                    r1 = 0;
                if (r2 < 0)
                    r2 = 0;
                if (r4 < 0)
                    r4 = 0;
                coarse_top1_regret_sum += r1;
                coarse_top2_regret_sum += r2;
                coarse_top4_regret_sum += r4;
                if (r1 > coarse_top1_regret_max)
                    coarse_top1_regret_max = r1;
                if (r2 > coarse_top2_regret_max)
                    coarse_top2_regret_max = r2;
                if (r4 > coarse_top4_regret_max)
                    coarse_top4_regret_max = r4;
            }
            gate_seconds += pangulu_partition_greedy_clock() - gate_started;
            if (best_ratio < PANGULU_PARTITION_GREEDY_MIN_BENEFIT_RATIO)
            {
                best_width = 1;
                best_cost = exact_prefix[begin + 1] - exact_prefix[begin];
                best_ratio = 0;
            }
            begin += best_width;
            ptr[++selected] = begin < blocks ? begin * p : n;
            predicted += best_cost;
        }
        if (coarse_audit)
            fclose(coarse_audit);
        free(coarse_ratio);
        free(exact_ratio);
        free(exact_cost);
        free(exact_prefix);
    }
    else
    {
        const char *binary_audit_path = getenv("PANGULU_PARTITION_BINARY_AUDIT");
        FILE *binary_audit = binary_audit_path && *binary_audit_path ? fopen(binary_audit_path, "w") : NULL;
        if (binary_audit)
            fprintf(
                binary_audit,
                "begin,current_width,merged_width,split_ms,coarse_merged_ms,coarse_ratio,refined,exact_merged_ms,exact_ratio,action\n");
        for (int begin = 0; begin < blocks;)
        {
            int width = 1;
            double current_cost = base_cost[begin];
            int finished = 0;
            while (!finished && begin + width < blocks && width < max_width)
            {
                int merged_width = width + 1;
                double split = prefix[begin + merged_width] - prefix[begin];
                double cheap_started = pangulu_partition_greedy_clock();
                pangulu_partition_layer_summary cheap =
                    pangulu_partition_layer_summary_interval(prefix_summary, begin, begin + merged_width);
                double cheap_featured = pangulu_partition_greedy_clock();
                double cheap_merged = pangulu_partition_greedy_layer_cost(&cheap);
                double cheap_scored = pangulu_partition_greedy_clock();
                cheap_feature_seconds += cheap_featured - cheap_started;
                cheap_predict_seconds += cheap_scored - cheap_featured;
                double coarse_ratio = split > 0 ? (split - cheap_merged) / split : -HUGE_VAL,
                       exact_merged = -1, exact_ratio = -HUGE_VAL;
                int refined = 0;
                const char *action = "cut";
                candidates++;
                coarse_candidates++;
                binary_boundaries++;
                gate_steps++;
                if (coarse_ratio >= binary_high_ratio)
                {
                    width = merged_width;
                    current_cost = cheap_merged;
                    binary_direct_merge++;
                    action = "direct_merge";
                }
                else if (coarse_ratio <= binary_low_ratio)
                {
                    binary_direct_cut++;
                    finished = 1;
                    action = "direct_cut";
                }
                else
                {
                    refined = 1;
                    binary_refine_calls++;
                    coarse_survivors++;
                    double exact_started = pangulu_partition_greedy_clock();
                    pangulu_partition_layer_summary exact = pangulu_partition_greedy_summarize_layer(
                        begin, merged_width, blocks, p, n, lgptr, lgblock, lgcount, ugptr, ugblock, ugcount,
                        lcell, ucell, lower, upper, lwork, uwork, lt, ut);
                    double exact_summarized = pangulu_partition_greedy_clock();
                    exact_merged = pangulu_partition_greedy_exact_v4_1_layer_cost(
                        begin, merged_width, blocks, p, n, raw_lp, raw_li, raw_up, raw_ui, lcell, ucell);
                    if (exact_merged < 0)
                    {
                        v4_refine_fallback++;
                        exact_merged = pangulu_partition_greedy_refine_layer_cost(&exact);
                    }
                    else
                        v4_refine_success++;
                    double exact_scored = pangulu_partition_greedy_clock();
                    candidate_summary_seconds += exact_summarized - exact_started;
                    exact_predict_seconds += exact_scored - exact_summarized;
                    exact_ratio = split > 0 ? (split - exact_merged) / split : -HUGE_VAL;
                    if (exact_ratio >= PANGULU_PARTITION_GREEDY_MIN_BENEFIT_RATIO)
                    {
                        width = merged_width;
                        current_cost = exact_merged;
                        binary_refine_merge++;
                        action = "refine_merge";
                    }
                    else
                    {
                        binary_refine_cut++;
                        finished = 1;
                        action = "refine_cut";
                    }
                }
                if (binary_audit)
                    fprintf(binary_audit, "%d,%d,%d,%.17g,%.17g,%.17g,%d,%.17g,%.17g,%s\n", begin,
                            merged_width - 1, merged_width, split, cheap_merged, coarse_ratio, refined,
                            exact_merged, exact_ratio, action);
            }
            if (width >= max_width && begin + width < blocks)
                binary_hard_cap++;
            int end = begin + width;
            predicted += current_cost;
            ptr[++selected] = end < blocks ? end * p : n;
            begin = end;
        }
        if (binary_audit)
            fclose(binary_audit);
    }
    double searched = pangulu_partition_greedy_clock();
    int_t *small = (int_t *)realloc(ptr, ((size_t)selected + 1) * sizeof(int_t));
    if (small)
        ptr = small;
    *ptr_out = ptr;
    *block_count_out = selected;
    if (stats)
    {
        memset(stats, 0, sizeof(*stats));
        stats->base_blocks = blocks;
        stats->base_size = p;
        stats->max_width = max_width;
        stats->selected_blocks = selected;
        stats->candidates = candidates;
        stats->coarse_candidates = coarse_candidates;
        stats->coarse_survivors = coarse_survivors;
        stats->gate_steps = gate_steps;
        stats->binary_boundaries = binary_boundaries;
        stats->binary_direct_merge = binary_direct_merge;
        stats->binary_direct_cut = binary_direct_cut;
        stats->binary_refine_calls = binary_refine_calls;
        stats->binary_refine_merge = binary_refine_merge;
        stats->binary_refine_cut = binary_refine_cut;
        stats->binary_hard_cap = binary_hard_cap;
        stats->v4_refine_success = v4_refine_success;
        stats->v4_refine_fallback = v4_refine_fallback;
        stats->build_seconds = built - started;
        stats->search_seconds = searched - built;
        stats->predicted_ms = predicted;
        stats->summary_build_seconds = base_summarized - started;
        stats->base_predict_seconds = base_predicted - base_summarized;
        stats->candidate_summary_seconds = candidate_summary_seconds;
        stats->cheap_feature_seconds = cheap_feature_seconds;
        stats->cheap_predict_seconds = cheap_predict_seconds;
        stats->exact_predict_seconds = exact_predict_seconds;
        stats->gate_seconds = gate_seconds;
        stats->search_control_seconds = (searched - built) - candidate_summary_seconds -
                                        cheap_feature_seconds - cheap_predict_seconds -
                                        exact_predict_seconds - gate_seconds;
        stats->coarse_top1_hits = coarse_top1_hits;
        stats->coarse_top2_hits = coarse_top2_hits;
        stats->coarse_top4_hits = coarse_top4_hits;
        stats->coarse_top1_regret_sum = coarse_top1_regret_sum;
        stats->coarse_top2_regret_sum = coarse_top2_regret_sum;
        stats->coarse_top4_regret_sum = coarse_top4_regret_sum;
        stats->coarse_top1_regret_max = coarse_top1_regret_max;
        stats->coarse_top2_regret_max = coarse_top2_regret_max;
        stats->coarse_top4_regret_max = coarse_top4_regret_max;
        stats->gate_topk = gate_topk;
        stats->gate_epsilon = gate_epsilon;
        stats->binary_low_ratio = binary_low_ratio;
        stats->binary_high_ratio = binary_high_ratio;
        stats->selected_uniform_width = uniform_width;
        stats->selected_nb = selected_nb;
        stats->uniform_max_nb = uniform_max_nb;
        stats->uniform_baseline_ms = uniform_baseline;
        stats->uniform_best_ms = uniform_best;
        stats->uniform_benefit_ratio = uniform_benefit;
        stats->interval_cache_hits = interval_cache_hits;
        stats->interval_cache_misses = interval_cache_misses;
        stats->interval_cell_queries = interval_cell_queries;
        stats->interval_cache_build_seconds = interval_cache_build_seconds;
        stats->backward_optimized = backward_optimized;
    }
    if (stats)
    {
        stats->backward_model_id = backward_model_id;
        stats->backward_model_explicit = backward_model_explicit;
    }
    free(base_cost);
    free(prefix);
    free(lower);
    free(upper);
    free(lwork);
    free(uwork);
    free(lt);
    free(ut);
    free(base_summary);
    free(prefix_summary);
    return 1;
}
#endif
