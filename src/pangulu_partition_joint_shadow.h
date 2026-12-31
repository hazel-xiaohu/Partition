#ifndef PANGULU_PARTITION_JOINT_SHADOW_H
#define PANGULU_PARTITION_JOINT_SHADOW_H

/* Persistent exact summaries for suffix/suffix target intervals.  The A
 * view of an SSSSM task is independent of the diagonal layer being tested, so
 * it can be reused at every earlier backward boundary.  Only compact
 * statistics are retained; rn/cn arrays stay in the reusable workspace. */
typedef struct
{
    int r0, r1, c0, c1, rows, cols;
    int_t nnz;
    pp_stat row, col;
    double csc_mean, csc_cv, csc_cons, csr_mean, csr_cv, csr_cons, bins[10];
    unsigned char used;
} pangulu_partition_interval_entry;
typedef struct
{
    int r, col;
    size_t keep_index, merge_index;
    pangulu_partition_interval_entry *entry;
    unsigned char keep_active, merge_active;
} pangulu_partition_active_pair;
typedef struct
{
    int blocks, p, n;
    int_t *lprefix, *uprefix;
    pangulu_partition_interval_entry *table;
    size_t cap, size;
    pangulu_partition_interval_entry *pending;
    size_t pending_cap;
    pangulu_partition_active_pair *active;
    size_t active_cap;
    double *keep_features, *merge_features, *keep_predictions, *merge_predictions;
    size_t keep_feature_cap, merge_feature_cap, keep_prediction_cap, merge_prediction_cap;
    ppv_workspace_slot build_ws[8];
    long hits, misses, cell_queries;
    double build_seconds;
} pangulu_partition_interval_cache;
static inline uint64_t pangulu_partition_interval_hash(int r0, int r1, int c0, int c1)
{
    uint64_t h = 1469598103934665603ULL;
    const uint32_t x[4] = {(uint32_t)r0, (uint32_t)r1, (uint32_t)c0, (uint32_t)c1};
    for (int q = 0; q < 4; q++)
    {
        h ^= x[q];
        h *= 1099511628211ULL;
    }
    return h;
}
static inline int pangulu_partition_interval_cache_rehash(pangulu_partition_interval_cache *c, size_t nc)
{
    pangulu_partition_interval_entry *nt = (pangulu_partition_interval_entry *)calloc(nc, sizeof(*nt));
    if (!nt)
        return 0;
    if (c->table)
        for (size_t q = 0; q < c->cap; q++)
            if (c->table[q].used)
            {
                pangulu_partition_interval_entry e = c->table[q];
                size_t z = (size_t)pangulu_partition_interval_hash(e.r0, e.r1, e.c0, e.c1) & (nc - 1);
                while (nt[z].used)
                    z = (z + 1) & (nc - 1);
                nt[z] = e;
            }
    free(c->table);
    c->table = nt;
    c->cap = nc;
    return 1;
}
static inline void pangulu_partition_interval_cache_release(pangulu_partition_interval_cache *c)
{
    if (!c)
        return;
    for (int q = 0; q < 8; q++)
        ppv_workspace_slot_release(&c->build_ws[q]);
    free(c->lprefix);
    free(c->uprefix);
    free(c->table);
    free(c->pending);
    free(c->active);
    free(c->keep_features);
    free(c->merge_features);
    free(c->keep_predictions);
    free(c->merge_predictions);
    memset(c, 0, sizeof(*c));
}
static inline int pangulu_partition_interval_cache_init(pangulu_partition_interval_cache *c, int blocks,
                                                        int p, int n, const int_t *lcell, const int_t *ucell)
{
    if (!c || blocks <= 0 || p <= 0 || n <= 0 || !lcell || !ucell)
        return 0;
    memset(c, 0, sizeof(*c));
    c->blocks = blocks;
    c->p = p;
    c->n = n;
    size_t side = (size_t)blocks + 1;
    if (side > SIZE_MAX / side || side * side > SIZE_MAX / sizeof(int_t))
        return 0;
    size_t cells = side * side;
    c->lprefix = (int_t *)calloc(cells, sizeof(int_t));
    c->uprefix = (int_t *)calloc(cells, sizeof(int_t));
    if (!c->lprefix || !c->uprefix || !pangulu_partition_interval_cache_rehash(c, 256))
    {
        pangulu_partition_interval_cache_release(c);
        return 0;
    }
    for (int r = 0; r < blocks; r++)
        for (int col = 0; col < blocks; col++)
        {
            size_t dst = (size_t)(r + 1) * side + col + 1, src = (size_t)r * blocks + col;
            c->lprefix[dst] =
                lcell[src] + c->lprefix[dst - side] + c->lprefix[dst - 1] - c->lprefix[dst - side - 1];
            c->uprefix[dst] =
                ucell[src] + c->uprefix[dst - side] + c->uprefix[dst - 1] - c->uprefix[dst - side - 1];
        }
    return 1;
}
static inline int_t pangulu_partition_interval_cell_sum(pangulu_partition_interval_cache *c, int upper,
                                                        int r0, int r1, int c0, int c1)
{
    if (!c || r0 < 0 || c0 < 0 || r1 <= r0 || c1 <= c0)
        return 0;
    int rb0 = r0 / c->p, rb1 = (r1 + c->p - 1) / c->p, cb0 = c0 / c->p, cb1 = (c1 + c->p - 1) / c->p;
    if (rb1 > c->blocks)
        rb1 = c->blocks;
    if (cb1 > c->blocks)
        cb1 = c->blocks;
    size_t s = (size_t)c->blocks + 1;
    const int_t *x = upper ? c->uprefix : c->lprefix;
    return x[(size_t)rb1 * s + cb1] - x[(size_t)rb0 * s + cb1] - x[(size_t)rb1 * s + cb0] +
           x[(size_t)rb0 * s + cb0];
}
static inline pangulu_partition_interval_entry *pangulu_partition_interval_lookup(
    pangulu_partition_interval_cache *c, int r0, int r1, int c0, int c1)
{
    if (!c || !c->table)
        return NULL;
    size_t z = (size_t)pangulu_partition_interval_hash(r0, r1, c0, c1) & (c->cap - 1);
    while (c->table[z].used)
    {
        pangulu_partition_interval_entry *e = &c->table[z];
        if (e->r0 == r0 && e->r1 == r1 && e->c0 == c0 && e->c1 == c1)
            return e;
        z = (z + 1) & (c->cap - 1);
    }
    return NULL;
}
static inline int pangulu_partition_interval_pending_reserve(pangulu_partition_interval_cache *c, size_t need)
{
    if (need <= c->pending_cap)
        return 1;
    size_t nc = c->pending_cap ? c->pending_cap : 64;
    while (nc < need)
        nc *= 2;
    pangulu_partition_interval_entry *x =
        (pangulu_partition_interval_entry *)realloc(c->pending, nc * sizeof(*x));
    if (!x)
        return 0;
    c->pending = x;
    c->pending_cap = nc;
    return 1;
}
static inline int pangulu_partition_interval_active_reserve(pangulu_partition_interval_cache *c, size_t need)
{
    if (need <= c->active_cap)
        return 1;
    size_t nc = c->active_cap ? c->active_cap : 64;
    while (nc < need)
        nc *= 2;
    pangulu_partition_active_pair *x = (pangulu_partition_active_pair *)realloc(c->active, nc * sizeof(*x));
    if (!x)
        return 0;
    c->active = x;
    c->active_cap = nc;
    return 1;
}
static inline int pangulu_partition_double_reserve(double **x, size_t *cap, size_t need)
{
    if (need <= *cap)
        return 1;
    size_t nc = *cap ? *cap : 64;
    while (nc < need)
        nc *= 2;
    double *p = (double *)realloc(*x, nc * sizeof(*p));
    if (!p)
        return 0;
    *x = p;
    *cap = nc;
    return 1;
}
/* Build one exact interval summary without mutating the shared hash table. */
static inline int pangulu_partition_interval_build_entry(pangulu_partition_interval_entry *e, int r0, int r1,
                                                         int c0, int c1, const int_t *lp, const idx_int *li,
                                                         const int_t *up, const idx_int *ui,
                                                         ppv_workspace_slot *w)
{
    pangulu_partition_view av;
    memset(&av, 0, sizeof(av));
    memset(e, 0, sizeof(*e));
    if (!ppv_build_workspace(&av, w, r0, r1, c0, c1, lp, li, up, ui, 0))
    {
        e->used = 3;
        return 0;
    }
    e->r0 = r0;
    e->r1 = r1;
    e->c0 = c0;
    e->c1 = c1;
    e->rows = av.rows;
    e->cols = av.cols;
    e->nnz = av.nnz;
    e->row = pp_stats(av.rn, av.rows);
    e->col = pp_stats(av.cn, av.cols);
    e->csc_mean = av.csc_mean;
    e->csc_cv = av.csc_cv;
    e->csc_cons = av.csc_cons;
    e->csr_mean = av.csr_mean;
    e->csr_cv = av.csr_cv;
    e->csr_cons = av.csr_cons;
    if (!PANGULU_PARTITION_LIGHT_FEATURES)
        for (int r = 0; r < av.rows; r++)
        {
            int b = pp_bin(av.rn[r]);
            if (b >= 1 && b <= 10)
                e->bins[b - 1]++;
        }
    e->used = 1;
    return 1;
}
static inline int_t pangulu_partition_sorted_lower_bound(const idx_int *x, int_t begin, int_t end, int value)
{
    while (begin < end)
    {
        int_t mid = begin + (end - begin) / 2;
        if ((int)x[mid] < value)
            begin = mid + 1;
        else
            end = mid;
    }
    return begin;
}
/* The symbolic phase explicitly sorts every L/U CSC column.  v4.2 only
 * consumes target-A column NNZ statistics, so obtain each column count with
 * two lower bounds instead of materializing and scanning full row vectors. */
static inline int pangulu_partition_interval_build_entry_v42(pangulu_partition_interval_entry *e, int r0,
                                                             int r1, int c0, int c1, const int_t *lp,
                                                             const idx_int *li, const int_t *up,
                                                             const idx_int *ui)
{
    if (!e || r1 < r0 || c1 < c0 || !lp || !li || !up || !ui)
        return 0;
    memset(e, 0, sizeof(*e));
    e->r0 = r0;
    e->r1 = r1;
    e->c0 = c0;
    e->c1 = c1;
    e->rows = r1 - r0;
    e->cols = c1 - c0;
    double sum = 0, sumsq = 0, maximum = 0, active = 0;
    for (int col = c0; col < c1; col++)
    {
        int_t count = (pangulu_partition_sorted_lower_bound(li, lp[col], lp[col + 1], r1) -
                       pangulu_partition_sorted_lower_bound(li, lp[col], lp[col + 1], r0)) +
                      (pangulu_partition_sorted_lower_bound(ui, up[col], up[col + 1], r1) -
                       pangulu_partition_sorted_lower_bound(ui, up[col], up[col + 1], r0));
        double z = (double)count;
        e->nnz += count;
        sum += z;
        sumsq += z * z;
        if (z > maximum)
            maximum = z;
        if (count > 0)
            active++;
    }
    e->col.mean = e->cols > 0 ? sum / e->cols : 0;
    e->col.max = maximum;
    e->col.active = active;
    if (e->col.mean > 0)
    {
        double variance = sumsq / e->cols - e->col.mean * e->col.mean;
        e->col.cv = sqrt(variance > 0 ? variance : 0) / e->col.mean;
    }
    e->used = 1;
    return 1;
}
static inline int pangulu_partition_interval_insert_built(pangulu_partition_interval_cache *c,
                                                          const pangulu_partition_interval_entry *src)
{
    if (!c || !src || src->used != 1)
        return 0;
    if ((c->size + 1) * 10 >= c->cap * 7 && !pangulu_partition_interval_cache_rehash(c, c->cap * 2))
        return 0;
    size_t z = (size_t)pangulu_partition_interval_hash(src->r0, src->r1, src->c0, src->c1) & (c->cap - 1);
    while (c->table[z].used)
        z = (z + 1) & (c->cap - 1);
    c->table[z] = *src;
    c->size++;
    return 1;
}
static inline pangulu_partition_interval_entry *pangulu_partition_interval_get(
    pangulu_partition_interval_cache *c, int r0, int r1, int c0, int c1, const int_t *lp, const idx_int *li,
    const int_t *up, const idx_int *ui, ppv_workspace_slot *w)
{
    pangulu_partition_interval_entry *e = pangulu_partition_interval_lookup(c, r0, r1, c0, c1);
    if (e)
    {
        c->hits++;
        return e;
    }
    c->misses++;
    if ((c->size + 1) * 10 >= c->cap * 7 && !pangulu_partition_interval_cache_rehash(c, c->cap * 2))
        return NULL;
    size_t z = (size_t)pangulu_partition_interval_hash(r0, r1, c0, c1) & (c->cap - 1);
    while (c->table[z].used)
        z = (z + 1) & (c->cap - 1);
    e = &c->table[z];
    double t0 = pangulu_partition_greedy_clock();
    pangulu_partition_interval_entry built;
    if (!pangulu_partition_interval_build_entry(&built, r0, r1, c0, c1, lp, li, up, ui, w))
        return NULL;
    *e = built;
    c->size++;
    c->build_seconds += pangulu_partition_greedy_clock() - t0;
    return e;
}
/* Reproduce pp_capture(SSSSM) from a compact exact A-view summary. */
static inline void pangulu_partition_capture_ssssm_interval(const pangulu_partition_interval_entry *a,
                                                            const pangulu_partition_view *b,
                                                            const pangulu_partition_view *c,
                                                            const pp_stat *br, const pp_stat *bc,
                                                            const pp_stat *cr, const pp_stat *cc,
                                                            pangulu_partition_features *f)
{
    double ws = 0, wss = 0, wm = 0, wi = 0, wa = 0, mac = 0;
    for (int x = 0; x < c->rows; x++)
    {
        double w = (x < b->cols) ? b->cn[x] : 0;
        if (w < 0)
            w = 0;
        mac += w * c->rn[x];
        pp_add_repeated(w, c->rn[x], &ws, &wss, &wm, &wi, &wa);
    }
    pangulu_partition_make_summary_features(f, a->cols, a->rows, a->cols, a->nnz, b->nnz, c->nnz, a->nnz, 0,
                                            mac, 0, a->row.mean, a->row.max, a->row.cv, a->row.active);
    pangulu_partition_set(f, PPF_ASPECT_RATIO, a->cols > 0 ? (double)a->rows / a->cols : 0);
    pangulu_partition_set(f, PPF_MIN_DIMENSION, a->rows < a->cols ? a->rows : a->cols);
    pangulu_partition_set(f, PPF_MAX_DIMENSION, a->rows > a->cols ? a->rows : a->cols);
    pangulu_partition_set(f, PPF_DENSITY_INPUT_1,
                          b->rows > 0 && b->cols > 0 ? (double)b->nnz / (b->rows * (double)b->cols) : 0);
    pangulu_partition_set(f, PPF_DENSITY_INPUT_2,
                          c->rows > 0 && c->cols > 0 ? (double)c->nnz / (c->rows * (double)c->cols) : 0);
    pp_store_input_stats(f->input_row_stats[0], a->row, a->rows);
    pp_store_input_stats(f->input_col_stats[0], a->col, a->cols);
    pp_store_input_stats(f->input_row_stats[1], *br, b->rows);
    pp_store_input_stats(f->input_col_stats[1], *bc, b->cols);
    pp_store_input_stats(f->input_row_stats[2], *cr, c->rows);
    pp_store_input_stats(f->input_col_stats[2], *cc, c->cols);
    f->input_row_mask = 7;
    f->input_col_mask = 7;
    double pb = (a->rows + a->cols + 2) * 8.0 + (b->rows + b->cols + 2) * 8.0 + (c->rows + c->cols + 2) * 8.0;
    pangulu_partition_complete_features(f, pb, a->col.mean, a->col.max, a->col.cv, a->col.active, ws, wss, wm,
                                        wi, wa, a->csc_mean, a->csc_cv, a->csc_cons, a->csr_mean, a->csr_cv,
                                        a->csr_cons, a->bins, (double)a->rows * a->cols * 8.0);
}

/* v4.2 consumes only the frozen A+B+C+D feature subset.  The generic
 * pp_capture() path still constructs dozens of retired v3/v4.1 fields and
 * repeatedly rescans row/column vectors for statistics already available in
 * the mixed workspace.  This helper assembles exactly the inputs consumed by
 * pangulu_partition_xgb_v4_2_direct_log_raw(), in the identical order and
 * with the identical log1p/expm1 transforms.  It is opt-in until the external
 * old-vs-fast shadow audit has established zero prediction/action/ptr drift. */
static inline int pangulu_partition_v42_fast_features_enabled(void)
{
    const char *e = getenv("PANGULU_PARTITION_V42_FAST_FEATURES");
    return !e || !*e || strcmp(e, "0") != 0;
}
static inline int pangulu_partition_v42_batch_enabled(void)
{
    const char *e = getenv("PANGULU_PARTITION_V42_BATCH");
    return !e || !*e || strcmp(e, "0") != 0;
}
static inline int pangulu_partition_sorted_panel_fast_enabled(void)
{
    const char *e = getenv("PANGULU_PARTITION_SORTED_PANEL_FAST");
    return !e || !*e || strcmp(e, "0") != 0;
}
static inline int pangulu_partition_sorted_panel_cursor_enabled(void)
{
    const char *e = getenv("PANGULU_PARTITION_SORTED_PANEL_CURSOR");
    return !e || !*e || strcmp(e, "0") != 0;
}
static inline int pangulu_partition_v42_panel_batch_enabled(void)
{
    const char *e = getenv("PANGULU_PARTITION_V42_PANEL_BATCH");
    return e && *e && strcmp(e, "0") != 0;
}
static inline int pangulu_partition_symmetry_reuse_enabled(void)
{
    const char *e = getenv("PANGULU_PARTITION_SYMMETRY_REUSE");
    return !e || !*e || strcmp(e, "0") != 0;
}
static inline int pangulu_partition_suffix_state_reuse_enabled(void)
{
    const char *e = getenv("PANGULU_PARTITION_SUFFIX_STATE_REUSE");
    return !e || !*e || strcmp(e, "0") != 0;
}
static inline int pangulu_partition_v42_fill_ssssm_interval_features(
    const pangulu_partition_interval_entry *a, const pangulu_partition_view *b,
    const pangulu_partition_view *c, const pp_stat *bc, const pp_stat *cc, double *x)
{
    double mac = 0;
    for (int z = 0; z < c->rows; z++)
    {
        double w = (z < b->cols) ? b->cn[z] : 0;
        if (w < 0)
            w = 0;
        mac += w * c->rn[z];
    }
    int q = 0;
    x[q++] = pangulu_partition_xgb_v4_2_feature_log(a->cols);
    x[q++] = pangulu_partition_xgb_v4_2_feature_log(a->nnz);
    x[q++] = pangulu_partition_xgb_v4_2_feature_log(b->nnz);
    x[q++] = pangulu_partition_xgb_v4_2_feature_log(c->nnz);
    x[q++] = pangulu_partition_xgb_v4_2_feature_log(2 * mac);
    const pp_stat *s[3] = {&a->col, bc, cc};
    for (int i = 0; i < 3; i++)
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(s[i]->max);
    for (int i = 0; i < 3; i++)
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(s[i]->mean);
    for (int i = 0; i < 3; i++)
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(s[i]->mean * s[i]->cv);
    return q == pangulu_partition_xgb_v4_2_feature_count[PANGULU_PARTITION_SSSSM_DENSE];
}
/* Tree-major batch traversal retains the original ascending tree-addition
 * order for every task, while reusing each tree's nodes across the batch. */
static inline void pangulu_partition_v42_predict_ssssm_batch(const double *x, size_t tasks, double *out)
{
    const pangulu_partition_xgb_v4_2_node *n = pangulu_xgb_v4_2_nodes_3;
    const int *r = pangulu_xgb_v4_2_roots_3;
    const int width = pangulu_partition_xgb_v4_2_feature_count[3];
    for (size_t q = 0; q < tasks; q++)
        out[q] = 0.23775615;
    for (int t = 0; t < 500; t++)
        for (size_t q = 0; q < tasks; q++)
        {
            int i = r[t];
            const double *z = x + q * (size_t)width;
            while (!n[i].leaf)
            {
                double v = z[n[i].feature];
                int go_left = isnan(v) ? n[i].missing_left : ((float)v < (float)n[i].threshold);
                i = go_left ? n[i].left : n[i].right;
            }
            out[q] += n[i].value;
        }
    for (size_t q = 0; q < tasks; q++)
    {
        double z = out[q];
        if (z < 0.0 && z < -700.0)
            out[q] = 0.0;
        else
        {
            z = expm1(z);
            out[q] = z > 0 ? z : 0;
        }
    }
}
static inline int pangulu_partition_v42_fill_compact_features(enum pangulu_partition_kernel k,
                                                              double block_size, double n0, double n1,
                                                              double n2, double operation_count,
                                                              const pp_stat *s0, const pp_stat *s1,
                                                              const pp_stat *s2, double *x)
{
    int q = 0;
    x[q++] = pangulu_partition_xgb_v4_2_feature_log(block_size);
    x[q++] = pangulu_partition_xgb_v4_2_feature_log(n0);
    if (k != PANGULU_PARTITION_GETRF)
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(n1);
    if (k == PANGULU_PARTITION_SSSSM_DENSE)
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(n2);
    x[q++] = pangulu_partition_xgb_v4_2_feature_log(operation_count);
    const int inputs = k == PANGULU_PARTITION_GETRF ? 1 : (k == PANGULU_PARTITION_SSSSM_DENSE ? 3 : 2);
    const pp_stat *stats[3] = {s0, s1, s2};
    for (int i = 0; i < inputs; i++)
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(stats[i]->max);
    for (int i = 0; i < inputs; i++)
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(stats[i]->mean);
    for (int i = 0; i < inputs; i++)
        x[q++] = pangulu_partition_xgb_v4_2_feature_log(stats[i]->mean * stats[i]->cv);
    return q == pangulu_partition_xgb_v4_2_feature_count[(int)k];
}
static inline double pangulu_partition_v42_predict_compact(enum pangulu_partition_kernel k, double block_size,
                                                           double n0, double n1, double n2,
                                                           double operation_count, const pp_stat *s0,
                                                           const pp_stat *s1, const pp_stat *s2)
{
    double x[14];
    if (!pangulu_partition_v42_fill_compact_features(k, block_size, n0, n1, n2, operation_count, s0, s1, s2,
                                                     x))
        return -1;
    double raw = pangulu_partition_xgb_v4_2_direct_log_raw((int)k, x);
    if (raw < 0.0 && raw < -700.0)
        return 0.0;
    double result = expm1(raw);
    return result > 0 ? result : 0;
}
static inline int pangulu_partition_v42_predict_kernel_batch(enum pangulu_partition_kernel k, const double *x,
                                                             size_t tasks, double *out)
{
    const pangulu_partition_xgb_v4_2_node *n = 0;
    const int *r = 0;
    double base = 0;
    int width = 0;
    switch (k)
    {
    case PANGULU_PARTITION_GESSM:
        n = pangulu_xgb_v4_2_nodes_1;
        r = pangulu_xgb_v4_2_roots_1;
        base = 0.53729749999999998;
        width = 10;
        break;
    case PANGULU_PARTITION_TSTRF:
        n = pangulu_xgb_v4_2_nodes_2;
        r = pangulu_xgb_v4_2_roots_2;
        base = 0.56662939999999995;
        width = 10;
        break;
    case PANGULU_PARTITION_SSSSM_DENSE:
        n = pangulu_xgb_v4_2_nodes_3;
        r = pangulu_xgb_v4_2_roots_3;
        base = 0.23775615;
        width = 14;
        break;
    default:
        return 0;
    }
    for (size_t q = 0; q < tasks; q++)
        out[q] = base;
    for (int t = 0; t < 500; t++)
        for (size_t q = 0; q < tasks; q++)
        {
            int i = r[t];
            const double *z = x + q * (size_t)width;
            while (!n[i].leaf)
            {
                double v = z[n[i].feature];
                int go_left = isnan(v) ? n[i].missing_left : ((float)v < (float)n[i].threshold);
                i = go_left ? n[i].left : n[i].right;
            }
            out[q] += n[i].value;
        }
    for (size_t q = 0; q < tasks; q++)
    {
        double z = out[q];
        if (z < 0.0 && z < -700.0)
            out[q] = 0.0;
        else
        {
            z = expm1(z);
            out[q] = z > 0 ? z : 0;
        }
    }
    return 1;
}
static inline double pangulu_partition_v42_predict_ssssm_interval_compact(
    const pangulu_partition_interval_entry *a, const pangulu_partition_view *b,
    const pangulu_partition_view *c, const pp_stat *bc, const pp_stat *cc)
{
    double x[14];
    if (!pangulu_partition_v42_fill_ssssm_interval_features(a, b, c, bc, cc, x))
        return -1;
    double raw = pangulu_partition_xgb_v4_2_direct_log_raw(PANGULU_PARTITION_SSSSM_DENSE, x);
    if (raw < 0.0 && raw < -700.0)
        return 0.0;
    double result = expm1(raw);
    return result > 0 ? result : 0;
}

static inline double pangulu_partition_joint_prepare(int first, int last, const int_t *suffix_ptr,
                                                     int suffix_blocks, int blocks, int p, int n,
                                                     const int_t *lp, const idx_int *li, const int_t *up,
                                                     const idx_int *ui, const int_t *lcell,
                                                     const int_t *ucell, pangulu_partition_mixed_workspace *w,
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
    double total = pangulu_partition_trace_predict(PANGULU_PARTITION_GETRF, &f, trace);
    if (total < 0)
        return -1;
    memset(w->lv, 0, (size_t)suffix_blocks * sizeof(*w->lv));
    memset(w->uv, 0, (size_t)suffix_blocks * sizeof(*w->uv));
    memset(w->lh, 0, (size_t)suffix_blocks);
    memset(w->uh, 0, (size_t)suffix_blocks);
    for (int q = 0; q < suffix_blocks; q++)
    {
        int b0 = (int)suffix_ptr[q], b1 = (int)suffix_ptr[q + 1];
        if (b0 < last || b1 <= b0)
            return -1;
        int_t ln = pangulu_partition_mixed_cell_sum(lcell, blocks, p, n, b0, b1, first, last);
        int_t un = pangulu_partition_mixed_cell_sum(ucell, blocks, p, n, first, last, b0, b1);
        if (ln > 0 && !ppv_build_workspace(&w->lv[q], &w->lws[q], b0, b1, first, last, lp, li, 0, 0, 0))
            return -1;
        w->lh[q] = w->lv[q].nnz > 0;
        if (un > 0 && !ppv_build_workspace(&w->uv[q], &w->uws[q], first, last, b0, b1, up, ui, 0, 0, 0))
            return -1;
        w->uh[q] = w->uv[q].nnz > 0;
        if (w->uh[q])
        {
            pp_capture(PANGULU_PARTITION_GESSM, &w->uv[q], &ld, 0, &w->uv[q], 0, &f);
            double z = pangulu_partition_trace_predict(PANGULU_PARTITION_GESSM, &f, trace);
            if (z < 0)
                return -1;
            total += z;
        }
        if (w->lh[q])
        {
            pp_capture(PANGULU_PARTITION_TSTRF, &w->lv[q], &ud, 0, &w->lv[q], 0, &f);
            double z = pangulu_partition_trace_predict(PANGULU_PARTITION_TSTRF, &f, trace);
            if (z < 0)
                return -1;
            total += z;
        }
    }
    return total;
}

/* Same task order as pangulu_partition_joint_prepare, with O(1) exact
 * occupancy tests from the base-cell integral images. */
static inline double pangulu_partition_joint_prepare_cached(
    enum pangulu_partition_exact_model model, int first, int last, const int_t *suffix_ptr, int suffix_blocks,
    int blocks, int p, int n, const int_t *lp, const idx_int *li, const int_t *up, const idx_int *ui,
    pangulu_partition_interval_cache *cache, pangulu_partition_mixed_workspace *w,
    pangulu_partition_feature_trace *trace)
{
    if (first < 0 || last <= first || suffix_blocks < 0 || (suffix_blocks > 0 && !suffix_ptr) || !lp || !li ||
        !up || !ui || !cache || !w || suffix_blocks > w->cap)
        return -1;
    pangulu_partition_view ad, ld, ud;
    memset(&ad, 0, sizeof(ad));
    memset(&ld, 0, sizeof(ld));
    memset(&ud, 0, sizeof(ud));
    const int symmetry_reuse = pangulu_partition_symmetry_reuse_enabled();
    if (symmetry_reuse)
    {
        if (!ppv_build_lu3_symmetric_workspace(&ad, &ld, &ud, &w->diag[0], &w->diag[1], &w->diag[2], first,
                                               last, lp, li, up, ui))
            return -1;
    }
    else if (!ppv_build_lu3_workspace(&ad, &ld, &ud, &w->diag[0], &w->diag[1], &w->diag[2], first, last,
                                      first, last, lp, li, up, ui))
        return -1;
    w->diag_view[0] = ad;
    w->diag_view[1] = ld;
    w->diag_view[2] = ud;
    pangulu_partition_features f;
    const int compact =
        model == PANGULU_PARTITION_EXACT_V4_2_ABCD && !trace && pangulu_partition_v42_fast_features_enabled();
    pp_stat adcol = {0, 0, 0, 0}, ldcol = {0, 0, 0, 0}, udrow = {0, 0, 0, 0};
    double total = -1;
    if (compact)
    {
        adcol = pp_stats(ad.cn, ad.cols);
        ldcol = pp_stats(ld.cn, ld.cols);
        udrow = pp_stats(ud.rn, ud.rows);
        double mac = 0, div = 0;
        int shared = ld.cols < ud.rows ? ld.cols : ud.rows;
        for (int x = 0; x < shared; x++)
        {
            double l = ld.cn[x] - 1, u = ud.rn[x] - 1;
            if (l < 0)
                l = 0;
            if (u < 0)
                u = 0;
            mac += l * u;
            div += l;
        }
        total = pangulu_partition_v42_predict_compact(PANGULU_PARTITION_GETRF, ad.rows, ad.nnz, 0, 0,
                                                      2 * mac + div, &adcol, &adcol, &adcol);
    }
    else
    {
        pp_capture(PANGULU_PARTITION_GETRF, &ad, 0, 0, &ld, &ud, &f);
        total = pangulu_partition_trace_predict(model, PANGULU_PARTITION_GETRF, &f, trace);
    }
    if (total < 0)
        return -1;
    memset(w->lv, 0, (size_t)suffix_blocks * sizeof(*w->lv));
    memset(w->uv, 0, (size_t)suffix_blocks * sizeof(*w->uv));
    memset(w->lh, 0, (size_t)suffix_blocks);
    memset(w->uh, 0, (size_t)suffix_blocks);
    const int diag = last - first;
    if (!PANGULU_PARTITION_LIGHT_FEATURES)
        return -1;
    for (int q = 0; q < suffix_blocks; q++)
    {
        int b0 = (int)suffix_ptr[q], b1 = (int)suffix_ptr[q + 1];
        if (b0 < last || b1 <= b0)
            return -1;
        if (!ppv_workspace_reserve(&w->lws[q], (size_t)(b1 - b0), (size_t)diag) ||
            (!symmetry_reuse && !ppv_workspace_reserve(&w->uws[q], (size_t)diag, (size_t)(b1 - b0))))
            return -1;
        w->lv[q].rows = b1 - b0;
        w->lv[q].cols = diag;
        w->lv[q].rn = w->lws[q].rn;
        w->lv[q].cn = w->lws[q].cn;
        w->uv[q].rows = diag;
        w->uv[q].cols = b1 - b0;
        if (symmetry_reuse)
        {
            w->uv[q].rn = w->lv[q].cn;
            w->uv[q].cn = w->lv[q].rn;
        }
        else
        {
            w->uv[q].rn = w->uws[q].rn;
            w->uv[q].cn = w->uws[q].cn;
        }
        memset(w->lv[q].rn, 0, (size_t)(b1 - b0) * sizeof(*w->lv[q].rn));
        memset(w->lv[q].cn, 0, (size_t)diag * sizeof(*w->lv[q].cn));
        if (!symmetry_reuse)
        {
            memset(w->uv[q].rn, 0, (size_t)diag * sizeof(*w->uv[q].rn));
            memset(w->uv[q].cn, 0, (size_t)(b1 - b0) * sizeof(*w->uv[q].cn));
        }
    }
    /* One CSC traversal distributes L entries to their mixed suffix rows. */
    const int sorted_panel_fast = pangulu_partition_sorted_panel_fast_enabled();
    const int sorted_panel_cursor = sorted_panel_fast && pangulu_partition_sorted_panel_cursor_enabled();
    const int suffix_limit = suffix_blocks > 0 ? (int)suffix_ptr[suffix_blocks] : last;
    for (int col = first; col < last; col++)
    {
        int_t z0 = sorted_panel_fast ? pangulu_partition_sorted_lower_bound(li, lp[col], lp[col + 1], last)
                                     : lp[col];
        int_t z1 = sorted_panel_fast
                       ? pangulu_partition_sorted_lower_bound(li, lp[col], lp[col + 1], suffix_limit)
                       : lp[col + 1];
        int sorted_q = 0;
        if (sorted_panel_cursor && z0 < z1 && suffix_blocks > 0)
        {
            int row = li[z0], lo = 0, hi = suffix_blocks;
            while (lo + 1 < hi)
            {
                int mid = (lo + hi) / 2;
                if (row < (int)suffix_ptr[mid])
                    hi = mid;
                else
                    lo = mid;
            }
            sorted_q = lo;
        }
        for (int_t z = z0; z < z1; z++)
        {
            int row = li[z];
            if (suffix_blocks <= 0 || row < last || row >= (int)suffix_ptr[suffix_blocks])
                continue;
            int q;
            if (sorted_panel_cursor)
            {
                while (sorted_q + 1 < suffix_blocks && row >= (int)suffix_ptr[sorted_q + 1])
                    sorted_q++;
                q = sorted_q;
            }
            else
            {
                int lo = 0, hi = suffix_blocks;
                while (lo + 1 < hi)
                {
                    int mid = (lo + hi) / 2;
                    if (row < (int)suffix_ptr[mid])
                        hi = mid;
                    else
                        lo = mid;
                }
                q = lo;
            }
            int b0 = (int)suffix_ptr[q], b1 = (int)suffix_ptr[q + 1];
            if (row < b0 || row >= b1)
                continue;
            pangulu_partition_view *v = &w->lv[q];
            v->rn[row - b0]++;
            v->cn[col - first]++;
            v->nnz++;
        }
    }
    /* U[D,S]=L[S,D]^T.  Alias the transposed L-panel count vectors in symmetry
     * mode; keep the materialized U traversal as a runtime A/B fallback. */
    if (symmetry_reuse)
    {
        for (int q = 0; q < suffix_blocks; q++)
            w->uv[q].nnz = w->lv[q].nnz;
    }
    else
        for (int q = 0; q < suffix_blocks; q++)
        {
            int b0 = (int)suffix_ptr[q], b1 = (int)suffix_ptr[q + 1];
            pangulu_partition_view *v = &w->uv[q];
            for (int col = b0; col < b1; col++)
            {
                int_t z0 = sorted_panel_fast
                               ? pangulu_partition_sorted_lower_bound(ui, up[col], up[col + 1], first)
                               : up[col];
                int_t z1 = sorted_panel_fast
                               ? pangulu_partition_sorted_lower_bound(ui, up[col], up[col + 1], last)
                               : up[col + 1];
                for (int_t z = z0; z < z1; z++)
                {
                    int row = ui[z];
                    if (row < first || row >= last)
                        continue;
                    v->rn[row - first]++;
                    v->cn[col - b0]++;
                    v->nnz++;
                }
            }
        }
    const int panel_batch =
        compact && pangulu_partition_v42_batch_enabled() && pangulu_partition_v42_panel_batch_enabled();
    if (panel_batch)
    {
        memset(w->g_features, 0, (size_t)suffix_blocks * 10 * sizeof(*w->g_features));
        memset(w->t_features, 0, (size_t)suffix_blocks * 10 * sizeof(*w->t_features));
    }
    for (int q = 0; q < suffix_blocks; q++)
    {
        w->lh[q] = w->lv[q].nnz > 0;
        w->uh[q] = w->uv[q].nnz > 0;
        if (w->lh[q])
        {
            w->lrow[q] = pp_stats(w->lv[q].rn, w->lv[q].rows);
            w->lcol[q] = pp_stats(w->lv[q].cn, w->lv[q].cols);
        }
        if (w->uh[q])
        {
            if (symmetry_reuse)
            {
                w->urow[q] = w->lcol[q];
                w->ucol[q] = w->lrow[q];
            }
            else
            {
                w->urow[q] = pp_stats(w->uv[q].rn, w->uv[q].rows);
                w->ucol[q] = pp_stats(w->uv[q].cn, w->uv[q].cols);
            }
        }
        if (w->uh[q])
        {
            double z;
            if (compact)
            {
                double mac = 0;
                for (int x = 0; x < w->uv[q].rows; x++)
                {
                    double z0 = (x < ld.cols) ? ld.cn[x] - 1 : 0;
                    if (z0 < 0)
                        z0 = 0;
                    mac += z0 * w->uv[q].rn[x];
                }
                if (panel_batch)
                {
                    if (!pangulu_partition_v42_fill_compact_features(
                            PANGULU_PARTITION_GESSM, w->uv[q].cols, w->uv[q].nnz, ld.nnz, 0, 2 * mac,
                            &w->ucol[q], &ldcol, &adcol, w->g_features + (size_t)q * 10))
                        return -1;
                    z = 0;
                }
                else
                    z = pangulu_partition_v42_predict_compact(PANGULU_PARTITION_GESSM, w->uv[q].cols,
                                                              w->uv[q].nnz, ld.nnz, 0, 2 * mac, &w->ucol[q],
                                                              &ldcol, &adcol);
            }
            else
            {
                pp_capture(PANGULU_PARTITION_GESSM, &w->uv[q], &ld, 0, &w->uv[q], 0, &f);
                z = pangulu_partition_trace_predict(model, PANGULU_PARTITION_GESSM, &f, trace);
            }
            if (z < 0)
                return -1;
            if (!panel_batch)
                total += z;
        }
        if (w->lh[q])
        {
            double z;
            if (compact)
            {
                double mac = 0;
                for (int x = 0; x < w->lv[q].cols; x++)
                {
                    double z0 = (x < ud.rows) ? ud.rn[x] - 1 : 0;
                    if (z0 < 0)
                        z0 = 0;
                    mac += z0 * w->lv[q].cn[x];
                }
                if (panel_batch)
                {
                    if (!pangulu_partition_v42_fill_compact_features(
                            PANGULU_PARTITION_TSTRF, w->lv[q].rows, w->lv[q].nnz, ud.nnz, 0,
                            2 * mac + w->lv[q].nnz, &w->lrow[q], &udrow, &adcol,
                            w->t_features + (size_t)q * 10))
                        return -1;
                    z = 0;
                }
                else
                    z = pangulu_partition_v42_predict_compact(PANGULU_PARTITION_TSTRF, w->lv[q].rows,
                                                              w->lv[q].nnz, ud.nnz, 0, 2 * mac + w->lv[q].nnz,
                                                              &w->lrow[q], &udrow, &adcol);
            }
            else
            {
                pp_capture(PANGULU_PARTITION_TSTRF, &w->lv[q], &ud, 0, &w->lv[q], 0, &f);
                z = pangulu_partition_trace_predict(model, PANGULU_PARTITION_TSTRF, &f, trace);
            }
            if (z < 0)
                return -1;
            if (!panel_batch)
                total += z;
        }
    }
    if (panel_batch)
    {
        if (!pangulu_partition_v42_predict_kernel_batch(PANGULU_PARTITION_GESSM, w->g_features,
                                                        (size_t)suffix_blocks, w->g_predictions) ||
            !pangulu_partition_v42_predict_kernel_batch(PANGULU_PARTITION_TSTRF, w->t_features,
                                                        (size_t)suffix_blocks, w->t_predictions))
            return -1;
        for (int q = 0; q < suffix_blocks; q++)
        {
            if (w->uh[q])
                total += w->g_predictions[q];
            if (w->lh[q])
                total += w->t_predictions[q];
        }
    }
    return total;
}

static inline int pangulu_partition_greedy_joint_shadow_cost(
    int first, int last, int first_suffix_end, const int_t *suffix_ptr, int suffix_blocks, int blocks, int p,
    int n, const int_t *lp, const idx_int *li, const int_t *up, const idx_int *ui, const int_t *lcell,
    const int_t *ucell, pangulu_partition_mixed_workspace *keep_ws,
    pangulu_partition_mixed_workspace *merge_ws, pangulu_partition_feature_trace *keep_trace,
    pangulu_partition_feature_trace *merge_trace, double *keep_total, double *merge_total)
{
    double kt = pangulu_partition_joint_prepare(first, last, suffix_ptr, suffix_blocks, blocks, p, n, lp, li,
                                                up, ui, lcell, ucell, keep_ws, keep_trace);
    double mt =
        pangulu_partition_joint_prepare(first, first_suffix_end, suffix_ptr + 1, suffix_blocks - 1, blocks, p,
                                        n, lp, li, up, ui, lcell, ucell, merge_ws, merge_trace);
    if (kt < 0 || mt < 0)
        return 0;
    pangulu_partition_features f;
    for (int r = 0; r < suffix_blocks; r++)
        for (int c = 0; c < suffix_blocks; c++)
        {
            int keep_active = keep_ws->lh[r] && keep_ws->uh[c];
            int merge_active = r > 0 && c > 0 && merge_ws->lh[r - 1] && merge_ws->uh[c - 1];
            if (!keep_active && !merge_active)
                continue;
            int r0 = (int)suffix_ptr[r], r1 = (int)suffix_ptr[r + 1];
            int c0 = (int)suffix_ptr[c], c1 = (int)suffix_ptr[c + 1];
            int_t an = pangulu_partition_mixed_cell_sum(lcell, blocks, p, n, r0, r1, c0, c1) +
                       pangulu_partition_mixed_cell_sum(ucell, blocks, p, n, r0, r1, c0, c1);
            if (an <= 0)
                continue;
            pangulu_partition_view av;
            memset(&av, 0, sizeof(av));
            if (!ppv_build_workspace(&av, &keep_ws->av, r0, r1, c0, c1, lp, li, up, ui, 0))
                return 0;
            if (av.nnz <= 0)
                continue;
            if (keep_active)
            {
                pp_capture(PANGULU_PARTITION_SSSSM_DENSE, &av, &keep_ws->lv[r], &keep_ws->uv[c], &av, 0, &f);
                double z = pangulu_partition_trace_predict(PANGULU_PARTITION_SSSSM_DENSE, &f, keep_trace);
                if (z < 0)
                    return 0;
                kt += z;
            }
            if (merge_active)
            {
                pp_capture(PANGULU_PARTITION_SSSSM_DENSE, &av, &merge_ws->lv[r - 1], &merge_ws->uv[c - 1],
                           &av, 0, &f);
                double z = pangulu_partition_trace_predict(PANGULU_PARTITION_SSSSM_DENSE, &f, merge_trace);
                if (z < 0)
                    return 0;
                mt += z;
            }
        }
    *keep_total = kt;
    *merge_total = mt;
    return 1;
}
static inline double pangulu_partition_greedy_cached_layer_cost(
    enum pangulu_partition_exact_model model, int first, int last, const int_t *suffix_ptr, int suffix_blocks,
    int blocks, int p, int n, const int_t *lp, const idx_int *li, const int_t *up, const idx_int *ui,
    pangulu_partition_interval_cache *cache, pangulu_partition_mixed_workspace *w,
    pangulu_partition_feature_trace *trace)
{
    double total = pangulu_partition_joint_prepare_cached(model, first, last, suffix_ptr, suffix_blocks,
                                                          blocks, p, n, lp, li, up, ui, cache, w, trace);
    if (total < 0)
        return -1;
    pangulu_partition_features f;
    const int compact =
        model == PANGULU_PARTITION_EXACT_V4_2_ABCD && !trace && pangulu_partition_v42_fast_features_enabled();
    for (int r = 0; r < suffix_blocks; r++)
        if (w->lh[r])
            for (int col = 0; col < suffix_blocks; col++)
                if (w->uh[col])
                {
                    int r0 = (int)suffix_ptr[r], r1 = (int)suffix_ptr[r + 1], c0 = (int)suffix_ptr[col],
                        c1 = (int)suffix_ptr[col + 1];
                    int_t an = pangulu_partition_interval_cell_sum(cache, 0, r0, r1, c0, c1) +
                               pangulu_partition_interval_cell_sum(cache, 1, r0, r1, c0, c1);
                    if (an <= 0)
                        continue;
                    pangulu_partition_interval_entry *a =
                        pangulu_partition_interval_get(cache, r0, r1, c0, c1, lp, li, up, ui, &w->av);
                    if (!a || a->nnz <= 0)
                        continue;
                    double z;
                    if (compact)
                        z = pangulu_partition_v42_predict_ssssm_interval_compact(a, &w->lv[r], &w->uv[col],
                                                                                 &w->lcol[r], &w->ucol[col]);
                    else
                    {
                        pangulu_partition_capture_ssssm_interval(a, &w->lv[r], &w->uv[col], &w->lrow[r],
                                                                 &w->lcol[r], &w->urow[col], &w->ucol[col],
                                                                 &f);
                        z = pangulu_partition_trace_predict(model, PANGULU_PARTITION_SSSSM_DENSE, &f, trace);
                    }
                    if (z < 0)
                        return -1;
                    total += z;
                }
    return total;
}

/* Reusable prediction buffers allow task-parallel inference without changing
 * the original row-major floating-point accumulation order. */
static inline int pangulu_partition_task_buffer_reserve(pangulu_partition_mixed_workspace *w, size_t need)
{
    if (need <= w->task_cap)
        return 1;
    double *x = (double *)realloc(w->task_pred, need * sizeof(*x));
    if (!x)
        return 0;
    w->task_pred = x;
    w->task_cap = need;
    return 1;
}
static inline int pangulu_partition_task_threads(int work)
{
    const char *e = getenv("PANGULU_PARTITION_BACKWARD_TASK_THREADS");
    int t = e && *e ? atoi(e) : 1;
    if (t < 1)
        t = 1;
    if (t > 8)
        t = 8;
    if (work < 64)
        t = 1;
    return t;
}
static inline int pangulu_partition_cache_threads(int work)
{
    const char *e = getenv("PANGULU_PARTITION_BACKWARD_CACHE_THREADS");
    /* Exact parallel construction is opt-in: concurrent CSC scans are often
     * memory-bandwidth bound and can be slower than the deterministic serial path. */
    int t = e && *e ? atoi(e) : 1;
    if (t < 1)
        t = 1;
    if (t > 8)
        t = 8;
    if (work < 8)
        t = 1;
    return t;
}

/* Exact compact SSSSM tail for v4.2.  Only structurally nonempty task pairs
 * are retained, but their prediction accumulation remains row-major. */
static inline int pangulu_partition_v42_batch_ssssm_tail(
    const int_t *suffix_ptr, int suffix_blocks, const int_t *lp, const idx_int *li, const int_t *up,
    const idx_int *ui, pangulu_partition_interval_cache *cache, pangulu_partition_mixed_workspace *keep_ws,
    pangulu_partition_mixed_workspace *merge_ws, double *keep_total, double *merge_total)
{
    size_t pairs = 0, missing = 0, keep_tasks = 0, merge_tasks = 0;
    for (int r = 0; r < suffix_blocks; r++)
    {
        const int keep_row = keep_ws->lh[r], merge_row = r > 0 && merge_ws->lh[r - 1];
        if (!keep_row && !merge_row)
            continue;
        for (int col = 0; col < suffix_blocks; col++)
        {
            const int keep_active = keep_row && keep_ws->uh[col];
            const int merge_active = merge_row && col > 0 && merge_ws->uh[col - 1];
            if (!keep_active && !merge_active)
                continue;
            int r0 = (int)suffix_ptr[r], r1 = (int)suffix_ptr[r + 1], c0 = (int)suffix_ptr[col],
                c1 = (int)suffix_ptr[col + 1];
            int_t an = pangulu_partition_interval_cell_sum(cache, 0, r0, r1, c0, c1) +
                       pangulu_partition_interval_cell_sum(cache, 1, r0, r1, c0, c1);
            if (an <= 0)
                continue;
            if (!pangulu_partition_interval_active_reserve(cache, pairs + 1))
                return 0;
            pangulu_partition_active_pair *p = &cache->active[pairs++];
            memset(p, 0, sizeof(*p));
            p->r = r;
            p->col = col;
            p->keep_active = (unsigned char)keep_active;
            p->merge_active = (unsigned char)merge_active;
            if (keep_active)
                p->keep_index = keep_tasks++;
            if (merge_active)
                p->merge_index = merge_tasks++;
            pangulu_partition_interval_entry *a = pangulu_partition_interval_lookup(cache, r0, r1, c0, c1);
            if (a)
            {
                cache->hits++;
                continue;
            }
            cache->misses++;
            if (!pangulu_partition_interval_pending_reserve(cache, missing + 1))
                return 0;
            pangulu_partition_interval_entry *e = &cache->pending[missing++];
            memset(e, 0, sizeof(*e));
            e->r0 = r0;
            e->r1 = r1;
            e->c0 = c0;
            e->c1 = c1;
            e->used = 2;
        }
    }
    if (pairs == 0)
    {
        return 1;
    }
    int cache_threads = pangulu_partition_cache_threads((int)missing);
    double cache_t0 = pangulu_partition_greedy_clock();
#pragma omp parallel for if (cache_threads > 1) num_threads(cache_threads) schedule(static)
    for (size_t q = 0; q < missing; q++)
    {
        pangulu_partition_interval_entry *e = &cache->pending[q];
        int tid = omp_get_thread_num();
        (void)tid;
        pangulu_partition_interval_build_entry_v42(e, e->r0, e->r1, e->c0, e->c1, lp, li, up, ui);
    }
    for (size_t q = 0; q < missing; q++)
        if (cache->pending[q].used != 1 ||
            !pangulu_partition_interval_insert_built(cache, &cache->pending[q]))
            return 0;
    if (missing)
        cache->build_seconds += pangulu_partition_greedy_clock() - cache_t0;
    const size_t width = (size_t)pangulu_partition_xgb_v4_2_feature_count[PANGULU_PARTITION_SSSSM_DENSE];
    if (!pangulu_partition_double_reserve(&cache->keep_features, &cache->keep_feature_cap,
                                          keep_tasks * width) ||
        !pangulu_partition_double_reserve(&cache->merge_features, &cache->merge_feature_cap,
                                          merge_tasks * width) ||
        !pangulu_partition_double_reserve(&cache->keep_predictions, &cache->keep_prediction_cap,
                                          keep_tasks) ||
        !pangulu_partition_double_reserve(&cache->merge_predictions, &cache->merge_prediction_cap,
                                          merge_tasks))
        return 0;
    for (size_t q = 0; q < pairs; q++)
    {
        pangulu_partition_active_pair *p = &cache->active[q];
        int r = p->r, col = p->col, r0 = (int)suffix_ptr[r], r1 = (int)suffix_ptr[r + 1],
            c0 = (int)suffix_ptr[col], c1 = (int)suffix_ptr[col + 1];
        p->entry = pangulu_partition_interval_lookup(cache, r0, r1, c0, c1);
        if (!p->entry || p->entry->nnz <= 0)
            return 0;
        if (p->keep_active && !pangulu_partition_v42_fill_ssssm_interval_features(
                                  p->entry, &keep_ws->lv[r], &keep_ws->uv[col], &keep_ws->lcol[r],
                                  &keep_ws->ucol[col], cache->keep_features + p->keep_index * width))
            return 0;
        if (p->merge_active &&
            !pangulu_partition_v42_fill_ssssm_interval_features(
                p->entry, &merge_ws->lv[r - 1], &merge_ws->uv[col - 1], &merge_ws->lcol[r - 1],
                &merge_ws->ucol[col - 1], cache->merge_features + p->merge_index * width))
            return 0;
    }
    pangulu_partition_v42_predict_ssssm_batch(cache->keep_features, keep_tasks, cache->keep_predictions);
    pangulu_partition_v42_predict_ssssm_batch(cache->merge_features, merge_tasks, cache->merge_predictions);
    double kt = *keep_total, mt = *merge_total;
    for (size_t q = 0; q < pairs; q++)
    {
        pangulu_partition_active_pair *p = &cache->active[q];
        if (p->keep_active)
            kt += cache->keep_predictions[p->keep_index];
        if (p->merge_active)
            mt += cache->merge_predictions[p->merge_index];
    }
    *keep_total = kt;
    *merge_total = mt;
    return 1;
}

/* Production candidate evaluator: keep and merge panels use independent
 * reusable workspaces, while invariant suffix/suffix A summaries persist
 * across boundaries.  Per-candidate accumulation order matches the reference. */
static inline int pangulu_partition_zero_view(pangulu_partition_view *v, ppv_workspace_slot *w, int rows,
                                              int cols)
{
    if (rows < 0 || cols < 0 || !ppv_workspace_reserve(w, (size_t)rows, (size_t)cols))
        return 0;
    memset(v, 0, sizeof(*v));
    v->rows = rows;
    v->cols = cols;
    v->rn = w->rn;
    v->cn = w->cn;
    memset(v->rn, 0, (size_t)rows * sizeof(*v->rn));
    memset(v->cn, 0, (size_t)cols * sizeof(*v->cn));
    return 1;
}

/* Form [current | finalized suffix-first] without rescanning symbolic CSC.
 * keep_ws contains current-to-suffix panels; state_ws retains the finalized
 * suffix-first diagonal and its panels to the remaining suffix. */
static inline double pangulu_partition_merge_prepare_from_state(
    enum pangulu_partition_exact_model model, int first, int last, const int_t *suffix_ptr, int suffix_blocks,
    pangulu_partition_mixed_workspace *keep_ws, pangulu_partition_mixed_workspace *state_ws,
    pangulu_partition_mixed_workspace *merge_ws, pangulu_partition_feature_trace *trace)
{
    if (!suffix_ptr || suffix_blocks < 1 || !keep_ws || !state_ws || !merge_ws || last != (int)suffix_ptr[0])
        return -1;
    const int kdim = last - first, fdim = (int)(suffix_ptr[1] - suffix_ptr[0]), mdim = kdim + fdim,
              tail = suffix_blocks - 1;
    pangulu_partition_view *ka = &keep_ws->diag_view[0], *kl = &keep_ws->diag_view[1],
                           *ku = &keep_ws->diag_view[2];
    pangulu_partition_view *fa = &state_ws->diag_view[0], *fl = &state_ws->diag_view[1],
                           *fu = &state_ws->diag_view[2];
    pangulu_partition_view *cross = &keep_ws->lv[0];
    if (kdim <= 0 || fdim <= 0 || ka->rows != kdim || fa->rows != fdim || cross->rows != fdim ||
        cross->cols != kdim)
        return -1;
    pangulu_partition_view *ma = &merge_ws->diag_view[0], *ml = &merge_ws->diag_view[1],
                           *mu = &merge_ws->diag_view[2];
    if (!pangulu_partition_zero_view(ma, &merge_ws->diag[0], mdim, mdim) ||
        !pangulu_partition_zero_view(ml, &merge_ws->diag[1], mdim, mdim) ||
        !pangulu_partition_zero_view(mu, &merge_ws->diag[2], mdim, mdim))
        return -1;
    for (int x = 0; x < kdim; x++)
    {
        ml->rn[x] = kl->rn[x];
        ml->cn[x] = kl->cn[x] + cross->cn[x];
        mu->rn[x] = ku->rn[x] + cross->cn[x];
        mu->cn[x] = ku->cn[x];
        ma->rn[x] = ka->rn[x] + cross->cn[x];
        ma->cn[x] = ka->cn[x] + cross->cn[x];
    }
    for (int x = 0; x < fdim; x++)
    {
        ml->rn[kdim + x] = fl->rn[x] + cross->rn[x];
        ml->cn[kdim + x] = fl->cn[x];
        mu->rn[kdim + x] = fu->rn[x];
        mu->cn[kdim + x] = fu->cn[x] + cross->rn[x];
        ma->rn[kdim + x] = fa->rn[x] + cross->rn[x];
        ma->cn[kdim + x] = fa->cn[x] + cross->rn[x];
    }
    ml->nnz = kl->nnz + cross->nnz + fl->nnz;
    mu->nnz = ku->nnz + cross->nnz + fu->nnz;
    ma->nnz = ka->nnz + 2 * cross->nnz + fa->nnz;
    pangulu_partition_features f;
    const int compact =
        model == PANGULU_PARTITION_EXACT_V4_2_ABCD && !trace && pangulu_partition_v42_fast_features_enabled();
    pp_stat adcol = pp_stats(ma->cn, ma->cols), ldcol = pp_stats(ml->cn, ml->cols),
            udrow = pp_stats(mu->rn, mu->rows);
    double total = -1;
    if (compact)
    {
        double mac = 0, div = 0;
        for (int x = 0; x < mdim; x++)
        {
            double l = ml->cn[x] - 1, u = mu->rn[x] - 1;
            if (l < 0)
                l = 0;
            if (u < 0)
                u = 0;
            mac += l * u;
            div += l;
        }
        total = pangulu_partition_v42_predict_compact(PANGULU_PARTITION_GETRF, mdim, ma->nnz, 0, 0,
                                                      2 * mac + div, &adcol, &adcol, &adcol);
    }
    else
    {
        pp_capture(PANGULU_PARTITION_GETRF, ma, 0, 0, ml, mu, &f);
        total = pangulu_partition_trace_predict(model, PANGULU_PARTITION_GETRF, &f, trace);
    }
    if (total < 0)
        return -1;
    memset(merge_ws->lv, 0, (size_t)tail * sizeof(*merge_ws->lv));
    memset(merge_ws->uv, 0, (size_t)tail * sizeof(*merge_ws->uv));
    memset(merge_ws->lh, 0, (size_t)tail);
    memset(merge_ws->uh, 0, (size_t)tail);
    memset(merge_ws->g_predictions, 0, (size_t)tail * sizeof(*merge_ws->g_predictions));
    memset(merge_ws->t_predictions, 0, (size_t)tail * sizeof(*merge_ws->t_predictions));
    int panel_ok = 1, panel_threads = compact ? pangulu_partition_cache_threads(tail) : 1;
#pragma omp parallel for num_threads(panel_threads) schedule(static) if (panel_threads > 1)
    for (int q = 0; q < tail; q++)
    {
        pangulu_partition_view *k = &keep_ws->lv[q + 1], *s = &state_ws->lv[q], *d = &merge_ws->lv[q],
                               *u = &merge_ws->uv[q];
        if (k->rows != s->rows || k->cols != kdim || s->cols != fdim ||
            !pangulu_partition_zero_view(d, &merge_ws->lws[q], k->rows, mdim))
        {
#pragma omp atomic write
            panel_ok = 0;
            continue;
        }
        for (int r = 0; r < d->rows; r++)
            d->rn[r] = k->rn[r] + s->rn[r];
        memcpy(d->cn, k->cn, (size_t)kdim * sizeof(*d->cn));
        memcpy(d->cn + kdim, s->cn, (size_t)fdim * sizeof(*d->cn));
        d->nnz = k->nnz + s->nnz;
        memset(u, 0, sizeof(*u));
        u->rows = mdim;
        u->cols = d->rows;
        u->rn = d->cn;
        u->cn = d->rn;
        u->nnz = d->nnz;
        merge_ws->lh[q] = merge_ws->uh[q] = d->nnz > 0;
        if (d->nnz > 0)
        {
            merge_ws->lrow[q] = pp_stats(d->rn, d->rows);
            merge_ws->lcol[q] = pp_stats(d->cn, d->cols);
            merge_ws->urow[q] = merge_ws->lcol[q];
            merge_ws->ucol[q] = merge_ws->lrow[q];
        }
        double gz = 0, tz = 0;
        pangulu_partition_features pf;
        if (merge_ws->uh[q])
        {
            if (compact)
            {
                double mac = 0;
                for (int x = 0; x < mdim; x++)
                {
                    double t = ml->cn[x] - 1;
                    if (t < 0)
                        t = 0;
                    mac += t * u->rn[x];
                }
                gz = pangulu_partition_v42_predict_compact(PANGULU_PARTITION_GESSM, u->cols, u->nnz, ml->nnz,
                                                           0, 2 * mac, &merge_ws->ucol[q], &ldcol, &adcol);
            }
            else
            {
                pp_capture(PANGULU_PARTITION_GESSM, u, ml, 0, u, 0, &pf);
                gz = pangulu_partition_trace_predict(model, PANGULU_PARTITION_GESSM, &pf, trace);
            }
        }
        if (gz < 0)
        {
#pragma omp atomic write
            panel_ok = 0;
            continue;
        }
        if (merge_ws->lh[q])
        {
            if (compact)
            {
                double mac = 0;
                for (int x = 0; x < mdim; x++)
                {
                    double t = mu->rn[x] - 1;
                    if (t < 0)
                        t = 0;
                    mac += t * d->cn[x];
                }
                tz = pangulu_partition_v42_predict_compact(PANGULU_PARTITION_TSTRF, d->rows, d->nnz, mu->nnz,
                                                           0, 2 * mac + d->nnz, &merge_ws->lrow[q], &udrow,
                                                           &adcol);
            }
            else
            {
                pp_capture(PANGULU_PARTITION_TSTRF, d, mu, 0, d, 0, &pf);
                tz = pangulu_partition_trace_predict(model, PANGULU_PARTITION_TSTRF, &pf, trace);
            }
        }
        if (tz < 0)
        {
#pragma omp atomic write
            panel_ok = 0;
            continue;
        }
        merge_ws->g_predictions[q] = gz;
        merge_ws->t_predictions[q] = tz;
    }
    if (!panel_ok)
        return -1;
    for (int q = 0; q < tail; q++)
    {
        if (merge_ws->uh[q])
            total += merge_ws->g_predictions[q];
        if (merge_ws->lh[q])
            total += merge_ws->t_predictions[q];
    }
    return total;
}

static inline int pangulu_partition_greedy_joint_state_cost(
    enum pangulu_partition_exact_model model, int first, int last, const int_t *suffix_ptr, int suffix_blocks,
    int blocks, int p, int n, const int_t *lp, const idx_int *li, const int_t *up, const idx_int *ui,
    pangulu_partition_interval_cache *cache, pangulu_partition_mixed_workspace *state_ws,
    pangulu_partition_mixed_workspace *keep_ws, pangulu_partition_mixed_workspace *merge_ws,
    pangulu_partition_feature_trace *keep_trace, pangulu_partition_feature_trace *merge_trace,
    double *keep_total, double *merge_total)
{
    double kt = pangulu_partition_joint_prepare_cached(model, first, last, suffix_ptr, suffix_blocks, blocks,
                                                       p, n, lp, li, up, ui, cache, keep_ws, keep_trace);
    double mt = pangulu_partition_merge_prepare_from_state(model, first, last, suffix_ptr, suffix_blocks,
                                                           keep_ws, state_ws, merge_ws, merge_trace);
    if (kt < 0 || mt < 0)
        return 0;
    const int compact = model == PANGULU_PARTITION_EXACT_V4_2_ABCD && !keep_trace && !merge_trace &&
                        pangulu_partition_v42_fast_features_enabled();
    if (compact && pangulu_partition_v42_batch_enabled())
        return pangulu_partition_v42_batch_ssssm_tail(suffix_ptr, suffix_blocks, lp, li, up, ui, cache,
                                                      keep_ws, merge_ws, &kt, &mt) &&
               ((*keep_total = kt), (*merge_total = mt), 1);
    pangulu_partition_features f;
    for (int r = 0; r < suffix_blocks; r++)
        for (int col = 0; col < suffix_blocks; col++)
        {
            const int keep_active = keep_ws->lh[r] && keep_ws->uh[col],
                      merge_active = r > 0 && col > 0 && merge_ws->lh[r - 1] && merge_ws->uh[col - 1];
            if (!keep_active && !merge_active)
                continue;
            int r0 = (int)suffix_ptr[r], r1 = (int)suffix_ptr[r + 1], c0 = (int)suffix_ptr[col],
                c1 = (int)suffix_ptr[col + 1];
            int_t an = pangulu_partition_interval_cell_sum(cache, 0, r0, r1, c0, c1) +
                       pangulu_partition_interval_cell_sum(cache, 1, r0, r1, c0, c1);
            if (an <= 0)
                continue;
            pangulu_partition_interval_entry *a =
                pangulu_partition_interval_get(cache, r0, r1, c0, c1, lp, li, up, ui, &keep_ws->av);
            if (!a || a->nnz <= 0)
                continue;
            if (keep_active)
            {
                pangulu_partition_capture_ssssm_interval(a, &keep_ws->lv[r], &keep_ws->uv[col],
                                                         &keep_ws->lrow[r], &keep_ws->lcol[r],
                                                         &keep_ws->urow[col], &keep_ws->ucol[col], &f);
                double z =
                    pangulu_partition_trace_predict(model, PANGULU_PARTITION_SSSSM_DENSE, &f, keep_trace);
                if (z < 0)
                    return 0;
                kt += z;
            }
            if (merge_active)
            {
                pangulu_partition_capture_ssssm_interval(
                    a, &merge_ws->lv[r - 1], &merge_ws->uv[col - 1], &merge_ws->lrow[r - 1],
                    &merge_ws->lcol[r - 1], &merge_ws->urow[col - 1], &merge_ws->ucol[col - 1], &f);
                double z =
                    pangulu_partition_trace_predict(model, PANGULU_PARTITION_SSSSM_DENSE, &f, merge_trace);
                if (z < 0)
                    return 0;
                mt += z;
            }
        }
    *keep_total = kt;
    *merge_total = mt;
    return 1;
}

static inline int pangulu_partition_greedy_joint_cached_cost(
    enum pangulu_partition_exact_model model, int first, int last, int first_suffix_end,
    const int_t *suffix_ptr, int suffix_blocks, int blocks, int p, int n, const int_t *lp, const idx_int *li,
    const int_t *up, const idx_int *ui, pangulu_partition_interval_cache *cache,
    pangulu_partition_mixed_workspace *keep_ws, pangulu_partition_mixed_workspace *merge_ws,
    pangulu_partition_feature_trace *keep_trace, pangulu_partition_feature_trace *merge_trace,
    double *keep_total, double *merge_total)
{
    double kt = -1, mt = -1;
#pragma omp parallel sections num_threads(2)
    {
#pragma omp section
        kt = pangulu_partition_joint_prepare_cached(model, first, last, suffix_ptr, suffix_blocks, blocks, p,
                                                    n, lp, li, up, ui, cache, keep_ws, keep_trace);
#pragma omp section
        mt = pangulu_partition_joint_prepare_cached(model, first, first_suffix_end, suffix_ptr + 1,
                                                    suffix_blocks - 1, blocks, p, n, lp, li, up, ui, cache,
                                                    merge_ws, merge_trace);
    }
    if (kt < 0 || mt < 0)
        return 0;
    const int compact = model == PANGULU_PARTITION_EXACT_V4_2_ABCD && !keep_trace && !merge_trace &&
                        pangulu_partition_v42_fast_features_enabled();
    if (compact && pangulu_partition_v42_batch_enabled())
        return pangulu_partition_v42_batch_ssssm_tail(suffix_ptr, suffix_blocks, lp, li, up, ui, cache,
                                                      keep_ws, merge_ws, &kt, &mt) &&
               ((*keep_total = kt), (*merge_total = mt), 1);
    const size_t work = (size_t)suffix_blocks * suffix_blocks;
    if (!pangulu_partition_task_buffer_reserve(keep_ws, work) ||
        !pangulu_partition_task_buffer_reserve(merge_ws, work))
        return 0;
    memset(keep_ws->task_pred, 0, work * sizeof(*keep_ws->task_pred));
    memset(merge_ws->task_pred, 0, work * sizeof(*merge_ws->task_pred));
    /* Identify misses in row-major order.  Build them independently, then insert
     * in the same fixed order so thread scheduling cannot affect the cache. */
    if (!pangulu_partition_interval_pending_reserve(cache, work))
        return 0;
    memset(cache->pending, 0, work * sizeof(*cache->pending));
    size_t missing = 0;
    for (size_t idx = 0; idx < work; idx++)
    {
        int r = (int)(idx / suffix_blocks), col = (int)(idx % suffix_blocks);
        int keep_active = keep_ws->lh[r] && keep_ws->uh[col];
        int merge_active = r > 0 && col > 0 && merge_ws->lh[r - 1] && merge_ws->uh[col - 1];
        if (!keep_active && !merge_active)
            continue;
        int r0 = (int)suffix_ptr[r], r1 = (int)suffix_ptr[r + 1], c0 = (int)suffix_ptr[col],
            c1 = (int)suffix_ptr[col + 1];
        int_t an = pangulu_partition_interval_cell_sum(cache, 0, r0, r1, c0, c1) +
                   pangulu_partition_interval_cell_sum(cache, 1, r0, r1, c0, c1);
        if (an <= 0)
            continue;
        pangulu_partition_interval_entry *a = pangulu_partition_interval_lookup(cache, r0, r1, c0, c1);
        if (a)
        {
            cache->hits++;
            continue;
        }
        cache->misses++;
        pangulu_partition_interval_entry *e = &cache->pending[idx];
        e->r0 = r0;
        e->r1 = r1;
        e->c0 = c0;
        e->c1 = c1;
        e->used = 2;
        missing++;
    }
    int cache_threads = pangulu_partition_cache_threads((int)missing);
    double cache_t0 = pangulu_partition_greedy_clock();
#pragma omp parallel for if (cache_threads > 1) num_threads(cache_threads) schedule(static)
    for (size_t idx = 0; idx < work; idx++)
        if (cache->pending[idx].used == 2)
        {
            pangulu_partition_interval_entry *e = &cache->pending[idx];
            int tid = omp_get_thread_num();
            pangulu_partition_interval_build_entry(e, e->r0, e->r1, e->c0, e->c1, lp, li, up, ui,
                                                   &cache->build_ws[tid]);
        }
    for (size_t idx = 0; idx < work; idx++)
        if (cache->pending[idx].used)
        {
            if (cache->pending[idx].used != 1 ||
                !pangulu_partition_interval_insert_built(cache, &cache->pending[idx]))
                return 0;
        }
    if (missing)
        cache->build_seconds += pangulu_partition_greedy_clock() - cache_t0;
    int threads = pangulu_partition_task_threads((int)work);
    const char *parallel_env = getenv("PANGULU_PARTITION_BACKWARD_TASK_PARALLEL");
    if (parallel_env && *parallel_env && strcmp(parallel_env, "0") == 0)
        threads = 1;
    if (keep_trace || merge_trace)
        threads = 1;
#pragma omp parallel for if (threads > 1) num_threads(threads) schedule(static)
    for (size_t idx = 0; idx < work; idx++)
    {
        int r = (int)(idx / suffix_blocks), col = (int)(idx % suffix_blocks);
        int keep_active = keep_ws->lh[r] && keep_ws->uh[col];
        int merge_active = r > 0 && col > 0 && merge_ws->lh[r - 1] && merge_ws->uh[col - 1];
        if (!keep_active && !merge_active)
            continue;
        int r0 = (int)suffix_ptr[r], r1 = (int)suffix_ptr[r + 1], c0 = (int)suffix_ptr[col],
            c1 = (int)suffix_ptr[col + 1];
        int_t an = pangulu_partition_interval_cell_sum(cache, 0, r0, r1, c0, c1) +
                   pangulu_partition_interval_cell_sum(cache, 1, r0, r1, c0, c1);
        if (an <= 0)
            continue;
        pangulu_partition_interval_entry *a = pangulu_partition_interval_lookup(cache, r0, r1, c0, c1);
        if (!a || a->nnz <= 0)
        {
            keep_ws->task_pred[idx] = merge_ws->task_pred[idx] = -1;
            continue;
        }
        pangulu_partition_features f;
        if (keep_active)
        {
            if (compact)
                keep_ws->task_pred[idx] = pangulu_partition_v42_predict_ssssm_interval_compact(
                    a, &keep_ws->lv[r], &keep_ws->uv[col], &keep_ws->lcol[r], &keep_ws->ucol[col]);
            else
            {
                pangulu_partition_capture_ssssm_interval(a, &keep_ws->lv[r], &keep_ws->uv[col],
                                                         &keep_ws->lrow[r], &keep_ws->lcol[r],
                                                         &keep_ws->urow[col], &keep_ws->ucol[col], &f);
                keep_ws->task_pred[idx] =
                    keep_trace
                        ? pangulu_partition_trace_predict(model, PANGULU_PARTITION_SSSSM_DENSE, &f,
                                                          keep_trace)
                        : pangulu_partition_predict_exact_model(model, PANGULU_PARTITION_SSSSM_DENSE, &f);
            }
        }
        if (merge_active)
        {
            if (compact)
                merge_ws->task_pred[idx] = pangulu_partition_v42_predict_ssssm_interval_compact(
                    a, &merge_ws->lv[r - 1], &merge_ws->uv[col - 1], &merge_ws->lcol[r - 1],
                    &merge_ws->ucol[col - 1]);
            else
            {
                pangulu_partition_capture_ssssm_interval(
                    a, &merge_ws->lv[r - 1], &merge_ws->uv[col - 1], &merge_ws->lrow[r - 1],
                    &merge_ws->lcol[r - 1], &merge_ws->urow[col - 1], &merge_ws->ucol[col - 1], &f);
                merge_ws->task_pred[idx] =
                    merge_trace
                        ? pangulu_partition_trace_predict(model, PANGULU_PARTITION_SSSSM_DENSE, &f,
                                                          merge_trace)
                        : pangulu_partition_predict_exact_model(model, PANGULU_PARTITION_SSSSM_DENSE, &f);
            }
        }
    }
    for (size_t idx = 0; idx < work; idx++)
    {
        if (keep_ws->task_pred[idx] < 0 || merge_ws->task_pred[idx] < 0)
            return 0;
        kt += keep_ws->task_pred[idx];
        mt += merge_ws->task_pred[idx];
    }
    *keep_total = kt;
    *merge_total = mt;
    return 1;
}
#endif
