#ifndef PANGULU_PARTITION_SYMBOLIC_FEATURES_H
#define PANGULU_PARTITION_SYMBOLIC_FEATURES_H
#include <stdlib.h>
#include <time.h>
#ifndef PANGULU_PARTITION_LIGHT_FEATURES
#define PANGULU_PARTITION_LIGHT_FEATURES 1
#endif
typedef struct
{
    int rows, cols;
    int_t nnz;
    int_t *rn, *cn;
    unsigned char owns_data;
    double csr_mean, csr_cv, csr_cons, csc_mean, csc_cv, csc_cons;
} pangulu_partition_view;
static inline void ppv_free(pangulu_partition_view *v)
{
    if (v->owns_data)
    {
        free(v->rn);
        free(v->cn);
    }
    memset(v, 0, sizeof(*v));
}
static inline void ppv_local_finish(double sum, double sumsq, int_t count, int_t cons, double *m, double *cv,
                                    double *cf)
{
    *m = *cv = *cf = 0;
    if (count <= 0)
        return;
    *m = sum / count;
    if (*m > 0)
    {
        double var = sumsq / count - *m * *m;
        *cv = sqrt(var > 0 ? var : 0) / *m;
    }
    *cf = (double)cons / count;
}
static inline int ppv_build(pangulu_partition_view *v, int r0, int r1, int c0, int c1, const int_t *p0,
                            const idx_int *i0, const int_t *p1, const idx_int *i1, int skip_second_diag)
{
    const int_t *ps[2] = {p0, p1};
    const idx_int *is[2] = {i0, i1};
    memset(v, 0, sizeof(*v));
    v->rows = r1 - r0;
    v->cols = c1 - c0;
    if (v->rows < 0 || v->cols < 0)
        return 0;
    v->rn = (int_t *)calloc((size_t)(v->rows ? v->rows : 1), sizeof(int_t));
    v->cn = (int_t *)calloc((size_t)(v->cols ? v->cols : 1), sizeof(int_t));
    v->owns_data = 1;
    int *first = (int *)malloc((size_t)(v->rows ? v->rows : 1) * sizeof(int));
    int *last = (int *)malloc((size_t)(v->rows ? v->rows : 1) * sizeof(int));
    if (!v->rn || !v->cn || !first || !last)
    {
        free(first);
        free(last);
        ppv_free(v);
        return 0;
    }
    for (int r = 0; r < v->rows; r++)
        first[r] = last[r] = -1;
    double css = 0, cs2 = 0, rss = 0, rs2 = 0;
    int_t cc = 0, rc = 0;
    int ccons = 0, rcons = 0, prev_r = -1;
    /* Symbolic L/U are CSC: pointer index is column, stored index is row. */
    for (int col = c0; col < c1; col++)
        for (int q = 0; q < 2; q++)
            if (ps[q] && is[q])
                for (int_t z = ps[q][col]; z < ps[q][col + 1]; z++)
                {
                    int row = is[q][z];
                    if (row < r0 || row >= r1 || (q && skip_second_diag && row == col))
                        continue;
                    int lr = row - r0, lc = col - c0;
                    v->rn[lr]++;
                    v->cn[lc]++;
                    v->nnz++;
                    if (prev_r >= 0)
                    {
                        double g = fabs((double)lr - prev_r);
                        css += g;
                        cs2 += g * g;
                        cc++;
                        if (g <= 1)
                            ccons++;
                    }
                    prev_r = lr;
                    if (first[lr] < 0)
                        first[lr] = lc;
                    if (last[lr] >= 0)
                    {
                        double g = lc - last[lr];
                        rss += g;
                        rs2 += g * g;
                        rc++;
                        if (g <= 1)
                            rcons++;
                    }
                    last[lr] = lc;
                }
    int prev_last = -1;
    for (int r = 0; r < v->rows; r++)
        if (first[r] >= 0)
        {
            if (prev_last >= 0)
            {
                double g = fabs((double)first[r] - prev_last);
                rss += g;
                rs2 += g * g;
                rc++;
                if (g <= 1)
                    rcons++;
            }
            prev_last = last[r];
        }
    ppv_local_finish(css, cs2, cc, ccons, &v->csc_mean, &v->csc_cv, &v->csc_cons);
    ppv_local_finish(rss, rs2, rc, rcons, &v->csr_mean, &v->csr_cv, &v->csr_cons);
    free(first);
    free(last);
    return 1;
}
/* Build the combined A view and its L/U factor views in one CSC traversal. */
typedef struct
{
    pangulu_partition_view *v;
    int *first, *last, prev_r;
    unsigned char keep_buffers;
    double css, cs2, rss, rs2;
    int_t cc, rc;
    int ccons, rcons;
} ppv_scan_acc;
static inline int ppv_scan_init(ppv_scan_acc *s, pangulu_partition_view *v, int rows, int cols)
{
    memset(s, 0, sizeof(*s));
    memset(v, 0, sizeof(*v));
    s->v = v;
    s->prev_r = -1;
    v->rows = rows;
    v->cols = cols;
    if (rows < 0 || cols < 0)
        return 0;
    v->rn = (int_t *)calloc((size_t)(rows ? rows : 1), sizeof(int_t));
    v->cn = (int_t *)calloc((size_t)(cols ? cols : 1), sizeof(int_t));
    v->owns_data = 1;
    s->first = (int *)malloc((size_t)(rows ? rows : 1) * sizeof(int));
    s->last = (int *)malloc((size_t)(rows ? rows : 1) * sizeof(int));
    if (!v->rn || !v->cn || !s->first || !s->last)
        return 0;
    if (!PANGULU_PARTITION_LIGHT_FEATURES)
        for (int r = 0; r < rows; r++)
            s->first[r] = s->last[r] = -1;
    return 1;
}
static inline void ppv_scan_add(ppv_scan_acc *s, int lr, int lc)
{
    pangulu_partition_view *v = s->v;
    v->rn[lr]++;
    v->cn[lc]++;
    v->nnz++;
    if (PANGULU_PARTITION_LIGHT_FEATURES)
        return;
    if (s->prev_r >= 0)
    {
        double g = fabs((double)lr - s->prev_r);
        s->css += g;
        s->cs2 += g * g;
        s->cc++;
        if (g <= 1)
            s->ccons++;
    }
    s->prev_r = lr;
    if (s->first[lr] < 0)
        s->first[lr] = lc;
    if (s->last[lr] >= 0)
    {
        double g = lc - s->last[lr];
        s->rss += g;
        s->rs2 += g * g;
        s->rc++;
        if (g <= 1)
            s->rcons++;
    }
    s->last[lr] = lc;
}
static inline void ppv_scan_finish(ppv_scan_acc *s)
{
    if (!PANGULU_PARTITION_LIGHT_FEATURES)
    {
        int prev_last = -1;
        for (int r = 0; r < s->v->rows; r++)
            if (s->first[r] >= 0)
            {
                if (prev_last >= 0)
                {
                    double g = fabs((double)s->first[r] - prev_last);
                    s->rss += g;
                    s->rs2 += g * g;
                    s->rc++;
                    if (g <= 1)
                        s->rcons++;
                }
                prev_last = s->last[r];
            }
        ppv_local_finish(s->css, s->cs2, s->cc, s->ccons, &s->v->csc_mean, &s->v->csc_cv, &s->v->csc_cons);
        ppv_local_finish(s->rss, s->rs2, s->rc, s->rcons, &s->v->csr_mean, &s->v->csr_cv, &s->v->csr_cons);
    }
    if (!s->keep_buffers)
    {
        free(s->first);
        free(s->last);
    }
    s->first = s->last = 0;
}
static inline void ppv_scan_abort(ppv_scan_acc *s)
{
    if (!s->keep_buffers)
    {
        free(s->first);
        free(s->last);
    }
    s->first = s->last = 0;
    if (s->v)
        ppv_free(s->v);
}
static inline int ppv_build_lu3(pangulu_partition_view *a, pangulu_partition_view *l,
                                pangulu_partition_view *u, int r0, int r1, int c0, int c1, const int_t *lp,
                                const idx_int *li, const int_t *up, const idx_int *ui)
{
    memset(a, 0, sizeof(*a));
    memset(l, 0, sizeof(*l));
    memset(u, 0, sizeof(*u));
    ppv_scan_acc sa, sl, su;
    memset(&sa, 0, sizeof(sa));
    memset(&sl, 0, sizeof(sl));
    memset(&su, 0, sizeof(su));
    int rows = r1 - r0, cols = c1 - c0;
    if (!ppv_scan_init(&sa, a, rows, cols) || !ppv_scan_init(&sl, l, rows, cols) ||
        !ppv_scan_init(&su, u, rows, cols))
    {
        ppv_scan_abort(&sa);
        ppv_scan_abort(&sl);
        ppv_scan_abort(&su);
        return 0;
    }
    for (int col = c0; col < c1; col++)
    {
        if (lp && li)
            for (int_t z = lp[col]; z < lp[col + 1]; z++)
            {
                int row = li[z];
                if (row < r0 || row >= r1)
                    continue;
                int lr = row - r0, lc = col - c0;
                ppv_scan_add(&sl, lr, lc);
                ppv_scan_add(&sa, lr, lc);
            }
        if (up && ui)
            for (int_t z = up[col]; z < up[col + 1]; z++)
            {
                int row = ui[z];
                if (row < r0 || row >= r1)
                    continue;
                int lr = row - r0, lc = col - c0;
                ppv_scan_add(&su, lr, lc);
                if (row != col)
                    ppv_scan_add(&sa, lr, lc);
            }
    }
    ppv_scan_finish(&sa);
    ppv_scan_finish(&sl);
    ppv_scan_finish(&su);
    return 1;
}
/* Reusable storage for the eleven candidate views. The symbolic loop is serial. */
typedef struct
{
    int_t *rn, *cn;
    int *first, *last;
    size_t rcap, ccap;
} ppv_workspace_slot;
static ppv_workspace_slot ppv_candidate_workspace[11];
static double ppv_last_alloc_seconds = 0, ppv_last_scan_seconds = 0;
static inline double ppv_clock_seconds(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
static inline int ppv_workspace_reserve(ppv_workspace_slot *w, size_t rows, size_t cols)
{
    rows = rows ? rows : 1;
    cols = cols ? cols : 1;
    if (rows > w->rcap)
    {
        int_t *rn = (int_t *)realloc(w->rn, rows * sizeof(int_t));
        if (!rn)
            return 0;
        w->rn = rn;
#if !PANGULU_PARTITION_LIGHT_FEATURES
        int *first = (int *)realloc(w->first, rows * sizeof(int));
        if (!first)
            return 0;
        w->first = first;
        int *last = (int *)realloc(w->last, rows * sizeof(int));
        if (!last)
            return 0;
        w->last = last;
#endif
        w->rcap = rows;
    }
    if (cols > w->ccap)
    {
        int_t *cn = (int_t *)realloc(w->cn, cols * sizeof(int_t));
        if (!cn)
            return 0;
        w->cn = cn;
        w->ccap = cols;
    }
    return 1;
}
static inline int ppv_scan_init_workspace(ppv_scan_acc *s, pangulu_partition_view *v, ppv_workspace_slot *w,
                                          int rows, int cols)
{
    memset(s, 0, sizeof(*s));
    memset(v, 0, sizeof(*v));
    if (rows < 0 || cols < 0 || !ppv_workspace_reserve(w, (size_t)rows, (size_t)cols))
        return 0;
    v->rows = rows;
    v->cols = cols;
    v->rn = w->rn;
    v->cn = w->cn;
    memset(v->rn, 0, (size_t)rows * sizeof(int_t));
    memset(v->cn, 0, (size_t)cols * sizeof(int_t));
    s->v = v;
    s->first = w->first;
    s->last = w->last;
    s->prev_r = -1;
    s->keep_buffers = 1;
    if (!PANGULU_PARTITION_LIGHT_FEATURES)
        for (int r = 0; r < rows; r++)
            s->first[r] = s->last[r] = -1;
    return 1;
}
static inline int ppv_build_workspace(pangulu_partition_view *v, ppv_workspace_slot *w, int r0, int r1,
                                      int c0, int c1, const int_t *p0, const idx_int *i0, const int_t *p1,
                                      const idx_int *i1, int skip_second_diag)
{
    const int_t *ps[2] = {p0, p1};
    const idx_int *is[2] = {i0, i1};
    ppv_scan_acc s;
    if (!ppv_scan_init_workspace(&s, v, w, r1 - r0, c1 - c0))
        return 0;
    for (int col = c0; col < c1; col++)
        for (int q = 0; q < 2; q++)
            if (ps[q] && is[q])
                for (int_t z = ps[q][col]; z < ps[q][col + 1]; z++)
                {
                    int row = is[q][z];
                    if (row < r0 || row >= r1 || (q && skip_second_diag && row == col))
                        continue;
                    ppv_scan_add(&s, row - r0, col - c0);
                }
    ppv_scan_finish(&s);
    return 1;
}
static inline int ppv_build_lu3_workspace(pangulu_partition_view *a, pangulu_partition_view *l,
                                          pangulu_partition_view *u, ppv_workspace_slot *wa,
                                          ppv_workspace_slot *wl, ppv_workspace_slot *wu, int r0, int r1,
                                          int c0, int c1, const int_t *lp, const idx_int *li, const int_t *up,
                                          const idx_int *ui)
{
    ppv_scan_acc sa, sl, su;
    memset(&sa, 0, sizeof(sa));
    memset(&sl, 0, sizeof(sl));
    memset(&su, 0, sizeof(su));
    int rows = r1 - r0, cols = c1 - c0;
    if (!ppv_scan_init_workspace(&sa, a, wa, rows, cols) ||
        !ppv_scan_init_workspace(&sl, l, wl, rows, cols) || !ppv_scan_init_workspace(&su, u, wu, rows, cols))
        return 0;
    for (int col = c0; col < c1; col++)
    {
        if (lp && li)
            for (int_t z = lp[col]; z < lp[col + 1]; z++)
            {
                int row = li[z];
                if (row < r0 || row >= r1)
                    continue;
                int lr = row - r0, lc = col - c0;
                ppv_scan_add(&sl, lr, lc);
                ppv_scan_add(&sa, lr, lc);
            }
        if (up && ui)
            for (int_t z = up[col]; z < up[col + 1]; z++)
            {
                int row = ui[z];
                if (row < r0 || row >= r1)
                    continue;
                int lr = row - r0, lc = col - c0;
                ppv_scan_add(&su, lr, lc);
                if (row != col)
                    ppv_scan_add(&sa, lr, lc);
            }
    }
    ppv_scan_finish(&sa);
    ppv_scan_finish(&sl);
    ppv_scan_finish(&su);
    return 1;
}
/* Symbolic U is transpose(L) with its diagonal omitted.  Build square A/L/U
 * views from one L traversal when only count-based features are enabled. */
static inline int ppv_build_lu3_symmetric_workspace(pangulu_partition_view *a, pangulu_partition_view *l,
                                                    pangulu_partition_view *u, ppv_workspace_slot *wa,
                                                    ppv_workspace_slot *wl, ppv_workspace_slot *wu, int first,
                                                    int last, const int_t *lp, const idx_int *li,
                                                    const int_t *up, const idx_int *ui)
{
    if (!PANGULU_PARTITION_LIGHT_FEATURES)
        return ppv_build_lu3_workspace(a, l, u, wa, wl, wu, first, last, first, last, lp, li, up, ui);
    if (first < 0 || last < first || !lp || !li)
        return 0;
    ppv_scan_acc sa, sl, su;
    memset(&sa, 0, sizeof(sa));
    memset(&sl, 0, sizeof(sl));
    memset(&su, 0, sizeof(su));
    int dim = last - first;
    if (!ppv_scan_init_workspace(&sa, a, wa, dim, dim) || !ppv_scan_init_workspace(&sl, l, wl, dim, dim) ||
        !ppv_scan_init_workspace(&su, u, wu, dim, dim))
    {
        ppv_scan_abort(&sa);
        ppv_scan_abort(&sl);
        ppv_scan_abort(&su);
        return 0;
    }
    for (int col = first; col < last; col++)
        for (int_t z = lp[col]; z < lp[col + 1]; z++)
        {
            int row = li[z];
            if (row < first || row >= last)
                continue;
            int lr = row - first, lc = col - first;
            ppv_scan_add(&sl, lr, lc);
            ppv_scan_add(&sa, lr, lc);
            if (row != col)
            {
                ppv_scan_add(&su, lc, lr);
                ppv_scan_add(&sa, lc, lr);
            }
        }
    ppv_scan_finish(&sa);
    ppv_scan_finish(&sl);
    ppv_scan_finish(&su);
    return 1;
}
static inline void ppv_workspace_slot_release(ppv_workspace_slot *w)
{
    if (!w)
        return;
    free(w->rn);
    free(w->cn);
    free(w->first);
    free(w->last);
    memset(w, 0, sizeof(*w));
}
static inline void ppv_workspace_release(void)
{
    for (int k = 0; k < 11; k++)
    {
        free(ppv_candidate_workspace[k].rn);
        free(ppv_candidate_workspace[k].cn);
        free(ppv_candidate_workspace[k].first);
        free(ppv_candidate_workspace[k].last);
        memset(&ppv_candidate_workspace[k], 0, sizeof(ppv_candidate_workspace[k]));
    }
}
/* Build all candidate views in one suffix traversal. */
static inline int ppv_build_candidate_views(pangulu_partition_view *aw, pangulu_partition_view *lw,
                                            pangulu_partition_view *uw, pangulu_partition_view *a1,
                                            pangulu_partition_view *l1, pangulu_partition_view *u1,
                                            pangulu_partition_view *a2, pangulu_partition_view *l2,
                                            pangulu_partition_view *u2, pangulu_partition_view *ug,
                                            pangulu_partition_view *lt, int origin, int cut, int end,
                                            int build_whole, const int_t *lp, const idx_int *li,
                                            const int_t *up, const idx_int *ui)
{
    pangulu_partition_view *views[11] = {aw, lw, uw, a1, l1, u1, a2, l2, u2, ug, lt};
    ppv_scan_acc s[11];
    int n1 = cut - origin, n2 = end - cut, whole = build_whole ? end - origin : 0,
        rows[11] = {whole, whole, whole, n1, n1, n1, n2, n2, n2, n1, n2},
        cols[11] = {whole, whole, whole, n1, n1, n1, n2, n2, n2, n2, n1};
    double t0 = ppv_clock_seconds();
    memset(s, 0, sizeof(s));
    for (int k = 0; k < 11; k++)
        memset(views[k], 0, sizeof(*views[k]));
    for (int k = 0; k < 11; k++)
        if (!ppv_scan_init_workspace(&s[k], views[k], &ppv_candidate_workspace[k], rows[k], cols[k]))
        {
            for (int j = 0; j < 11; j++)
                ppv_scan_abort(&s[j]);
            return 0;
        }
    ppv_last_alloc_seconds = ppv_clock_seconds() - t0;
    t0 = ppv_clock_seconds();
    for (int col = origin; col < end; col++)
    {
        if (lp && li)
            for (int_t z = lp[col]; z < lp[col + 1]; z++)
            {
                int row = li[z];
                if (row < origin || row >= end)
                    continue;
                int wr = row - origin, wc = col - origin;
                if (build_whole)
                {
                    ppv_scan_add(&s[1], wr, wc);
                    ppv_scan_add(&s[0], wr, wc);
                }
                if (col < cut)
                {
                    if (row < cut)
                    {
                        ppv_scan_add(&s[4], row - origin, col - origin);
                        ppv_scan_add(&s[3], row - origin, col - origin);
                    }
                    else
                        ppv_scan_add(&s[10], row - cut, col - origin);
                }
                else if (row >= cut)
                {
                    ppv_scan_add(&s[7], row - cut, col - cut);
                    ppv_scan_add(&s[6], row - cut, col - cut);
                }
            }
        if (up && ui)
            for (int_t z = up[col]; z < up[col + 1]; z++)
            {
                int row = ui[z];
                if (row < origin || row >= end)
                    continue;
                int wr = row - origin, wc = col - origin;
                if (build_whole)
                {
                    ppv_scan_add(&s[2], wr, wc);
                    if (row != col)
                        ppv_scan_add(&s[0], wr, wc);
                }
                if (col < cut)
                {
                    if (row < cut)
                    {
                        ppv_scan_add(&s[5], row - origin, col - origin);
                        if (row != col)
                            ppv_scan_add(&s[3], row - origin, col - origin);
                    }
                }
                else if (row >= cut)
                {
                    ppv_scan_add(&s[8], row - cut, col - cut);
                    if (row != col)
                        ppv_scan_add(&s[6], row - cut, col - cut);
                }
                else
                    ppv_scan_add(&s[9], row - origin, col - cut);
            }
    }
    for (int k = 0; k < 11; k++)
        ppv_scan_finish(&s[k]);
    ppv_last_scan_seconds = ppv_clock_seconds() - t0;
    return 1;
}
typedef struct
{
    double mean, max, cv, active;
} pp_stat;
static inline pp_stat pp_stats(const int_t *x, int n)
{
    pp_stat d = {0, 0, 0, 0};
    double ss = 0;
    if (n <= 0)
        return d;
    for (int i = 0; i < n; i++)
    {
        double z = x[i];
        d.mean += z;
        ss += z * z;
        if (z > d.max)
            d.max = z;
        if (z > 0)
            d.active++;
    }
    d.mean /= n;
    if (d.mean > 0)
    {
        double v = ss / n - d.mean * d.mean;
        d.cv = sqrt(v > 0 ? v : 0) / d.mean;
    }
    return d;
}
static inline void pp_store_input_stats(double out[PPIS_COUNT], pp_stat s, int length)
{
    out[PPIS_MEAN] = s.mean;
    out[PPIS_MAX] = s.max;
    out[PPIS_CV] = s.cv;
    out[PPIS_MAX_MEAN_RATIO] = s.mean > 0 ? s.max / s.mean : 0;
    out[PPIS_EMPTY_FRACTION] = length > 0 ? 1.0 - s.active / length : 0;
}
static inline int pp_bin(int_t z)
{
    if (z <= 0)
        return 1;
    if (z == 1)
        return 2;
    int l = (int)ceil(log2((double)z));
    if (l >= 14)
        return 11;
    if (l > 5)
        return l - 2;
    return 3;
}
static inline void pp_add_repeated(double w, int_t count, double *ws, double *wss, double *wm, double *wi,
                                   double *wa)
{
    if (count <= 0)
        return;
    *ws += w * count;
    *wss += w * w * count;
    if (w > *wm)
        *wm = w;
    *wi += count;
    if (w > 0)
        *wa += count;
}
static inline void pp_capture(enum pangulu_partition_kernel k, const pangulu_partition_view *a,
                              const pangulu_partition_view *b, const pangulu_partition_view *c,
                              const pangulu_partition_view *o0, const pangulu_partition_view *o1,
                              pangulu_partition_features *f)
{
    pp_stat rs = pp_stats(a->rn, a->rows), cs = pp_stats(a->cn, a->cols);
    double ws = 0, wss = 0, wm = 0, wi = 0, wa = 0, mac = 0, div = 0, bins[10] = {0};
    if (k == PANGULU_PARTITION_GETRF)
    {
        int n = o0->cols < o1->rows ? o0->cols : o1->rows;
        for (int x = 0; x < n; x++)
        {
            double l = o0->cn[x] - 1, u = o1->rn[x] - 1;
            if (l < 0)
                l = 0;
            if (u < 0)
                u = 0;
            double w = l * u;
            mac += w;
            div += l;
            pp_add_repeated(w, 1, &ws, &wss, &wm, &wi, &wa);
        }
    }
    else if (k == PANGULU_PARTITION_GESSM)
    {
        for (int x = 0; x < a->rows; x++)
        {
            double w = (x < b->cols) ? b->cn[x] - 1 : 0;
            if (w < 0)
                w = 0;
            mac += w * a->rn[x];
            pp_add_repeated(w, a->rn[x], &ws, &wss, &wm, &wi, &wa);
        }
    }
    else if (k == PANGULU_PARTITION_TSTRF)
    {
        div = a->nnz;
        for (int x = 0; x < a->cols; x++)
        {
            double w = (x < b->rows) ? b->rn[x] - 1 : 0;
            if (w < 0)
                w = 0;
            mac += w * a->cn[x];
            pp_add_repeated(w, a->cn[x], &ws, &wss, &wm, &wi, &wa);
        }
    }
    else
    {
        for (int x = 0; x < c->rows; x++)
        {
            double w = (x < b->cols) ? b->cn[x] : 0;
            if (w < 0)
                w = 0;
            mac += w * c->rn[x];
            pp_add_repeated(w, c->rn[x], &ws, &wss, &wm, &wi, &wa);
        }
        if (!PANGULU_PARTITION_LIGHT_FEATURES)
            for (int r = 0; r < a->rows; r++)
            {
                int q = pp_bin(a->rn[r]);
                if (q >= 1 && q <= 10)
                    bins[q - 1]++;
            }
    }
    double main_dimension = (k == PANGULU_PARTITION_GESSM || k == PANGULU_PARTITION_SSSSM_DENSE ||
                             k == PANGULU_PARTITION_SSSSM_SPARSE)
                                ? a->cols
                                : a->rows;
    pangulu_partition_make_summary_features(f, main_dimension, a->rows, a->cols, a->nnz, b ? b->nnz : 0,
                                            c ? c->nnz : 0, o0 ? o0->nnz : 0, o1 ? o1->nnz : 0, mac, div,
                                            rs.mean, rs.max, rs.cv, rs.active);
    pangulu_partition_set(f, PPF_ASPECT_RATIO, a->cols > 0 ? (double)a->rows / a->cols : 0);
    pangulu_partition_set(f, PPF_MIN_DIMENSION, a->rows < a->cols ? a->rows : a->cols);
    pangulu_partition_set(f, PPF_MAX_DIMENSION, a->rows > a->cols ? a->rows : a->cols);
    pangulu_partition_set(f, PPF_DENSITY_INPUT_1,
                          b && b->rows > 0 && b->cols > 0 ? (double)b->nnz / (b->rows * (double)b->cols) : 0);
    pangulu_partition_set(f, PPF_DENSITY_INPUT_2,
                          c && c->rows > 0 && c->cols > 0 ? (double)c->nnz / (c->rows * (double)c->cols) : 0);
    const pangulu_partition_view *inputs[3] = {a, b, c};
    for (int input = 0; input < 3; input++)
        if (inputs[input])
        {
            pp_stat ir = pp_stats(inputs[input]->rn, inputs[input]->rows);
            pp_stat ic = pp_stats(inputs[input]->cn, inputs[input]->cols);
            pp_store_input_stats(f->input_row_stats[input], ir, inputs[input]->rows);
            pp_store_input_stats(f->input_col_stats[input], ic, inputs[input]->cols);
            f->input_row_mask |= 1u << input;
            f->input_col_mask |= 1u << input;
        }
    double pb = (a->rows + a->cols + 2) * 8.0;
    if (b)
        pb += (b->rows + b->cols + 2) * 8.0;
    if (c)
        pb += (c->rows + c->cols + 2) * 8.0;
    pangulu_partition_complete_features(
        f, pb, cs.mean, cs.max, cs.cv, cs.active, ws, wss, wm, wi, wa, a->csc_mean, a->csc_cv, a->csc_cons,
        a->csr_mean, a->csr_cv, a->csr_cons, bins,
        k == PANGULU_PARTITION_SSSSM_DENSE || k == PANGULU_PARTITION_SSSSM_SPARSE
            ? (double)a->rows * a->cols * 8.0
            : 0);
}
#endif
