#ifndef PANGULU_PARTITION_DECISION_H
#define PANGULU_PARTITION_DECISION_H
#include <stdio.h>
#include <stdlib.h>
#ifndef PANGULU_PARTITION_MIN_BENEFIT_RATIO
#define PANGULU_PARTITION_MIN_BENEFIT_RATIO 0.15
#endif
#ifndef PANGULU_PARTITION_MIN_BENEFIT_MS
#define PANGULU_PARTITION_MIN_BENEFIT_MS 0.10
#endif
#ifndef PANGULU_PARTITION_OOD_MIN_BENEFIT_RATIO
#define PANGULU_PARTITION_OOD_MIN_BENEFIT_RATIO 0.30
#endif
#ifndef PANGULU_PARTITION_GT_OVERLAP
#define PANGULU_PARTITION_GT_OVERLAP 0.50
#endif
#ifndef PANGULU_PARTITION_LAUNCH_PENALTY_MS
#define PANGULU_PARTITION_LAUNCH_PENALTY_MS 0.010
#endif
#ifndef PANGULU_PARTITION_PREPROCESS_PENALTY_MS
#define PANGULU_PARTITION_PREPROCESS_PENALTY_MS 0.050
#endif
#ifndef PANGULU_PARTITION_SYMBOLIC_FIXED_PENALTY_MS
#define PANGULU_PARTITION_SYMBOLIC_FIXED_PENALTY_MS 0.020
#endif
#ifndef PANGULU_PARTITION_SYMBOLIC_NNZ_PENALTY_MS
#define PANGULU_PARTITION_SYMBOLIC_NNZ_PENALTY_MS 1.0e-7
#endif
#ifndef PANGULU_PARTITION_SMALL_TASK_DIMENSION
#define PANGULU_PARTITION_SMALL_TASK_DIMENSION 1024.0
#endif
#ifndef PANGULU_PARTITION_SMALL_TASK_PENALTY_MS
#define PANGULU_PARTITION_SMALL_TASK_PENALTY_MS 0.050
#endif

typedef struct
{
    double kernel_ms, launch_ms, preprocess_ms, symbolic_ms, small_task_ms;
    double makespan_ms, total_ms;
    int launches, ood;
} pangulu_partition_plan_cost;
typedef struct
{
    double no_cut_ms, cut_ms, benefit_ms, benefit_ratio, required_ratio;
    pangulu_partition_plan_cost no_cut, cut;
    int cut_ood, no_cut_ood, accepted, reason;
} pangulu_partition_decision;
enum pangulu_partition_decision_reason
{
    PANGULU_PARTITION_DECISION_ACCEPT = 0,
    PANGULU_PARTITION_DECISION_INVALID = 1,
    PANGULU_PARTITION_DECISION_CUT_OOD = 2,
    PANGULU_PARTITION_DECISION_ABSOLUTE_MARGIN = 3,
    PANGULU_PARTITION_DECISION_RELATIVE_MARGIN = 4
};
static inline const char *pangulu_partition_decision_reason_name(int r)
{
    switch (r)
    {
    case 0:
        return "accept";
    case 1:
        return "invalid";
    case 2:
        return "cut_ood";
    case 3:
        return "absolute_margin";
    default:
        return "relative_margin";
    }
}
/* Profiling main dimensions were 1024..16384; use a half/double guard band. */
static inline int pangulu_partition_is_ood(enum pangulu_partition_kernel k,
                                           const pangulu_partition_features *f)
{
    double m = f->value[PPF_BLOCK_SIZE], r = f->value[PPF_BLOCK_ROWS], c = f->value[PPF_BLOCK_COLS],
           a = f->value[PPF_ASPECT_RATIO], o = f->value[PPF_OPERATION_COUNT_V2],
           b = f->value[PPF_BASE_BYTES_EST];
    (void)k;
    if (!isfinite(m) || !isfinite(r) || !isfinite(c) || !isfinite(a) || !isfinite(o) || !isfinite(b))
        return 1;
    return m < 512.0 || m > 32768.0 || r <= 0 || c <= 0 || o < 0 || b <= 0 || a < 1.0 / 32.0 || a > 32.0;
}
static inline int pangulu_partition_launches(enum pangulu_partition_kernel k,
                                             const pangulu_partition_features *f)
{
    if (k == PANGULU_PARTITION_SSSSM_SPARSE)
    {
        int n = (int)ceil(f->value[PPF_SSSSM_SPARSE_LAUNCHES_EST]);
        return n > 0 ? n : 1;
    }
    return 1;
}
static inline double pangulu_partition_small_penalty(const pangulu_partition_features *f)
{
    double m = f->value[PPF_BLOCK_SIZE];
    if (m >= PANGULU_PARTITION_SMALL_TASK_DIMENSION)
        return 0;
    if (m < 0)
        m = 0;
    return PANGULU_PARTITION_SMALL_TASK_PENALTY_MS * (1 - m / PANGULU_PARTITION_SMALL_TASK_DIMENSION);
}
static inline pangulu_partition_plan_cost pangulu_partition_no_cut_cost(double t,
                                                                        const pangulu_partition_features *f)
{
    pangulu_partition_plan_cost c;
    memset(&c, 0, sizeof(c));
    c.kernel_ms = c.makespan_ms = t;
    c.launches = pangulu_partition_launches(PANGULU_PARTITION_GETRF, f);
    c.launch_ms = c.launches * PANGULU_PARTITION_LAUNCH_PENALTY_MS;
    c.small_task_ms = pangulu_partition_small_penalty(f);
    c.ood = pangulu_partition_is_ood(PANGULU_PARTITION_GETRF, f);
    c.total_ms = c.makespan_ms + c.launch_ms + c.small_task_ms;
    return c;
}
static inline pangulu_partition_plan_cost pangulu_partition_cut_cost(
    double t1, double t2, double tg, double tt, double ts, const pangulu_partition_features *f1,
    const pangulu_partition_features *f2, const pangulu_partition_features *fg,
    const pangulu_partition_features *ft, const pangulu_partition_features *fs,
    enum pangulu_partition_kernel sk)
{
    pangulu_partition_plan_cost c;
    memset(&c, 0, sizeof(c));
    c.kernel_ms = t1 + tg + tt + ts +
                  t2; /* GETRF1 -> GESSM -> TSTRF -> SSSSM -> GETRF2: all kernel times are accumulated. */
    c.makespan_ms = c.kernel_ms;
    c.launches = pangulu_partition_launches(PANGULU_PARTITION_GETRF, f1) +
                 pangulu_partition_launches(PANGULU_PARTITION_GETRF, f2) +
                 pangulu_partition_launches(PANGULU_PARTITION_GESSM, fg) +
                 pangulu_partition_launches(PANGULU_PARTITION_TSTRF, ft) + pangulu_partition_launches(sk, fs);
    c.launch_ms = c.launches * PANGULU_PARTITION_LAUNCH_PENALTY_MS;
    c.preprocess_ms = 2 * PANGULU_PARTITION_PREPROCESS_PENALTY_MS;
    c.symbolic_ms =
        PANGULU_PARTITION_SYMBOLIC_FIXED_PENALTY_MS +
        PANGULU_PARTITION_SYMBOLIC_NNZ_PENALTY_MS *
            (f1->value[PPF_NNZ_INPUT_0] + f2->value[PPF_NNZ_INPUT_0] + fg->value[PPF_NNZ_INPUT_0] +
             ft->value[PPF_NNZ_INPUT_0] + fs->value[PPF_NNZ_INPUT_0]);
    c.small_task_ms = pangulu_partition_small_penalty(f1) + pangulu_partition_small_penalty(f2) +
                      pangulu_partition_small_penalty(fg) + pangulu_partition_small_penalty(ft) +
                      pangulu_partition_small_penalty(fs);
    c.ood = pangulu_partition_is_ood(PANGULU_PARTITION_GETRF, f1) ||
            pangulu_partition_is_ood(PANGULU_PARTITION_GETRF, f2) ||
            pangulu_partition_is_ood(PANGULU_PARTITION_GESSM, fg) ||
            pangulu_partition_is_ood(PANGULU_PARTITION_TSTRF, ft) || pangulu_partition_is_ood(sk, fs);
    c.total_ms = c.makespan_ms + c.launch_ms + c.preprocess_ms + c.symbolic_ms + c.small_task_ms;
    return c;
}
static inline int pangulu_partition_verbose(void)
{
    const char *v = getenv("PANGULU_PARTITION_DECISION_VERBOSE");
    return v && *v && strcmp(v, "0") != 0;
}
static inline pangulu_partition_decision pangulu_partition_choose(pangulu_partition_plan_cost n,
                                                                  pangulu_partition_plan_cost c)
{
    pangulu_partition_decision d;
    memset(&d, 0, sizeof(d));
    d.no_cut = n;
    d.cut = c;
    d.no_cut_ms = n.total_ms;
    d.cut_ms = c.total_ms;
    d.benefit_ms = d.no_cut_ms - d.cut_ms;
    d.benefit_ratio = d.no_cut_ms > 0 ? d.benefit_ms / d.no_cut_ms : -HUGE_VAL;
    d.no_cut_ood = n.ood;
    d.cut_ood = c.ood;
    d.required_ratio = n.ood ? PANGULU_PARTITION_OOD_MIN_BENEFIT_RATIO : PANGULU_PARTITION_MIN_BENEFIT_RATIO;
    if (!isfinite(d.no_cut_ms) || !isfinite(d.cut_ms) || d.no_cut_ms <= 0 || d.cut_ms <= 0)
        d.reason = PANGULU_PARTITION_DECISION_INVALID;
    else if (c.ood)
        d.reason = PANGULU_PARTITION_DECISION_CUT_OOD;
    else if (d.benefit_ms < PANGULU_PARTITION_MIN_BENEFIT_MS)
        d.reason = PANGULU_PARTITION_DECISION_ABSOLUTE_MARGIN;
    else if (d.benefit_ratio < d.required_ratio)
        d.reason = PANGULU_PARTITION_DECISION_RELATIVE_MARGIN;
    else
    {
        d.reason = PANGULU_PARTITION_DECISION_ACCEPT;
        d.accepted = 1;
    }
    return d;
}

typedef struct
{
    long calls, accepted, reasons[5], cut_ood, no_cut_ood;
    double benefit_sum, benefit_min, benefit_max;
} pangulu_partition_decision_stats;
static pangulu_partition_decision_stats pangulu_partition_stats = {0, 0, {0, 0, 0, 0, 0}, 0, 0, 0, 0, 0};
static inline void pangulu_partition_record_decision(int origin, int first, const char *variant,
                                                     const pangulu_partition_decision *d, double t1,
                                                     double t2, double tg, double tt, double ts)
{
    pangulu_partition_decision_stats *s = &pangulu_partition_stats;
    if (s->calls == 0)
        s->benefit_min = s->benefit_max = d->benefit_ratio;
    s->calls++;
    s->accepted += d->accepted;
    if (d->reason >= 0 && d->reason < 5)
        s->reasons[d->reason]++;
    s->cut_ood += d->cut_ood;
    s->no_cut_ood += d->no_cut_ood;
    s->benefit_sum += d->benefit_ratio;
    if (d->benefit_ratio < s->benefit_min)
        s->benefit_min = d->benefit_ratio;
    if (d->benefit_ratio > s->benefit_max)
        s->benefit_max = d->benefit_ratio;
    if (pangulu_partition_verbose())
    {
        printf(
            "partition decision cost: origin=%d first=%d variant=%s decision=%d reason=%s benefit=%.3f%% required=%.3f%%\n",
            origin, first, variant, d->accepted, pangulu_partition_decision_reason_name(d->reason),
            100 * d->benefit_ratio, 100 * d->required_ratio);
        printf("  no_cut total=%.6f makespan=%.6f kernel=%.6f launch=%.6f small=%.6f ood=%d\n",
               d->no_cut.total_ms, d->no_cut.makespan_ms, d->no_cut.kernel_ms, d->no_cut.launch_ms,
               d->no_cut.small_task_ms, d->no_cut.ood);
        printf(
            "  cut total=%.6f makespan=%.6f serial_kernel=%.6f launch=%.6f preprocess=%.6f symbolic=%.6f small=%.6f launches=%d ood=%d\n",
            d->cut.total_ms, d->cut.makespan_ms, d->cut.kernel_ms, d->cut.launch_ms, d->cut.preprocess_ms,
            d->cut.symbolic_ms, d->cut.small_task_ms, d->cut.launches, d->cut.ood);
        printf("  cut kernels GETRF1=%.6f GETRF2=%.6f GESSM=%.6f TSTRF=%.6f SSSSM=%.6f\n", t1, t2, tg, tt,
               ts);
        fflush(stdout);
    }
    const char *path = getenv("PANGULU_PARTITION_CANDIDATE_LOG");
    if (path && *path)
    {
        static FILE *fp = 0;
        if (!fp)
        {
            int empty = 0;
            FILE *r = fopen(path, "r");
            if (r)
            {
                empty = fgetc(r) == EOF;
                fclose(r);
            }
            else
                empty = 1;
            fp = fopen(path, "a");
            if (fp && empty)
                fprintf(
                    fp,
                    "origin,first,variant,no_cut_ms,cut_ms,benefit_ms,benefit_ratio,required_ratio,decision,reason,no_cut_ood,cut_ood,getrf1_ms,getrf2_ms,gessm_ms,tstrf_ms,ssssm_ms,cut_launch_ms,cut_preprocess_ms,cut_symbolic_ms,cut_small_ms,actual_no_cut_ms,actual_cut_ms\n");
        }
        if (fp)
        {
            fprintf(
                fp,
                "%d,%d,%s,%.12g,%.12g,%.12g,%.12g,%.12g,%d,%s,%d,%d,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,,\n",
                origin, first, variant, d->no_cut_ms, d->cut_ms, d->benefit_ms, d->benefit_ratio,
                d->required_ratio, d->accepted, pangulu_partition_decision_reason_name(d->reason),
                d->no_cut_ood, d->cut_ood, t1, t2, tg, tt, ts, d->cut.launch_ms, d->cut.preprocess_ms,
                d->cut.symbolic_ms, d->cut.small_task_ms);
            fflush(fp);
        }
    }
}
static inline void pangulu_partition_report_decisions(void)
{
    pangulu_partition_decision_stats *s = &pangulu_partition_stats;
    printf(
        "partition decision distribution: calls=%ld cut=%ld no_cut=%ld accept=%ld invalid=%ld cut_ood=%ld absolute_margin=%ld relative_margin=%ld no_cut_ood=%ld benefit_avg=%.3f%% benefit_min=%.3f%% benefit_max=%.3f%%\n",
        s->calls, s->accepted, s->calls - s->accepted, s->reasons[0], s->reasons[1], s->reasons[2],
        s->reasons[3], s->reasons[4], s->no_cut_ood, s->calls ? 100 * s->benefit_sum / s->calls : 0,
        100 * s->benefit_min, 100 * s->benefit_max);
    fflush(stdout);
}
/* Paired-label hook: override exactly one origin; absent variables change nothing. */
static inline int pangulu_partition_apply_override(int origin, int decision)
{
    const char *at = getenv("PANGULU_PARTITION_FORCE_ORIGIN");
    const char *mode = getenv("PANGULU_PARTITION_FORCE_DECISION");
    if (!at || !mode || atoi(at) != origin)
        return decision;
    if (strcmp(mode, "cut") == 0)
    {
        printf("partition decision override: origin=%d forced=cut\n", origin);
        return 1;
    }
    if (strcmp(mode, "no_cut") == 0)
    {
        printf("partition decision override: origin=%d forced=no_cut\n", origin);
        return 0;
    }
    return decision;
}
static inline int pangulu_partition_override_active(int origin)
{
    const char *at = getenv("PANGULU_PARTITION_FORCE_ORIGIN");
    const char *mode = getenv("PANGULU_PARTITION_FORCE_DECISION");
    return at && mode && atoi(at) == origin && (strcmp(mode, "cut") == 0 || strcmp(mode, "no_cut") == 0);
}
#endif
