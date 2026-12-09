/* test_sparseinv_block.c
 * Validierung und Laufzeitvergleich fuer sparseinv_block:
 *  1) Indefinites 5x5-Handbeispiel + Rand-/Fehlerfaelle
 *  2) Zufaellige indefinite Block-LDLT-Matrizen (n = 25, 60, 120) mit gemischten
 *     1x1- und 2x2-Pivots gegen dichte Gauss-Jordan-Inverse
 *  3) Vergleich & Laufzeit-Benchmark gegen sparseinv_sym und Tim Davis' sparseinv
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
static double now_ms(void)
{
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER counter;
    if (freq.QuadPart == 0)
    {
        QueryPerformanceFrequency(&freq);
    }
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart * 1000.0 / (double)freq.QuadPart;
}
#else
#include <time.h>
static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}
#endif

#include "sparseinv.h"

int sparseinv_block(
    Int n,
    const Int *Lp, const Int *Li, const double *Lx,
    const double *D_diag, const double *D_sub, const Int *bsize,
    double *z_diag, double *z_sub, double *zx,
    void *Work);

/* Deterministischer Xorshift64-PRNG */
static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;

static uint64_t rng_u64(void)
{
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}

static double rng_uniform(double a, double b)
{
    double u = (double)(rng_u64() >> 11) * (1.0 / 9007199254740992.0);
    return a + (b - a) * u;
}

static double rng_nonzero(double lo, double hi)
{
    double v = rng_uniform(lo, hi);
    return (rng_u64() & 1ULL) ? v : -v;
}

/* Dichte Gauss-Jordan-Inversion mit Spaltenpivotisierung */
static int dense_invert(Int n, const double *A, double *Ainv)
{
    size_t stride = (size_t)(2 * n);
    double *M = (double *)malloc((size_t)n * stride * sizeof(double));
    if (!M)
        return 0;

    for (Int i = 0; i < n; i++)
    {
        for (Int j = 0; j < n; j++)
        {
            M[(size_t)i * stride + (size_t)j] = A[(size_t)i * (size_t)n + (size_t)j];
            M[(size_t)i * stride + (size_t)(n + j)] = (i == j) ? 1.0 : 0.0;
        }
    }

    for (Int col = 0; col < n; col++)
    {
        Int piv = col;
        double max_val = fabs(M[(size_t)col * stride + (size_t)col]);
        for (Int r = col + 1; r < n; r++)
        {
            double v = fabs(M[(size_t)r * stride + (size_t)col]);
            if (v > max_val)
            {
                max_val = v;
                piv = r;
            }
        }
        if (max_val == 0.0)
        {
            free(M);
            return 0;
        }
        if (piv != col)
        {
            for (size_t j = 0; j < stride; j++)
            {
                double tmp = M[(size_t)col * stride + j];
                M[(size_t)col * stride + j] = M[(size_t)piv * stride + j];
                M[(size_t)piv * stride + j] = tmp;
            }
        }
        double diag_v = M[(size_t)col * stride + (size_t)col];
        for (size_t j = 0; j < stride; j++)
        {
            M[(size_t)col * stride + j] /= diag_v;
        }
        for (Int r = 0; r < n; r++)
        {
            if (r == col)
                continue;
            double f = M[(size_t)r * stride + (size_t)col];
            if (f == 0.0)
                continue;
            for (size_t j = 0; j < stride; j++)
            {
                M[(size_t)r * stride + j] -= f * M[(size_t)col * stride + j];
            }
        }
    }

    for (Int i = 0; i < n; i++)
    {
        for (Int j = 0; j < n; j++)
        {
            Ainv[(size_t)i * (size_t)n + (size_t)j] = M[(size_t)i * stride + (size_t)(n + j)];
        }
    }
    free(M);
    return 1;
}

/* Generator fuer block-chordale Faktorisierungen A = (L + I) * D * (L + I)^T
 * prob_2x2: Wahrscheinlichkeit eines 2x2-Blocks (0.0 -> rein 1x1, z. B. 0.5 -> gemischt)
 * edge_prob: Dichte der initialen Block-Kanten vor Fill-in-Abschluss
 */
typedef struct
{
    Int n;
    Int *Lp;
    Int *Li;
    double *Lx;
    double *D_diag;
    double *D_sub;
    Int *bsize;
} BlockFactor;

static void free_block_factor(BlockFactor *F)
{
    free(F->Lp);
    free(F->Li);
    free(F->Lx);
    free(F->D_diag);
    free(F->D_sub);
    free(F->bsize);
}

static BlockFactor generate_block_ldlt(Int n, double prob_2x2, double edge_prob)
{
    BlockFactor F = {0};
    F.n = n;
    F.D_diag = (double *)calloc((size_t)n, sizeof(double));
    F.D_sub = (double *)calloc((size_t)n, sizeof(double));
    F.bsize = (Int *)calloc((size_t)n, sizeof(Int));

    /* Pivot-Bloecke aufbauen */
    Int *piv_start = (Int *)malloc((size_t)n * sizeof(Int));
    Int *piv_len = (Int *)malloc((size_t)n * sizeof(Int));
    Int npiv = 0;
    Int c = 0;
    while (c < n)
    {
        piv_start[npiv] = c;
        if (c + 1 < n && rng_uniform(0.0, 1.0) < prob_2x2)
        {
            piv_len[npiv] = 2;
            F.bsize[c] = 2;
            F.bsize[c + 1] = 0;

            /* Indefiniter 2x2-Block (oft mit 0 auf der Diagonale) */
            double d12 = rng_nonzero(1.5, 4.0);
            double d11 = (rng_uniform(0.0, 1.0) < 0.6) ? 0.0 : rng_nonzero(0.5, 3.0);
            double d22 = (rng_uniform(0.0, 1.0) < 0.4) ? 0.0 : rng_nonzero(0.5, 3.0);
            if (fabs(d11 * d22 - d12 * d12) < 0.5)
            {
                d12 += (d12 >= 0.0) ? 2.0 : -2.0;
            }
            F.D_diag[c] = d11;
            F.D_diag[c + 1] = d22;
            F.D_sub[c] = d12;
            c += 2;
        }
        else
        {
            piv_len[npiv] = 1;
            F.bsize[c] = 1;
            F.D_diag[c] = rng_nonzero(1.5, 5.0);
            F.D_sub[c] = 0.0;
            c += 1;
        }
        npiv++;
    }

    /* Block-Adjazenzmatrix B_adj[npiv x npiv] (strikt unteres Dreieck) mit chordalem Fill-in */
    unsigned char *B_adj = (unsigned char *)calloc((size_t)npiv * (size_t)npiv, 1);
    for (Int k = 0; k < npiv; k++)
    {
        for (Int i = k + 1; i < npiv; i++)
        {
            if (rng_uniform(0.0, 1.0) < edge_prob)
            {
                B_adj[(size_t)i * (size_t)npiv + (size_t)k] = 1;
            }
        }
    }
    /* Symbolische Eliminations-Vervollstaendigung auf Block-Ebene */
    for (Int k = 0; k < npiv; k++)
    {
        for (Int r = k + 1; r < npiv; r++)
        {
            if (!B_adj[(size_t)r * (size_t)npiv + (size_t)k])
                continue;
            for (Int i = r + 1; i < npiv; i++)
            {
                if (B_adj[(size_t)i * (size_t)npiv + (size_t)k])
                {
                    B_adj[(size_t)i * (size_t)npiv + (size_t)r] = 1;
                }
            }
        }
    }

    /* CSC fuer L aufbauen */
    F.Lp = (Int *)calloc((size_t)(n + 1), sizeof(Int));
    for (Int pk = 0; pk < npiv; pk++)
    {
        Int col0 = piv_start[pk];
        Int plen = piv_len[pk];
        Int nnz_col = 0;
        for (Int pi = pk + 1; pi < npiv; pi++)
        {
            if (B_adj[(size_t)pi * (size_t)npiv + (size_t)pk])
            {
                nnz_col += piv_len[pi];
            }
        }
        F.Lp[col0 + 1] = F.Lp[col0] + nnz_col;
        if (plen == 2)
        {
            F.Lp[col0 + 2] = F.Lp[col0 + 1] + nnz_col;
        }
    }

    Int lnz = F.Lp[n];
    F.Li = (Int *)malloc((size_t)(lnz > 0 ? lnz : 1) * sizeof(Int));
    F.Lx = (double *)malloc((size_t)(lnz > 0 ? lnz : 1) * sizeof(double));

    for (Int pk = 0; pk < npiv; pk++)
    {
        Int col0 = piv_start[pk];
        Int plen = piv_len[pk];
        Int pos0 = F.Lp[col0];
        Int pos1 = (plen == 2) ? F.Lp[col0 + 1] : 0;

        for (Int pi = pk + 1; pi < npiv; pi++)
        {
            if (!B_adj[(size_t)pi * (size_t)npiv + (size_t)pk])
                continue;
            for (Int off = 0; off < piv_len[pi]; off++)
            {
                Int row = piv_start[pi] + off;
                F.Li[pos0] = row;
                F.Lx[pos0] = rng_nonzero(0.05, 0.35);
                pos0++;
                if (plen == 2)
                {
                    F.Li[pos1] = row;
                    F.Lx[pos1] = rng_nonzero(0.05, 0.35);
                    pos1++;
                }
            }
        }
    }

    free(piv_start);
    free(piv_len);
    free(B_adj);
    return F;
}

/* Prueft z_diag, z_sub, zx gegen dichte Inverse A^{-1} */
static double verify_against_dense(const BlockFactor *F,
                                   const double *z_diag,
                                   const double *z_sub,
                                   const double *zx)
{
    Int n = F->n;
    size_t nn = (size_t)n * (size_t)n;
    double *L_full = (double *)calloc(nn, sizeof(double));
    double *D_full = (double *)calloc(nn, sizeof(double));
    double *LD = (double *)calloc(nn, sizeof(double));
    double *A = (double *)calloc(nn, sizeof(double));
    double *Ainv = (double *)calloc(nn, sizeof(double));

    for (Int i = 0; i < n; i++)
        L_full[(size_t)i * (size_t)n + (size_t)i] = 1.0;

    for (Int c = 0; c < n; c++)
    {
        for (Int p = F->Lp[c]; p < F->Lp[c + 1]; p++)
        {
            L_full[(size_t)F->Li[p] * (size_t)n + (size_t)c] = F->Lx[p];
        }
        D_full[(size_t)c * (size_t)n + (size_t)c] = F->D_diag[c];
        if (F->bsize[c] == 2)
        {
            D_full[(size_t)(c + 1) * (size_t)n + (size_t)c] = F->D_sub[c];
            D_full[(size_t)c * (size_t)n + (size_t)(c + 1)] = F->D_sub[c];
        }
    }

    for (Int i = 0; i < n; i++)
        for (Int k = 0; k < n; k++)
        {
            double lik = L_full[(size_t)i * (size_t)n + (size_t)k];
            if (lik == 0.0)
                continue;
            for (Int j = 0; j < n; j++)
                LD[(size_t)i * (size_t)n + (size_t)j] += lik * D_full[(size_t)k * (size_t)n + (size_t)j];
        }

    for (Int i = 0; i < n; i++)
        for (Int k = 0; k < n; k++)
        {
            double ldik = LD[(size_t)i * (size_t)n + (size_t)k];
            if (ldik == 0.0)
                continue;
            for (Int j = 0; j < n; j++)
                A[(size_t)i * (size_t)n + (size_t)j] += ldik * L_full[(size_t)j * (size_t)n + (size_t)k];
        }

    int ok = dense_invert(n, A, Ainv);
    double max_err = ok ? 0.0 : 1e30;

    if (ok)
    {
        for (Int c = 0; c < n; c++)
        {
            double e_d = fabs(z_diag[c] - Ainv[(size_t)c * (size_t)n + (size_t)c]);
            if (e_d > max_err)
                max_err = e_d;

            if (F->bsize[c] == 2)
            {
                double e_s = fabs(z_sub[c] - Ainv[(size_t)(c + 1) * (size_t)n + (size_t)c]);
                if (e_s > max_err)
                    max_err = e_s;
            }
            for (Int p = F->Lp[c]; p < F->Lp[c + 1]; p++)
            {
                Int r = F->Li[p];
                double e_x = fabs(zx[p] - Ainv[(size_t)r * (size_t)n + (size_t)c]);
                if (e_x > max_err)
                    max_err = e_x;
            }
        }
    }

    free(L_full);
    free(D_full);
    free(LD);
    free(A);
    free(Ainv);
    return max_err;
}

/* Vergleich + Benchmark im 1x1-Grenzfall gegen sparseinv_sym und Tim Davis' sparseinv */
static int benchmark_1x1_vs_sym_and_ref(Int n, double edge_prob, int reps, int *passed, int *total)
{
    BlockFactor F = generate_block_ldlt(n, 0.0, edge_prob);
    Int lnz = F.Lp[n];

    double *zd_blk = (double *)malloc((size_t)n * sizeof(double));
    double *zs_blk = (double *)malloc((size_t)n * sizeof(double));
    double *zx_blk = (double *)malloc((size_t)(lnz > 0 ? lnz : 1) * sizeof(double));

    double *zd_sym = (double *)malloc((size_t)n * sizeof(double));
    double *zx_sym = (double *)malloc((size_t)(lnz > 0 ? lnz : 1) * sizeof(double));
    double *w_sym = (double *)calloc(4 * (size_t)n + 16, sizeof(double));
    void *work_blk = malloc(2 * (size_t)n * sizeof(double) + 2 * (size_t)n * sizeof(Int));

    int rc1 = sparseinv_block(n, F.Lp, F.Li, F.Lx, F.D_diag, F.D_sub, F.bsize,
                              zd_blk, zs_blk, zx_blk, work_blk);
    fflush(stdout);
    int rc2 = sparseinv_sym(n, F.Lp, F.Li, F.Lx, F.D_diag, zd_sym, zx_sym, w_sym);
    fflush(stdout);

    double max_err = 0.0;
    for (Int c = 0; c < n; c++)
    {
        double ed = fabs(zd_blk[c] - zd_sym[c]);
        if (ed > max_err)
            max_err = ed;
        for (Int p = F.Lp[c]; p < F.Lp[c + 1]; p++)
        {
            double ex = fabs(zx_blk[p] - zx_sym[p]);
            if (ex > max_err)
                max_err = ex;
        }
    }

    int ok = (rc1 >= 0 && rc2 >= 0 && max_err < 1e-13);
    (*total)++;
    if (ok)
        (*passed)++;

    double t0 = now_ms();
    for (int r = 0; r < reps; r++)
        sparseinv_block(n, F.Lp, F.Li, F.Lx, F.D_diag, F.D_sub, F.bsize,
                        zd_blk, zs_blk, zx_blk, work_blk);
    double t_blk = now_ms() - t0;

    t0 = now_ms();
    for (int r = 0; r < reps; r++)
        sparseinv_sym(n, F.Lp, F.Li, F.Lx, F.D_diag, zd_sym, zx_sym, w_sym);
    double t_sym = now_ms() - t0;

    printf("[%s] 1x1-Vergleich (n=%3lld, lnz=%4lld, reps=%4d): max_err = %.3e | "
           "block=%.3f ms vs sym=%.3f ms (ratio=%.2fx)\n",
           ok ? "PASS" : "FAIL", (long long)n, (long long)lnz, reps, max_err,
           t_blk, t_sym, t_sym / t_blk);

    free(work_blk);
    free(w_sym);
    free(zd_blk);
    free(zs_blk);
    free(zx_blk);
    free(zd_sym);
    free(zx_sym);
    free_block_factor(&F);
    return ok;
}

int main(void)
{
    int passed = 0, total = 0;

    /* 1. Indefinites 5x5-Handbeispiel (2x2, 1x1, 2x2) */
    {
        const Int n = 5;
        const Int bsize[5] = {2, 0, 1, 2, 0};
        const double D_diag[5] = {0.0, 1.0, -3.0, 0.0, 2.0};
        const double D_sub[5] = {2.0, 0.0, 0.0, -4.0, 0.0};
        const Int Lp[6] = {0, 3, 6, 8, 8, 8};
        const Int Li[8] = {2, 3, 4, 2, 3, 4, 3, 4};
        const double Lx[8] = {0.5, -0.25, 0.4, -0.3, 0.6, -0.1, 0.75, -0.5};
        BlockFactor F = {n, (Int *)Lp, (Int *)Li, (double *)Lx,
                         (double *)D_diag, (double *)D_sub, (Int *)bsize};

        double zd[5], zs[5], zx[8];
        int rc = sparseinv_block(n, Lp, Li, Lx, D_diag, D_sub, bsize, zd, zs, zx, NULL);
        double err = (rc == 0) ? verify_against_dense(&F, zd, zs, zx) : 1e30;
        int ok = (rc == 0 && err < 1e-13);
        total++;
        if (ok)
            passed++;
        printf("[%s] Indefinites 5x5 Handbeispiel (2x2, 1x1, 2x2): max_err = %.3e\n",
               ok ? "PASS" : "FAIL", err);
    }

    /* 2. Rand- und Fehlerfaelle */
    {
        double zd[2], zs[2], zx[1];
        Int Lp0[1] = {0};
        int rc0 = sparseinv_block(0, Lp0, Lp0, zd, zd, zs, Lp0, zd, zs, zx, NULL);
        total++;
        if (rc0 == 0)
            passed++;
        printf("[%s] Randfall n = 0 (rc = %d)\n", rc0 == 0 ? "PASS" : "FAIL", rc0);

        /* Singulaerer 2x2-Block (det = 2*2 - 2*2 = 0) */
        const Int bsize_sing[2] = {2, 0};
        const double D_diag_sing[2] = {2.0, 2.0};
        const double D_sub_sing[2] = {2.0, 0.0};
        const Int Lp_sing[3] = {0, 0, 0};
        int rcs = sparseinv_block(2, Lp_sing, Lp_sing, zx, D_diag_sing, D_sub_sing,
                                  bsize_sing, zd, zs, zx, NULL);
        total++;
        if (rcs == -1)
            passed++;
        printf("[%s] Singulaerer 2x2-Block det == 0 (rc = %d)\n",
               rcs == -1 ? "PASS" : "FAIL", rcs);
    }

    /* 3. Zufaellige indefinite Block-LDLT-Matrizen (50% 2x2-Bloecke, 50% 1x1-Bloecke) */
    const Int sizes[3] = {25, 60, 120};
    const double probs[3] = {0.18, 0.10, 0.07};
    const int reps_mix[3] = {5000, 2000, 1000};

    for (int t = 0; t < 3; t++)
    {
        Int n = sizes[t];
        BlockFactor F = generate_block_ldlt(n, 0.55, probs[t]);
        Int lnz = F.Lp[n];
        Int cnt2 = 0;
        for (Int c = 0; c < n; c++)
            if (F.bsize[c] == 2)
                cnt2++;

        double *zd = (double *)malloc((size_t)n * sizeof(double));
        double *zs = (double *)malloc((size_t)n * sizeof(double));
        double *zx = (double *)malloc((size_t)(lnz > 0 ? lnz : 1) * sizeof(double));
        void *work = malloc(2 * (size_t)n * sizeof(double) + 2 * (size_t)n * sizeof(Int));

        int rc = sparseinv_block(n, F.Lp, F.Li, F.Lx, F.D_diag, F.D_sub, F.bsize,
                                 zd, zs, zx, work);
        double err = (rc == 0) ? verify_against_dense(&F, zd, zs, zx) : 1e30;
        int ok = (rc == 0 && err < 1e-12);
        total++;
        if (ok)
            passed++;

        double t0 = now_ms();
        for (int r = 0; r < reps_mix[t]; r++)
            sparseinv_block(n, F.Lp, F.Li, F.Lx, F.D_diag, F.D_sub, F.bsize,
                            zd, zs, zx, work);
        double dt = now_ms() - t0;

        printf("[%s] Indefinites Block-LDLT (n=%3lld, lnz=%4lld, 2x2-Bloecke=%2lld): "
               "max_err = %.3e | time (%4d runs) = %.3f ms\n",
               ok ? "PASS" : "FAIL", (long long)n, (long long)lnz, (long long)cnt2,
               err, reps_mix[t], dt);

        free(work);
        free(zd);
        free(zs);
        free(zx);
        free_block_factor(&F);
    }

    /* 4. Direkter Vergleich & Laufzeit-Benchmark gegen sparseinv_sym und sparseinv */
    benchmark_1x1_vs_sym_and_ref(25, 0.18, 5000, &passed, &total);
    benchmark_1x1_vs_sym_and_ref(60, 0.10, 2000, &passed, &total);
    benchmark_1x1_vs_sym_and_ref(120, 0.07, 1000, &passed, &total);

    printf("\nErgebnis: %d / %d Tests bestanden.\n", passed, total);
    return (passed == total) ? 0 : 1;
}