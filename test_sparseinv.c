#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "sparseinv.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

/* Deklarationen der Funktionen aus sparseinv_sym.c und sparseinv_asym.c */
int sparseinv_sym(
    Int n,
    const Int *Lp,
    const Int *Li,
    const double *Lx,
    const double *d,
    double *Zdiag,
    double *Zx,
    double *Work);

int sparseinv_asym(
    Int n,
    const Int *Lp, const Int *Li, const double *Lx,
    const Int *Up, const Int *Uj, const double *Ux,
    const double *D,
    double *diag, double *zl, double *zu,
    void *Work);

/* Hochaufloesende monotone Zeitmessung in Sekunden */
static double now_sec(void)
{
#ifdef _WIN32
    LARGE_INTEGER freq, counter;
    if (QueryPerformanceFrequency(&freq) && freq.QuadPart != 0 &&
        QueryPerformanceCounter(&counter))
    {
        return (double)counter.QuadPart / (double)freq.QuadPart;
    }
    return 0.0;
#elif defined(CLOCK_MONOTONIC)
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
#else
    return (double)clock() / (double)CLOCKS_PER_SEC;
#endif
}

/* Dichte Inversion einer n x n Matrix per Gauss-Jordan */
static int dense_invert(int n, const double *A, double *Ainv)
{
    double *aug = (double *)malloc((size_t)n * (size_t)(2 * n) * sizeof(double));
    int i, j, k, piv;
    double max_val, tmp, factor, diag;

    if (!aug)
        return 0;

    for (i = 0; i < n; i++)
    {
        for (j = 0; j < n; j++)
        {
            aug[i * 2 * n + j] = A[i * n + j];
            aug[i * 2 * n + n + j] = (i == j) ? 1.0 : 0.0;
        }
    }

    for (k = 0; k < n; k++)
    {
        piv = k;
        max_val = fabs(aug[k * 2 * n + k]);
        for (i = k + 1; i < n; i++)
        {
            double v = fabs(aug[i * 2 * n + k]);
            if (v > max_val)
            {
                max_val = v;
                piv = i;
            }
        }
        if (max_val == 0.0)
        {
            free(aug);
            return 0;
        }
        if (piv != k)
        {
            for (j = 0; j < 2 * n; j++)
            {
                tmp = aug[k * 2 * n + j];
                aug[k * 2 * n + j] = aug[piv * 2 * n + j];
                aug[piv * 2 * n + j] = tmp;
            }
        }

        diag = aug[k * 2 * n + k];
        for (j = 0; j < 2 * n; j++)
        {
            aug[k * 2 * n + j] /= diag;
        }

        for (i = 0; i < n; i++)
        {
            if (i == k)
                continue;
            factor = aug[i * 2 * n + k];
            for (j = 0; j < 2 * n; j++)
            {
                aug[i * 2 * n + j] -= factor * aug[k * 2 * n + j];
            }
        }
    }

    for (i = 0; i < n; i++)
    {
        for (j = 0; j < n; j++)
        {
            Ainv[i * n + j] = aug[i * 2 * n + n + j];
        }
    }

    free(aug);
    return 1;
}

/* Baut dichte symmetrische Matrix A = (L + I) * D * (L + I)^T aus strikt unterem CSC */
static void build_dense_A_sym(
    int n,
    const Int *Lp, const Int *Li, const double *Lx,
    const double *d,
    double *A)
{
    double *LI = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    int j, p, i, r, c, k;

    for (i = 0; i < n; i++)
    {
        LI[i * n + i] = 1.0;
    }
    for (j = 0; j < n; j++)
    {
        for (p = (int)Lp[j]; p < (int)Lp[j + 1]; p++)
        {
            i = (int)Li[p];
            LI[i * n + j] = Lx[p];
        }
    }

    for (r = 0; r < n; r++)
    {
        for (c = 0; c < n; c++)
        {
            double sum = 0.0;
            for (k = 0; k < n; k++)
            {
                sum += LI[r * n + k] * d[k] * LI[c * n + k];
            }
            A[r * n + c] = sum;
        }
    }

    free(LI);
}

/* Baut dichte asymmetrische Matrix A = (L + I) * D * (U_csr + I)
 * L: strikt unteres Dreieck in CSC (Lp, Li, Lx)
 * U_csr: strikt oberes Dreieck in CSR (Up_csr[r]..Up_csr[r+1]-1 -> Spalte c > r)
 */
static void build_dense_A_asym(
    int n,
    const Int *Lp, const Int *Li, const double *Lx,
    const Int *Up_csr, const Int *Uj_csr, const double *Ux_csr,
    const double *d,
    double *A)
{
    double *LI = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    double *UI = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    int j, p, i, r, c, k;

    for (i = 0; i < n; i++)
    {
        LI[i * n + i] = 1.0;
        UI[i * n + i] = 1.0;
    }

    for (j = 0; j < n; j++)
    {
        for (p = (int)Lp[j]; p < (int)Lp[j + 1]; p++)
        {
            i = (int)Li[p];
            LI[i * n + j] = Lx[p];
        }
    }

    for (r = 0; r < n; r++)
    {
        for (p = (int)Up_csr[r]; p < (int)Up_csr[r + 1]; p++)
        {
            c = (int)Uj_csr[p];
            UI[r * n + c] = Ux_csr[p];
        }
    }

    /* A[r, c] = sum_k LI[r, k] * d[k] * UI[k, c] */
    for (r = 0; r < n; r++)
    {
        for (c = 0; c < n; c++)
        {
            double sum = 0.0;
            for (k = 0; k < n; k++)
            {
                sum += LI[r * n + k] * d[k] * UI[k * n + c];
            }
            A[r * n + c] = sum;
        }
    }

    free(LI);
    free(UI);
}

/* Baut aus strikt unterem CSC (Lp, Li) und strikt oberem CSR (Up_csr, Uj_csr)
 * das CSC-Muster (Zp, Zi) fuer das Original sparseinv auf.
 */
static int build_asym_z_pattern(
    Int n,
    const Int *Lp, const Int *Li,
    const Int *Up_csr, const Int *Uj_csr,
    Int **p_Zp, Int **p_Zi)
{
    Int *col_counts = (Int *)calloc((size_t)(n > 0 ? n : 1), sizeof(Int));
    Int *Zp = (Int *)malloc((size_t)(n + 1) * sizeof(Int));
    Int *Zi = NULL;
    Int *pos = NULL;
    Int j, p, r, c, nnz_z = 0;

    if (!col_counts || !Zp)
    {
        free(col_counts);
        free(Zp);
        return 0;
    }

    for (j = 0; j < n; j++)
    {
        col_counts[j] += 1; /* Diagonale (j, j) */
        for (p = Lp[j]; p < Lp[j + 1]; p++)
        {
            col_counts[j] += 1; /* strikt unterer Eintrag (Li[p], j) in Spalte j */
        }
    }

    for (r = 0; r < n; r++)
    {
        for (p = Up_csr[r]; p < Up_csr[r + 1]; p++)
        {
            c = Uj_csr[p];
            col_counts[c] += 1; /* strikt oberer Eintrag (r, c) in Spalte c */
        }
    }

    Zp[0] = 0;
    for (j = 0; j < n; j++)
    {
        nnz_z += col_counts[j];
        Zp[j + 1] = nnz_z;
    }

    Zi = (Int *)malloc((size_t)(nnz_z > 0 ? nnz_z : 1) * sizeof(Int));
    pos = (Int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(Int));
    if (!Zi || !pos)
    {
        free(col_counts);
        free(Zp);
        free(Zi);
        free(pos);
        return 0;
    }

    for (j = 0; j < n; j++)
    {
        pos[j] = Zp[j];
        Zi[pos[j]++] = j; /* Diagonale */
        for (p = Lp[j]; p < Lp[j + 1]; p++)
        {
            Zi[pos[j]++] = Li[p];
        }
    }

    for (r = 0; r < n; r++)
    {
        for (p = Up_csr[r]; p < Up_csr[r + 1]; p++)
        {
            c = Uj_csr[p];
            Zi[pos[c]++] = r;
        }
    }

    /* Zeilenindizes je Spalte aufsteigend sortieren */
    for (j = 0; j < n; j++)
    {
        Int start = Zp[j];
        Int end = Zp[j + 1];
        Int a, b;
        for (a = start; a < end; a++)
        {
            for (b = a + 1; b < end; b++)
            {
                if (Zi[b] < Zi[a])
                {
                    Int tmp = Zi[a];
                    Zi[a] = Zi[b];
                    Zi[b] = tmp;
                }
            }
        }
    }

    free(col_counts);
    free(pos);
    *p_Zp = Zp;
    *p_Zi = Zi;
    return 1;
}

/* Prueft ein einzelnes symmetrisches Problem gegen die dichte Inverse */
static int check_case_sym(
    const char *label,
    int n,
    const Int *Lp, const Int *Li, const double *Lx,
    const double *d,
    double tol)
{
    int lnz = (n > 0) ? (int)Lp[n] : 0;
    size_t work_bytes = (size_t)(n > 0 ? n : 1) * (sizeof(double) + sizeof(Int));
    double *Zdiag = (double *)calloc((size_t)(n > 0 ? n : 1), sizeof(double));
    double *Zx = (double *)calloc((size_t)(lnz > 0 ? lnz : 1), sizeof(double));
    double *Work = (double *)calloc((work_bytes + sizeof(double) - 1) / sizeof(double), sizeof(double));
    double *A = (double *)calloc((size_t)(n > 0 ? n * n : 1), sizeof(double));
    double *Ainv = (double *)calloc((size_t)(n > 0 ? n * n : 1), sizeof(double));
    double max_err = 0.0;
    int ok, j, p;

    if (!Zdiag || !Zx || !Work || !A || !Ainv)
    {
        printf("[FAIL] %s (sym): Speicherallokation fehlgeschlagen\n", label);
        free(Zdiag);
        free(Zx);
        free(Work);
        free(A);
        free(Ainv);
        return 0;
    }

    ok = sparseinv_sym((Int)n, Lp, Li, Lx, d, Zdiag, Zx, Work);
    if (!ok)
    {
        printf("[FAIL] %s (sym): sparseinv_sym lieferte 0 statt 1\n", label);
        free(Zdiag);
        free(Zx);
        free(Work);
        free(A);
        free(Ainv);
        return 0;
    }

    if (n > 0)
    {
        build_dense_A_sym(n, Lp, Li, Lx, d, A);
        if (!dense_invert(n, A, Ainv))
        {
            printf("[FAIL] %s (sym): dense_invert fehlgeschlagen\n", label);
            free(Zdiag);
            free(Zx);
            free(Work);
            free(A);
            free(Ainv);
            return 0;
        }

        for (j = 0; j < n; j++)
        {
            double err_d = fabs(Zdiag[j] - Ainv[j * n + j]);
            if (err_d > max_err)
                max_err = err_d;

            for (p = (int)Lp[j]; p < (int)Lp[j + 1]; p++)
            {
                int r = (int)Li[p];
                double err_l = fabs(Zx[p] - Ainv[r * n + j]);
                if (err_l > max_err)
                    max_err = err_l;
            }
        }
    }

    free(Zdiag);
    free(Zx);
    free(Work);
    free(A);
    free(Ainv);

    if (max_err <= tol && !isnan(max_err))
    {
        printf("[PASS] %-28s (n=%3d, lnz=%4d): max_err = %.3e\n", label, n, lnz, max_err);
        return 1;
    }
    else
    {
        printf("[FAIL] %-28s (n=%3d, lnz=%4d): max_err = %.3e > %.3e\n", label, n, lnz, max_err, tol);
        return 0;
    }
}

/* Prueft ein einzelnes asymmetrisches Problem gegen die dichte Inverse */
static int check_case_asym(
    const char *label,
    int n,
    const Int *Lp, const Int *Li, const double *Lx,
    const Int *Up_csr, const Int *Uj_csr, const double *Ux_csr,
    const double *d,
    double tol)
{
    int lnz = (n > 0) ? (int)Lp[n] : 0;
    int unnz = (n > 0) ? (int)Up_csr[n] : 0;
    double *diag = (double *)calloc((size_t)(n > 0 ? n : 1), sizeof(double));
    double *zl = (double *)calloc((size_t)(lnz > 0 ? lnz : 1), sizeof(double));
    double *zu = (double *)calloc((size_t)(unnz > 0 ? unnz : 1), sizeof(double));
    double *A = (double *)calloc((size_t)(n > 0 ? n * n : 1), sizeof(double));
    double *Ainv = (double *)calloc((size_t)(n > 0 ? n * n : 1), sizeof(double));
    double max_err = 0.0;
    int rc, j, p, r, c;

    if (!diag || !zl || !zu || !A || !Ainv)
    {
        printf("[FAIL] %s (asym): Speicherallokation fehlgeschlagen\n", label);
        free(diag);
        free(zl);
        free(zu);
        free(A);
        free(Ainv);
        return 0;
    }

    rc = sparseinv_asym((Int)n, Lp, Li, Lx, Up_csr, Uj_csr, Ux_csr, d, diag, zl, zu, NULL);
    if (rc != 0)
    {
        printf("[FAIL] %s (asym): sparseinv_asym lieferte rc=%d statt 0\n", label, rc);
        free(diag);
        free(zl);
        free(zu);
        free(A);
        free(Ainv);
        return 0;
    }

    if (n > 0)
    {
        build_dense_A_asym(n, Lp, Li, Lx, Up_csr, Uj_csr, Ux_csr, d, A);
        if (!dense_invert(n, A, Ainv))
        {
            printf("[FAIL] %s (asym): dense_invert fehlgeschlagen\n", label);
            free(diag);
            free(zl);
            free(zu);
            free(A);
            free(Ainv);
            return 0;
        }

        for (j = 0; j < n; j++)
        {
            double err_d = fabs(diag[j] - Ainv[j * n + j]);
            if (err_d > max_err)
                max_err = err_d;

            for (p = (int)Lp[j]; p < (int)Lp[j + 1]; p++)
            {
                r = (int)Li[p];
                double err_l = fabs(zl[p] - Ainv[r * n + j]);
                if (err_l > max_err)
                    max_err = err_l;
            }
        }

        for (r = 0; r < n; r++)
        {
            for (p = (int)Up_csr[r]; p < (int)Up_csr[r + 1]; p++)
            {
                c = (int)Uj_csr[p];
                double err_u = fabs(zu[p] - Ainv[r * n + c]);
                if (err_u > max_err)
                    max_err = err_u;
            }
        }
    }

    free(diag);
    free(zl);
    free(zu);
    free(A);
    free(Ainv);

    if (max_err <= tol && !isnan(max_err))
    {
        printf("[PASS] %-28s (n=%3d, lnz=%4d, unnz=%4d): max_err = %.3e\n",
               label, n, lnz, unnz, max_err);
        return 1;
    }
    else
    {
        printf("[FAIL] %-28s (n=%3d, lnz=%4d, unnz=%4d): max_err = %.3e > %.3e\n",
               label, n, lnz, unnz, max_err, tol);
        return 0;
    }
}

/* Einfacher deterministischer PRNG (unabhaengig von rand()-Implementierung) */
static unsigned int next_rng(unsigned int *state)
{
    *state = (*state * 1664525u + 1013904223u);
    return *state;
}

static double rng_uniform(unsigned int *state, double lo, double hi)
{
    double u = (double)(next_rng(state) >> 8) / (double)(1u << 24);
    return lo + u * (hi - lo);
}

/* Erzeugt ein zufaelliges strikt unteres CSC-Muster inkl. symbolischem Fill-in */
static void generate_random_lower_csc(
    int n,
    double density,
    unsigned int *seed,
    Int **p_Lp,
    Int **p_Li,
    double **p_Lx,
    double **p_d)
{
    double *L_dense = (double *)calloc((size_t)(n > 0 ? n * n : 1), sizeof(double));
    unsigned char *pattern = (unsigned char *)calloc((size_t)(n > 0 ? n * n : 1), sizeof(unsigned char));
    double *d = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    Int *Lp = (Int *)malloc((size_t)(n + 1) * sizeof(Int));
    Int *Li = NULL;
    double *Lx = NULL;
    int j, i, k, nnz = 0;

    for (j = 0; j < n; j++)
    {
        double sign = (next_rng(seed) & 1u) ? 1.0 : -1.0;
        d[j] = sign * rng_uniform(seed, 0.8, 3.0);

        for (i = j + 1; i < n; i++)
        {
            if (rng_uniform(seed, 0.0, 1.0) < density)
            {
                L_dense[i * n + j] = rng_uniform(seed, -0.4, 0.4);
                pattern[i * n + j] = 1;
            }
        }
    }

    for (j = 0; j < n; j++)
    {
        for (i = j + 1; i < n; i++)
        {
            if (!pattern[i * n + j])
                continue;
            for (k = i + 1; k < n; k++)
            {
                if (pattern[k * n + j])
                {
                    pattern[k * n + i] = 1;
                }
            }
        }
    }

    for (j = 0; j < n; j++)
    {
        for (i = j + 1; i < n; i++)
        {
            if (pattern[i * n + j])
                nnz++;
        }
    }

    Li = (Int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(Int));
    Lx = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));

    nnz = 0;
    Lp[0] = 0;
    for (j = 0; j < n; j++)
    {
        for (i = j + 1; i < n; i++)
        {
            if (pattern[i * n + j])
            {
                Li[nnz] = (Int)i;
                Lx[nnz] = L_dense[i * n + j];
                nnz++;
            }
        }
        Lp[j + 1] = (Int)nnz;
    }

    free(L_dense);
    free(pattern);

    *p_Lp = Lp;
    *p_Li = Li;
    *p_Lx = Lx;
    *p_d = d;
}

/* Erzeugt ein gekoppeltes asymmetrisches LU-Paar (L in CSC, U in CSR)
 * inklusive symbolischem LU-Fill-in und symmetrischer Z-Huelle um L + U.
 */
static void generate_random_asym_lu(
    int n,
    double density,
    unsigned int *seed,
    Int **p_Lp, Int **p_Li, double **p_Lx,
    Int **p_Up_csr, Int **p_Uj_csr, double **p_Ux_csr,
    double **p_d)
{
    double *L_dense = (double *)calloc((size_t)(n > 0 ? n * n : 1), sizeof(double));
    double *U_dense = (double *)calloc((size_t)(n > 0 ? n * n : 1), sizeof(double));
    unsigned char *pat_L = (unsigned char *)calloc((size_t)(n > 0 ? n * n : 1), sizeof(unsigned char));
    unsigned char *pat_U = (unsigned char *)calloc((size_t)(n > 0 ? n * n : 1), sizeof(unsigned char));
    double *d = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    Int *Lp = (Int *)malloc((size_t)(n + 1) * sizeof(Int));
    Int *Up = (Int *)malloc((size_t)(n + 1) * sizeof(Int));
    Int *Li = NULL, *Uj = NULL;
    double *Lx = NULL, *Ux = NULL;
    int k, i, j, lnz = 0, unnz = 0;

    for (k = 0; k < n; k++)
    {
        double sign = (next_rng(seed) & 1u) ? 1.0 : -1.0;
        d[k] = sign * rng_uniform(seed, 0.8, 3.0);

        for (i = k + 1; i < n; i++)
        {
            if (rng_uniform(seed, 0.0, 1.0) < density)
            {
                L_dense[i * n + k] = rng_uniform(seed, -0.4, 0.4);
                pat_L[i * n + k] = 1;
            }
        }
        for (j = k + 1; j < n; j++)
        {
            if (rng_uniform(seed, 0.0, 1.0) < density)
            {
                U_dense[k * n + j] = rng_uniform(seed, -0.4, 0.4);
                pat_U[k * n + j] = 1;
            }
        }
    }

    /* Gekoppeltes symbolisches LU-Fill-in + symmetrische Z-Huelle */
    for (k = 0; k < n; k++)
    {
        for (i = k + 1; i < n; i++)
        {
            if (pat_L[i * n + k] || pat_U[k * n + i])
            {
                pat_L[i * n + k] = 1;
                pat_U[k * n + i] = 1;
            }
        }

        for (i = k + 1; i < n; i++)
        {
            if (!pat_L[i * n + k])
                continue;
            for (j = k + 1; j < n; j++)
            {
                if (!pat_U[k * n + j] || i == j)
                    continue;
                if (i > j)
                {
                    pat_L[i * n + j] = 1;
                    pat_U[j * n + i] = 1;
                }
                else
                {
                    pat_U[i * n + j] = 1;
                    pat_L[j * n + i] = 1;
                }
            }
        }
    }

    for (j = 0; j < n; j++)
    {
        for (i = j + 1; i < n; i++)
        {
            if (pat_L[i * n + j])
                lnz++;
        }
    }
    for (i = 0; i < n; i++)
    {
        for (j = i + 1; j < n; j++)
        {
            if (pat_U[i * n + j])
                unnz++;
        }
    }

    Li = (Int *)malloc((size_t)(lnz > 0 ? lnz : 1) * sizeof(Int));
    Lx = (double *)malloc((size_t)(lnz > 0 ? lnz : 1) * sizeof(double));
    Uj = (Int *)malloc((size_t)(unnz > 0 ? unnz : 1) * sizeof(Int));
    Ux = (double *)malloc((size_t)(unnz > 0 ? unnz : 1) * sizeof(double));

    lnz = 0;
    Lp[0] = 0;
    for (j = 0; j < n; j++)
    {
        for (i = j + 1; i < n; i++)
        {
            if (pat_L[i * n + j])
            {
                Li[lnz] = (Int)i;
                Lx[lnz] = L_dense[i * n + j];
                lnz++;
            }
        }
        Lp[j + 1] = (Int)lnz;
    }

    unnz = 0;
    Up[0] = 0;
    for (i = 0; i < n; i++)
    {
        for (j = i + 1; j < n; j++)
        {
            if (pat_U[i * n + j])
            {
                Uj[unnz] = (Int)j;
                Ux[unnz] = U_dense[i * n + j];
                unnz++;
            }
        }
        Up[i + 1] = (Int)unnz;
    }

    free(L_dense);
    free(U_dense);
    free(pat_L);
    free(pat_U);

    *p_Lp = Lp;
    *p_Li = Li;
    *p_Lx = Lx;
    *p_Up_csr = Up;
    *p_Uj_csr = Uj;
    *p_Ux_csr = Ux;
    *p_d = d;
}

/* Baut aus strictly-lower CSC (Lp, Li) das symmetrische CSC-Muster von Z auf */
static int build_symmetric_z_pattern(
    Int n,
    const Int *Lp,
    const Int *Li,
    Int **p_Zp,
    Int **p_Zi)
{
    Int *col_counts = (Int *)calloc((size_t)(n > 0 ? n : 1), sizeof(Int));
    Int *Zp = (Int *)malloc((size_t)(n + 1) * sizeof(Int));
    Int *Zi = NULL;
    Int *pos = NULL;
    Int j, i, p, nnz_z = 0;

    if (!col_counts || !Zp)
    {
        free(col_counts);
        free(Zp);
        return 0;
    }

    for (j = 0; j < n; j++)
    {
        col_counts[j] += 1;
        for (p = Lp[j]; p < Lp[j + 1]; p++)
        {
            i = Li[p];
            col_counts[j] += 1;
            col_counts[i] += 1;
        }
    }

    Zp[0] = 0;
    for (j = 0; j < n; j++)
    {
        nnz_z += col_counts[j];
        Zp[j + 1] = nnz_z;
    }

    Zi = (Int *)malloc((size_t)(nnz_z > 0 ? nnz_z : 1) * sizeof(Int));
    pos = (Int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(Int));
    if (!Zi || !pos)
    {
        free(col_counts);
        free(Zp);
        free(Zi);
        free(pos);
        return 0;
    }

    for (j = 0; j < n; j++)
    {
        pos[j] = Zp[j];
    }

    for (j = 0; j < n; j++)
    {
        Zi[pos[j]++] = j;
        for (p = Lp[j]; p < Lp[j + 1]; p++)
        {
            i = Li[p];
            Zi[pos[j]++] = i;
            Zi[pos[i]++] = j;
        }
    }

    for (j = 0; j < n; j++)
    {
        Int start = Zp[j];
        Int end = Zp[j + 1];
        Int a, b;
        for (a = start; a < end; a++)
        {
            for (b = a + 1; b < end; b++)
            {
                if (Zi[b] < Zi[a])
                {
                    Int tmp = Zi[a];
                    Zi[a] = Zi[b];
                    Zi[b] = tmp;
                }
            }
        }
    }

    free(col_counts);
    free(pos);
    *p_Zp = Zp;
    *p_Zi = Zi;
    return 1;
}

/* Hilfsfunktion: Wert Z[row, col] aus sparseinv-Ergebnis (Zp, Zi, Zx_full) lesen */
static double get_z_from_csc(
    Int row,
    Int col,
    const Int *Zp,
    const Int *Zi,
    const double *Zx_full)
{
    Int p;
    for (p = Zp[col]; p < Zp[col + 1]; p++)
    {
        if (Zi[p] == row)
        {
            return Zx_full[p];
        }
    }
    return 0.0;
}

/* Vergleicht sparseinv und sparseinv_sym auf einer symmetrischen Matrix */
static void benchmark_and_compare_symmetric(
    const char *label,
    Int n,
    const Int *Lp,
    const Int *Li,
    const double *Lx,
    const double *d,
    int reps)
{
    Int lnz = Lp[n];
    Int *Zp = NULL;
    Int *Zi = NULL;
    double *Zx_full = NULL;
    double *Zdiag_sym = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    double *Zx_sym = (double *)malloc((size_t)(lnz > 0 ? lnz : 1) * sizeof(double));
    double *work_sym = (double *)calloc((size_t)(2 * (n > 0 ? n : 1)), sizeof(double));

    double *z_gen = (double *)calloc((size_t)(n > 0 ? n : 1), sizeof(double));
    Int *Zdiagp = (Int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(Int));
    Int *Lmunch = (Int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(Int));

    const Int *Up = Lp;
    const Int *Uj = Li;
    const double *Ux = Lx;

    Int ok_sym = 0, ok_gen = 0;
    Int j, p;
    double max_diag_err = 0.0;
    double max_off_err = 0.0;
    double t0, ms_sym = 0.0, ms_gen = 0.0;
    int r;

    if (!build_symmetric_z_pattern(n, Lp, Li, &Zp, &Zi))
    {
        printf("[ERR] Speicherfehler beim Aufbau des Z-Musters (%s)\n", label);
        goto cleanup;
    }

    Zx_full = (double *)calloc((size_t)(Zp[n] > 0 ? Zp[n] : 1), sizeof(double));

    /* Warm-up */
    (void)sparseinv_sym(n, Lp, Li, Lx, d, Zdiag_sym, Zx_sym, work_sym);
    memset(z_gen, 0, (size_t)(n > 0 ? n : 1) * sizeof(double));
    (void)sparseinv(n, (Int *)Lp, (Int *)Li, (double *)Lx, (double *)d,
                    (Int *)Up, (Int *)Uj, (double *)Ux,
                    Zp, Zi, Zx_full, z_gen, Zdiagp, Lmunch);

    /* 1. Laufzeitmessung sparseinv_sym */
    t0 = now_sec();
    for (r = 0; r < reps; r++)
    {
        ok_sym = sparseinv_sym(n, Lp, Li, Lx, d, Zdiag_sym, Zx_sym, work_sym);
    }
    ms_sym = 1000.0 * (now_sec() - t0);

    /* 2. Laufzeitmessung sparseinv (allgemeine Version) */
    t0 = now_sec();
    for (r = 0; r < reps; r++)
    {
        memset(z_gen, 0, (size_t)(n > 0 ? n : 1) * sizeof(double));
        ok_gen = sparseinv(
            n,
            (Int *)Lp, (Int *)Li, (double *)Lx,
            (double *)d,
            (Int *)Up, (Int *)Uj, (double *)Ux,
            Zp, Zi,
            Zx_full,
            z_gen, Zdiagp, Lmunch);
    }
    ms_gen = 1000.0 * (now_sec() - t0);

    if (!ok_sym || !ok_gen)
    {
        printf("[FAIL] %s: ok_sym=%d, ok_gen=%d\n", label, (int)ok_sym, (int)ok_gen);
        goto cleanup;
    }

    /* 3. Numerischer Vergleich Diagonale und strikt unteres Dreieck */
    for (j = 0; j < n; j++)
    {
        double z_gen_diag = get_z_from_csc(j, j, Zp, Zi, Zx_full);
        double err_d = fabs(Zdiag_sym[j] - z_gen_diag);
        if (err_d > max_diag_err)
        {
            max_diag_err = err_d;
        }

        for (p = Lp[j]; p < Lp[j + 1]; p++)
        {
            Int i = Li[p];
            double z_gen_ij = get_z_from_csc(i, j, Zp, Zi, Zx_full);
            double err_ij = fabs(Zx_sym[p] - z_gen_ij);
            if (err_ij > max_off_err)
            {
                max_off_err = err_ij;
            }
        }
    }

    printf(
        "[COMPARE] %-22s (n=%3d, lnz=%4d, reps=%d)\n"
        "          max_err: diag=%.3e, lower=%.3e\n"
        "          time (%d runs): sparseinv_sym=%.3f ms | sparseinv=%.3f ms (ratio=%.2fx)\n",
        label, (int)n, (int)lnz, reps,
        max_diag_err, max_off_err,
        reps, ms_sym, ms_gen,
        (ms_sym > 0.0) ? (ms_gen / ms_sym) : 0.0);

cleanup:
    free(Zp);
    free(Zi);
    free(Zx_full);
    free(Zdiag_sym);
    free(Zx_sym);
    free(work_sym);
    free(z_gen);
    free(Zdiagp);
    free(Lmunch);
}

/* Vergleicht sparseinv und sparseinv_asym auf einer asymmetrischen Matrix */
static void benchmark_and_compare_asymmetric(
    const char *label,
    Int n,
    const Int *Lp, const Int *Li, const double *Lx,
    const Int *Up_csr, const Int *Uj_csr, const double *Ux_csr,
    const double *d,
    int reps)
{
    Int lnz = Lp[n];
    Int unnz = Up_csr[n];
    Int *Up_csc = NULL, *Ui_csc = NULL;
    double *Ux_csc = NULL;
    Int *Zp = NULL, *Zi = NULL;
    double *Zx_full = NULL;

    double *diag_asym = (double *)calloc((size_t)(n > 0 ? n : 1), sizeof(double));
    double *zl_asym = (double *)calloc((size_t)(lnz > 0 ? lnz : 1), sizeof(double));
    double *zu_asym = (double *)calloc((size_t)(unnz > 0 ? unnz : 1), sizeof(double));
    /*void *work_asym = malloc((size_t)(n > 0 ? n : 1) * (sizeof(double) + 2 * sizeof(Int))); */
    void *work_asym = malloc((size_t)(n > 0 ? n : 1) * (sizeof(double) + 3 * sizeof(Int)));

    double *z_gen = (double *)calloc((size_t)(n > 0 ? n : 1), sizeof(double));
    Int *Zdiagp = (Int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(Int));
    Int *Lmunch = (Int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(Int));

    Int ok_gen = 0;
    int rc_asym = -1;
    Int k, p, i;
    double max_diag_err = 0.0;
    double max_lower_err = 0.0;
    double max_upper_err = 0.0;
    double t0, ms_asym = 0.0, ms_gen = 0.0;
    int r;

    if (!work_asym ||
        !build_asym_z_pattern(n, Lp, Li, Up_csr, Uj_csr, &Zp, &Zi))
    {
        printf("[ERR] Speicherfehler beim Aufbau der asymmetrischen Strukturen (%s)\n", label);
        goto cleanup;
    }

    Zx_full = (double *)calloc((size_t)(Zp[n] > 0 ? Zp[n] : 1), sizeof(double));

    /* Warm-up */
    rc_asym = sparseinv_asym(n, Lp, Li, Lx, Up_csr, Uj_csr, Ux_csr, d,
                             diag_asym, zl_asym, zu_asym, work_asym);
    memset(z_gen, 0, (size_t)(n > 0 ? n : 1) * sizeof(double));
    ok_gen = sparseinv(n, (Int *)Lp, (Int *)Li, (double *)Lx, (double *)d,
                       (Int *)Up_csr, (Int *)Uj_csr, (double *)Ux_csr,
                       Zp, Zi, Zx_full, z_gen, Zdiagp, Lmunch);

    if (rc_asym != 0 || !ok_gen)
    {
        printf("[FAIL] %s (asym): rc_asym=%d, ok_gen=%d\n", label, rc_asym, (int)ok_gen);
        goto cleanup;
    }

    /* 1. Laufzeitmessung sparseinv_asym */
    t0 = now_sec();
    for (r = 0; r < reps; r++)
    {
        rc_asym = sparseinv_asym(n, Lp, Li, Lx, Up_csr, Uj_csr, Ux_csr, d,
                                 diag_asym, zl_asym, zu_asym, work_asym);
    }
    ms_asym = 1000.0 * (now_sec() - t0);

    /* 2. Laufzeitmessung sparseinv (allgemeine Version) */
    t0 = now_sec();
    for (r = 0; r < reps; r++)
    {
        memset(z_gen, 0, (size_t)(n > 0 ? n : 1) * sizeof(double));
        ok_gen = sparseinv(
            n,
            (Int *)Lp, (Int *)Li, (double *)Lx,
            (double *)d,
            (Int *)Up_csr, (Int *)Uj_csr, (double *)Ux_csr,
            Zp, Zi,
            Zx_full,
            z_gen, Zdiagp, Lmunch);
    }
    ms_gen = 1000.0 * (now_sec() - t0);

    if (rc_asym != 0 || !ok_gen)
    {
        printf("[FAIL] %s (asym benchmark): rc_asym=%d, ok_gen=%d\n", label, rc_asym, (int)ok_gen);
        goto cleanup;
    }

    /* 3. Numerischer Vergleich Diagonale, unteres und oberes Dreieck */
    for (k = 0; k < n; k++)
    {
        double z_gen_diag = get_z_from_csc(k, k, Zp, Zi, Zx_full);
        double err_d = fabs(diag_asym[k] - z_gen_diag);
        if (err_d > max_diag_err)
            max_diag_err = err_d;

        for (p = Lp[k]; p < Lp[k + 1]; p++)
        {
            i = Li[p];
            double z_gen_ik = get_z_from_csc(i, k, Zp, Zi, Zx_full);
            double err_l = fabs(zl_asym[p] - z_gen_ik);
            if (err_l > max_lower_err)
                max_lower_err = err_l;
        }
    }

    for (i = 0; i < n; i++)
    {
        for (p = Up_csr[i]; p < Up_csr[i + 1]; p++)
        {
            k = Uj_csr[p];
            double z_gen_ik = get_z_from_csc(i, k, Zp, Zi, Zx_full);
            double err_u = fabs(zu_asym[p] - z_gen_ik);
            if (err_u > max_upper_err)
                max_upper_err = err_u;
        }
    }

    printf(
        "[COMPARE ASYM] %-17s (n=%3d, lnz=%4d, unnz=%4d, reps=%d)\n"
        "               max_err: diag=%.3e, lower=%.3e, upper=%.3e\n"
        "               time (%d runs): sparseinv_asym=%.3f ms | sparseinv=%.3f ms (ratio=%.2fx)\n",
        label, (int)n, (int)lnz, (int)unnz, reps,
        max_diag_err, max_lower_err, max_upper_err,
        reps, ms_asym, ms_gen,
        (ms_asym > 0.0) ? (ms_gen / ms_asym) : 0.0);

cleanup:
    free(Up_csc);
    free(Ui_csc);
    free(Ux_csc);
    free(Zp);
    free(Zi);
    free(Zx_full);
    free(diag_asym);
    free(zl_asym);
    free(zu_asym);
    free(work_asym);
    free(z_gen);
    free(Zdiagp);
    free(Lmunch);
}

int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    int passed = 0;
    int total = 0;
    const double tol = 1e-12;

    /* 1. Handbeispiel 3x3 (symmetrische Z-Huelle: (2, 0) in L <-> (0, 2) in U) */
    {
        const Int Lp[4] = {0, 2, 3, 3};
        const Int Li[3] = {1, 2, 2};
        const double Lx[3] = {0.5, -0.25, 0.4};
        const Int Up_csr[4] = {0, 2, 3, 3};
        const Int Uj_csr[3] = {1, 2, 2};
        const double Ux_csr[3] = {-0.3, 0.0, 0.2};
        const double d[3] = {2.0, 1.5, 4.0};

        total++;
        passed += check_case_sym("Handbeispiel 3x3", 3, Lp, Li, Lx, d, tol);
        benchmark_and_compare_symmetric("Handbeispiel 3x3", 3, Lp, Li, Lx, d, 20000);

        total++;
        passed += check_case_asym("Handbeispiel 3x3", 3, Lp, Li, Lx, Up_csr, Uj_csr, Ux_csr, d, tol);
        benchmark_and_compare_asymmetric("Handbeispiel 3x3", 3, Lp, Li, Lx, Up_csr, Uj_csr, Ux_csr, d, 20000);
    }

    /* 2. Randfall n = 0 */
    {
        const Int Lp[1] = {0};
        const Int Li[1] = {0};
        const double Lx[1] = {0.0};
        const Int Up_csr[1] = {0};
        const Int Uj_csr[1] = {0};
        const double Ux_csr[1] = {0.0};
        const double d[1] = {1.0};

        total++;
        passed += check_case_sym("Randfall n = 0", 0, Lp, Li, Lx, d, tol);

        total++;
        passed += check_case_asym("Randfall n = 0", 0, Lp, Li, Lx, Up_csr, Uj_csr, Ux_csr, d, tol);
    }

    /* 3. Randfall n = 1 */
    {
        const Int Lp[2] = {0, 0};
        const Int Li[1] = {0};
        const double Lx[1] = {0.0};
        const Int Up_csr[2] = {0, 0};
        const Int Uj_csr[1] = {0};
        const double Ux_csr[1] = {0.0};
        const double d[1] = {-2.5};

        total++;
        passed += check_case_sym("Randfall n = 1", 1, Lp, Li, Lx, d, tol);

        total++;
        passed += check_case_asym("Randfall n = 1", 1, Lp, Li, Lx, Up_csr, Uj_csr, Ux_csr, d, tol);
    }

    /* 4. Zufaellige duennbesetzte Matrizen verschiedener Groessen und Dichten */
    {
        const int sizes[4] = {8, 25, 60, 120};
        const double densities[4] = {0.35, 0.20, 0.10, 0.05};
        const int bench_reps[4] = {10000, 5000, 2000, 1000};
        unsigned int seed_sym = 42u;
        unsigned int seed_asym = 1337u;
        int t;

        for (t = 0; t < 4; t++)
        {
            Int *Lp = NULL, *Li = NULL;
            double *Lx = NULL, *d_sym = NULL;
            Int *Lp_a = NULL, *Li_a = NULL, *Up_a = NULL, *Uj_a = NULL;
            double *Lx_a = NULL, *Ux_a = NULL, *d_asym = NULL;
            char label[64];

            generate_random_lower_csc(sizes[t], densities[t], &seed_sym, &Lp, &Li, &Lx, &d_sym);
            snprintf(label, sizeof(label), "Random sparse #%d", t + 1);

            total++;
            passed += check_case_sym(label, sizes[t], Lp, Li, Lx, d_sym, tol);
            benchmark_and_compare_symmetric(label, sizes[t], Lp, Li, Lx, d_sym, bench_reps[t]);

            generate_random_asym_lu(sizes[t], densities[t], &seed_asym,
                                    &Lp_a, &Li_a, &Lx_a,
                                    &Up_a, &Uj_a, &Ux_a,
                                    &d_asym);

            total++;
            passed += check_case_asym(label, sizes[t], Lp_a, Li_a, Lx_a, Up_a, Uj_a, Ux_a, d_asym, tol);
            benchmark_and_compare_asymmetric(label, sizes[t], Lp_a, Li_a, Lx_a, Up_a, Uj_a, Ux_a, d_asym, bench_reps[t]);

            free(Lp);
            free(Li);
            free(Lx);
            free(d_sym);
            free(Lp_a);
            free(Li_a);
            free(Lx_a);
            free(Up_a);
            free(Uj_a);
            free(Ux_a);
            free(d_asym);
        }
    }

    /* 5. Fehlerfall: d[j] == 0.0 muss sauber Fehler zurueckgeben */
    {
        const Int Lp[4] = {0, 2, 3, 3};
        const Int Li[3] = {1, 2, 2};
        const double Lx[3] = {0.5, -0.25, 0.4};
        const Int Up_csr[4] = {0, 2, 3, 3};
        const Int Uj_csr[3] = {1, 2, 2};
        const double Ux_csr[3] = {-0.3, 0.0, 0.2};
        const double d_zero[3] = {2.0, 0.0, 4.0};
        double Zdiag[3] = {0.0};
        double Zx[3] = {0.0};
        double Work[8] = {0.0};
        double diag_a[3] = {0.0};
        double zl_a[3] = {0.0};
        double zu_a[3] = {0.0};

        int ok_sym = sparseinv_sym(3, Lp, Li, Lx, d_zero, Zdiag, Zx, Work);
        int rc_asym = sparseinv_asym(3, Lp, Li, Lx, Up_csr, Uj_csr, Ux_csr, d_zero, diag_a, zl_a, zu_a, NULL);

        total++;
        if (ok_sym == 0)
        {
            printf("[PASS] %-28s (sym: d[1] == 0.0 -> ok = 0)\n", "Null-Diagonale d[j] == 0.0");
            passed++;
        }
        else
        {
            printf("[FAIL] %-28s (sym: erwartet ok = 0, erhalten ok = %d)\n", "Null-Diagonale d[j] == 0.0", ok_sym);
        }

        total++;
        if (rc_asym != 0)
        {
            printf("[PASS] %-28s (asym: d[1] == 0.0 -> rc = %d)\n", "Null-Diagonale d[j] == 0.0", rc_asym);
            passed++;
        }
        else
        {
            printf("[FAIL] %-28s (asym: erwartet rc != 0, erhalten rc = 0)\n", "Null-Diagonale d[j] == 0.0");
        }
    }

    /* 6. Fehlerfall: n < 0 muss sauber Fehler zurueckgeben */
    {
        const Int Lp[1] = {0};
        const Int Li[1] = {0};
        const double Lx[1] = {0.0};
        const Int Up_csr[1] = {0};
        const Int Uj_csr[1] = {0};
        const double Ux_csr[1] = {0.0};
        const double d[1] = {1.0};
        double Zdiag[1] = {0.0};
        double Zx[1] = {0.0};
        double Work[4] = {0.0};
        double diag_a[1] = {0.0};
        double zl_a[1] = {0.0};
        double zu_a[1] = {0.0};

        int ok_sym = sparseinv_sym(-1, Lp, Li, Lx, d, Zdiag, Zx, Work);
        int rc_asym = sparseinv_asym(-1, Lp, Li, Lx, Up_csr, Uj_csr, Ux_csr, d, diag_a, zl_a, zu_a, NULL);

        total++;
        if (ok_sym == 0)
        {
            printf("[PASS] %-28s (sym: n = -1 -> ok = 0)\n", "Negative Dimension n < 0");
            passed++;
        }
        else
        {
            printf("[FAIL] %-28s (sym: erwartet ok = 0, erhalten ok = %d)\n", "Negative Dimension n < 0", ok_sym);
        }

        total++;
        if (rc_asym != 0)
        {
            printf("[PASS] %-28s (asym: n = -1 -> rc = %d)\n", "Negative Dimension n < 0", rc_asym);
            passed++;
        }
        else
        {
            printf("[FAIL] %-28s (asym: erwartet rc != 0, erhalten rc = 0)\n", "Negative Dimension n < 0");
        }
    }

    printf("\nErgebnis: %d / %d Tests bestanden.\n", passed, total);
    return (passed == total) ? 0 : 1;
}