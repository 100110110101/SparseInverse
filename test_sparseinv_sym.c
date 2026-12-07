#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "sparseinv.h"

/* Deklaration deiner Funktion aus sparseinv_sym.c (bei Bedarf Namen anpassen) */
int sparseinv_sym(
    Int n,
    const Int *Lp,
    const Int *Li,
    const double *Lx,
    const double *d,
    double *Zdiag,
    double *Zx,
    double *Work);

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

/* Baut dichte Matrix A = (L + I) * D * (L + I)^T aus strikt unterem CSC (Lp, Li, Lx) */
static void build_dense_A(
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

    /* A[r, c] = sum_k LI[r, k] * d[k] * LI[c, k] */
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

/* Prueft ein einzelnes Problem gegen die dichte Inverse */
static int check_case(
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
        printf("[FAIL] %s: Speicherallokation fehlgeschlagen\n", label);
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
        printf("[FAIL] %s: sparseinv_sym lieferte 0 statt 1\n", label);
        free(Zdiag);
        free(Zx);
        free(Work);
        free(A);
        free(Ainv);
        return 0;
    }

    if (n > 0)
    {
        build_dense_A(n, Lp, Li, Lx, d, A);
        if (!dense_invert(n, A, Ainv))
        {
            printf("[FAIL] %s: dense_invert fehlgeschlagen\n", label);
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

/* Erzeugt eine zufaellige strikt untere CSC-Matrix inkl. symbolischem Fill-in */
static void generate_random_lower_csc(
    int n,
    double density,
    unsigned int *seed,
    Int **p_Lp,
    Int **p_Li,
    double **p_Lx,
    double **p_d)
{
    double *L_dense = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    unsigned char *pattern = (unsigned char *)calloc((size_t)n * (size_t)n, sizeof(unsigned char));
    double *d = (double *)malloc((size_t)n * sizeof(double));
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

    /* Symbolischer Fill-in (Elimination Tree):
     * Wenn (i, j) und (k, j) mit k > i > j im Muster sind, muss auch (k, i) im Muster sein.
     */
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
                Lx[nnz] = L_dense[i * n + j]; /* 0.0 bei reinem Fill-in */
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
static void benchmark_and_compare_symmetric(
    const char *label,
    Int n,
    const Int *Lp,
    const Int *Li,
    const double *Lx,
    const double *d,
    int reps);

int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    int passed = 0;
    int total = 0;
    const double tol = 1e-12;

    /* 1. Handbeispiel 3x3 */
    {
        const Int Lp[4] = {0, 2, 3, 3};
        const Int Li[3] = {1, 2, 2};
        const double Lx[3] = {0.5, -0.25, 0.4};
        const double d[3] = {2.0, 1.5, 4.0};
        total++;
        passed += check_case("Handbeispiel 3x3", 3, Lp, Li, Lx, d, tol);
        benchmark_and_compare_symmetric("Handbeispiel 3x3", 3, Lp, Li, Lx, d, 20000);
    }

    /* 2. Randfall n = 0 */
    {
        const Int Lp[1] = {0};
        const Int Li[1] = {0};
        const double Lx[1] = {0.0};
        const double d[1] = {1.0};
        total++;
        passed += check_case("Randfall n = 0", 0, Lp, Li, Lx, d, tol);
    }

    /* 3. Randfall n = 1 */
    {
        const Int Lp[2] = {0, 0};
        const Int Li[1] = {0};
        const double Lx[1] = {0.0};
        const double d[1] = {-2.5};
        total++;
        passed += check_case("Randfall n = 1", 1, Lp, Li, Lx, d, tol);
    }

    /* 4. Zufaellige duennbesetzte Matrizen verschiedener Groessen und Dichten */
    {
        const int sizes[4] = {8, 25, 60, 120};
        const double densities[4] = {0.35, 0.20, 0.10, 0.05};
        const int bench_reps[4] = {10000, 5000, 2000, 1000};
        unsigned int seed = 42u;
        int t;

        for (t = 0; t < 4; t++)
        {
            Int *Lp = NULL, *Li = NULL;
            double *Lx = NULL, *d = NULL;
            char label[64];

            generate_random_lower_csc(sizes[t], densities[t], &seed, &Lp, &Li, &Lx, &d);
            snprintf(label, sizeof(label), "Random sparse #%d", t + 1);

            total++;
            passed += check_case(label, sizes[t], Lp, Li, Lx, d, tol);
            benchmark_and_compare_symmetric(label, sizes[t], Lp, Li, Lx, d, bench_reps[t]);

            free(Lp);
            free(Li);
            free(Lx);
            free(d);
        }
    }

    /* 5. Fehlerfall: d[j] == 0.0 muss sauber 0 zurueckgeben */
    {
        const Int Lp[4] = {0, 2, 3, 3};
        const Int Li[3] = {1, 2, 2};
        const double Lx[3] = {0.5, -0.25, 0.4};
        const double d_zero[3] = {2.0, 0.0, 4.0};
        double Zdiag[3] = {0.0};
        double Zx[3] = {0.0};
        double Work[8] = {0.0};
        int ok = sparseinv_sym(3, Lp, Li, Lx, d_zero, Zdiag, Zx, Work);

        total++;
        if (ok == 0)
        {
            printf("[PASS] %-28s (d[1] == 0.0 -> ok = 0)\n", "Null-Diagonale d[j] == 0.0");
            passed++;
        }
        else
        {
            printf("[FAIL] %-28s (erwartet ok = 0, erhalten ok = %d)\n", "Null-Diagonale d[j] == 0.0", ok);
        }
    }

    /* 6. Fehlerfall: n < 0 muss sauber 0 zurueckgeben */
    {
        const Int Lp[1] = {0};
        const Int Li[1] = {0};
        const double Lx[1] = {0.0};
        const double d[1] = {1.0};
        double Zdiag[1] = {0.0};
        double Zx[1] = {0.0};
        double Work[4] = {0.0};
        int ok = sparseinv_sym(-1, Lp, Li, Lx, d, Zdiag, Zx, Work);

        total++;
        if (ok == 0)
        {
            printf("[PASS] %-28s (n = -1 -> ok = 0)\n", "Negative Dimension n < 0");
            passed++;
        }
        else
        {
            printf("[FAIL] %-28s (erwartet ok = 0, erhalten ok = %d)\n", "Negative Dimension n < 0", ok);
        }
    }

    printf("\nErgebnis: %d / %d Tests bestanden.\n", passed, total);
    return (passed == total) ? 0 : 1;
}

/* Baut aus strictly-lower CSC (Lp, Li, Lx) das symmetrische CSC-Muster
 * von Z (Diagonale + strikt unteres + strikt oberes Dreieck) auf.
 */
static int build_symmetric_z_pattern(
    Int n,
    const Int *Lp,
    const Int *Li,
    Int **p_Zp,
    Int **p_Zi)
{
    Int *col_counts = (Int *)calloc((size_t)n, sizeof(Int));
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

    /* Jede Spalte j enthaelt: Diagonale (j), untere Eintraege i > j aus col j,
     * und obere Eintraege j < i, die als untere Eintraege (i, j) in col i stehen.
     */
    for (j = 0; j < n; j++)
    {
        col_counts[j] += 1; /* Diagonale */
        for (p = Lp[j]; p < Lp[j + 1]; p++)
        {
            i = Li[p];
            col_counts[j] += 1; /* (i, j) in Spalte j */
            col_counts[i] += 1; /* (j, i) in Spalte i */
        }
    }

    Zp[0] = 0;
    for (j = 0; j < n; j++)
    {
        nnz_z += col_counts[j];
        Zp[j + 1] = nnz_z;
    }

    Zi = (Int *)malloc((size_t)(nnz_z > 0 ? nnz_z : 1) * sizeof(Int));
    pos = (Int *)malloc((size_t)n * sizeof(Int));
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
        Zi[pos[j]++] = j; /* Diagonale */
        for (p = Lp[j]; p < Lp[j + 1]; p++)
        {
            i = Li[p];
            Zi[pos[j]++] = i; /* unteres Dreieck in Spalte j */
            Zi[pos[i]++] = j; /* oberes Dreieck in Spalte i */
        }
    }

    /* Zeilenindizes je Spalte sortieren (von sparseinv erwartet) */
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

/* Vergleicht sparseinv und sparseinv_sym auf einer symmetrischen Matrix
 * A = (L + I) * D * (L + I)^T und misst die Laufzeiten.
 */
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

    /* Workspace fuer sparseinv: z (size n), Zdiagp (size n), Lmunch (size n) */
    double *z_gen = (double *)calloc((size_t)(n > 0 ? n : 1), sizeof(double));
    Int *Zdiagp = (Int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    Int *Lmunch = (Int *)malloc((size_t)(n > 0 ? n : 1) * sizeof(Int));

    /* Fuer symmetrisches A = (L + I) D (L + I)^T gilt U = L^T.
     * Da sparseinv U zeilenweise erwartet (Up, Uj, Ux), entspricht die Zeile r
     * von U genau der Spalte r von L (mit Eintraegen (r, c) bzw. Spaltenindizes c > r).
     */
    const Int *Up = Lp;
    const Int *Uj = Li;
    const double *Ux = Lx;

    Int ok_sym = 0, ok_gen = 0;
    Int j, p;
    double max_diag_err = 0.0;
    double max_off_err = 0.0;
    clock_t t0, t1;
    double ms_sym = 0.0, ms_gen = 0.0;
    int r;

    if (!build_symmetric_z_pattern(n, Lp, Li, &Zp, &Zi))
    {
        printf("[ERR] Speicherfehler beim Aufbau des Z-Musters (%s)\n", label);
        goto cleanup;
    }

    Zx_full = (double *)calloc((size_t)(Zp[n] > 0 ? Zp[n] : 1), sizeof(double));

    /* 1. Laufzeitmessung sparseinv_sym */
    t0 = clock();
    for (r = 0; r < reps; r++)
    {
        ok_sym = sparseinv_sym(n, Lp, Li, Lx, d, Zdiag_sym, Zx_sym, work_sym);
    }
    t1 = clock();
    ms_sym = 1000.0 * (double)(t1 - t0) / (double)CLOCKS_PER_SEC;

    /* 2. Laufzeitmessung sparseinv (allgemeine Version) */
    t0 = clock();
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
    t1 = clock();
    ms_gen = 1000.0 * (double)(t1 - t0) / (double)CLOCKS_PER_SEC;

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