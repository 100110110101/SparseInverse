/* sparseinv_sym.c
 * Symmetric sparse inverse subset for A = (L + I) * D * (L + I)^T
 *
 * Copyright (c) 2026, Thomas Leveringhaus. All Rights Reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Based on Takahashi's equations and API-compatible with SPARSEINV
 * (Copyright (c) 2011, Timothy A. Davis, BSD-3-Clause).
 */

/* Computes the exact inverse subset Z (diagonal in Zdiag[0..n-1] and
 * strictly lower triangular entries in Zx matching Lp/Li) for a symmetric
 * matrix A = (L + I) * D * (L + I)^T.
 *
 * Work requires at least 2 * n doubles:
 *   Work[0 .. n-1]     -> double *z (accumulates Z[i, j] for i >= j)
 *   Work[n .. 2*n-1]   -> double *w (holds scattered L[k, j] for k > j)
 *
 * Returns 1 on success, 0 on invalid input or zero diagonal entry.
 */
#include <stddef.h>
#include "sparseinv.h"

int sparseinv_sym(
    Int n,
    const Int *Lp,
    const Int *Li,
    const double *Lx,
    const double *d,
    double *Zdiag,
    double *Zx,
    double *Work)
{
    double *z, *w;
    Int j, i, k, p, zp, lnz;

    if (!Lp || !Li || !Lx || !d || !Zdiag || !Zx || !Work || n < 0)
    {
        return (0);
    }

    if (n == 0)
    {
        return (1);
    }

    if (Lp[0] != 0)
    {
        return (0);
    }

    for (j = 0; j < n; j++)
    {
        if (Lp[j + 1] < Lp[j])
        {
            return (0);
        }
    }

    lnz = Lp[n];
    z = Work;     /* n doubles, maintained at 0.0 outside active column j */
    w = Work + n; /* n doubles, maintained at 0.0 outside active column j */

    for (j = 0; j < n; j++)
    {
        if (d[j] == 0.0)
        {
            return (0);
        }
        Zdiag[j] = 0.0;
        z[j] = 0.0;
        w[j] = 0.0;
    }

    for (p = 0; p < lnz; p++)
    {
        Zx[p] = 0.0;
    }

    /* Backward sweep over columns j = (n - 1) down to 0 */
    for (j = n - 1; j >= 0; j--)
    {
        /* 1. Scatter L[:, j] into w and initialize z[i] = 0.0 */
        for (p = Lp[j]; p < Lp[j + 1]; p++)
        {
            i = Li[p];
            if (i <= j || i >= n)
            {
                return (0);
            }
            w[i] = Lx[p];
            z[i] = 0.0;
        }

        /* 2. For each strictly lower row i = Li[p] > j in column j, accumulate:
         *      z[i] -= L[i, j] * Z[i, i] + sum_{k > i} L[k, j] * Z[k, i]
         *    and by symmetry (Z[i, k] = Z[k, i] for k > i) also update z[k]:
         *      z[k] -= L[i, j] * Z[k, i]
         */
        for (p = Lp[j]; p < Lp[j + 1]; p++)
        {
            double wi, sum_i;
            i = Li[p];
            wi = w[i];
            sum_i = wi * Zdiag[i];

            for (zp = Lp[i]; zp < Lp[i + 1]; zp++)
            {
                k = Li[zp];
                if (k <= i || k >= n)
                {
                    return (0);
                }
                sum_i += w[k] * Zx[zp];
                z[k] -= wi * Zx[zp];
            }
            z[i] -= sum_i;
        }

        /* 3. Compute diagonal entry Z[j, j] = 1 / d[j] - sum_{k > j} L[k, j] * z[k] */
        {
            double diag_val = 1.0 / d[j];
            for (p = Lp[j]; p < Lp[j + 1]; p++)
            {
                k = Li[p];
                diag_val -= w[k] * z[k];
            }
            z[j] = diag_val;
        }

        /* 4. Gather column j into Zdiag[j] and Zx[Lp[j]..Lp[j+1]-1], and clear z & w */
        Zdiag[j] = z[j];
        z[j] = 0.0;

        for (p = Lp[j]; p < Lp[j + 1]; p++)
        {
            i = Li[p];
            Zx[p] = z[i];
            z[i] = 0.0;
            w[i] = 0.0;
        }
    }

    return (1);
}