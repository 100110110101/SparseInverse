/* sparseinv_asym.c
 * High-performance unsymmetric sparse inverse variant for A = (L + I) * D * (U + I).
 * L: strictly lower triangle in CSC (Lp, Li, Lx) - ascending sorted row indices
 * U: strictly upper triangle in CSR (Up, Uj, Ux) - ascending sorted column indices
 * Work: optional workspace of at least n * sizeof(double) + 3 * n * sizeof(Int) bytes (if NULL, allocated internally).
 *
 * Renewed and extended Version of SPARSEINV by
 * Copyright (c) 2026, Thomas Leveringhaus.
 * Based on the ideas of SPARSEINV, Copyright (c) 2011, Timothy A. Davis. All Rights Reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include "sparseinv.h"

int sparseinv_asym(
    Int n,
    const Int *Lp, const Int *Li, const double *Lx,
    const Int *Up, const Int *Uj, const double *Ux,
    const double *D,
    double *diag, double *zl, double *zu,
    void *Work)
{
    if (n < 0 || !Lp || !Li || !Lx || !Up || !Uj || !Ux || !D || !diag || !zl || !zu)
    {
        return -1;
    }
    if (n == 0)
    {
        return 0;
    }

    size_t bytes_w = (size_t)n * sizeof(double);
    size_t bytes_cur = (size_t)n * sizeof(Int);
    void *owned_buf = NULL;
    char *raw = (char *)Work;

    if (!raw)
    {
        owned_buf = malloc(bytes_w + 3 * bytes_cur);
        if (!owned_buf)
        {
            return -1;
        }
        raw = (char *)owned_buf;
    }

    double *w = (double *)raw;
    Int *l_munch = (Int *)(raw + bytes_w);
    Int *u_munch = (Int *)(raw + bytes_w + bytes_cur);
    Int *cur = (Int *)(raw + bytes_w + 2 * bytes_cur);

    memset(w, 0, bytes_w);
    memset(diag, 0, (size_t)n * sizeof(double));
    memset(zl, 0, (size_t)Lp[n] * sizeof(double));
    memset(zu, 0, (size_t)Up[n] * sizeof(double));

    for (Int j = 0; j < n; j++)
    {
        l_munch[j] = Lp[j + 1] - 1;
        u_munch[j] = Up[j + 1] - 1;
    }

    for (Int k = n - 1; k >= 0; k--)
    {
        if (D[k] == 0.0)
        {
            free(owned_buf);
            return -1;
        }

        /* 1. Zeile k von Z (strikt oberes Dreieck, zu):
         *    Z(k, :) = - sum_{r > k} U(k, r) * Z(r, :)
         */
        for (Int p = Up[k]; p < Up[k + 1]; p++)
        {
            Int c = Uj[p];
            if (c > k)
            {
                cur[c] = l_munch[c];
            }
        }

        for (Int q = Up[k + 1] - 1; q >= Up[k]; q--)
        {
            Int r = Uj[q];
            if (r <= k)
                continue;
            double u_kr = Ux[q];
            if (u_kr == 0.0)
                continue;

            /* Diagonale Z(r, r) */
            w[r] -= u_kr * diag[r];

            /* Oberes Dreieck von Zeile r: Z(r, c) mit c > r */
            for (Int s = Up[r]; s < Up[r + 1]; s++)
            {
                w[Uj[s]] -= u_kr * zu[s];
            }

            /* Unteres Dreieck von Zeile r: Z(r, c) mit k < c < r (in Spalte c von L) */
            for (Int s = Up[k]; s < q; s++)
            {
                Int c = Uj[s];
                if (c > k)
                {
                    Int idx = cur[c];
                    while (idx >= Lp[c] && Li[idx] > r)
                    {
                        idx--;
                    }
                    cur[c] = idx;
                    if (idx >= Lp[c] && Li[idx] == r)
                    {
                        w[c] -= u_kr * zl[idx];
                    }
                }
            }
        }

        /* Ergebnisse in zu uebernehmen und w vollstaendig auf 0 zuruecksetzen */
        for (Int p = Up[k]; p < Up[k + 1]; p++)
        {
            Int j = Uj[p];
            if (j > k)
            {
                zu[p] = w[j];
                w[j] = 0.0;
            }
        }
        for (Int q = Up[k]; q < Up[k + 1]; q++)
        {
            Int r = Uj[q];
            if (r > k && Ux[q] != 0.0)
            {
                for (Int s = Up[r]; s < Up[r + 1]; s++)
                {
                    w[Uj[s]] = 0.0;
                }
            }
        }

        /* 2. Spalte k von Z (strikt unteres Dreieck, zl):
         *    Z(:, k) = - sum_{r > k} L(r, k) * Z(:, r)
         */
        for (Int p = Lp[k]; p < Lp[k + 1]; p++)
        {
            Int i = Li[p];
            if (i > k)
            {
                cur[i] = u_munch[i];
            }
        }

        for (Int q = Lp[k + 1] - 1; q >= Lp[k]; q--)
        {
            Int r = Li[q];
            if (r <= k)
                continue;
            double l_rk = Lx[q];
            if (l_rk == 0.0)
                continue;

            /* Diagonale Z(r, r) */
            w[r] -= l_rk * diag[r];

            /* Unteres Dreieck von Spalte r: Z(i, r) mit i > r */
            for (Int s = Lp[r]; s < Lp[r + 1]; s++)
            {
                w[Li[s]] -= l_rk * zl[s];
            }

            /* Oberes Dreieck von Spalte r: Z(i, r) mit k < i < r (in Zeile i von U) */
            for (Int s = Lp[k]; s < q; s++)
            {
                Int i = Li[s];
                if (i > k)
                {
                    Int idx = cur[i];
                    while (idx >= Up[i] && Uj[idx] > r)
                    {
                        idx--;
                    }
                    cur[i] = idx;
                    if (idx >= Up[i] && Uj[idx] == r)
                    {
                        w[i] -= l_rk * zu[idx];
                    }
                }
            }
        }

        /* Ergebnisse in zl uebernehmen, Diagonale mitrechnen und w vollstaendig nullen */
        double d_acc = 0.0;
        Int p_u = Up[k];
        for (Int p = Lp[k]; p < Lp[k + 1]; p++)
        {
            Int i = Li[p];
            if (i > k)
            {
                double z_ik = w[i];
                zl[p] = z_ik;
                w[i] = 0.0;

                while (p_u < Up[k + 1] && Uj[p_u] < i)
                {
                    p_u++;
                }
                if (p_u < Up[k + 1] && Uj[p_u] == i)
                {
                    d_acc += Ux[p_u] * z_ik;
                }
            }
        }
        for (Int q = Lp[k]; q < Lp[k + 1]; q++)
        {
            Int r = Li[q];
            if (r > k && Lx[q] != 0.0)
            {
                for (Int s = Lp[r]; s < Lp[r + 1]; s++)
                {
                    w[Li[s]] = 0.0;
                }
            }
        }
        diag[k] = (1.0 / D[k]) - d_acc;

        /* Munch-Cursor dauerhaft ueber Zeile k / Spalte k schieben (fuer k' < k) */
        for (Int p = Lp[k]; p < Lp[k + 1]; p++)
        {
            Int i = Li[p];
            if (i > k && u_munch[i] >= Up[i] && Uj[u_munch[i]] == k)
            {
                u_munch[i]--;
            }
        }
        for (Int p = Up[k]; p < Up[k + 1]; p++)
        {
            Int j = Uj[p];
            if (j > k && l_munch[j] >= Lp[j] && Li[l_munch[j]] == k)
            {
                l_munch[j]--;
            }
        }
    }

    free(owned_buf);
    return 0;
}