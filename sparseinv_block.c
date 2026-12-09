/* sparseinv_block.c
 * Takahashi sparse inverse subset for symmetric block-LDLT factorizations:
 *   A = (L + I) * D * (L + I)^T
 * with mixed 1x1 and 2x2 diagonal blocks in D.
 *
 * Work: optional workspace of at least 2 * n * sizeof(double) + 2 * n * sizeof(Int) bytes
 *       (if NULL, allocated internally).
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

int sparseinv_block(
    Int n,
    const Int *Lp, const Int *Li, const double *Lx,
    const double *D_diag, const double *D_sub, const Int *bsize,
    double *z_diag, double *z_sub, double *zx,
    void *Work)
{
    if (n < 0 || !Lp || !Li || !Lx || !D_diag || !D_sub || !bsize ||
        !z_diag || !z_sub || !zx)
    {
        return -1;
    }
    if (n == 0)
    {
        return 0;
    }

    size_t bytes_w = 2 * (size_t)n * sizeof(double);
    size_t bytes_idx = (size_t)n * sizeof(Int);
    void *owned_buf = NULL;
    char *raw = (char *)Work;

    if (!raw)
    {
        owned_buf = malloc(bytes_w + 2 * bytes_idx);
        if (!owned_buf)
        {
            return -1;
        }
        raw = (char *)owned_buf;
    }

    double *w0 = (double *)raw;
    double *w1 = w0 + n;
    Int *l_munch = (Int *)(raw + bytes_w);
    Int *cur = (Int *)(raw + bytes_w + bytes_idx);

    memset(w0, 0, bytes_w);
    memset(z_diag, 0, (size_t)n * sizeof(double));
    memset(z_sub, 0, (size_t)n * sizeof(double));
    memset(zx, 0, (size_t)Lp[n] * sizeof(double));

    for (Int c = 0; c < n; c++)
    {
        l_munch[c] = Lp[c + 1] - 1;
        if (bsize[c] == 2)
        {
            if (c + 1 >= n || bsize[c + 1] != 0)
            {
                free(owned_buf);
                return -1;
            }
            Int len0 = Lp[c + 1] - Lp[c];
            Int len1 = Lp[c + 2] - Lp[c + 1];
            if (len0 != len1)
            {
                free(owned_buf);
                return -1;
            }
            for (Int off = 0; off < len0; off++)
            {
                Int r0 = Li[Lp[c] + off];
                Int r1 = Li[Lp[c + 1] + off];
                if (r0 != r1 || r0 < c + 2)
                {
                    free(owned_buf);
                    return -1;
                }
            }
        }
        else if (bsize[c] != 1 && bsize[c] != 0)
        {
            free(owned_buf);
            return -1;
        }
    }

    for (Int k = n - 1; k >= 0; k--)
    {
        Int bs = bsize[k];
        if (bs == 0)
        {
            continue;
        }

        if (bs == 1)
        {
            /* ============================================================
             * FALL 1: 1x1-Pivot an Spalte k
             * ============================================================ */
            double d = D_diag[k];
            if (d == 0.0)
            {
                free(owned_buf);
                return -1;
            }

            for (Int p = Lp[k]; p < Lp[k + 1]; p++)
            {
                cur[Li[p]] = l_munch[Li[p]];
            }

            for (Int q = Lp[k + 1] - 1; q >= Lp[k]; q--)
            {
                Int r = Li[q];
                double l_rk = Lx[q];
                if (l_rk == 0.0)
                    continue;

                /* 1) Diagonale / 2x2-Pivotblock um r */
                w0[r] -= l_rk * z_diag[r];
                if (bsize[r] == 2)
                {
                    w0[r + 1] -= l_rk * z_sub[r];
                }
                else if (bsize[r] == 0)
                {
                    w0[r - 1] -= l_rk * z_sub[r - 1];
                }

                /* 2) Strikt unteres Dreieck von Spalte r: Z(i, r) mit i > r */
                for (Int s = Lp[r]; s < Lp[r + 1]; s++)
                {
                    w0[Li[s]] -= l_rk * zx[s];
                }

                /* 3) Oberes Dreieck von Spalte r: Z(i, r) = Z(r, i) mit k < i < r */
                for (Int s = Lp[k]; s < q; s++)
                {
                    Int i = Li[s];
                    Int idx = cur[i];
                    while (idx >= Lp[i] && Li[idx] > r)
                    {
                        idx--;
                    }
                    cur[i] = idx;
                    if (idx >= Lp[i] && Li[idx] == r)
                    {
                        w0[i] -= l_rk * zx[idx];
                    }
                }
            }

            double d_acc = 0.0;
            for (Int p = Lp[k]; p < Lp[k + 1]; p++)
            {
                Int i = Li[p];
                double z_ik = w0[i];
                zx[p] = z_ik;
                w0[i] = 0.0;
                d_acc += z_ik * Lx[p];
            }
            for (Int q = Lp[k]; q < Lp[k + 1]; q++)
            {
                Int r = Li[q];
                if (bsize[r] == 2)
                    w0[r + 1] = 0.0;
                else if (bsize[r] == 0)
                    w0[r - 1] = 0.0;
                for (Int s = Lp[r]; s < Lp[r + 1]; s++)
                    w0[Li[s]] = 0.0;
            }

            z_diag[k] = (1.0 / d) - d_acc;

            for (Int p = Lp[k]; p < Lp[k + 1]; p++)
            {
                Int i = Li[p];
                if (l_munch[i] >= Lp[i] && Li[l_munch[i]] == k)
                {
                    l_munch[i]--;
                }
            }
        }
        else
        {
            /* ============================================================
             * FALL 2: 2x2-Pivot an den Spalten k und k+1
             * ============================================================ */
            double d11 = D_diag[k];
            double d12 = D_sub[k];
            double d22 = D_diag[k + 1];
            double det = d11 * d22 - d12 * d12;
            if (det == 0.0)
            {
                free(owned_buf);
                return -1;
            }
            double inv_det = 1.0 / det;

            Int p0_start = Lp[k];
            Int p0_end = Lp[k + 1];
            Int col_shift = p0_end - p0_start;

            for (Int p = p0_start; p < p0_end; p++)
            {
                cur[Li[p]] = l_munch[Li[p]];
            }

            for (Int q = p0_end - 1; q >= p0_start; q--)
            {
                Int r = Li[q];
                double l_rk0 = Lx[q];
                double l_rk1 = Lx[q + col_shift];
                if (l_rk0 == 0.0 && l_rk1 == 0.0)
                    continue;

                /* 1) Diagonale / 2x2-Pivotblock um r */
                double z_rr = z_diag[r];
                w0[r] -= z_rr * l_rk0;
                w1[r] -= z_rr * l_rk1;

                if (bsize[r] == 2)
                {
                    double z_sub_r = z_sub[r];
                    w0[r + 1] -= z_sub_r * l_rk0;
                    w1[r + 1] -= z_sub_r * l_rk1;
                }
                else if (bsize[r] == 0)
                {
                    double z_sub_prev = z_sub[r - 1];
                    w0[r - 1] -= z_sub_prev * l_rk0;
                    w1[r - 1] -= z_sub_prev * l_rk1;
                }

                /* 2) Strikt unteres Dreieck von Spalte r: Z(i, r) mit i > r */
                for (Int s = Lp[r]; s < Lp[r + 1]; s++)
                {
                    Int i = Li[s];
                    double z_ir = zx[s];
                    w0[i] -= z_ir * l_rk0;
                    w1[i] -= z_ir * l_rk1;
                }

                /* 3) Oberes Dreieck von Spalte r: Z(i, r) = Z(r, i) mit k+2 <= i < r */
                for (Int s = p0_start; s < q; s++)
                {
                    Int i = Li[s];
                    Int idx = cur[i];
                    while (idx >= Lp[i] && Li[idx] > r)
                    {
                        idx--;
                    }
                    cur[i] = idx;
                    if (idx >= Lp[i] && Li[idx] == r)
                    {
                        double z_ri = zx[idx];
                        w0[i] -= z_ri * l_rk0;
                        w1[i] -= z_ri * l_rk1;
                    }
                }
            }

            double s00 = 0.0, s01 = 0.0, s10 = 0.0, s11 = 0.0;
            for (Int p = p0_start; p < p0_end; p++)
            {
                Int i = Li[p];
                double z_ik0 = w0[i];
                double z_ik1 = w1[i];
                double l_ik0 = Lx[p];
                double l_ik1 = Lx[p + col_shift];

                zx[p] = z_ik0;
                zx[p + col_shift] = z_ik1;
                w0[i] = 0.0;
                w1[i] = 0.0;

                s00 += z_ik0 * l_ik0;
                s01 += z_ik0 * l_ik1;
                s10 += z_ik1 * l_ik0;
                s11 += z_ik1 * l_ik1;
            }

            for (Int q = p0_start; q < p0_end; q++)
            {
                Int r = Li[q];
                if (bsize[r] == 2)
                {
                    w0[r + 1] = 0.0;
                    w1[r + 1] = 0.0;
                }
                else if (bsize[r] == 0)
                {
                    w0[r - 1] = 0.0;
                    w1[r - 1] = 0.0;
                }
                for (Int s = Lp[r]; s < Lp[r + 1]; s++)
                {
                    Int i = Li[s];
                    w0[i] = 0.0;
                    w1[i] = 0.0;
                }
            }

            z_diag[k] = d22 * inv_det - s00;
            z_diag[k + 1] = d11 * inv_det - s11;
            z_sub[k] = -d12 * inv_det - 0.5 * (s01 + s10);

            for (Int p = p0_start; p < p0_end; p++)
            {
                Int i = Li[p];
                if (l_munch[i] >= Lp[i] && Li[l_munch[i]] == k + 1)
                {
                    l_munch[i]--;
                }
                if (l_munch[i] >= Lp[i] && Li[l_munch[i]] == k)
                {
                    l_munch[i]--;
                }
            }
        }
    }

    free(owned_buf);
    return 0;
}