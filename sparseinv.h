/* sparseinv.h
 * Renewed and extended Version of SPARSEINV by
 * Copyright (c) 2026, Thomas Leveringhaus.
 * Based on the ideas of SPARSEINV, Copyright (c) 2011, Timothy A. Davis. All Rights Reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef _SPARSEINV_H_
#define _SPARSEINV_H_

#include <stddef.h>

#ifndef Int
#define Int ptrdiff_t
#endif

#ifdef __cplusplus
extern "C"
{
#endif

    Int sparseinv /* returns 1 if OK, 0 if failure */
        (
            /* inputs, not modified on output: */
            Int n, /* L, U, D, and Z are n-by-n */

            Int *Lp,    /* L is sparse, lower triangular, stored by column */
            Int *Li,    /* the row indices of L must be sorted */
            double *Lx, /* diagonal of L, if present, is ignored */

            double *d, /* diagonal of D, of size n */

            Int *Up,    /* U is sparse, upper triangular, stored by row */
            Int *Uj,    /* the column indices of U need not be sorted */
            double *Ux, /* diagonal of U, if present, is ignored */

            Int *Zp, /* Z is sparse, stored by column */
            Int *Zi, /* the row indices of Z must be sorted */

            /* output, not defined on input: */
            double *Zx,

            /* workspace: */
            double *z,   /* size n, zero on input, restored as such on output */
            Int *Zdiagp, /* size n */
            Int *Lmunch  /* size n */
        );

    /* Symmetric sparse inverse subset for A = (L + I) * D * (L + I)^T.
     * Returns 1 on success, 0 on invalid input or zero diagonal entry.
     */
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
        ptrdiff_t n,
        const ptrdiff_t *Lp, const ptrdiff_t *Li, const double *Lx,
        const ptrdiff_t *Up, const ptrdiff_t *Uj, const double *Ux,
        const double *D,
        double *diag, double *zl, double *zu,
        void *Work);

    int sparseinv_block(
        Int n,
        const Int *Lp, const Int *Li, const double *Lx,
        const double *D_diag, const double *D_sub, const Int *bsize,
        double *z_diag, double *z_sub, double *zx,
        void *Work);

#ifdef __cplusplus
}
#endif

#endif