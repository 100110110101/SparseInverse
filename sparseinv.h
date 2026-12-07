/* sparseinv.h
 * SPARSEINV, Copyright (c) 2011, Timothy A. Davis. All Rights Reserved.
 * Modifications (standalone C header & sparseinv_sym declaration):
 * Copyright (c) 2026, Thomas Leveringhaus.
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

#ifdef __cplusplus
}
#endif

#endif