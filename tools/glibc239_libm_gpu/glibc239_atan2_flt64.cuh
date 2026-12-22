// ======================================================================
// THIRD-PARTY NOTICE: LGPL-2.1-or-later.  OPT-IN ONLY (see NOTICE,
// "glibc 2.39 binary64 sin, cos, atan and asin for the GPU").  This file is not
// package data: the recast-woof and metal-woof wheels and every default
// build contain none of it.  A source checkout uses it only with
// WOOF_GLIBC239_LIBM64=1 (woof/core/glibc239_gpu.py).
//
// IBM Accurate Mathematical Library
// written by International Business Machines Corp.
// Copyright (C) 2001-2024 Free Software Foundation, Inc.
// SPDX-License-Identifier: LGPL-2.1-or-later
//
// This program is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as published by
// the Free Software Foundation; either version 2.1 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public License
// along with this program; if not, see <https://www.gnu.org/licenses/>.
// The licence text is at licenses/LICENSE-glibc-LGPL-2.1.txt.
//
// Modified: transcribed to CUDA C++ by Recast WOOF contributors, 2026, from
// glibc 2.39 sysdeps/ieee754/dbl-64/e_atan2.c, atnat2.h and dla.h, by way of
// the repository's Rust transcription (tools/rustwx/crates/glibc239-libm:
// atan2.rs, dla.rs), in the form of glibc's x86-64 __ieee754_atan2_fma: every
// g239_fma is a fused site of that variant, and nothing else is fused.
//
// Prepend glibc239_trig_flt64.cuh, whose atan table and polynomial it reads.
// PROOF: tools/glibc239_libm_gpu/grade_atan2.py; record in verification.log.
// ======================================================================
#pragma once
namespace g239 {

#define G239_ATAN2_INV16 g239_d(0x3fb0000000000000ULL)
#define G239_OPI g239_d(0x400921fb54442d18ULL)
#define G239_OPI1 g239_d(0x3ca1a62633145c07ULL)
#define G239_QPI g239_d(0x3fe921fb54442d18ULL)
#define G239_TQPI g239_d(0x4002d97c7f3321d2ULL)
#define G239_TWO500 g239_d(0x5f30000000000000ULL)
#define G239_TWOM500 g239_d(0x20b0000000000000ULL)

// cij[2] + v (cij[3] + v (cij[4] + v (cij[5] + v cij[6]))), and from cij[3]
__device__ __forceinline__ double atan2_poly36(int i, double v) {
    return g239_fma(v, g239_fma(v, g239_fma(v, cij(i, 6), cij(i, 5)), cij(i, 4)), cij(i, 3));
}
__device__ __forceinline__ double atan2_poly26(int i, double v) { return g239_fma(v, atan2_poly36(i, v), cij(i, 2)); }

// EADD, ESUB of dla.h: z + zz = x + y, x - y exactly
__device__ __forceinline__ double atan2_eadd(double x, double y, double &zz) {
    const double z = g239_add(x, y);
    zz = fabs(x) > fabs(y) ? g239_add(g239_sub(x, z), y) : g239_add(g239_sub(y, z), x);
    return z;
}
__device__ __forceinline__ double atan2_esub(double x, double y, double &zz) {
    const double z = g239_sub(x, y);
    zz = fabs(x) > fabs(y) ? g239_sub(g239_sub(x, z), y) : g239_sub(x, g239_add(y, z));
    return z;
}

// glibc 2.39's binary64 atan2 (__ieee754_atan2_fma)
__device__ __noinline__ double g239_atan2(double y, double x) {
    if (x != x) return g239_add(x, y);
    if (y != y) return g239_add(y, y);
    const unsigned int ux = (unsigned int)(g239_w(x) >> 32), uy = (unsigned int)(g239_w(y) >> 32);
    const bool west = (ux & 0x80000000u) != 0u;
    if (y == 0.0) return copysign(west ? G239_OPI : 0.0, y);
    if (x == 0.0) return copysign(G239_HPI, y);
    if ((ux & 0x7ff00000u) == 0x7ff00000u) {
        if ((uy & 0x7ff00000u) == 0x7ff00000u) return copysign(west ? G239_TQPI : G239_QPI, y);
        return copysign(west ? G239_OPI : 0.0, y);
    }
    if ((uy & 0x7ff00000u) == 0x7ff00000u) return copysign(G239_HPI, y);

    double ax = fabs(x), ay = fabs(y);
    const int de = (int)(uy & 0x7ff00000u) - (int)(ux & 0x7ff00000u);
    if (de >= 59768832) return copysign(G239_HPI, y);
    if (de <= -59768832) return copysign(west ? G239_OPI : g239_div(ay, ax), y);

    // away from the extremes
    if (ax < G239_TWOM500 || ay < G239_TWOM500) { ax = g239_mul(ax, G239_TWO500); ay = g239_mul(ay, G239_TWO500); }
    if (ax > G239_TWO500 || ay > G239_TWO500) { ax = g239_mul(ax, G239_TWOM500); ay = g239_mul(ay, G239_TWOM500); }

    // u + du = the smaller over the larger
    const bool flat = ay < ax;
    const double lo = flat ? ay : ax, hi = flat ? ax : ay;
    const double u = g239_div(lo, hi);
    const double p = g239_mul(hi, u), pp = g239_fma(hi, u, -p);
    const double du = g239_div(g239_sub(g239_sub(lo, p), pp), hi);
    const bool small = u < G239_ATAN2_INV16;
    const double v2 = g239_mul(u, u), uv = g239_mul(u, v2);
    double cor;
    if (!west && flat) {  // atan(ay/ax)
        if (small) return copysign(g239_add(u, g239_fma(uv, poly_d(v2), du)), y);
        const int i = row(u);
        double dv;
        const double v = atan2_eadd(g239_sub(u, cij(i, 0)), du, dv);
        const double t2 = cij(i, 2);
        const double zz = g239_fma(v, t2, g239_fma(dv, t2, g239_mul(g239_mul(v, v), atan2_poly36(i, v))));
        return copysign(g239_add(cij(i, 1), zz), y);
    }
    // pi/2 - atan(ax/ay); pi/2 + atan(ax/ay); pi - atan(ay/ax).  Where the
    // two are equal glibc takes the first with x > 0 and the last with x < 0
    const bool plus = west && ax < ay, half = !west || plus;
    const double base = half ? G239_HPI : G239_OPI, base1 = half ? G239_HPI1 : G239_OPI1;
    if (small) {
        const double zz = g239_mul(uv, poly_d(v2));
        if (plus) {
            const double t2 = atan2_eadd(base, u, cor);
            return copysign(g239_add(t2, g239_add(g239_add(g239_add(base1, cor), du), zz)), y);
        }
        const double t2 = atan2_esub(base, u, cor);
        return copysign(g239_add(t2, g239_sub(g239_sub(g239_add(base1, cor), du), zz)), y);
    }
    const int i = row(u);
    const double v = g239_add(g239_sub(u, cij(i, 0)), du);
    const double zz = g239_fma(plus ? v : -v, atan2_poly26(i, v), base1);
    return copysign(g239_add(plus ? g239_add(base, cij(i, 1)) : g239_sub(base, cij(i, 1)), zz), y);
}

}  // namespace g239
