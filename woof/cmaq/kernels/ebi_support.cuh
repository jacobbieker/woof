// Arithmetic and workspace macros of the CMAQ gas solver: each operation rounded on its own, as gfortran -O0
// writes it.  One grid point per thread; its state lives in the caller's workspace, points interleaved.
#ifndef DADD
#define DADD(a, b) __dadd_rn((a), (b))
#define DSUB(a, b) __dsub_rn((a), (b))
#define DMUL(a, b) __dmul_rn((a), (b))
#define DDIV(a, b) __ddiv_rn((a), (b))
#endif
#define DSQRT(a) __dsqrt_rn(a)
#define CMAQ_WS double *ws, int stride
#define CMAQ_WS_PASS ws, stride
#define CMAQ_AT(offset, i) ws[((offset) + (i)) * stride]
__device__ __forceinline__ double f2cu_maxd(double a, double b) { return a > b ? a : b; }
__device__ __forceinline__ double f2cu_mind(double a, double b) { return a < b ? a : b; }
__device__ __forceinline__ float f2cu_maxf(float a, float b) { return a > b ? a : b; }
/*
 * fdlibm e_log10.c, transcribed for the device over glibc_log:
 * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 * Developed at SunSoft, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this
 * software is freely granted, provided that this notice
 * is preserved.
 */
__device__ inline double cmaq_log10(double x) {
  const double two54 = 1.80143985094819840000e+16, ivln10 = 4.34294481903251816668e-01,
               log10_2hi = 3.01029995663611771306e-01, log10_2lo = 3.69423907715893078616e-13;
  long long w = __double_as_longlong(x);
  int hx = (int)(w >> 32);
  unsigned lx = (unsigned)(w & 0xffffffffLL);
  int k = 0;
  if (hx < 0x00100000) {
    if (((hx & 0x7fffffff) | lx) == 0) return -two54 / 0.0;
    if (hx < 0) return (x - x) / 0.0;
    k -= 54;
    x = DMUL(x, two54);
    w = __double_as_longlong(x);
    hx = (int)(w >> 32);
  }
  if (hx >= 0x7ff00000) return DADD(x, x);
  k += (hx >> 20) - 1023;
  int i = (int)(((unsigned)k & 0x80000000u) >> 31);
  hx = (hx & 0x000fffff) | ((0x3ff - i) << 20);
  double y = (double)(k + i);
  x = __longlong_as_double(((long long)(unsigned)hx << 32) | (__double_as_longlong(x) & 0xffffffffLL));
  double z = DADD(DMUL(y, log10_2lo), DMUL(ivln10, glibc_log(x)));
  return DADD(z, DMUL(y, log10_2hi));
}
