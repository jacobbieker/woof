// WOOF-OPTIN: noahmp-v5
// Device build of the translated Noah-MP v5.0 column (UCAR's Noah-MP terms, ../../LICENSE).  Included after
// woof's shared math headers (glibc_flt32.cuh, glibc_trig_flt32.cuh, glibc_flt64.cuh, sfire_libm.cuh,
// corem_log10f.cuh), which column.py assembles in front of it.  Every operation is the IEEE one gfortran's x86-64
// build performs; the libm calls are glibc's words (expf/logf/powf unchanged since 2.28; atanf/tanf/acosf/cosf,
// log10f and tanhf are the CORE-MATH routines glibc ships since 2.41-2.43, correctly rounded).
#pragma once
#define NMP_DEVICE __device__
#define NMP_FADD(a, b) __fadd_rn((a), (b))
#define NMP_FSUB(a, b) __fsub_rn((a), (b))
#define NMP_FMUL(a, b) __fmul_rn((a), (b))
#define NMP_FDIV(a, b) __fdiv_rn((a), (b))
#define NMP_DADD(a, b) __dadd_rn((a), (b))
#define NMP_DSUB(a, b) __dsub_rn((a), (b))
#define NMP_DMUL(a, b) __dmul_rn((a), (b))
#define NMP_DDIV(a, b) __ddiv_rn((a), (b))
#define NMP_FSQRT(a) __fsqrt_rn(a)
#define NMP_DSQRT(a) __dsqrt_rn(a)
#define NMP_FABS(a) fabsf(a)
#define NMP_F2I(a) __float_as_int(a)
#define NMP_I2F(a) __int_as_float(a)
#define NMP_DABS(a) fabs(a)
#define NMP_SIGNBIT_F(a) signbit(a)
#define NMP_SIGNBIT_D(a) signbit(a)
#define NMP_ROUNDF(a) roundf(a)
#define NMP_ROUND(a) round(a)
#define NMP_FMODF(a, b) fmodf(a, b)
// glibc's powf of a negative base and a non-integer exponent is __math_invalid(x) = (x - x) / (x - x), the x86-64
// default NaN 0xffc00000 (sign set); gfk_pow returns 0x7fc00000 there.  RunoffSurfaceDynamicVic meets it under heavy
// inflow (iopt_runsrf = 8) and carries the NaN into sfcrunoff, so the column takes glibc's word.
__device__ static inline float nmp_powf(float x, float y) {
  float r = gfk_pow(x, y);
  if (x < 0.0f && y == y && __float_as_uint(r) == 0x7fc00000u) r = __uint_as_float(0xffc00000u);
  return r;
}
#define NMP_POWF(a, b) nmp_powf(a, b)
#define NMP_DPOW(a, b) glibc_pow(a, b)
#define NMP_EXPF(a) gfk_exp(a)
#define NMP_LOGF(a) gfk_log(a)
#define NMP_ATANF(a) glibc_atanf(a)
#define NMP_TANF(a) glibc_tanf(a)
#define NMP_ACOSF(a) glibc_acosf(a)
#define NMP_COSF(a) glibc_cosf(a)
#define NMP_SINF(a) glibc_sinf(a)
#define NMP_TANHF(a) sfire_tanhf(a)
#define NMP_LOG10F(a) cm_log10f(a)
#define NMP_DEXP(a) glibc_exp(a)
#define NMP_DLOG(a) glibc_log(a)
__device__ static inline int nmp_strlen_trim(const char* a, int n) { int m = 0; for (int i = 0; i < n && a[i]; ++i) if (a[i] != ' ') m = i + 1; return m; }
__device__ static inline bool nmp_streq(const char* a, const char* b) {
  int la = nmp_strlen_trim(a, 256), lb = nmp_strlen_trim(b, 256);
  if (la != lb) return false;
  for (int i = 0; i < la; ++i) if (a[i] != b[i]) return false;
  return true;
}
__device__ static inline void nmp_strcpy(char* dst, const char* src, int n) {
  int i = 0; for (; i < n && src[i]; ++i) dst[i] = src[i]; for (; i < n; ++i) dst[i] = ' ';
}
