// WOOF-OPTIN: noahmp-v5
// Host build of the translated Noah-MP v5.0 column (UCAR's Noah-MP terms, ../../LICENSE): the words gfortran's
// own build gives on this host, for grading the translation against the Fortran oracle without a GPU.
// Compile with -O2 -ffp-contract=off (no fast-math): every float op is one IEEE binary32 operation.
#pragma once
#include <math.h>
#include <string.h>
#define NMP_DEVICE
#define NMP_FADD(a, b) ((float)(a) + (float)(b))
#define NMP_FSUB(a, b) ((float)(a) - (float)(b))
#define NMP_FMUL(a, b) ((float)(a) * (float)(b))
#define NMP_FDIV(a, b) ((float)(a) / (float)(b))
#define NMP_DADD(a, b) ((double)(a) + (double)(b))
#define NMP_DSUB(a, b) ((double)(a) - (double)(b))
#define NMP_DMUL(a, b) ((double)(a) * (double)(b))
#define NMP_DDIV(a, b) ((double)(a) / (double)(b))
#define NMP_FSQRT(a) sqrtf(a)
#define NMP_DSQRT(a) sqrt(a)
#define NMP_FABS(a) fabsf(a)
static inline int nmp_f2i(float x) { int i; memcpy(&i, &x, 4); return i; }
static inline float nmp_i2f(int i) { float x; memcpy(&x, &i, 4); return x; }
#define NMP_F2I(a) nmp_f2i(a)
#define NMP_I2F(a) nmp_i2f(a)
#define NMP_DABS(a) fabs(a)
#define NMP_SIGNBIT_F(a) signbit(a)
#define NMP_SIGNBIT_D(a) signbit(a)
#define NMP_ROUNDF(a) roundf(a)
#define NMP_ROUND(a) round(a)
#define NMP_FMODF(a, b) fmodf(a, b)
#define NMP_POWF(a, b) powf(a, b)
#define NMP_DPOW(a, b) pow(a, b)
#define NMP_EXPF(a) expf(a)
#define NMP_LOGF(a) logf(a)
#define NMP_ATANF(a) atanf(a)
#define NMP_TANF(a) tanf(a)
#define NMP_ACOSF(a) acosf(a)
#define NMP_TANHF(a) tanhf(a)
#define NMP_LOG10F(a) log10f(a)
#define NMP_COSF(a) cosf(a)
#define NMP_SINF(a) sinf(a)
#define NMP_DEXP(a) exp(a)
#define NMP_DLOG(a) log(a)
static inline int nmp_strlen_trim(const char* a, int n) { int m = 0; for (int i = 0; i < n && a[i]; ++i) if (a[i] != ' ') m = i + 1; return m; }
static inline bool nmp_streq(const char* a, const char* b) {
  int la = nmp_strlen_trim(a, 256), lb = nmp_strlen_trim(b, 256);
  return la == lb && memcmp(a, b, la) == 0;
}
static inline void nmp_strcpy(char* dst, const char* src, int n) {
  int i = 0; for (; i < n && src[i]; ++i) dst[i] = src[i]; for (; i < n; ++i) dst[i] = ' ';
}
