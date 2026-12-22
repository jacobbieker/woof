// Correctly rounded binary64 sin, cos, atan and asin under the names the
// opt-in glibc 2.39 transcription gives (g239::g239_*), so a kernel's
// WOOF_GLIBC239_TRIG64 section compiles without LGPL code.
// woof.core.glibc239_gpu.cr_header_text() prepends it after f64cr.cuh
// (wcr_sin, wcr_atan), cr_cos_flt64.cuh (uw_cr_cos, glibc_flt64.cuh's
// CORE-MATH cr_cos) and cr_asin_flt64.cuh (uw_asin): self-contained.
// Each result is within 1 ulp of glibc's (glibc's are faithful, these are
// correctly rounded); the words differ on about 0.02-0.16 % of arguments
// (tools/uwpbl_wrf471_oracle/libm64/README.md, "asin").  wcr_sin takes the
// platform sin above |x| = 2^20.
#ifndef WOOF_TRIG64_CR
#define WOOF_TRIG64_CR 1
#define WOOF_GLIBC239_TRIG64 1
namespace g239 {
__device__ __forceinline__ double g239_sin(double x) { return wcr_sin(x); }
__device__ __forceinline__ double g239_cos(double x) { return uw_cr_cos(x); }
__device__ __forceinline__ double g239_atan(double x) { return wcr_atan(x); }
__device__ __forceinline__ double g239_asin(double x) { return uw_asin(x); }
}  // namespace g239
#endif  // WOOF_TRIG64_CR
