// The opt-in native macOS maths (WOOF_MAC_NATIVE_LIBM=1, woof.core.mac_native_libm) only: the binary64 functions
// the df64 libm (f64_df64.h, f64_df64_bind.h) does not define, composed from its exp, expm1, atan2, log1p and cbrt,
// and two binary32 functions Metal lacks, through the same.  They replace the vendored correctly rounded
// libm's (woof/backend/translate/vendor_libm64.cuh) words; the results differ from CUDA's in their last bits.
// No default translation includes this file.
static inline f64 cosh(f64 a) {
  f64 x = fabs(a);
  if (x > f64(709)) {                                  // exp(x) overflows before cosh does: (exp(x/2)/2)*exp(x/2)
    f64 h = exp(x * f64::bits(0x3FE0000000000000UL));
    return (h * f64::bits(0x3FE0000000000000UL)) * h;
  }
  f64 e = exp(x);
  return (e + f64(1) / e) * f64::bits(0x3FE0000000000000UL);
}
static inline f64 sinh(f64 a) {
  f64 x = fabs(a), r;
  if (x < f64::bits(0x3FE0000000000000UL)) {          // |a| < 1/2: (m + m/(m+1))/2 keeps the small words
    f64 m = expm1(x);
    r = (m + m / (m + f64(1))) * f64::bits(0x3FE0000000000000UL);
  } else if (x > f64(709)) {                           // as cosh: exp(x) overflows before sinh does
    f64 h = exp(x * f64::bits(0x3FE0000000000000UL));
    r = (h * f64::bits(0x3FE0000000000000UL)) * h;
  } else {
    f64 e = exp(x);
    r = (e - f64(1) / e) * f64::bits(0x3FE0000000000000UL);
  }
  return copysign(r, a);
}
static inline f64 asin(f64 a) { return atan2(a, sqrt((f64(1) - a) * (f64(1) + a))); }
static inline f64 acos(f64 a) { return atan2(sqrt((f64(1) - a) * (f64(1) + a)), a); }
static inline float log1pf(float a) { return __double2float_rn(log1p(f64(a))); }
static inline float cbrtf(float a) { return __double2float_rn(cbrt(f64(a))); }
