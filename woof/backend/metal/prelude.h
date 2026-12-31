// Metal prelude for kernels translated from woof's CUDA sources.
//
// woof.backend.translate emits this text ahead of every translated unit.
// It gives CUDA's names the arithmetic woof.backend.metal.arith_receipt.json
// measured to match CUDA word for word on Apple GPUs:
//
// * binary32 + - * / and fma are IEEE round-to-nearest in math_mode safe;
//   sqrt is only correctly rounded as metal::precise::sqrt, so every CUDA
//   sqrt spelling goes there;
// * contraction is off unless the unit asked for --fmad=true (the
//   translator writes the pragma ahead of this prelude);
// * binary32 subnormals flush, as CUDA's -ftz=true route does.
//
// `double` is `f64`: binary64 words computed by f64_soft.h, one value type
// with free-function operators (member operators would need one overload
// per address space of `this`).  Conversions both ways are implicit, as
// C++'s are between double and the other arithmetic types; the ambiguity
// that would leave in `f64 op float` is settled by exact-match templates
// for every mixed operator, each evaluating in binary64 exactly as C++
// promotes.  Template bodies (whose conversions libclang cannot see) thus
// resolve as CUDA's do; outside templates the translator also spells every
// narrowing conversion as a cast.
#pragma once
#include <metal_stdlib>
#ifndef NULL
#define NULL nullptr   // CUDA defines it (vendored CFE)
#endif

// F64_SOFT_H_TEXT

// binary64 -> binary32 as CUDA converts: under -ftz=true (every unit that
// does not keep subnormals) a subnormal result flushes to a signed zero
// (cvt.rn.ftz.f32.f64).  Tested on the bits: a Metal compare would itself
// flush the subnormal it is testing.
static inline float __woof_cvt_f32(ulong b) {
  float r = f64_to_f32(b);
#ifndef WOOF_RETAIN_SUBNORMALS
  uint u = as_type<uint>(r);
  if ((u & 0x7F800000u) == 0u) u &= 0x80000000u;
  r = as_type<float>(u);
#endif
  return r;
}

struct f64 {
  ulong b;
  f64() = default;
  f64() threadgroup = default;  // threadgroup arrays of f64
  f64(float x) : b(f64_from_f32(x)) {}
  f64(int x) : b(f64_from_i32(x)) {}
  f64(uint x) : b(f64_from_u64((ulong)x)) {}
  f64(long x) : b(f64_from_i64(x)) {}
  f64(ulong x) : b(f64_from_u64(x)) {}
  f64(short x) : b(f64_from_i32(x)) {}
  f64(ushort x) : b(f64_from_i32(x)) {}
  f64(char x) : b(f64_from_i32(x)) {}
  f64(uchar x) : b(f64_from_i32(x)) {}
  f64(bool x) : b(x ? 0x3FF0000000000000UL : 0UL) {}
  static constexpr f64 bits(ulong u) { f64 r = f64(); r.b = u; return r; }
#define WOOF_F64_CONV(AS)                                                        \
  operator float() const AS { return __woof_cvt_f32(b); }                        \
  operator int() const AS { return f64_to_i32(b); }                              \
  operator uint() const AS { return (uint)f64_to_i64(b); }                       \
  operator long() const AS { return f64_to_i64(b); }                             \
  operator ulong() const AS { return (ulong)f64_to_i64(b); }                     \
  operator short() const AS { return (short)f64_to_i32(b); }                     \
  operator ushort() const AS { return (ushort)f64_to_i32(b); }                   \
  operator char() const AS { return (char)f64_to_i32(b); }                       \
  operator uchar() const AS { return (uchar)f64_to_i32(b); }                     \
  explicit operator bool() const AS { return (b << 1) != 0; }
  WOOF_F64_CONV(thread)
  WOOF_F64_CONV(device)
  WOOF_F64_CONV(constant)
  WOOF_F64_CONV(threadgroup)
#undef WOOF_F64_CONV
};

static constexpr f64 __woof_f64_lit(ulong u) { return f64::bits(u); }

static inline f64 operator+(f64 a, f64 b) { return f64::bits(f64_add(a.b, b.b)); }
static inline f64 operator-(f64 a, f64 b) { return f64::bits(f64_sub(a.b, b.b)); }
static inline f64 operator*(f64 a, f64 b) { return f64::bits(f64_mul(a.b, b.b)); }
static inline f64 operator/(f64 a, f64 b) { return f64::bits(f64_div(a.b, b.b)); }
static constexpr f64 operator-(f64 a) { return f64::bits(a.b ^ 0x8000000000000000UL); }
static constexpr f64 operator+(f64 a) { return a; }
static inline bool operator==(f64 a, f64 b) { return f64_eq(a.b, b.b); }
static inline bool operator!=(f64 a, f64 b) { return !f64_eq(a.b, b.b); }
static inline bool operator<(f64 a, f64 b) { return f64_lt(a.b, b.b); }
static inline bool operator<=(f64 a, f64 b) { return f64_le(a.b, b.b); }
static inline bool operator>(f64 a, f64 b) { return f64_lt(b.b, a.b); }
static inline bool operator>=(f64 a, f64 b) { return f64_le(b.b, a.b); }
static inline bool operator!(f64 a) { return (a.b << 1) == 0; }

// Mixed operands: an exact match for every arithmetic type, evaluated in
// binary64 as C++ promotes (`f64 op T` and `T op f64`).
#define WOOF_ARITH(T) typename T, typename = metal::enable_if_t<metal::is_arithmetic_v<T>>
#define WOOF_F64_MIXED(OP, R)                                                         \
  template <WOOF_ARITH(T)> static inline R operator OP(f64 a, T b) { return a OP f64(b); } \
  template <WOOF_ARITH(T)> static inline R operator OP(T a, f64 b) { return f64(a) OP b; }
WOOF_F64_MIXED(+, f64)
WOOF_F64_MIXED(-, f64)
WOOF_F64_MIXED(*, f64)
WOOF_F64_MIXED(/, f64)
WOOF_F64_MIXED(==, bool)
WOOF_F64_MIXED(!=, bool)
WOOF_F64_MIXED(<, bool)
WOOF_F64_MIXED(<=, bool)
WOOF_F64_MIXED(>, bool)
WOOF_F64_MIXED(>=, bool)
#undef WOOF_F64_MIXED
// `c ? a : b` in a template whose arms are two type parameters (TEMPO's
// tmax(A a, B b)): C++'s common type, the usual arithmetic conversions, as
// `a + b` gives it (an arm of the same type keeps it).  Spelled as a cast
// on each arm, so f64 against float is not two conversions each way.
template <class X, class Y> struct __woof_common { typedef decltype(*(thread X*)0 + *(thread Y*)0) type; };
template <class X> struct __woof_common<X, X> { typedef X type; };
template <class X, class Y> using __woof_common_t = typename __woof_common<X, Y>::type;

#define WOOF_F64_ASSIGN(AS)                                                              \
  static inline AS f64& operator+=(AS f64& a, f64 b) { a.b = f64_add(a.b, b.b); return a; } \
  static inline AS f64& operator-=(AS f64& a, f64 b) { a.b = f64_sub(a.b, b.b); return a; } \
  static inline AS f64& operator*=(AS f64& a, f64 b) { a.b = f64_mul(a.b, b.b); return a; } \
  static inline AS f64& operator/=(AS f64& a, f64 b) { a.b = f64_div(a.b, b.b); return a; } \
  static inline AS f64& operator++(AS f64& a) { a.b = f64_add(a.b, 0x3FF0000000000000UL); return a; } \
  static inline AS f64& operator--(AS f64& a) { a.b = f64_sub(a.b, 0x3FF0000000000000UL); return a; } \
  static inline f64 operator++(AS f64& a, int) { f64 o = a; a.b = f64_add(a.b, 0x3FF0000000000000UL); return o; } \
  static inline f64 operator--(AS f64& a, int) { f64 o = a; a.b = f64_sub(a.b, 0x3FF0000000000000UL); return o; }
WOOF_F64_ASSIGN(thread)
WOOF_F64_ASSIGN(device)
WOOF_F64_ASSIGN(threadgroup)
#undef WOOF_F64_ASSIGN

// `f64 op= T` (T converted up) and `T op= f64` (computed in binary64, then
// rounded to T once): C++'s compound-assignment semantics.
#define WOOF_MIXED_ASSIGN(AS, OP)                                                     \
  template <WOOF_ARITH(T)> static inline AS f64& operator OP##=(AS f64& a, T b) {    \
    a = a OP f64(b); return a; }                                                      \
  template <WOOF_ARITH(T)> static inline AS T& operator OP##=(AS T& a, f64 b) {      \
    a = T(f64(a) OP b); return a; }
#define WOOF_MIXED_ASSIGN_ALL(AS) \
  WOOF_MIXED_ASSIGN(AS, +) WOOF_MIXED_ASSIGN(AS, -) WOOF_MIXED_ASSIGN(AS, *) WOOF_MIXED_ASSIGN(AS, /)
WOOF_MIXED_ASSIGN_ALL(thread)
WOOF_MIXED_ASSIGN_ALL(device)
WOOF_MIXED_ASSIGN_ALL(threadgroup)
#undef WOOF_MIXED_ASSIGN_ALL
#undef WOOF_MIXED_ASSIGN

// ---------------------------------------------------------------- binary64 math
static inline f64 sqrt(f64 a) { return f64::bits(f64_sqrt(a.b)); }
static inline f64 fabs(f64 a) { return f64::bits(a.b & 0x7FFFFFFFFFFFFFFFUL); }
// CUDA's rsqrt(double) (sf_gfs, 1.1.6): 1/sqrt, two correctly rounded steps.
static inline f64 rsqrt(f64 a) { return f64::bits(0x3FF0000000000000UL) / sqrt(a); }
static inline f64 fma(f64 a, f64 b, f64 c) { return f64::bits(f64_fma(a.b, b.b, c.b)); }
static inline f64 copysign(f64 a, f64 b) {
  return f64::bits((a.b & 0x7FFFFFFFFFFFFFFFUL) | (b.b & 0x8000000000000000UL));
}
static inline bool isnan(f64 a) { return F64_IS_NAN(a.b); }
static inline bool isinf(f64 a) { return (a.b << 1) == 0xFFE0000000000000UL; }
static inline bool isfinite(f64 a) { return ((a.b >> 52) & 0x7FF) != 0x7FF; }
static inline bool signbit(f64 a) { return (a.b >> 63) != 0; }
// fmin/fmax: the non-NaN operand; -0 orders below +0 (PTX min/max.f64).
static inline f64 fmin(f64 a, f64 b) {
  if (isnan(a)) return b;
  if (isnan(b)) return a;
  if (f64_lt(a.b, b.b)) return a;
  if (f64_lt(b.b, a.b)) return b;
  return f64::bits(a.b | b.b);
}
static inline f64 fmax(f64 a, f64 b) {
  if (isnan(a)) return b;
  if (isnan(b)) return a;
  if (f64_lt(a.b, b.b)) return b;
  if (f64_lt(b.b, a.b)) return a;
  return f64::bits(a.b & b.b);
}
static inline f64 min(f64 a, f64 b) { return fmin(a, b); }
static inline f64 max(f64 a, f64 b) { return fmax(a, b); }
#define WOOF_F64_MIXED_FN(F)                                                          \
  template <WOOF_ARITH(T)> static inline f64 F(f64 a, T b) { return F(a, f64(b)); }   \
  template <WOOF_ARITH(T)> static inline f64 F(T a, f64 b) { return F(f64(a), b); }
WOOF_F64_MIXED_FN(fmin)
WOOF_F64_MIXED_FN(fmax)
WOOF_F64_MIXED_FN(min)
WOOF_F64_MIXED_FN(max)
WOOF_F64_MIXED_FN(copysign)
// Integral rounding by exponent masking: exact.
static inline f64 trunc(f64 a) {
  int e = F64_EXP(a.b) - 0x3FF;
  if (e >= 52) return a;
  if (e < 0) return f64::bits(a.b & 0x8000000000000000UL);
  return f64::bits(a.b & ~(0x000FFFFFFFFFFFFFUL >> e));
}
static inline f64 floor(f64 a) {
  f64 t = trunc(a);
  return (signbit(a) && f64_lt(a.b, t.b)) ? t - f64(1) : t;
}
static inline f64 ceil(f64 a) {
  f64 t = trunc(a);
  return (!signbit(a) && f64_lt(t.b, a.b)) ? t + f64(1) : t;
}
static inline f64 rint(f64 a) {  // round half to even, via the 2^52 shift
  if (!isfinite(a) || F64_EXP(a.b) >= 0x3FF + 52) return a;
  f64 big = f64::bits(0x4330000000000000UL | (a.b & 0x8000000000000000UL));
  f64 r = (a + big) - big;
  return copysign(r, a);
}
static inline f64 nearbyint(f64 a) { return rint(a); }
static inline f64 round(f64 a) {  // half away from zero
  f64 t = trunc(a);
  f64 d = fabs(a - t);
  return (f64_le(0x3FE0000000000000UL, d.b)) ? t + copysign(f64(1), a) : t;
}
// fmod: exact (the remainder is representable), by the integer long
// division of musl's fmod.c on the significands.
static inline f64 fmod(f64 x, f64 y) {
  ulong ux = x.b, uy = y.b;
  int ex = int((ux >> 52) & 0x7FF), ey = int((uy >> 52) & 0x7FF);
  ulong sx = ux >> 63;
  if ((uy << 1) == 0 || isnan(y) || ex == 0x7FF) return (x * y) / (x * y);
  if ((ux << 1) <= (uy << 1)) return (ux << 1) == (uy << 1) ? x * f64(0) : x;
  if (!ex) { for (ulong i = ux << 12; (long)i >= 0; ex--, i <<= 1) {} ux <<= -ex + 1; }
  else { ux &= ~0UL >> 12; ux |= 1UL << 52; }
  if (!ey) { for (ulong i = uy << 12; (long)i >= 0; ey--, i <<= 1) {} uy <<= -ey + 1; }
  else { uy &= ~0UL >> 12; uy |= 1UL << 52; }
  for (; ex > ey; ex--) {
    ulong i = ux - uy;
    if ((i >> 63) == 0) { if (i == 0) return x * f64(0); ux = i; }
    ux <<= 1;
  }
  ulong i = ux - uy;
  if ((i >> 63) == 0) { if (i == 0) return x * f64(0); ux = i; }
  for (; (ux >> 52) == 0; ux <<= 1, ex--) {}
  if (ex > 0) { ux -= 1UL << 52; ux |= (ulong)ex << 52; }
  else { ux >>= -ex + 1; }
  ux |= sx << 63;
  return f64::bits(ux);
}

// remainder: exact, x - n y with n = x/y rounded half to even (musl's
// remquo.c: the integer long division, keeping the quotient's last bit).
static inline f64 remainder(f64 x, f64 y) {
  ulong ux = x.b, uy = y.b;
  int ex = int((ux >> 52) & 0x7FF), ey = int((uy >> 52) & 0x7FF);
  ulong sx = ux >> 63;
  if ((uy << 1) == 0 || isnan(y) || ex == 0x7FF) return (x * y) / (x * y);
  if ((ux << 1) == 0) return x;
  y = f64::bits(uy & (~0UL >> 1));
  if (!ex) { for (ulong i = ux << 12; (long)i >= 0; ex--, i <<= 1) {} ux <<= -ex + 1; }
  else { ux &= ~0UL >> 12; ux |= 1UL << 52; }
  if (!ey) { for (ulong i = uy << 12; (long)i >= 0; ey--, i <<= 1) {} uy <<= -ey + 1; }
  else { uy &= ~0UL >> 12; uy |= 1UL << 52; }
  uint q = 0;
  if (ex >= ey) {
    for (; ex > ey; ex--) {
      ulong i = ux - uy;
      if ((i >> 63) == 0) { ux = i; q++; }
      ux <<= 1; q <<= 1;
    }
    ulong i = ux - uy;
    if ((i >> 63) == 0) { ux = i; q++; }
    if (ux == 0) ex = -60;
    else for (; (ux >> 52) == 0; ux <<= 1, ex--) {}
  } else if (ex + 1 != ey) {
    return x;                      // |x| < |y|/2
  }
  if (ex > 0) { ux -= 1UL << 52; ux |= (ulong)ex << 52; }
  else { ux = (-ex + 1 < 64) ? ux >> (-ex + 1) : 0UL; }
  f64 r = f64::bits(ux);
  f64 twice = r + r;
  if (ex == ey || (ex + 1 == ey && (twice > y || (twice == y && (q & 1u))))) r = r - y;
  return f64::bits(r.b ^ (sx << 63));
}

static inline f64 ldexp(f64 a, int n) {
  // Exact scaling by repeated power-of-two multiplies (each exact unless the
  // result under/overflows, where the final multiply rounds once).
  while (n > 1023) { a = a * f64::bits(0x7FE0000000000000UL); n -= 1023; }
  while (n < -1022) { a = a * f64::bits(0x0010000000000000UL); n += 1022; }
  return a * f64::bits((ulong)(n + 0x3FF) << 52);
}

static inline float nextafterf(float x, float y) {
  // the neighbouring binary32 word toward y, on the bits ordered as
  // sign-magnitude integers (subnormal operands are not flushed)
  uint ux = as_type<uint>(x), uy = as_type<uint>(y);
  if ((ux & 0x7FFFFFFFu) > 0x7F800000u || (uy & 0x7FFFFFFFu) > 0x7F800000u)
    return as_type<float>(0x7FC00000u);
  int ix = (ux >> 31) ? -int(ux & 0x7FFFFFFFu) : int(ux);
  int iy = (uy >> 31) ? -int(uy & 0x7FFFFFFFu) : int(uy);
  if (ix == iy) return y;
  ix += (ix < iy) ? 1 : -1;
  return as_type<float>(ix < 0 ? (uint(-ix) | 0x80000000u) : uint(ix));
}
static inline f64 nextafter(f64 x, f64 y) {
  if (x != x || y != y) return x + y;
  if (x == y) return y;
  if (x == f64(0.0f)) return f64::bits((y.b & 0x8000000000000000UL) | 1UL);
  return f64::bits(((x < y) == (x > f64(0.0f))) ? x.b + 1UL : x.b - 1UL);
}

static inline f64 frexp(f64 a, thread int* e) {
  // a = m * 2^e with |m| in [0.5, 1): exact, by moving the exponent field
  ulong u = a.b, mag = u & 0x7FFFFFFFFFFFFFFFUL;
  *e = 0;
  if (mag == 0 || mag >= 0x7FF0000000000000UL) return a;   // zero, inf, NaN
  int bias = 0;
  if (mag < 0x0010000000000000UL) {                      // subnormal: normalise
    u = (a * f64::bits(0x4350000000000000UL)).b;         // * 2^54, exact
    bias = -54;
  }
  *e = (int)((u >> 52) & 0x7FF) - 1022 + bias;
  return f64::bits((u & 0x800FFFFFFFFFFFFFUL) | 0x3FE0000000000000UL);
}
// ... into an exponent in device or threadgroup memory (woof.ad's p_frexp(x, int* e))
static inline f64 frexp(f64 a, device int* e) { int k; f64 r = frexp(a, &k); *e = k; return r; }
static inline f64 frexp(f64 a, threadgroup int* e) { int k; f64 r = frexp(a, &k); *e = k; return r; }

// CUDA's binary64 intrinsics.
static inline f64 __dadd_rn(f64 a, f64 b) { return a + b; }
static inline f64 __dsub_rn(f64 a, f64 b) { return a - b; }
static inline f64 __dmul_rn(f64 a, f64 b) { return a * b; }
static inline f64 __ddiv_rn(f64 a, f64 b) { return a / b; }
static inline f64 __dsqrt_rn(f64 a) { return sqrt(a); }
static inline f64 __drcp_rn(f64 a) { return f64(1) / a; }
// The directed modes (dir -1 _rd, 0 _rz, +1 _ru): the round-to-nearest word r, then
// one step when the exact error points past r in the mode's direction.  + - * fma are
// exact soft operations and / is the correctly rounded word in both numerics, so the
// TwoSum error is exact; the fma residuals of * and / keep their sign, read on operands
// scaled by 2^300 where a small product or numerator would take the residual below
// binary64's range.  e: the sign of (exact - r), 0 when r is exact.
static inline f64 __woof_dir(f64 r, int e, bool finite_ops, int dir) {
  if (isnan(r)) return r;
  if (isinf(r)) {  // overflow: the mode may stop at the largest finite word
    bool keep = !finite_ops || (dir > 0 && !signbit(r)) || (dir < 0 && signbit(r));
    return keep ? r : f64::bits((r.b & 0x8000000000000000UL) | 0x7FEFFFFFFFFFFFFFUL);
  }
  bool down = dir < 0 ? e < 0 : dir > 0 ? false : (e < 0 && !signbit(r) && r != f64(0.0f));
  bool up = dir > 0 ? e > 0 : dir < 0 ? false : (e > 0 && signbit(r) && r != f64(0.0f));
  if (down) return nextafter(r, f64::bits(0xFFF0000000000000UL));
  if (up) return nextafter(r, f64::bits(0x7FF0000000000000UL));
  return r;
}
static inline int __woof_sgn(f64 a) { return a > f64(0.0f) ? 1 : a < f64(0.0f) ? -1 : 0; }
static inline f64 __woof_dadd(f64 a, f64 b, int dir) {
  f64 s = a + b;
  bool fin = !isinf(a) && !isinf(b) && !isnan(a) && !isnan(b);
  if (!fin || isinf(s)) return __woof_dir(s, 0, fin, dir);
  f64 bb = s - a, err = (a - (s - bb)) + (b - bb);
  // an exact zero sum of words that are not both +0 is -0 rounding down
  if (s == f64(0.0f) && err == f64(0.0f))
    return (dir < 0 && (a.b | b.b) != 0UL) ? f64::bits(0x8000000000000000UL) : s;
  return __woof_dir(s, __woof_sgn(err), true, dir);
}
static inline f64 __woof_dmul(f64 a, f64 b, int dir) {
  f64 p = a * b;
  bool fin = !isinf(a) && !isinf(b) && !isnan(a) && !isnan(b);
  if (!fin || isinf(p) || a == f64(0.0f) || b == f64(0.0f)) return __woof_dir(p, 0, fin, dir);
  if (p == f64(0.0f)) return __woof_dir(p, signbit(a) != signbit(b) ? -1 : 1, true, dir);
  if (fabs(p) < f64::bits(0x07B0000000000000UL)) {  // |p| < 2^-900: scale the smaller operand
    f64 s = f64::bits(0x52B0000000000000UL);         // 2^300, exact
    bool sa = fabs(a) < fabs(b);
    return __woof_dir(p, __woof_sgn(fma(sa ? a * s : a, sa ? b : b * s, -(p * s))), true, dir);
  }
  return __woof_dir(p, __woof_sgn(fma(a, b, -p)), true, dir);
}
static inline f64 __woof_ddiv(f64 a, f64 b, int dir) {
  f64 q = a / b;
  bool fin = !isinf(a) && !isinf(b) && !isnan(a) && !isnan(b) && b != f64(0.0f);
  if (!fin || isinf(q) || a == f64(0.0f)) return __woof_dir(q, 0, fin, dir);
  if (q == f64(0.0f)) return __woof_dir(q, signbit(a) != signbit(b) ? -1 : 1, true, dir);
  if (fabs(a) < f64::bits(0x07B0000000000000UL)) {  // |a| < 2^-900: a and q scaled by 2^300
    f64 s = f64::bits(0x52B0000000000000UL);
    return __woof_dir(q, __woof_sgn(fma(-(q * s), b, a * s)) * __woof_sgn(b), true, dir);
  }
  return __woof_dir(q, __woof_sgn(fma(-q, b, a)) * __woof_sgn(b), true, dir);
}
static inline f64 __dadd_rd(f64 a, f64 b) { return __woof_dadd(a, b, -1); }
static inline f64 __dadd_ru(f64 a, f64 b) { return __woof_dadd(a, b, 1); }
static inline f64 __dadd_rz(f64 a, f64 b) { return __woof_dadd(a, b, 0); }
static inline f64 __dsub_rd(f64 a, f64 b) { return __woof_dadd(a, -b, -1); }
static inline f64 __dsub_ru(f64 a, f64 b) { return __woof_dadd(a, -b, 1); }
static inline f64 __dsub_rz(f64 a, f64 b) { return __woof_dadd(a, -b, 0); }
static inline f64 __dmul_rd(f64 a, f64 b) { return __woof_dmul(a, b, -1); }
static inline f64 __dmul_ru(f64 a, f64 b) { return __woof_dmul(a, b, 1); }
static inline f64 __dmul_rz(f64 a, f64 b) { return __woof_dmul(a, b, 0); }
static inline f64 __ddiv_rd(f64 a, f64 b) { return __woof_ddiv(a, b, -1); }
static inline f64 __ddiv_ru(f64 a, f64 b) { return __woof_ddiv(a, b, 1); }
static inline f64 __ddiv_rz(f64 a, f64 b) { return __woof_ddiv(a, b, 0); }
static inline f64 __fma_rn(f64 a, f64 b, f64 c) { return fma(a, b, c); }
static inline long __double_as_longlong(f64 a) { return (long)a.b; }
static inline f64 __longlong_as_double(long u) { return f64::bits((ulong)u); }
static inline int __double2hiint(f64 a) { return (int)(a.b >> 32); }
static inline int __double2loint(f64 a) { return (int)(uint)a.b; }
static inline f64 __hiloint2double(int hi, int lo) {
  return f64::bits(((ulong)(uint)hi << 32) | (ulong)(uint)lo);
}
static inline float __double2float_rn(f64 a) { return __woof_cvt_f32(a.b); }
static inline int __double2int_rz(f64 a) { return f64_to_i32(a.b); }
static inline int __double2int_rn(f64 a) { return f64_to_i32(rint(a).b); }
static inline int __double2int_rd(f64 a) { return f64_to_i32(floor(a).b); }
static inline int __double2int_ru(f64 a) { return f64_to_i32(ceil(a).b); }
static inline long __double2ll_rz(f64 a) { return f64_to_i64(a.b); }
static inline long __double2ll_rn(f64 a) { return f64_to_i64(rint(a).b); }
static inline f64 __int2double_rn(int a) { return f64(a); }
static inline f64 __ll2double_rn(long a) { return f64(a); }

// ---------------------------------------------------------------- binary32
static inline float __fadd_rn(float a, float b) { return a + b; }
static inline float __fsub_rn(float a, float b) { return a - b; }
static inline float __fmul_rn(float a, float b) { return a * b; }
static inline float __fdiv_rn(float a, float b) { return a / b; }
static inline float __frcp_rn(float a) { return 1.0f / a; }
static inline float __fsqrt_rn(float a) { return metal::precise::sqrt(a); }
static inline float __fmaf_rn(float a, float b, float c) { return metal::fma(a, b, c); }
static inline float __int_as_float(int a) { return as_type<float>(a); }
static inline int __float_as_int(float a) { return as_type<int>(a); }
static inline float __uint_as_float(uint a) { return as_type<float>(a); }
static inline uint __float_as_uint(float a) { return as_type<uint>(a); }
static inline int __float2int_rz(float a) { return (int)a; }
static inline int __float2int_rn(float a) { return (int)metal::rint(a); }
static inline int __float2int_rd(float a) { return (int)metal::floor(a); }
static inline int __float2int_ru(float a) { return (int)metal::ceil(a); }
static inline float __int2float_rn(int a) { return (float)a; }
static inline float __uint2float_rn(uint a) { return (float)a; }
static inline float __saturatef(float a) { return metal::clamp(a, 0.0f, 1.0f); }

static inline float sqrtf(float a) { return metal::precise::sqrt(a); }
static inline float sqrt(float a) { return metal::precise::sqrt(a); }
// -ftz=true: CUDA flushes a subnormal operand of abs, neg, copysign, min
// and max (abs.ftz / neg.ftz / min.ftz ...), which Metal implements as bit
// operations or compares that keep it.  __woof_ftz flushes on the bits;
// a unit that keeps subnormals (WOOF_RETAIN_SUBNORMALS) never flushes.
static inline float __woof_ftz(float a) {
#ifndef WOOF_RETAIN_SUBNORMALS
  uint u = as_type<uint>(a);
  if ((u & 0x7F800000u) == 0u) u &= 0x80000000u;
  return as_type<float>(u);
#else
  return a;
#endif
}
// unary minus on a float (the translator rewrites `-x` in flushing units)
static inline float __woof_neg(float a) { return -__woof_ftz(a); }
static inline float fabsf(float a) { return metal::fabs(__woof_ftz(a)); }
static inline float fabs(float a) { return fabsf(a); }
static inline float floorf(float a) { return metal::floor(a); }
static inline float floor(float a) { return metal::floor(a); }
static inline float ceilf(float a) { return metal::ceil(a); }
static inline float ceil(float a) { return metal::ceil(a); }
static inline float truncf(float a) { return metal::trunc(a); }
static inline float trunc(float a) { return metal::trunc(a); }
static inline float rintf(float a) { return metal::rint(a); }
static inline float rint(float a) { return metal::rint(a); }
static inline float nearbyintf(float a) { return metal::rint(a); }
static inline float roundf(float a) { return metal::round(a); }
static inline float round(float a) { return metal::round(a); }
static inline float copysignf(float a, float b) { return metal::copysign(__woof_ftz(a), b); }
static inline float copysign(float a, float b) { return copysignf(a, b); }
static inline float fmaf(float a, float b, float c) { return metal::fma(a, b, c); }
static inline float fma(float a, float b, float c) { return metal::fma(a, b, c); }
// CUDA's min/max order -0 below +0 (max(-0, +0) = +0, min = -0, in either
// operand order); Metal's return the second operand for equal zeros.  Equal
// operands combine their bits: OR for min (sign set if either), AND for max.
static inline float fminf(float a, float b) {
  a = __woof_ftz(a); b = __woof_ftz(b);
  return a == b ? as_type<float>(as_type<uint>(a) | as_type<uint>(b)) : metal::fmin(a, b);
}
static inline float fmaxf(float a, float b) {
  a = __woof_ftz(a); b = __woof_ftz(b);
  return a == b ? as_type<float>(as_type<uint>(a) & as_type<uint>(b)) : metal::fmax(a, b);
}
// `a > b ? a : b` / `a < b ? a : b` as NVCC compiles them (max.f32 /
// min.f32): the conditional's result, except that equal operands combine
// their bits, so -0 orders below +0 (translate select_minmax).
static inline float __woof_selmax(float a, float b) {
  return a > b ? a : (a == b ? as_type<float>(as_type<uint>(a) & as_type<uint>(b)) : b);
}
static inline float __woof_selmin(float a, float b) {
  return a < b ? a : (a == b ? as_type<float>(as_type<uint>(a) | as_type<uint>(b)) : b);
}
static inline float fmin(float a, float b) { return fminf(a, b); }
static inline float fmax(float a, float b) { return fmaxf(a, b); }
static inline float ldexpf(float a, int n) { return metal::ldexp(a, n); }
// FLT_RADIX is 2, so scalbnf is ldexpf.
static inline float scalbnf(float a, int n) { return ldexpf(a, n); }
static inline float frexpf(float a, thread int* e) {
  // a = m * 2^e with |m| in [0.5, 1): exact, on the bits (subnormal
  // operands are normalised, not flushed)
  uint u = as_type<uint>(a), mag = u & 0x7FFFFFFFu;
  *e = 0;
  if (mag == 0 || mag >= 0x7F800000u) return a;           // zero, inf, NaN
  if (mag < 0x00800000u) {                                // subnormal
    int top = 31 - (int)metal::clz(mag);                        // leading 1's bit
    *e = top - 148;
    return as_type<float>((u & 0x80000000u) | 0x3F000000u | ((mag << (23 - top)) & 0x007FFFFFu));
  }
  *e = (int)(mag >> 23) - 126;
  return as_type<float>((u & 0x807FFFFFu) | 0x3F000000u);
}
static inline float frexpf(float a, device int* e) { int k; float r = frexpf(a, &k); *e = k; return r; }
static inline float frexpf(float a, threadgroup int* e) { int k; float r = frexpf(a, &k); *e = k; return r; }
static inline bool isnan(float a) { return metal::isnan(a); }
static inline bool isinf(float a) { return metal::isinf(a); }
static inline bool isfinite(float a) { return metal::isfinite(a); }
static inline bool signbit(float a) { return metal::signbit(a); }
// Vendor libm: not CUDA's words.  Units graded word for word call woof's
// own ports (glibc_flt32.cuh and kin) instead; these are known deltas.
static inline float expf(float a) { return metal::precise::exp(a); }
static inline float exp2f(float a) { return metal::precise::exp2(a); }
static inline float logf(float a) { return metal::precise::log(a); }
static inline float log2f(float a) { return metal::precise::log2(a); }
static inline float log10f(float a) { return metal::precise::log10(a); }
static inline float powf(float a, float b) { return metal::precise::pow(a, b); }
static inline float sinf(float a) { return metal::precise::sin(a); }
static inline float cosf(float a) { return metal::precise::cos(a); }
static inline void sincosf(float a, thread float* s, thread float* c) { *s = sinf(a); *c = cosf(a); }
static inline void sincosf(float a, device float* s, device float* c) { *s = sinf(a); *c = cosf(a); }
static inline void sincosf(float a, threadgroup float* s, threadgroup float* c) { *s = sinf(a); *c = cosf(a); }
static inline float tanf(float a) { return metal::precise::tan(a); }
static inline float sinpif(float a) { return metal::precise::sinpi(a); }
static inline float cospif(float a) { return metal::precise::cospi(a); }
static inline float asinf(float a) { return metal::precise::asin(a); }
static inline float acosf(float a) { return metal::precise::acos(a); }
static inline float atanf(float a) { return metal::precise::atan(a); }
static inline float atan2f(float a, float b) { return metal::precise::atan2(a, b); }
static inline float sinhf(float a) { return metal::precise::sinh(a); }
static inline float coshf(float a) { return metal::precise::cosh(a); }
static inline float tanhf(float a) { return metal::precise::tanh(a); }
static inline float fmodf(float a, float b) { return metal::precise::fmod(a, b); }
// CUDA's fast intrinsics: ex2.approx / lg2.approx on a rounded product, as
// CUDA documents them (__expf(x) = 2^(x log2 e), __logf(x) = log2(x) ln 2),
// on Metal's fast:: approximations.  Approximate on both: known deltas.
static inline float __expf(float a) { return metal::fast::exp2(a * 1.4426950408889634f); }
static inline float __logf(float a) { return metal::fast::log2(a) * 0.6931471805599453f; }
static inline float __fdividef(float a, float b) { return metal::fast::divide(a, b); }
// __log2f / __log10f / __exp10f (lg2.approx / ex2.approx in PTX; TEMPO v3.0.3/v3.2.5
// fast and mixed columns, 1.2.0): CUDA documents __log10f(x) = __log2f(x) * log10(2) and
// __exp10f(x) = 2^(x log2 10), on Metal's fast:: approximations.  Known deltas, as __expf.
static inline float __log2f(float a) { return metal::fast::log2(a); }
static inline float __log10f(float a) { return metal::fast::log2(a) * 0.30102999566398120f; }
static inline float __exp10f(float a) { return metal::fast::exp2(a * 3.3219280948873622f); }
// __sinf / __cosf / __tanf / __sincosf (sin.approx, cos.approx in PTX;
// gfs_rrtmgp_fast's coszen): Metal's fast:: approximations.  Known deltas.
static inline float __sinf(float a) { return metal::fast::sin(a); }
static inline float __cosf(float a) { return metal::fast::cos(a); }
static inline float __tanf(float a) { return metal::fast::tan(a); }
static inline void __sincosf(float a, thread float* s, thread float* c) { *s = metal::fast::sin(a); *c = metal::fast::cos(a); }
static inline void __sincosf(float a, device float* s, device float* c) { *s = metal::fast::sin(a); *c = metal::fast::cos(a); }
static inline void __sincosf(float a, threadgroup float* s, threadgroup float* c) { *s = metal::fast::sin(a); *c = metal::fast::cos(a); }
// __isGlobal / __isShared / __isLocal / __isConstant (woof.ad's AV::operator=, which tapes a store
// to global memory): an MSL pointer's address space is its type, so each is an overload on it.
template <typename T> static inline unsigned int __isGlobal(const device T*) { return 1u; }
template <typename T> static inline unsigned int __isGlobal(const thread T*) { return 0u; }
template <typename T> static inline unsigned int __isGlobal(const threadgroup T*) { return 0u; }
template <typename T> static inline unsigned int __isGlobal(const constant T*) { return 0u; }
template <typename T> static inline unsigned int __isShared(const device T*) { return 0u; }
template <typename T> static inline unsigned int __isShared(const thread T*) { return 0u; }
template <typename T> static inline unsigned int __isShared(const threadgroup T*) { return 1u; }
template <typename T> static inline unsigned int __isShared(const constant T*) { return 0u; }
template <typename T> static inline unsigned int __isLocal(const device T*) { return 0u; }
template <typename T> static inline unsigned int __isLocal(const thread T*) { return 1u; }
template <typename T> static inline unsigned int __isLocal(const threadgroup T*) { return 0u; }
template <typename T> static inline unsigned int __isLocal(const constant T*) { return 0u; }
template <typename T> static inline unsigned int __isConstant(const device T*) { return 0u; }
template <typename T> static inline unsigned int __isConstant(const thread T*) { return 0u; }
template <typename T> static inline unsigned int __isConstant(const threadgroup T*) { return 0u; }
template <typename T> static inline unsigned int __isConstant(const constant T*) { return 1u; }
// rsqrtf / __powf (1.1.6's keps, qnsesfc): MSL's rsqrt, and __powf as CUDA
// documents it, exp2f(y * __log2f(x)), on fast:: approximations.  Known
// deltas, as __expf above.
static inline float rsqrtf(float a) { return metal::precise::rsqrt(a); }
static inline float __powf(float a, float b) { return metal::fast::exp2(b * metal::fast::log2(a)); }
// expm1f, erff and erfcf have no MSL builtin; 1.1.6's tc_spray and wind_mav
// call them.  Transcribed from fdlibm's s_expm1f.c and s_erff.c (Copyright
// (C) 1993 by Sun Microsystems, Inc.: "Permission to use, copy, modify, and
// distribute this software is freely granted, provided that this notice is
// preserved.").  Not CUDA's libdevice words: known deltas (expm1f within
// 1 ulp, erff 1, erfcf 4 of the true value).
static inline float __woof_f32_bits(uint w) { return as_type<float>(w); }
static inline float expm1f(float x) {
  const float ln2_hi = __woof_f32_bits(0x3f317180u), ln2_lo = __woof_f32_bits(0x3717f7d1u);
  const float invln2 = __woof_f32_bits(0x3fb8aa3bu);
  const float Q1 = __woof_f32_bits(0xbd088889u), Q2 = __woof_f32_bits(0x3ad00d01u),
              Q3 = __woof_f32_bits(0xb8a670cdu), Q4 = __woof_f32_bits(0x36867e54u),
              Q5 = __woof_f32_bits(0xb457edbbu);
  uint hx = as_type<uint>(x), xsb = hx & 0x80000000u;
  hx &= 0x7fffffffu;
  if (hx >= 0x4195b844u) {                       // |x| >= 27 ln2
    if (hx >= 0x42b17218u) {                     // |x| >= 88.72
      if (hx > 0x7f800000u) return x + x;        // NaN
      if (hx == 0x7f800000u) return xsb == 0u ? x : -1.0f;
      if (x > 8.8721679688e+01f) return __woof_f32_bits(0x7f800000u);
    }
    if (xsb != 0u) return -1.0f;
  }
  float hi, lo, c = 0.0f;
  int k;
  if (hx > 0x3eb17218u) {                        // |x| > 0.5 ln2
    if (hx < 0x3f851592u) {                      // and < 1.5 ln2
      if (xsb == 0u) { hi = x - ln2_hi; lo = ln2_lo; k = 1; }
      else { hi = x + ln2_hi; lo = -ln2_lo; k = -1; }
    } else {
      k = (int)(invln2 * x + (xsb == 0u ? 0.5f : -0.5f));
      float t = (float)k;
      hi = x - t * ln2_hi;
      lo = t * ln2_lo;
    }
    x = hi - lo;
    c = (hi - x) - lo;
  } else if (hx < 0x33000000u) {                 // |x| < 2^-25
    return x;
  } else {
    k = 0;
  }
  float hfx = 0.5f * x, hxs = x * hfx;
  float r1 = 1.0f + hxs * (Q1 + hxs * (Q2 + hxs * (Q3 + hxs * (Q4 + hxs * Q5))));
  float t = 3.0f - r1 * hfx;
  float e = hxs * ((r1 - t) / (6.0f - x * t));
  if (k == 0) return x - (x * e - hxs);
  e = x * (e - c) - c;
  e -= hxs;
  if (k == -1) return 0.5f * (x - e) - 0.5f;
  if (k == 1) return x < -0.25f ? -2.0f * (e - (x + 0.5f)) : 1.0f + 2.0f * (x - e);
  float twopk = __woof_f32_bits((uint)(0x7f + k) << 23), y;
  if (k <= -2 || k > 56) {
    y = 1.0f - (e - x);
    y = k == 128 ? y * 2.0f * 0x1p127f : y * twopk;
    return y - 1.0f;
  }
  if (k < 23) {
    y = __woof_f32_bits(0x3f800000u - (0x1000000u >> k)) - (e - x);
  } else {
    y = x - (e + __woof_f32_bits((uint)(0x7f - k) << 23));
    y += 1.0f;
  }
  return y * twopk;
}
// erff/erfcf on |x| < 0.84375: x*(1 + y) (erf) from the rational p(z)/q(z), z = x*x.
static inline float __woof_erf_small(float x) {
  const float pp0 = __woof_f32_bits(0x3e0375d4u), pp1 = __woof_f32_bits(0xbea66bebu),
              pp2 = __woof_f32_bits(0xbce9528fu), pp3 = __woof_f32_bits(0xbbbd1489u),
              pp4 = __woof_f32_bits(0xb7c756b1u);
  const float qq1 = __woof_f32_bits(0x3ecbbbceu), qq2 = __woof_f32_bits(0x3d852a63u),
              qq3 = __woof_f32_bits(0x3ba68116u), qq4 = __woof_f32_bits(0x390aee49u),
              qq5 = __woof_f32_bits(0xb684e21au);
  float z = x * x;
  float r = pp0 + z * (pp1 + z * (pp2 + z * (pp3 + z * pp4)));
  float s = 1.0f + z * (qq1 + z * (qq2 + z * (qq3 + z * (qq4 + z * qq5))));
  return r / s;
}
// erf(1 + s) - erx on 0.84375 <= |x| < 1.25, s = |x| - 1.
static inline float __woof_erf_mid(float s) {
  const float pa0 = __woof_f32_bits(0xbb1acdc6u), pa1 = __woof_f32_bits(0x3ed46805u),
              pa2 = __woof_f32_bits(0xbebe9208u), pa3 = __woof_f32_bits(0x3ea2fe54u),
              pa4 = __woof_f32_bits(0xbde31cc2u), pa5 = __woof_f32_bits(0x3d1151b3u),
              pa6 = __woof_f32_bits(0xbb0df9c0u);
  const float qa1 = __woof_f32_bits(0x3dd9f331u), qa2 = __woof_f32_bits(0x3f0a5785u),
              qa3 = __woof_f32_bits(0x3d931ae7u), qa4 = __woof_f32_bits(0x3e013307u),
              qa5 = __woof_f32_bits(0x3c5f6e13u), qa6 = __woof_f32_bits(0x3c445aa3u);
  float P = pa0 + s * (pa1 + s * (pa2 + s * (pa3 + s * (pa4 + s * (pa5 + s * pa6)))));
  float Q = 1.0f + s * (qa1 + s * (qa2 + s * (qa3 + s * (qa4 + s * (qa5 + s * qa6)))));
  return P / Q;
}
// erfc(ax) for 1.25 <= ax < 28: exp(-z*z - 0.5625) * exp((z-ax)(z+ax) + R/S) / ax.
static inline float __woof_erfc_tail(float ax) {
  float s = 1.0f / (ax * ax), R, S;
  if (ax < 1.0f / 0.35f) {
    const float ra0 = __woof_f32_bits(0xbc21a093u), ra1 = __woof_f32_bits(0xbf31a0b7u),
                ra2 = __woof_f32_bits(0xc128f022u), ra3 = __woof_f32_bits(0xc2798057u),
                ra4 = __woof_f32_bits(0xc322658cu), ra5 = __woof_f32_bits(0xc3389ae7u),
                ra6 = __woof_f32_bits(0xc2a2932bu), ra7 = __woof_f32_bits(0xc11d077eu);
    const float sa1 = __woof_f32_bits(0x419d35ceu), sa2 = __woof_f32_bits(0x4309a863u),
                sa3 = __woof_f32_bits(0x43d9486fu), sa4 = __woof_f32_bits(0x442158c9u),
                sa5 = __woof_f32_bits(0x43d6810bu), sa6 = __woof_f32_bits(0x42d9451fu),
                sa7 = __woof_f32_bits(0x40d23f7cu), sa8 = __woof_f32_bits(0xbd777f97u);
    R = ra0 + s * (ra1 + s * (ra2 + s * (ra3 + s * (ra4 + s * (ra5 + s * (ra6 + s * ra7))))));
    S = 1.0f + s * (sa1 + s * (sa2 + s * (sa3 + s * (sa4 + s * (sa5 + s * (sa6 + s * (sa7 + s * sa8)))))));
  } else {
    const float rb0 = __woof_f32_bits(0xbc21a092u), rb1 = __woof_f32_bits(0xbf4c9dd4u),
                rb2 = __woof_f32_bits(0xc18e104bu), rb3 = __woof_f32_bits(0xc320a2eau),
                rb4 = __woof_f32_bits(0xc41f6441u), rb5 = __woof_f32_bits(0xc480230bu),
                rb6 = __woof_f32_bits(0xc3f1c275u);
    const float sb1 = __woof_f32_bits(0x41f2b459u), sb2 = __woof_f32_bits(0x43a2e571u),
                sb3 = __woof_f32_bits(0x44c01759u), sb4 = __woof_f32_bits(0x4547fdbbu),
                sb5 = __woof_f32_bits(0x451f90ceu), sb6 = __woof_f32_bits(0x43ed43a7u),
                sb7 = __woof_f32_bits(0xc1b38712u);
    R = rb0 + s * (rb1 + s * (rb2 + s * (rb3 + s * (rb4 + s * (rb5 + s * rb6)))));
    S = 1.0f + s * (sb1 + s * (sb2 + s * (sb3 + s * (sb4 + s * (sb5 + s * (sb6 + s * sb7))))));
  }
  float z = __woof_f32_bits(as_type<uint>(ax) & 0xffffe000u);
  return metal::precise::exp(-z * z - 0.5625f) * metal::precise::exp((z - ax) * (z + ax) + R / S) / ax;
}
static inline float erff(float x) {
  const float erx = __woof_f32_bits(0x3f58560bu);
  float ax = metal::fabs(x);
  if (metal::isnan(x)) return x + x;
  if (ax < 0.84375f) return x + x * __woof_erf_small(x);
  if (ax < 1.25f) return x >= 0.0f ? erx + __woof_erf_mid(ax - 1.0f) : -erx - __woof_erf_mid(ax - 1.0f);
  if (ax >= 4.0f) return x >= 0.0f ? 1.0f : -1.0f;
  float r = __woof_erfc_tail(ax);
  return x >= 0.0f ? 1.0f - r : r - 1.0f;
}
static inline float erfcf(float x) {
  const float erx = __woof_f32_bits(0x3f58560bu);
  float ax = metal::fabs(x);
  if (metal::isnan(x)) return x + x;
  if (ax < 0.84375f) {
    float y = __woof_erf_small(x);
    if (x < 0.25f) return 1.0f - (x + x * y);
    return 0.5f - ((x - 0.5f) + x * y);
  }
  if (ax < 1.25f) {
    float m = __woof_erf_mid(ax - 1.0f);
    return x >= 0.0f ? (1.0f - erx) - m : 1.0f + (erx + m);
  }
  if (ax < 28.0f) {
    if (x < -6.0f) return 2.0f;
    float r = __woof_erfc_tail(ax);
    return x > 0.0f ? r : 2.0f - r;
  }
  return x > 0.0f ? 0.0f : 2.0f;
}
// CUDA's float overloads of the three names above.  MSL has none, so in a
// template on T = float a call such as expm1(x) would convert to f64 and take
// the binary64 overload (upstream 1.2.10's rte_sw_pifm<float>, an f64 arm
// against a float one).
// lgammaf has no MSL builtin; the hail diagnostics call it in binary32 (1.2.12). Written here from the formulas, no other
// library's text: Stirling's series ln Gamma(z) = (z - 1/2) ln z - z + ln(2 pi)/2 + 1/(12 z) - 1/(360 z^3) + 1/(1260 z^5)
// (the Bernoulli numbers B2, B4, B6; Abramowitz and Stegun 6.1.41) at z = x + n >= 8, less ln(x (x+1) ... (x+n-1)), and the
// reflection ln(pi / |sin(pi x)|) - ln Gamma(1 - x) below 0. Not CUDA's words: on an Apple GPU within 5e-6 of the 64-bit value for
// 1e-6 <= x < 8, which holds the hail shapes (alpha + 1), and 4 parts in 1e7 above.
static inline float lgammaf(float x) {
  if (metal::isnan(x)) return x;
  if (metal::isinf(x)) return INFINITY;
  if (x <= 0.0f) {
    if (x == metal::floor(x)) return INFINITY;
    const float s = metal::fabs(metal::precise::sinpi(x));
    const float y = 1.0f - x;
    float shift = 1.0f, z = y;
    while (z < 8.0f) { shift *= z; z += 1.0f; }
    const float r = 1.0f / z, r2 = r * r;
    const float g = (z - 0.5f) * logf(z) - z + 0.918938533f + r * (0.0833333333f - r2 * (0.00277777778f - r2 * 0.000793650794f));
    return 1.14472989f - logf(s) - (g - logf(shift));
  }
  float shift = 1.0f, z = x;
  while (z < 8.0f) { shift *= z; z += 1.0f; }
  const float r = 1.0f / z, r2 = r * r;
  const float g = (z - 0.5f) * logf(z) - z + 0.918938533f + r * (0.0833333333f - r2 * (0.00277777778f - r2 * 0.000793650794f));
  return g - logf(shift);
}
static inline float expm1(float x) { return expm1f(x); }
static inline float erf(float x) { return erff(x); }
static inline float erfc(float x) { return erfcf(x); }
// hypotf and remainderf have no MSL builtin; upstream's wind_farm.cu (1.1.5)
// calls both.  hypotf scales by the larger magnitude so neither the square
// nor the sum overflows or flushes (CUDA's is within 2 ulp, as this is).
static inline float hypotf(float a, float b) {
    float x = metal::fabs(a), y = metal::fabs(b);
    float m = metal::max(x, y), n = metal::min(x, y);
    if (m == 0.0f || metal::isinf(m)) return m + n;
    if (metal::isnan(m) || metal::isnan(n)) return a + b;
    float r = n / m;
    return m * metal::precise::sqrt(metal::fma(r, r, 1.0f));
}
static inline float hypot(float a, float b) { return hypotf(a, b); }
// IEEE remainder: x - n*y, n the integer nearest x/y with ties to even.
static inline float remainderf(float x, float y) {
    float ay = metal::fabs(y);
    if (metal::isnan(x) || metal::isnan(y) || metal::isinf(x) || ay == 0.0f)
        return (x * y) / (x * y);  // NaN, as C's remainder
    float r = metal::precise::fmod(x, ay);   // sign of x, |r| < |y|
    float ar = metal::fabs(r), mid = 0.5f * ay;
    if (ar > mid) {
        r -= metal::copysign(ay, r);
    } else if (ar == mid) {
        // Tie: n = trunc(x/|y|) is odd exactly when x - r is an odd multiple.
        float q = metal::precise::fmod(metal::fabs(x - r) / ay, 2.0f);
        if (q != 0.0f) r -= metal::copysign(ay, r);
    }
    return r;
}

// ---------------------------------------------------------------- integers
static inline int min(int a, int b) { return metal::min(a, b); }
static inline int max(int a, int b) { return metal::max(a, b); }
static inline uint min(uint a, uint b) { return metal::min(a, b); }
static inline uint max(uint a, uint b) { return metal::max(a, b); }
static inline long min(long a, long b) { return metal::min(a, b); }
static inline long max(long a, long b) { return metal::max(a, b); }
static inline ulong min(ulong a, ulong b) { return metal::min(a, b); }
static inline ulong max(ulong a, ulong b) { return metal::max(a, b); }
static inline float min(float a, float b) { return fminf(a, b); }
static inline float max(float a, float b) { return fmaxf(a, b); }
static inline int abs(int a) { return metal::abs(a); }
// CUDA's abs(float) / abs(double) are fabsf / fabs (Thrust's complex division calls them)
static inline float abs(float a) { return fabs(a); }
static inline f64 abs(f64 a) { return fabs(a); }
static inline long llabs(long a) { return metal::abs(a); }
static inline int __clz(int a) { return metal::clz(a); }
static inline int __clzll(long a) { return (int)metal::clz(a); }
static inline int __popc(uint a) { return metal::popcount(a); }
static inline int __ffs(int a) { return a == 0 ? 0 : (int)metal::ctz((uint)a) + 1; }
static inline int __ffsll(long a) { return a == 0 ? 0 : (int)metal::ctz((ulong)a) + 1; }
static inline int __popcll(ulong a) { return (int)metal::popcount(a); }
static inline uint __umulhi(uint a, uint b) { return metal::mulhi(a, b); }
static inline ulong __umul64hi(ulong a, ulong b) { return metal::mulhi(a, b); }
static inline int __mulhi(int a, int b) { return metal::mulhi(a, b); }
static inline uint __brev(uint a) { return metal::reverse_bits(a); }

static inline void __syncthreads() { metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup | metal::mem_flags::mem_device); }
static inline void __threadfence() { metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device); }
static inline void __woof_compiler_fence() { metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_thread); }
// `static_cast<volatile T&>(x)` read as a value: a volatile load of x in
// whichever space x lives (a reference cast must name one; the overload
// finds it).
#define WOOF_VLOAD(AS) \
  template <typename T> static inline T __woof_vload(const AS T& x) { return *(const volatile AS T*)&x; }
WOOF_VLOAD(thread) WOOF_VLOAD(device) WOOF_VLOAD(threadgroup)
#undef WOOF_VLOAD
static inline void __threadfence_block() { metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup); }

constant f64 DBL_MAX = f64::bits(0x7FEFFFFFFFFFFFFFUL);
constant f64 DBL_MIN = f64::bits(0x0010000000000000UL);
constant f64 DBL_EPSILON = f64::bits(0x3CB0000000000000UL);

// ---------------------------------------------------------------- atomics
// CUDA's atomics on device and threadgroup memory, relaxed ordering (CUDA's
// atomicX are relaxed).  CAS emulates CUDA's strong compare-and-swap with a
// weak-exchange loop and returns the old value as CUDA does.  64-bit
// atomics are not declared: Apple GPUs support 64-bit min/max only, so a
// unit using atomicAdd on double or unsigned long long fails by name.
#define WOOF_ATOMIC_RMW(AS, T, A, NAME, OP)                                              \
  static inline T NAME(AS T* p, T v) {                                                   \
    return metal::atomic_fetch_##OP##_explicit((AS A*)p, v, metal::memory_order_relaxed); }
#define WOOF_ATOMIC_INT(AS, T, A)                                                        \
  WOOF_ATOMIC_RMW(AS, T, A, atomicAdd, add) WOOF_ATOMIC_RMW(AS, T, A, atomicSub, sub)    \
  WOOF_ATOMIC_RMW(AS, T, A, atomicMax, max) WOOF_ATOMIC_RMW(AS, T, A, atomicMin, min)    \
  WOOF_ATOMIC_RMW(AS, T, A, atomicOr, or) WOOF_ATOMIC_RMW(AS, T, A, atomicAnd, and)      \
  WOOF_ATOMIC_RMW(AS, T, A, atomicXor, xor)                                              \
  static inline T atomicExch(AS T* p, T v) {                                             \
    return metal::atomic_exchange_explicit((AS A*)p, v, metal::memory_order_relaxed); }  \
  static inline T atomicCAS(AS T* p, T compare, T value) {                               \
    T expected = compare;                                                                \
    while (!metal::atomic_compare_exchange_weak_explicit((AS A*)p, &expected, value,     \
              metal::memory_order_relaxed, metal::memory_order_relaxed)) {               \
      if (expected != compare) break;                                                    \
    }                                                                                    \
    return expected;                                                                     \
  }
WOOF_ATOMIC_INT(device, int, metal::atomic_int)
WOOF_ATOMIC_INT(device, uint, metal::atomic_uint)
WOOF_ATOMIC_INT(threadgroup, int, metal::atomic_int)
WOOF_ATOMIC_INT(threadgroup, uint, metal::atomic_uint)
#define WOOF_ATOMIC_FLOAT(AS)                                                            \
  static inline float atomicAdd(AS float* p, float v) {                                  \
    return metal::atomic_fetch_add_explicit((AS metal::atomic_float*)p, v, metal::memory_order_relaxed); } \
  static inline float atomicExch(AS float* p, float v) {                                 \
    return metal::atomic_exchange_explicit((AS metal::atomic_float*)p, v, metal::memory_order_relaxed); }
WOOF_ATOMIC_FLOAT(device)
#undef WOOF_ATOMIC_FLOAT
// threadgroup memory has no atomic_float: a compare-exchange on the bits.
static inline float atomicAdd(threadgroup float* p, float v) {
  threadgroup metal::atomic_uint* a = (threadgroup metal::atomic_uint*)p;
  uint old = metal::atomic_load_explicit(a, metal::memory_order_relaxed);
  while (!metal::atomic_compare_exchange_weak_explicit(a, &old, as_type<uint>(as_type<float>(old) + v),
                                                       metal::memory_order_relaxed, metal::memory_order_relaxed)) {}
  return as_type<float>(old);
}
static inline float atomicExch(threadgroup float* p, float v) {
  return as_type<float>(metal::atomic_exchange_explicit((threadgroup metal::atomic_uint*)p, as_type<uint>(v),
                                                        metal::memory_order_relaxed));
}
#undef WOOF_ATOMIC_INT
#undef WOOF_ATOMIC_RMW

// ---------------------------------------------------------------- SIMD-groups
// A CUDA warp is an Apple SIMD-group: 32 lanes, consecutive threads of a
// threadgroup.  Masks are taken as "every lane" (woof's kernels pass
// 0xffffffff); a sub-warp width takes the segmented form CUDA defines.
static inline uint __woof_lane() { return metal::simd_prefix_exclusive_sum(1u); }
static inline void __syncwarp(uint mask = 0xffffffffu) {
  metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup | metal::mem_flags::mem_device);
}
static inline uint __ballot_sync(uint mask, int pred) {
  return (uint)(ulong)(metal::simd_vote::vote_t)metal::simd_ballot(pred != 0);
}
static inline int __any_sync(uint mask, int pred) { return metal::simd_any(pred != 0) ? 1 : 0; }
static inline int __all_sync(uint mask, int pred) { return metal::simd_all(pred != 0) ? 1 : 0; }
// redux.sync (sm_80's __reduce_<op>_sync): the SIMD-group's reduction.
static inline uint __reduce_add_sync(uint mask, uint v) { return metal::simd_sum(v); }
static inline int __reduce_add_sync(uint mask, int v) { return metal::simd_sum(v); }
static inline uint __reduce_min_sync(uint mask, uint v) { return metal::simd_min(v); }
static inline int __reduce_min_sync(uint mask, int v) { return metal::simd_min(v); }
static inline uint __reduce_max_sync(uint mask, uint v) { return metal::simd_max(v); }
static inline int __reduce_max_sync(uint mask, int v) { return metal::simd_max(v); }
template <typename T> static inline T __woof_shfl(T v, uint src) { return metal::simd_shuffle(v, ushort(src)); }
static inline ulong __woof_shfl(ulong v, uint src) {
  uint lo = metal::simd_shuffle((uint)v, ushort(src));
  uint hi = metal::simd_shuffle((uint)(v >> 32), ushort(src));
  return ((ulong)hi << 32) | lo;
}
static inline long __woof_shfl(long v, uint src) { return (long)__woof_shfl((ulong)v, src); }
static inline f64 __woof_shfl(f64 v, uint src) { return f64::bits(__woof_shfl(v.b, src)); }
template <typename T> static inline T __shfl_sync(uint mask, T v, int src, int width = 32) {
  uint lane = __woof_lane();
  uint base = lane & ~uint(width - 1);
  return __woof_shfl(v, base + (uint(src) & uint(width - 1)));
}
template <typename T> static inline T __shfl_down_sync(uint mask, T v, uint delta, int width = 32) {
  uint lane = __woof_lane();
  uint seg = lane & uint(width - 1);
  T got = __woof_shfl(v, (seg + delta < uint(width)) ? lane + delta : lane);
  return got;
}
template <typename T> static inline T __shfl_up_sync(uint mask, T v, uint delta, int width = 32) {
  uint lane = __woof_lane();
  uint seg = lane & uint(width - 1);
  return __woof_shfl(v, (seg >= delta) ? lane - delta : lane);
}
template <typename T> static inline T __shfl_xor_sync(uint mask, T v, int lane_mask, int width = 32) {
  uint lane = __woof_lane();
  uint other = lane ^ uint(lane_mask);
  return __woof_shfl(v, ((other & ~uint(width - 1)) == (lane & ~uint(width - 1))) ? other : lane);
}

// A constant index into a private array of more than 32 elements, hidden
// from Apple's shader compiler, which otherwise reads the element as 0 after
// loops of runtime trip count over the array (translator
// opaque_constant_index).  The value is the index.
static inline int __woof_opaque_index(int i) { volatile int z = 0; return i + z; }

// A function-local array of more than 32 elements declared with an
// initializer: one byte at an index the compiler cannot know is stored back
// unchanged, so Apple's shader compiler holds no initial value of the array
// to read in place of a later store (translator
// forget_initialized_private_arrays).  The array's words do not change.
#define __woof_forget(a) do { thread uchar* __woof_w = (thread uchar*)&(a); \
    __woof_w[__woof_opaque_index(0)] = __woof_w[__woof_opaque_index(0)]; } while (0)

// A CUDA T** kernel parameter: a buffer of device addresses (the facade
// passes real GPU addresses), read one entry at a time.
template <typename T> struct __woof_addr_table {
  const device ulong* w;
  __woof_addr_table() : w(nullptr) {}   // a struct field set later
  __woof_addr_table(const device ulong* p) : w(p) {}
  // a table reached through a device pointer to its entries (`(T**)address`):
  // in device memory, an array of pointers is an array of 64-bit words
  template <typename P> __woof_addr_table(const device P* p) : w(reinterpret_cast<const device ulong*>(p)) {}
  T operator[](long i) const { return reinterpret_cast<T>(w[i]); }
  T operator*() const { return reinterpret_cast<T>(w[0]); }
  // `table + k`: the table from its k-th entry (cam3_emissivity's
  // per-column descriptor rows)
  __woof_addr_table operator+(long i) const { return __woof_addr_table(w + i); }
  __woof_addr_table operator-(long i) const { return __woof_addr_table(w - i); }
  // the same for a table held by a struct in device memory
  T operator[](long i) const device { return reinterpret_cast<T>(w[i]); }
  T operator*() const device { return reinterpret_cast<T>(w[0]); }
  __woof_addr_table operator+(long i) const device { return __woof_addr_table(w + i); }
  __woof_addr_table operator-(long i) const device { return __woof_addr_table(w - i); }
  // `table[i] = p` (translator table_field_stores): the entry's word
  template <typename Q> void __woof_set(long i, Q q) const { const_cast<device ulong*>(w)[i] = reinterpret_cast<ulong>(q); }
  template <typename Q> void __woof_set(long i, Q q) const device { const_cast<device ulong*>(w)[i] = reinterpret_cast<ulong>(q); }
  // `if (table)` / `table && table[s]`: a null T** (the launch's address 0)
  explicit operator bool() const { return w != nullptr; }
  explicit operator bool() const device { return w != nullptr; }
};

// A mutable pointer global (`__device__ T* p;`): Metal binds no buffer of
// pointers, so its buffer is one 64-bit word holding the address, and each
// reference to the global is this cell -- assignable from a pointer, and a
// pointer where one is read.
template <typename P> struct __woof_ptr_cell {
  device ulong* w;
  __woof_ptr_cell(device ulong* p) : w(p) {}
  template <typename Q> __woof_ptr_cell operator=(Q q) { *w = reinterpret_cast<ulong>(q); return *this; }
  operator P() const { return reinterpret_cast<P>(*w); }
};

// A space-generic struct's pointer and reference types (translator
// generic_struct): its __WS template argument names the address space of
// the data it wraps, 0 thread, 1 device, 2 constant, 3 threadgroup.
// (pointer and reference apart: a struct over void, such as a constructor
// taking `void*`, names the pointer only, and `device void&` cannot be formed)
template <typename T, int S> struct __woof_space_ptr;
template <typename T> struct __woof_space_ptr<T, 0> { typedef thread T* ptr; };
template <typename T> struct __woof_space_ptr<T, 1> { typedef device T* ptr; };
template <typename T> struct __woof_space_ptr<T, 2> { typedef constant T* ptr; };
template <typename T> struct __woof_space_ptr<T, 3> { typedef threadgroup T* ptr; };
template <typename T, int S> struct __woof_space_ref;
template <typename T> struct __woof_space_ref<T, 0> { typedef thread T& ref; };
template <typename T> struct __woof_space_ref<T, 1> { typedef device T& ref; };
template <typename T> struct __woof_space_ref<T, 2> { typedef constant T& ref; };
template <typename T> struct __woof_space_ref<T, 3> { typedef threadgroup T& ref; };
template <typename T, int S> using __woof_sptr = typename __woof_space_ptr<T, S>::ptr;
template <typename T, int S> using __woof_sref = typename __woof_space_ref<T, S>::ref;

// A read-only pointer that, as CUDA's generic pointers may, points into one
// address space now and another later (a const parameter reassigned to a
// threadgroup tile, then indexed): one pointer per space and a tag.  Reads
// dispatch on the tag; a use that needs a device pointer gets the device one.
template <typename T> struct __woof_vptr {
  const device T* d = nullptr; const threadgroup T* g = nullptr;
  const thread T* t = nullptr; const constant T* c = nullptr; int which = 0;
  __woof_vptr(const device T* p) : d(p), which(0) {}
  __woof_vptr(const threadgroup T* p) : g(p), which(1) {}
  __woof_vptr(const thread T* p) : t(p), which(2) {}
  __woof_vptr(const constant T* p) : c(p), which(3) {}
  thread __woof_vptr& operator=(const device T* p) { d = p; which = 0; return *this; }
  thread __woof_vptr& operator=(const threadgroup T* p) { g = p; which = 1; return *this; }
  thread __woof_vptr& operator=(const thread T* p) { t = p; which = 2; return *this; }
  thread __woof_vptr& operator=(const constant T* p) { c = p; which = 3; return *this; }
  T operator[](long i) const {
    return which == 0 ? d[i] : which == 1 ? g[i] : which == 2 ? t[i] : c[i];
  }
  T operator*() const { return (*this)[0]; }
  __woof_vptr operator+(long i) const {
    __woof_vptr r = *this;
    if (which == 0) r.d += i; else if (which == 1) r.g += i; else if (which == 2) r.t += i; else r.c += i;
    return r;
  }
  operator const device T*() const { return d; }
};

// ---------------------------------------------------------------- misc
static inline float nanf(constant char*) { return as_type<float>(0x7FC00000u); }
static inline f64 nan(constant char*) { return f64::bits(0x7FF8000000000000UL); }
static inline long lroundf(float a) { return (long)metal::round(a); }
static inline long llroundf(float a) { return (long)metal::round(a); }
static inline long lround(f64 a) { return f64_to_i64(round(a).b); }
static inline long llround(f64 a) { return f64_to_i64(round(a).b); }
static inline long lround(float a) { return (long)metal::round(a); }
// lrint / llrint (the AD twins' Dual and RevVar overloads call ::llrint): round half to
// even, as the default rounding mode CUDA runs in.
static inline long lrintf(float a) { return (long)metal::rint(a); }
static inline long llrintf(float a) { return (long)metal::rint(a); }
static inline long lrint(f64 a) { return f64_to_i64(rint(a).b); }
static inline long llrint(f64 a) { return f64_to_i64(rint(a).b); }
static inline long __float2ll_rz(float a) { return (long)a; }
static inline long __float2ll_rn(float a) { return (long)metal::rint(a); }
// No trap on Metal: the thread carries on (woof's kernels trap only on
// states their launchers already refuse).
static inline void __trap() {}
// No cycle counter in a Metal shader: clock64() is 0.  woof's kernels read it
// only for a cost that orders work (TEMPO's column order), never a word.
static inline long clock64() { return 0; }
// binary64 -> binary32 toward zero / up / down: the nearest result, stepped
// back across x when it rounded the wrong way.
static inline float __woof_f2f_dir(f64 a, int dir) {
  float r = f64_to_f32(a.b);
  if (isnan(a) || isinf(a)) return r;
  f64 back = f64(r);
  if (back == a) return r;
  bool above = a < back;  // r rounded up
  uint u = as_type<uint>(r);
  bool step = (dir == 0) ? ((r > 0.0f || (r == 0.0f && !signbit(a))) == above) :
              (dir > 0) ? !above : above;
  if (!step) return r;
  // one binary32 step toward the side x lies on
  bool toward_negative = above;
  if (r == 0.0f) return toward_negative ? as_type<float>(0x80000001u) : as_type<float>(0x00000001u);
  bool positive = (u >> 31) == 0u;
  return as_type<float>((positive == toward_negative) ? u - 1u : u + 1u);
}
static inline float __double2float_rz(f64 a) { return __woof_f2f_dir(a, 0); }
static inline float __double2float_ru(f64 a) { return __woof_f2f_dir(a, 1); }
static inline float __double2float_rd(f64 a) { return __woof_f2f_dir(a, -1); }

// ---------------------------------------------------------------- vectors
static inline float2 make_float2(float x, float y) { return float2(x, y); }
static inline float4 make_float4(float x, float y, float z, float w) { return float4(x, y, z, w); }
static inline packed_float3 make_packed_float3(float x, float y, float z) { return packed_float3(x, y, z); }
static inline int2 make_int2(int x, int y) { return int2(x, y); }
static inline int3 make_int3(int x, int y, int z) { return int3(x, y, z); }
static inline int4 make_int4(int x, int y, int z, int w) { return int4(x, y, z, w); }
static inline uint2 make_uint2(uint x, uint y) { return uint2(x, y); }
static inline uint3 make_uint3(uint x, uint y, uint z) { return uint3(x, y, z); }
// CUDA's dim3 is the launch builtins' uint3 here (blockDim, gridDim)
typedef uint3 dim3;
static inline uint4 make_uint4(uint x, uint y, uint z, uint w) { return uint4(x, y, z, w); }
struct __woof_double2 { f64 x, y; };
struct __woof_double3 { f64 x, y, z; };
struct alignas(16) __woof_double4 { f64 x, y, z, w; };
static inline __woof_double2 __woof_make_double2(f64 x, f64 y) { __woof_double2 r; r.x = x; r.y = y; return r; }
static inline __woof_double3 __woof_make_double3(f64 x, f64 y, f64 z) { __woof_double3 r; r.x = x; r.y = y; r.z = z; return r; }
static inline __woof_double4 __woof_make_double4(f64 x, f64 y, f64 z, f64 w) {
  __woof_double4 r; r.x = x; r.y = y; r.z = z; r.w = w; return r; }

// __syncthreads_or/_and/_count: a barrier-bracketed reduction in one
// threadgroup word (declared by the kernel, passed down by the translator).
#define WOOF_SYNC_REDUCE(NAME, INIT, OP)                                                      \
  static inline int NAME(threadgroup metal::atomic_int* s, int p) {                           \
    metal::atomic_store_explicit(s, INIT, metal::memory_order_relaxed);                       \
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);                            \
    OP;                                                                                       \
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);                            \
    int r = metal::atomic_load_explicit(s, metal::memory_order_relaxed);                      \
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);                            \
    return r;                                                                                 \
  }
WOOF_SYNC_REDUCE(__woof_syncthreads_or, 0, if (p) metal::atomic_fetch_or_explicit(s, 1, metal::memory_order_relaxed))
WOOF_SYNC_REDUCE(__woof_syncthreads_and, 1, if (!p) metal::atomic_fetch_and_explicit(s, 0, metal::memory_order_relaxed))
WOOF_SYNC_REDUCE(__woof_syncthreads_count, 0, if (p) metal::atomic_fetch_add_explicit(s, 1, metal::memory_order_relaxed))
#undef WOOF_SYNC_REDUCE

// 64-bit atomics.  Apple GPUs have 64-bit atomic min/max only, returning
// nothing; bitwise OR/AND/XOR split exactly into two 32-bit atomics on the
// halves.  These return void: code that reads CUDA's returned old value
// fails to compile, by name, instead of reading garbage.  (No 64-bit add.)
static inline void atomicMin(device ulong* p, ulong v) {
  metal::atomic_min_explicit((device metal::atomic_ulong*)p, v, metal::memory_order_relaxed); }
static inline void atomicMax(device ulong* p, ulong v) {
  metal::atomic_max_explicit((device metal::atomic_ulong*)p, v, metal::memory_order_relaxed); }
#define WOOF_ATOMIC64_SPLIT(NAME, OP)                                                          \
  static inline void NAME(device ulong* p, ulong v) {                                          \
    device metal::atomic_uint* w = (device metal::atomic_uint*)p;                              \
    metal::atomic_fetch_##OP##_explicit(w, (uint)v, metal::memory_order_relaxed);              \
    metal::atomic_fetch_##OP##_explicit(w + 1, (uint)(v >> 32), metal::memory_order_relaxed);  \
  }
WOOF_ATOMIC64_SPLIT(atomicOr, or)
WOOF_ATOMIC64_SPLIT(atomicAnd, and)
WOOF_ATOMIC64_SPLIT(atomicXor, xor)
#undef WOOF_ATOMIC64_SPLIT

// CUDA's max/min over mixed integer types: the usual arithmetic
// conversions, as C++ would choose the common type.
template <WOOF_ARITH(A), WOOF_ARITH(B)>
static inline auto max(A a, B b) -> decltype(a + b) { return max(decltype(a + b)(a), decltype(a + b)(b)); }  // the same-type max: CUDA's zero order
template <WOOF_ARITH(A), WOOF_ARITH(B)>
static inline auto min(A a, B b) -> decltype(a + b) { return min(decltype(a + b)(a), decltype(a + b)(b)); }
