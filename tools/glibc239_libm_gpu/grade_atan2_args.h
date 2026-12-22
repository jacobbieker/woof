// The atan2 grading argument stream, shared verbatim by the host
// (grade_atan2.cpp) and device (grade_atan2.py) legs: the pair i is a pure
// function of i.
#pragma once
#if defined(__CUDACC_RTC__)
typedef unsigned long long uint64_t;
typedef long long int64_t;
#endif
__device__ __forceinline__ uint64_t atan2_mix(uint64_t z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
__device__ __forceinline__ double atan2_double(uint64_t w) { return __longlong_as_double((long long)w); }
// sign and 52 bits of r, the exponent lo..lo+span-1
__device__ __forceinline__ double atan2_scaled(uint64_t r, uint64_t lo, uint64_t span) {
    return atan2_double((r & 0x800fffffffffffffULL) | ((lo + (r >> 52) % 2048 % span) << 52));
}
__device__ __forceinline__ void atan2_args(uint64_t i, double *y, double *x) {
    const uint64_t r = atan2_mix(i), s = atan2_mix(r);
    const uint64_t special[8] = {0x0ULL, 0x8000000000000000ULL, 0x7ff0000000000000ULL, 0xfff0000000000000ULL,
                                 0x7ff8000000000000ULL, 0x3ff0000000000000ULL, 0x1ULL, 0xbff0000000000000ULL};
    switch (i & 7) {
    case 0: *y = atan2_double(r); *x = atan2_double(s); break;                        // every pair of words
    case 1: *y = atan2_scaled(r, 1019, 8); *x = atan2_scaled(s, 1019, 8); break;      // 2^-4 .. 2^4
    case 2: *y = atan2_scaled(r, 1003, 24); *x = atan2_scaled(s, 1011, 16); break;    // stresses and drifts
    case 3: *x = atan2_scaled(s, 1019, 8);                                            // |y| near |x|
            *y = atan2_double((uint64_t)__double_as_longlong(*x) + (r & 0xffffff) - 0x800000); break;
    case 4: *x = atan2_scaled(s, 1019, 8);                                            // |y/x| near 1/16
            *y = __dmul_rn(*x, __dadd_rn(0.0625, __dmul_rn((double)((int64_t)(r & 0xffff) - 0x8000), 1e-17))); break;
    case 5: *x = atan2_scaled(s, 1019, 8);                                            // |y/x| near 16
            *y = __dmul_rn(*x, __dadd_rn(16.0, __dmul_rn((double)((int64_t)(r & 0xffff) - 0x8000), 1e-15))); break;
    case 6: *y = atan2_scaled(r, 994, 58); *x = atan2_scaled(s, 994, 58); break;      // the exponents' cut-off
    default: *y = (r & 8) ? atan2_double(special[(r >> 8) & 7]) : atan2_double(r ^ s);
             *x = (r & 16) ? atan2_double(special[(r >> 16) & 7]) : atan2_double(s); break;
    }
}
