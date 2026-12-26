// The erfc grading argument stream, shared verbatim by the host
// (grade_erfc.cpp) and device (grade_erfc.py) legs: argument i is a pure
// function of i.
#pragma once
__device__ __forceinline__ uint64_t erfc_mix(uint64_t z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
// The branch points of cr_erfc and two of the hard cases it tabulates.
__device__ const uint64_t erfc_edges[8] = {
    0x4007713786d9c7c0ULL, 0x3ffb59ffb450828cULL, 0x4039db1bb14e15caULL, 0x403b39dc41e48bfdULL,
    0x403a8b12fc6e4892ULL, 0x3fde861fbb24c00aULL, 0x403a8f7bfbd15495ULL, 0x3ff9a3a5f5f28f30ULL,
};
__device__ __forceinline__ uint64_t erfc_span(uint64_t r, uint64_t lo, uint64_t hi) { return lo + r % (hi - lo); }
__device__ __forceinline__ double erfc_arg(uint64_t i) {
    uint64_t r = erfc_mix(i), s = erfc_mix(r) & 0x8000000000000000ULL, u;
    switch (i & 7) {
    case 0: u = r; break;                                                               // every binary64 word
    case 1: u = erfc_span(r, 0x3f50000000000000ULL, 0x403c000000000000ULL); break;      // 2^-10 .. 28
    case 2: u = erfc_span(r, 0x3c80000000000000ULL, 0x3fb0000000000000ULL) | s; break;  // 2^-55 .. 1/16
    case 3: u = erfc_span(r, 0x3fb0000000000000ULL, 0x4007713786d9c7c1ULL); break;      // 1/16 .. ~2.93
    case 4: u = erfc_span(r, 0x4007713786d9c7c1ULL, 0x403b39dc41e48bfdULL); break;      // ~2.93 .. ~27.23
    case 5: u = erfc_span(r, 0x3fb0000000000000ULL, 0x4018000000000000ULL) | 0x8000000000000000ULL; break;  // -6 .. -1/16
    case 6: u = erfc_edges[(r >> 40) & 7] + (int64_t)(r & 0xffffff) - 0x800000; break;  // edges +- 2^23 ulp
    default: u = erfc_span(r, 0x4039000000000000ULL, 0x403b39dc41e48bfdULL); break;     // 25 .. ~27.23, tiny results
    }
    return __longlong_as_double((long long)u);
}
