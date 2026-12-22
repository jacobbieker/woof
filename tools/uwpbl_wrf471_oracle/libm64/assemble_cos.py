"""Writes woof/core/kernels/cr_cos_flt64.cuh: glibc_flt64.cuh's CORE-MATH cr_cos (its notice and the g64_cos
namespace, byte for byte) under a guard and its own namespace, so the correctly rounded stand-ins
(cr_trig64_g239.cuh) carry a cosine in units that do not include glibc_flt64.cuh.

Run from the repository root.
"""
from pathlib import Path
import hashlib

k = Path('woof/core/kernels')
src = (k / 'glibc_flt64.cuh').read_text(encoding='utf-8')
a = src.index('/* Correctly-rounded cosine function for binary64 value.')
b = src.index('/* Correctly-rounded arc cosine of binary64 value.')
body = src[a:b].rstrip() + '\n'
assert body.count('namespace g64_cos {') == 1 and 'uw_cos' not in body
# glibc_flt64.cuh's two file-scope helpers, inside the namespace (they shadow the file-scope ones there)
body = body.replace('namespace g64_cos {', 'namespace g64_crcos {\n'
                    '__device__ __forceinline__ double g64_inf(){return __longlong_as_double(0x7ff0000000000000ULL);}\n'
                    '__device__ __forceinline__ int g64_clzll(unsigned long long x){return __clzll(x);}')
digest = hashlib.sha256((Path('tools/uwpbl_wrf471_oracle/libm64/upstream') / 'cos.c').read_bytes()).hexdigest()
head = f'''// ======================================================================
// THIRD-PARTY NOTICE. Original CUDA adaptation is distributed under
// Apache-2.0. The MIT grant below covers the transcribed upstream part.
// CORE-MATH binary64 cos (upstream/cos.c, sha256
// {digest},
// kept verbatim at tools/uwpbl_wrf471_oracle/libm64/upstream/cos.c): the
// g64_cos namespace of glibc_flt64.cuh byte for byte, renamed g64_crcos.
// uw_cr_cos returns the same words as glibc_flt64.cuh's uw_cos. It is NOT
// glibc's cos (LGPL, not transcribed).
// Generated: assemble_cos.py (this directory's README, "asin").
// Self-contained; the guard lets a unit carry it twice.
// ======================================================================
#ifndef WOOF_CR_COS_FLT64
#define WOOF_CR_COS_FLT64 1
#if !defined(__CUDACC_RTC__)
#include <stdint.h>
#else
typedef unsigned long long uint64_t;
typedef long long int64_t;
typedef unsigned int uint32_t;
typedef int int32_t;
#endif
'''
end = '__device__ __forceinline__ double uw_cr_cos(double x){return g64_crcos::cr_cos(x);}\n#endif  // WOOF_CR_COS_FLT64\n'
(k / 'cr_cos_flt64.cuh').write_text(head + body + end, encoding='utf-8')
