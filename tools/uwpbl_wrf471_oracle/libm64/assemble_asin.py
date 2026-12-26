"""Writes woof/core/kernels/cr_asin_flt64.cuh from CORE-MATH asin.c.

Run from the repository root after ``NAMES=asin python tools/uwpbl_wrf471_oracle/libm64/generate.py``
(the generator renders every binary64 operation as an explicit ``__d*_rn``/``__fma_rn`` intrinsic).
"""
from pathlib import Path
import hashlib
import re

r = Path('tools/uwpbl_wrf471_oracle/libm64')
src = (r / 'upstream' / 'asin.c').read_text()
s = (r / 'generated-asin.inc').read_text()
s = s.replace('__attribute__((noinline,cold))', '')
s = re.sub(r'(\w+) (\w+) = \{\.([fu])\s*=\s*([^;]+)\};', r'\1 \2; \2.\3 = \4;', s)  # postprocess.py's rule
# the refinement initialises three unions in one declaration (C99 designators)
s = s.replace('b64u64_u th = {.f = ph}, tl = {.f = pl}, tn;', 'b64u64_u th, tl, tn; th.f = ph; tl.f = pl;')
# function-local tables become device globals (as postprocess.py does for cos/acos)
glob, at = [], 0
while True:
    m = re.search(r'\bstatic const double\s+(\w+)([^=;]*)=', s[at:])
    if not m:
        break
    a, b, name, shape = at + m.start(), at + m.end(), m[1], m[2].strip()
    depth, j = 0, b
    while j < len(s):
        depth += s[j] == '{'
        depth -= s[j] == '}'
        if s[j] == ';' and depth == 0:
            break
        j += 1
    unique = 'g64_table_' + str(len(glob))
    glob.append('__device__ const double ' + unique + shape + ' = ' + s[b:j].strip() + ';')
    repl = 'const auto &' + name + ' = ' + unique + ';'
    s, at = s[:a] + repl + s[j + 1:], a + len(repl)
s = s.replace('namespace g64_asin {', 'namespace g64_asin {\n' + '\n'.join(glob), 1)
assert 'static' not in s and '{.f' not in s
digest = hashlib.sha256((r / 'upstream' / 'asin.c').read_bytes()).hexdigest()
head = f'''// ======================================================================
// THIRD-PARTY NOTICE. Original CUDA adaptation is distributed under
// Apache-2.0. The MIT grant below covers the transcribed upstream part.
// CORE-MATH binary64 asin (src/binary64/asin/asin.c, revision
// 8ae55cdd0d953dc1d6f78659435283d3436865ab, sha256
// {digest[:64]},
// kept verbatim at tools/uwpbl_wrf471_oracle/libm64/upstream/asin.c).
// uw_asin is CORE-MATH's correctly rounded binary64 arcsine, rounding to
// nearest, ties to even; it is NOT glibc's asin (LGPL, not transcribed).
// Generated: NAMES=asin generate.py, then assemble_asin.py (this directory's
// README, "asin"). Self-contained; the guard lets a unit carry it twice.
// ======================================================================
#ifndef WOOF_CR_ASIN_FLT64
#define WOOF_CR_ASIN_FLT64 1
#if !defined(__CUDACC_RTC__)
#include <stdint.h>
#else
typedef unsigned long long uint64_t;
typedef long long int64_t;
#endif
'''
notice = src[:src.index('*/') + 2]
end = '__device__ __forceinline__ double uw_asin(double x){return g64_asin::cr_asin(x);}\n#endif  // WOOF_CR_ASIN_FLT64\n'
Path('woof/core/kernels/cr_asin_flt64.cuh').write_text(head + notice + '\n' + s.strip() + '\n' + end)
