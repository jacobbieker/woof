#!/usr/bin/env python3
"""NTU wrf_481's device LOG_GAMMA against the C library, every binary32 word.

gfortran compiles WRF v4.8.1's ``LOG_GAMMA(x)`` of a REAL as a call to the
C library's ``lgammaf``.  From glibc 2.43 that is CORE-MATH's correctly
rounded lgammaf; glibc 2.39 (Ubuntu 24.04) misrounds about 28 percent of
arguments.  The device function (woof.mp_generations._NTU_481_INTRINSICS)
is the FDLIBM binary64 lgamma (MIT, woof/backend/translate/vendor_libm64.cuh)
rounded once to binary32, with two listed words.  This tool compares it
with a host build of ``lgammaf`` over all 2^32 words, NaNs equal by class.

Run it on a host whose glibc is 2.43 or newer, with a CUDA device:

    python tools/ntu_wrf481_oracle/lgammaf_exhaustive.py [--chunk-log2 26]

Measured 2026-12-03 on pb (RTX A6000, glibc 2.44, CuPy NVRTC): 0 differing
words of 4,294,967,296 (67 s).  Without the two listed words it reports
exactly those two; without the subnormal widening, every subnormal argument
(the compiled float-to-double conversion flushes it, so lgamma(+-0) = inf).
"""
from __future__ import annotations

import argparse
import ctypes
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

_HOST_C = r"""
#include <math.h>
#include <stdint.h>
#include <string.h>
void fill(uint32_t base, float* out, long long n) {
#pragma omp parallel for schedule(static)
  for (long long i = 0; i < n; i++) {
    uint32_t u = base + (uint32_t)i; float x; memcpy(&x, &u, 4);
    out[i] = lgammaf(x);
  }
}
"""

_KERNEL = r"""
extern "C" __global__ void ntu_lgammaf_words(unsigned int base, float* out, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = NTU_LGAMMAF(__uint_as_float(base + (unsigned int)i));
}
extern "C" __global__ void ntu_lgammaf_list(const unsigned int* words, float* out, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = NTU_LGAMMAF(__uint_as_float(words[i]));
}
"""


def device_source() -> str:
    """The wrf_481 LOG_GAMMA exactly as ntu.cu composes it, plus probes."""
    from woof.backend.translate import cuda_libm64_prelude
    from woof.mp_generations import _NTU_481_INTRINSICS
    head = ("#define NTU_DEV static __device__ __forceinline__\n"
            "#define NTU_DEV_BIG static __device__ __noinline__\n"
            "NTU_DEV unsigned int ntu_f2u(float f) { return __float_as_uint(f); }\n"
            "__device__ float glibc_atanf(float x);\n")
    return head + cuda_libm64_prelude() + "\n" + _NTU_481_INTRINSICS + _KERNEL


def host_library(directory: Path):
    src = directory / "fill.c"
    lib = directory / "fill.so"
    src.write_text(_HOST_C)
    subprocess.run(["cc", "-O2", "-fopenmp", "-fPIC", "-shared",
                    "-ffp-contract=off", str(src), "-o", str(lib), "-lm"],
                   check=True)
    return ctypes.CDLL(str(lib))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--chunk-log2", type=int, default=26)
    args = ap.parse_args(argv)
    import cupy as cp
    version = subprocess.run(["ldd", "--version"], capture_output=True,
                             text=True).stdout.splitlines()[0]
    print(version)
    module = cp.RawModule(code=device_source(), options=("-std=c++17", "--ftz=false"))
    kernel = module.get_function("ntu_lgammaf_words")
    chunk = 1 << args.chunk_log2
    with tempfile.TemporaryDirectory() as tmp:
        lib = host_library(Path(tmp))
        start, bad, total = time.time(), [], 0
        out = cp.empty(chunk, dtype=cp.float32)
        ref = np.empty(chunk, dtype=np.float32)
        for base in range(0, 1 << 32, chunk):
            kernel(((chunk + 255) // 256,), (256,), (np.uint32(base), out, np.int64(chunk)))
            lib.fill(ctypes.c_uint32(base), ref.ctypes.data_as(ctypes.c_void_p),
                     ctypes.c_longlong(chunk))
            got = cp.asnumpy(out)
            differ = (got.view(np.uint32) != ref.view(np.uint32)) & ~(
                np.isnan(got) & np.isnan(ref))
            for i in np.nonzero(differ)[0][:16]:
                bad.append((f"0x{base + int(i):08x}", float(got[i]).hex(), float(ref[i]).hex()))
            total += int(differ.sum())
            if differ.any():
                print(f"chunk 0x{base:08x}: {int(differ.sum())} words", flush=True)
    print(f"differing words: {total} {bad[:16]} ({time.time() - start:.0f} s)")
    return 1 if total else 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    sys.exit(main())
