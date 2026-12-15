"""Measure rcp.approx.ftz.f64 on the GPU this runs on and write rcp64h_sm86_step.bin (an NVIDIA GPU; the
committed table is an RTX A6000's, sm_86).  Checks the structure generate.py relies on: the seed's low
word is zero; it depends only on the operand's top 20 mantissa bits; it scales exactly with the
exponent and is odd in the sign; it is the truncated correctly rounded reciprocal of 1.m plus 0 or 1
unit in the 20th mantissa bit.  Writes bit m of the table = that step.

    python tools/cuda_libm64/measure_rcp64h.py [OUT]
"""
import struct
import sys
from pathlib import Path

import cupy as cp
import numpy as np

SRC = r"""
extern "C" __global__ void k(const double* a, double* o, unsigned long long n) {
  unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  if (i < n) { double r; asm("rcp.approx.ftz.f64 %0, %1;" : "=d"(r) : "d"(a[i])); o[i] = r; } }"""


def main():
    k = cp.RawKernel(SRC, "k")

    def rcp(a):
        a = cp.asarray(a)
        o = cp.empty_like(a)
        k(((a.size + 255) // 256,), (256,), (a, o, cp.uint64(a.size)))
        return o.get()

    m = np.arange(1 << 20, dtype=np.uint64)
    base = (np.uint64(0x3FF00000) | m) << np.uint64(32)
    x = base.view(np.float64)
    s = rcp(x)
    sw = s.view(np.uint64)
    assert ((sw & np.uint64(0xFFFFFFFF)) == 0).all(), "a seed with a nonzero low word"
    rng = np.random.default_rng(1)
    for _ in range(4):
        low = rng.integers(0, 1 << 32, m.size, dtype=np.uint64)
        assert (rcp((base | low).view(np.float64)).view(np.uint64) == sw).all(), "the low word matters"
    for e in (-1022, -1000, -3, 1, 5, 700, 1021):
        assert (rcp(x * 2.0 ** e) == s * 2.0 ** -e).all(), f"no exact scaling at 2^{e}"
    assert (rcp(-x) == -s).all(), "not odd"
    trunc = ((1.0 / x).view(np.uint64) >> np.uint64(32)).astype(np.int64)
    step = (sw >> np.uint64(32)).astype(np.int64) - trunc
    assert np.isin(step, (0, 1)).all(), "a seed more than one unit above the truncated reciprocal"
    bits = step.astype(np.uint64).reshape(-1, 32)
    words = (bits << np.arange(32, dtype=np.uint64)).sum(axis=1)
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "rcp64h_sm86_step.bin"
    out.write_bytes(struct.pack("<32768I", *[int(w) for w in words]))
    print(cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), "steps", int(step.sum()), "of", step.size, "->", out)


if __name__ == "__main__":
    main()
