"""remainder(double, double) in a kernel is C's: exact, and halves go to the even quotient.

Metal has no such function, so the translated kernels carry their own
(woof/backend/metal/prelude.h); the vortex initialiser and the hex tropical
cyclone diagnostics take longitude differences with it.
"""
import math

import numpy as np
import pytest

SOURCE = r"""
extern "C" __global__ void take_remainder(const double* x, const double* y, double* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = remainder(x[i], y[i]);
}
"""


def test_words_are_the_c_librarys():
    cp = pytest.importorskip("cupy")
    rng = np.random.default_rng(7)
    lon = np.concatenate([rng.uniform(-1080, 1080, 4000), np.arange(-1080, 1081, 90, dtype=float), [0.0, -0.0]])
    halves = np.arange(-40, 41) * 0.5
    x = np.concatenate([lon, np.radians(lon), halves, halves])
    y = np.concatenate([np.full(lon.size, 360.0), np.full(lon.size, 6.283185307179586),
                        np.full(halves.size, 1.0), np.full(halves.size, 3.0)])
    want = np.array([math.remainder(a, b) for a, b in zip(x, y)])
    out = cp.zeros(x.size, cp.float64)
    kernel = cp.RawModule(code=SOURCE, options=("--std=c++17",)).get_function("take_remainder")
    kernel(((x.size + 63) // 64,), (64,), (cp.asarray(x), cp.asarray(y), out, np.int32(x.size)))
    np.testing.assert_array_equal(cp.asnumpy(out).view(np.uint64), want.view(np.uint64))
