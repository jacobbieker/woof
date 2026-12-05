"""``cupy.empty``/``zeros``/``ones``/``ndarray`` with no dtype are binary64, as in CuPy.

Breakage this prevents: the MLX facade defaulted them to float32.  A caller that
leaves the dtype to CuPy (``cp.zeros(ncol)`` for a ``double*`` output: samf_ccpp,
samf_shallow, the TEMPO limiter probe) got half the bytes on Metal; the kernel
wrote its doubles past the end into a neighbouring buffer and the caller read
float32 garbage (test_limiter_routine_closes_water_and_energy_per_level: NaN and
overflow on Metal, closed on CUDA).
"""
import numpy as np
import pytest

cp = pytest.importorskip("cupy")

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("make", [
    lambda: cp.empty(5), lambda: cp.zeros(5), lambda: cp.ones(5), lambda: cp.ndarray((5,)),
    lambda: cp.zeros((2, 3)), lambda: cp.empty((2, 3), order="F")])
def test_creation_defaults_to_binary64(make):
    a = make()
    assert a.dtype == np.float64 and a.nbytes == a.size * 8


def test_a_double_kernel_fills_a_default_zeros():
    src = r'''extern "C" __global__ void fill(double* out, int n) {
      int i = blockIdx.x * blockDim.x + threadIdx.x;
      if (i < n) out[i] = 1.0 + i / 3.0;
    }'''
    k = cp.RawModule(code=src).get_function("fill")
    n = 37
    guard = cp.full(64, 7.0)
    out = cp.zeros(n)
    k((1,), (64,), (out, np.int32(n)))
    np.testing.assert_array_equal(cp.asnumpy(out), 1.0 + np.arange(n) / 3.0)
    assert bool((guard == 7.0).all())
