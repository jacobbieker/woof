"""``c ? a : b`` with arms of two arithmetic types on the MLX backend.

C++ brings the arms to a common type (the usual arithmetic conversions). MSL holds
``double`` as the class ``f64`` (and ``float`` as ``f32s`` in a unit that keeps
subnormals), which converts both to and from the other arm's type, so Metal refused
the expression as ambiguous. TEMPO v3.0.3/v3.2.5 mixed mode (hex,
config_tempo_math=mixed) did not compile. The translator now casts such an arm to the
common type.
"""

import importlib.util

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("mlx") is None,
                                reason="needs mlx (Apple silicon)")


@pytest.fixture
def cp():
    from woof import backend
    if backend.active() != "mlx":
        pytest.skip("runs under WOOF_BACKEND=mlx")
    import cupy
    return cupy


_SOURCE = r'''
typedef double acc;
template <class A, class B> __device__ auto tmax(A a, B b) -> decltype(a + b) { return a > b ? a : b; }
template <class A> __device__ double pick(A a, double d) { return a > 0 ? a : d; }
__device__ float halve(float x) { return 0.5f * x; }
__device__ acc third(double x) { return x / 3.0; }
extern "C" __global__ void common_type(const float* x, const double* y, const int* k, double* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[4 * i + 0] = x[i] <= 0.0f ? halve(x[i]) : third(y[i]);   // float, double
    out[4 * i + 1] = x[i] > 0.0f ? third(y[i]) : x[i];          // double, float
    out[4 * i + 2] = k[i] > 2 ? k[i] : y[i];                    // int, double
    acc a = third(y[i]);
    out[4 * i + 3] = k[i] > 2 ? a : 2;                          // double, literal int
    out[4 * n + i] = tmax(x[i], y[i]) + tmax(x[i], x[i]);       // template: float, double
    out[5 * n + i] = pick(x[i], y[i]);                          // template: float, concrete double
}
'''


def test_mixed_arms_translate_cast_to_the_common_type():
    from woof.backend.translate import translate
    msl = translate(_SOURCE, unit="common_type").msl
    assert "? ((acc)(halve(x[i]))) : third(y[i])" in msl
    assert "? third(y[i]) : ((acc)(x[i]))" in msl
    assert "? ((f64)(k[i])) : y[i]" in msl
    assert "a > b ? ((__woof_common_t<A, B>)(a)) : ((__woof_common_t<A, B>)(b))" in msl
    assert "a > 0 ? ((__woof_common_t<A, f64>)(a)) : ((__woof_common_t<A, f64>)(d))" in msl


def test_a_macro_conditional_casts_its_arm():
    # the translation expands function-like macros first, so the arm is cast, not the invocation
    from woof.backend.translate import translate
    src = r'''
#define PICK(c, a, b) ((c) ? (a) : (b))
extern "C" __global__ void macro_pick(const float* x, const double* y, double* out) {
    out[threadIdx.x] = PICK(x[threadIdx.x] > 0.0f, x[threadIdx.x], y[threadIdx.x]);
}
'''
    msl = translate(src, unit="macro_pick").msl.split("// ---- translated unit: macro_pick", 1)[1]
    assert "? ((f64)((x[__woof_tid.x]))) : (y[__woof_tid.x])" in msl


def test_mixed_arms_run(cp):
    n = 64
    rng = np.random.default_rng(15)
    x = rng.standard_normal(n).astype(np.float32)
    y = rng.standard_normal(n)
    k = rng.integers(0, 5, n).astype(np.int32)
    out = cp.zeros(6 * n, dtype=cp.float64)
    cp.RawKernel(_SOURCE, "common_type")((1,), (n,), (cp.asarray(x), cp.asarray(y), cp.asarray(k), out, np.int32(n)))
    third = y / 3.0
    want = np.empty((n, 4))
    want[:, 0] = np.where(x <= 0, (np.float32(0.5) * x).astype(np.float64), third)
    want[:, 1] = np.where(x > 0, third, x.astype(np.float64))
    want[:, 2] = np.where(k > 2, k.astype(np.float64), y)
    want[:, 3] = np.where(k > 2, third, 2.0)
    got = cp.asnumpy(out)
    assert got[:4 * n].reshape(n, 4).tobytes() == want.tobytes()
    assert got[4 * n:5 * n].tobytes() == (np.maximum(x.astype(np.float64), y) + x.astype(np.float64)).tobytes()
    assert got[5 * n:].tobytes() == np.where(x > 0, x.astype(np.float64), y).tobytes()
