"""Operators that reach thread state, and a program-scope ``__shared__`` array, on any GPU.

The fast TEMPO v3.2.5 adjoint (woof.ad.gfs_v17.analytical.tempo325_ad_fast) records its semi-Lagrangian
tape through overloaded operators (``a * b`` on its ARf type pushes onto ``g_mt[threadIdx.x]``, a
program-scope ``__shared__`` array).  MSL gives a thread its position and its threadgroup memory only
through kernel parameters, which the translator passes down as leading arguments; an operator takes
exactly its operands, so one that needs them becomes a named function (``__woof_op_mul``) and each
``a * b`` a call to it.  The program-scope array is declared in each kernel that reaches it.
"""

import numpy as np
import pytest

from conftest import requires_gpu

_SOURCE = r'''
struct Tape { float w[8]; int n; };
__shared__ Tape g_tape[64];
struct V { float v; };
__device__ inline Tape& tape() { return g_tape[threadIdx.x]; }
__device__ inline V mk(float v) { Tape& t = tape(); t.w[t.n++] = v; V z; z.v = v; return z; }
__device__ inline V operator*(const V& a, const V& b) { return mk(a.v * b.v); }
__device__ inline V operator*(const V& a, float b) { return mk(a.v * b); }
__device__ inline V operator+(const V& a, const V& b) { return mk(a.v + b.v); }
__device__ inline V operator-(const V& a) { return mk(-a.v); }
extern "C" __global__ void tape_ops(const float* x, float* out, float* rec, int n) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    tape().n = 0;
    if (c >= n) return;
    V a = mk(x[c]), b = mk(2.0f);
    V ab3 = a * b * 3.0f;
    V aa = operator*(a, a);
    V d = -(ab3 + aa);
    out[c] = d.v;
    for (int k = 0; k < 8; ++k) rec[c * 8 + k] = k < tape().n ? tape().w[k] : -1.0f;
}
'''


def test_operators_become_named_functions_and_the_array_moves_into_the_kernel():
    pytest.importorskip("clang.cindex")
    from woof.backend import translate as T
    msl = T.translate(_SOURCE, unit="operator_shared").msl
    body = msl.split("// ---- translated unit: operator_shared", 1)[1]
    assert "operator*" not in body and "operator-" not in body and "operator+" not in body
    assert "__woof_op_mul(" in body and "__woof_op_add(" in body and "__woof_op_sub(" in body
    kernel = body[body.index("void tape_ops("):]
    assert "threadgroup Tape __woof_sh_" in kernel
    assert "g_tape" not in body


@pytest.mark.gpu
@requires_gpu
def test_operator_tape_words_match_the_host():
    import cupy as cp
    n = 50
    x = (np.arange(n, dtype=np.float32) * np.float32(0.37) - np.float32(4.0))
    out, rec = cp.zeros(n, cp.float32), cp.zeros(n * 8, cp.float32)
    cp.RawKernel(_SOURCE, "tape_ops")((1,), (64,), (cp.asarray(x), out, rec, np.int32(n)))
    two, three = np.float32(2.0), np.float32(3.0)
    ab = x * two
    ab3 = ab * three
    aa = x * x
    s = ab3 + aa
    want = np.stack([x, np.full(n, two), ab, ab3, aa, s, -s, np.full(n, -1.0, np.float32)], axis=1)
    assert cp.asnumpy(out).tobytes() == (-s).astype(np.float32).tobytes()
    assert cp.asnumpy(rec).reshape(n, 8).tobytes() == want.astype(np.float32).tobytes()


_PASSED_FN = r'''
__device__ __noinline__ void halve(float x, float* out) { *out = 0.5f * x; }
template <class Fn> __device__ inline float apply(Fn fn, const float& x) { float r = 0.0f; fn(x, &r); return r; }
extern "C" __global__ void passed_fn(const float* x, float* out, int n) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < n) out[c] = apply(halve, x[c]);
}
'''


def test_a_function_passed_by_name_takes_the_spaces_of_its_calls():
    """``fn(x, &r)`` through a callable parameter reaches the function passed for it (TEMPO's
    ``surface_diags_eval(P, C, adp_f::freezing_rain, ...)``): its pointer is the local's, thread."""
    pytest.importorskip("clang.cindex")
    from woof.backend import translate as T
    msl = T.translate(_PASSED_FN, unit="passed_fn").msl
    body = msl.split("// ---- translated unit: passed_fn", 1)[1]
    assert "thread float* out" in body.replace("thread float *", "thread float* ")


@pytest.mark.gpu
@requires_gpu
def test_a_function_passed_by_name_runs():
    import cupy as cp
    x = cp.asarray(np.arange(40, dtype=np.float32) - np.float32(7.5))
    out = cp.zeros(40, cp.float32)
    cp.RawKernel(_PASSED_FN, "passed_fn")((1,), (64,), (x, out, np.int32(40)))
    np.testing.assert_array_equal(cp.asnumpy(out), np.float32(0.5) * cp.asnumpy(x))


_NESTED = r'''
struct Tape { float w[8]; int n; };
__shared__ Tape g_tape[64];
struct V {
    float v;
    __device__ V& operator+=(const V& b) { g_tape[threadIdx.x].n++; v += b.v; return *this; }
};
__device__ inline V mk(float v) { Tape& t = g_tape[threadIdx.x]; t.w[t.n++] = v; V z; z.v = v; return z; }
__device__ inline V operator*(const V& a, const V& b) { return mk(a.v * b.v); }
__device__ inline V operator+(const V& a, const V& b) { return mk(a.v + b.v); }
__device__ __noinline__ void store(float x, float* out) { *out = mk(x).v; }
template <class Fn> __device__ inline float apply(Fn fn, float x) { float r = 0.0f; fn(x, &r); return r; }
extern "C" __global__ void nested(const float* x, float* out, int n) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    g_tape[threadIdx.x].n = 0;
    if (c >= n) return;
    V a = mk(x[c]), b = mk(2.0f);
    V d = b + operator*(a, a);
    V* p = &d;
    *p += a;
    out[c] = d.v + apply(store, x[c]);
}
'''


def test_nested_explicit_member_and_passed_operator_calls_translate():
    """An explicit ``operator*(a, a)`` inside ``b + ...``, a member ``*p += a`` (its object kept whole)
    and a function passed by name that reaches the tape each take the leading arguments once."""
    pytest.importorskip("clang.cindex")
    from woof.backend import translate as T
    msl = T.translate(_NESTED, unit="nested_ops").msl
    body = msl.split("// ---- translated unit: nested_ops", 1)[1]
    kernel = body[body.index("void nested("):]
    assert "__woof_op_add(" in kernel and "__woof_op_mul(" in kernel
    assert "(*p).__woof_op_add_assign(" in kernel.replace(" ", "")
    assert "operator" not in kernel


@pytest.mark.gpu
@requires_gpu
def test_nested_operator_calls_run():
    import cupy as cp
    n = 40
    x = np.arange(n, dtype=np.float32) * np.float32(0.25) - np.float32(3.0)
    out = cp.zeros(n, cp.float32)
    cp.RawKernel(_NESTED, "nested")((1,), (64,), (cp.asarray(x), out, np.int32(n)))
    two = np.float32(2.0)
    want = (two + x * x) + x + x
    np.testing.assert_array_equal(cp.asnumpy(out), want)


_CONVERTED = r'''
__shared__ double g_acc[64];
struct D { double v; };
__device__ inline double operator*(const D& a, const D& b) { g_acc[threadIdx.x] += 1.0; return a.v * b.v; }
__device__ inline float operator_scale(float x) { return x * (float)(threadIdx.x % 2 + 1); }
extern "C" __global__ void converted(const float* x, float* out, int n) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    g_acc[threadIdx.x] = 0.0;
    if (c >= n) return;
    D a{x[c]}, b{2.0};
    float y = a * b;
    out[c] = operator_scale(y) + (float)g_acc[threadIdx.x];
}
'''


def test_a_conversion_over_a_respelled_operator_call_encloses_it():
    """``float y = a * b`` with a binary64 operator: the narrowing wraps the whole respelled call,
    and ``operator_scale`` (a name, not an operator) keeps its name and takes the builtins."""
    pytest.importorskip("clang.cindex")
    from woof.backend import translate as T
    msl = T.translate(_CONVERTED, unit="converted_ops").msl
    body = msl.split("// ---- translated unit: converted_ops", 1)[1]
    kernel = body[body.index("void converted("):].replace(" ", "")
    assert "floaty=" in kernel and "__woof_op_mul(" in kernel
    assert "floaty=((float)(__woof_op_mul(" in kernel
    assert "operator_scale(__woof_tid" in kernel


@pytest.mark.gpu
@requires_gpu
def test_a_conversion_over_a_respelled_operator_call_runs():
    import cupy as cp
    n = 40
    x = np.arange(n, dtype=np.float32) * np.float32(0.5) - np.float32(6.0)
    out = cp.zeros(n, cp.float32)
    cp.RawKernel(_CONVERTED, "converted")((1,), (64,), (cp.asarray(x), out, np.int32(n)))
    y = (x.astype(np.float64) * 2.0).astype(np.float32)
    want = y * (np.arange(n) % 2 + 1).astype(np.float32) + np.float32(1.0)
    np.testing.assert_array_equal(cp.asnumpy(out), want)
