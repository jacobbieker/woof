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
