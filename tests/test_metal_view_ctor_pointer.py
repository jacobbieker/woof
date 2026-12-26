"""A space-generic view constructed over a pointer a call returns, on the MLX backend.

satmedmf's binary32 column (woof/core/gfs_v17_pbl_conv_gwd_fast.py, the t16 kernel)
carves its work arrays out of a device workspace: ``SMView<float> al(ws.alloc<float>(n), ...)``.
SMView also views thread-local arrays, so it takes an address-space parameter. The view
over ``ws.alloc`` took the thread space instead of the space of the memory ``alloc``
returns, and Metal did not compile the unit. The constructor's pointer argument now
gives the view its space, whatever expression makes that pointer.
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
struct WS {
    float* base; int top;
    __device__ WS(float* b) : base(b), top(0) {}
    template<class T> __device__ T* alloc(int n) { T* p = reinterpret_cast<T*>(base + top); top += n; return p; }
};
template<class T> struct V {
    T* p; int n;
    __device__ V(T* q, int a) : p(q), n(a) {}
    __device__ T& operator()(int i) const { return p[i - 1]; }
};
__device__ void fill(int l, float* raw, WS& ws) {
    V<float> a(raw, l);
    float loc[8]; V<float> b(loc, l);
    V<float> t(ws.alloc<float>(l), l);
    for (int i = 1; i <= l; ++i) { t(i) = 2.0f * i; b(i) = t(i); a(i) = b(i) + 1.0f; }
}
extern "C" __global__ void view_ctor_pointer(float* scratch, float* out, int l) {
    WS ws(scratch + threadIdx.x * 64);
    V<float> o(ws.alloc<float>(l), l);
    V<float> o2({scratch}, l);
    fill(l, o.p, ws);
    for (int i = 1; i <= l; ++i) out[threadIdx.x * l + i - 1] = o(i);
}
'''


def test_view_over_a_returned_pointer_translates_in_its_space():
    from woof.backend.translate import translate
    msl = translate(_SOURCE, unit="view_ctor_pointer").msl
    assert "V<float, 1> t(ws.alloc<float>(l), l);" in msl
    assert "V<float, 1> o(ws.alloc<float>(l), l);" in msl
    assert "V<float, 0> b(loc, l);" in msl
    assert "V<float, 1> o2({scratch}, l);" in msl       # a braced pointer: its element's space


def test_view_over_a_returned_pointer_runs(cp):
    threads, l = 16, 8
    scratch = cp.zeros(threads * 64, dtype=cp.float32)
    out = cp.zeros(threads * l, dtype=cp.float32)
    cp.RawKernel(_SOURCE, "view_ctor_pointer")((1,), (threads,), (scratch, out, np.int32(l)))
    want = np.tile(2.0 * np.arange(1, l + 1) + 1.0, threads).astype(np.float32)
    assert cp.asnumpy(out).tobytes() == want.tobytes()
    s = cp.asnumpy(scratch).reshape(threads, 64)
    assert s[:, l:2 * l].tobytes() == np.tile(2.0 * np.arange(1, l + 1), (threads, 1)).astype(np.float32).tobytes()
