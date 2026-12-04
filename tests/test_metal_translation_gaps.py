"""Translator and facade constructs the MLX backend once got wrong.

* A kernel-local ``const dim3 blockIdx(...)`` (the ensemble batch adapter's
  virtual block coordinates, woof/ensemble/batch_kernel.py) hides CUDA's
  builtin.  The translator replaced every ``blockIdx`` with the physical
  threadgroup position, so each member past the first indexed past its
  extent and wrote nothing (its words stayed zero).
* ``ndarray.data.mem`` is CuPy's allocation (its ``ptr`` is the first byte
  of the backing, not of the view), and ``reshape`` of a strided view is a
  view where NumPy's layout rules allow it.  The batch adapter admits padded
  member slabs only on both.
* In an ``--ftz=false`` unit ``float`` is ``f32s``, but float vector
  components stay ``float``: ``out.x = f(...)`` did not compile
  (bandwidth_glue under GPUWM_WRF_EXACT=1), and arithmetic on components
  must keep subnormals as CUDA does.
* ``scalbnf`` and ``frexpf`` (the GF gamma normalization) had no Metal
  definition, so every GF unit under GPUWM_WRF_EXACT=1 failed to compile.
  ``frexpf`` works on the bits, so a subnormal operand is normalised as
  CUDA does, not flushed.
* An ``ElementwiseKernel`` output is read-write, as in CuPy.  On a
  non-contiguous view (a ring or interior slice of a 3-D field) the facade
  ran the operation on an empty dense stand-in, so ``if (x < t) x = 0``
  read zeros and wrote zeros everywhere (microphysics_zero_out).
* Metal's compare and fmax/fmin instructions treat a subnormal as zero, so
  under GPUWM_WRF_EXACT=1 ``cp.maximum(qr, 0)`` zeroed a subnormal rain
  mixing ratio that CUDA keeps (RRTM's rain path).  Float32 comparisons
  and min/max take the f32s kernels in that process.
* An accessor struct whose pointer field only ever holds threadgroup memory
  (fast GBM's cooperative workspace, woof/core/gbmpbl_fast.py) gave its
  ``operator[]`` a ``device`` reference when a function using it was
  analysed before the field's threadgroup assignment, and the MSL did not
  compile.  The field's space is now seeded from the whole-unit probe.
* A local array of pointers sized by a template parameter (P3's
  ``float* qi_[NCAT]``) is dependent-sized in the template: it got no
  address space, its element assignments were not seen, and passing it to a
  ``float* const*`` parameter through an unresolved template call kept the
  address-table overload, so the P3 unit did not compile.
* A struct field that is an array of pointers (gfs_rrtmgp's GasTab
  ``const R* kminor[2]``) got no address space, so the GFS v17 RRTMGP unit
  did not compile ("pointer type must have explicit address space").  It now
  takes the space a plain pointer field takes.
* ``__sincosf`` (gfs_rrtmgp_fast's coszen), ``__sinf``, ``__cosf``,
  ``__tanf``, ``llrint`` and ``llrintf`` (the GFS v17 AD twins' Dual and
  RevVar overloads) had no declaration or Metal definition.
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


_SHADOWED = r'''
extern "C" __global__ void shadowed(float* out, int n) {
    const uint3 physical = blockIdx;
    const dim3 blockIdx(physical.x % 2u, physical.y, physical.z);
    const dim3 gridDim(2u, 1u, 1u);
    out = out + (physical.x / 2u) * n;
    int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at < n) out[at] = (float)(blockIdx.x * 1000u + gridDim.x * 10u + physical.x);
}
'''


def test_local_block_coordinates_shadow_the_builtins(cp):
    from woof.backend.translate import translate
    msl = translate(_SHADOWED, unit="shadowed").msl
    assert "int at = blockIdx.x * __woof_bdim.x" in msl
    out = cp.zeros((3, 8), dtype=cp.float32)
    kernel = cp.RawKernel(_SHADOWED, "shadowed")
    kernel((6,), (4,), (out, np.int32(8)))
    got = cp.asnumpy(out)
    want = np.array([[(b % 2) * 1000 + 20 + b for b in range(m * 2, m * 2 + 2) for _ in range(4)]
                     for m in range(3)], dtype=np.float32)
    assert got.tobytes() == want.tobytes()


def test_data_mem_is_the_allocation_and_strided_reshape_is_a_view(cp):
    backing = cp.zeros((4, 3 + 77 + 5), dtype=cp.uint32)
    view = backing.view(cp.float32)[:, 3:80].reshape((4, 7, 11))
    assert view.data.mem.ptr == backing.data.mem.ptr
    assert view.data.mem is backing.data.mem
    assert view.data.ptr == backing.data.ptr + 12
    assert view.strides == (85 * 4, 44, 4)
    view[...] = 1.5
    host = cp.asnumpy(backing).view(np.float32)
    assert (host[:, 3:80] == 1.5).all() and (cp.asnumpy(backing)[:, :3] == 0).all()
    assert (cp.asnumpy(backing)[:, 80:] == 0).all()
    one = backing[:1, 3:80].reshape((1, 7, 11))
    assert one.data.mem is backing.data.mem
    assert backing[:, 3:80].reshape(-1).data.mem is not backing.data.mem  # a copy, as NumPy


_VECTOR_F32S = r'''
__device__ float halve(float a) { return a * 0.5f; }
extern "C" __global__ void vector_halve(const float* in, float* out) {
    float4 a = ((const float4*)in)[0];
    float4 r;
    r.x = halve(a.x);
    r.y = a.y * 0.5f;
    r.z = a.z;
    r.z *= 0.5f;
    r.w = 0.0f;
    float2 q = make_float2(halve(a.w), a.w);
    r.w += q.x;
    ((float4*)out)[0] = r;
}
'''


def test_float_vector_components_keep_subnormals_in_an_ftz_false_unit(cp):
    tiny = np.float32(np.finfo(np.float32).tiny)  # halves to a subnormal
    module = cp.RawModule(code=_VECTOR_F32S, options=("--ftz=false",))
    src = cp.asarray(np.full(4, tiny, dtype=np.float32))
    out = cp.zeros(4, dtype=cp.float32)
    module.get_function("vector_halve")((1,), (1,), (src, out))
    want = np.full(4, tiny, dtype=np.float32) * np.float32(0.5)
    assert want[0] != 0
    assert cp.asnumpy(out).tobytes() == want.tobytes()


_POINTER_GLOBAL = r'''
__device__ unsigned int* bound_counts;
extern "C" __global__ void bind_counts(unsigned int* counts) {
    if (blockIdx.x == 0 && threadIdx.x == 0) bound_counts = counts;
}
extern "C" __global__ void count(int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&bound_counts[i % 4], 1u);
}
'''


def test_mutable_pointer_global_set_by_one_kernel_and_read_by_another(cp):
    """`__device__ T* p;` (rrtmg_lw's writer proof): Metal binds no buffer
    of pointers, so the global is an address word behind a pointer cell."""
    module = cp.RawModule(code=_POINTER_GLOBAL)
    counts = cp.zeros(4, dtype=cp.uint32)
    module.get_function("bind_counts")((1,), (1,), (counts,))
    module.get_function("count")((1,), (64,), (np.int32(50),))
    assert cp.asnumpy(counts).tolist() == [13, 13, 12, 12]


_REPOINTED = r'''
extern "C" __global__ void repointed(const float* dnw, float* out, int n) {
    __shared__ float cache[4];
    for (unsigned int at = threadIdx.x; at < 4u; at += blockDim.x) cache[at] = dnw[at] * 2.0f;
    __syncthreads();
    dnw = cache;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = dnw[i % 4] + dnw[0];
}
'''


def test_kernel_pointer_parameter_repointed_at_shared_memory(cp):
    """A layout trial stages coefficients in shared memory and points the
    kernel's const parameter at them: a variant pointer on Metal."""
    src = cp.asarray(np.array([1, 2, 3, 4], dtype=np.float32))
    out = cp.zeros(8, dtype=cp.float32)
    cp.RawKernel(_REPOINTED, "repointed")((1,), (8,), (src, out, np.int32(8)))
    assert cp.asnumpy(out).tolist() == [4, 6, 8, 10, 4, 6, 8, 10]


_THREADGROUP_FIELD = r'''
#define LANES 32
struct Col {
    float *p;
    __device__ __forceinline__ float &operator[](int k) const { return p[k * LANES]; }
};
struct Work { Col a, b; };
__device__ Work make(float *base) { Work w; w.a.p = base; w.b.p = base + 4 * LANES; return w; }
__device__ void step(const Col &a, const Col &b, int n) {
    for (int k = 1; k < n; ++k) b[k] = a[k] + b[k - 1];
}
extern "C" __global__ void threadgroup_field(const float *in, float *out, int n) {
    __shared__ float ws[8 * LANES];
    const Work w = make(ws + threadIdx.x);
    for (int k = 0; k < n; ++k) { w.a[k] = in[k * LANES + threadIdx.x]; w.b[k] = 0.0f; }
    step(w.a, w.b, n);
    out[threadIdx.x] = w.b[n - 1];
}
'''


def test_accessor_field_holding_only_threadgroup_memory(cp):
    host = np.arange(4 * 32, dtype=np.float32)
    out = cp.zeros(32, dtype=cp.float32)
    cp.RawKernel(_THREADGROUP_FIELD, "threadgroup_field")((1,), (32,), (cp.asarray(host), out, np.int32(4)))
    assert cp.asnumpy(out).tobytes() == host.reshape(4, 32)[1:].sum(axis=0).tobytes()


_FREXP_SCALBN = r'''
extern "C" __global__ void frexp_scalbn(const float* in, float* mant, int* expo, float* back, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int e;
    float m = frexpf(in[i], &e);
    mant[i] = m;
    expo[i] = e;
    back[i] = scalbnf(m, e);
}
'''


@pytest.mark.parametrize("options", [(), ("--ftz=false",)], ids=["default", "ftz-false"])
def test_frexpf_and_scalbnf_are_exact_on_normals_and_subnormals(cp, options):
    info = np.finfo(np.float32)
    values = np.array([1.0, -3.75, 0.5, 1e30, -1e-30, info.tiny, info.max,
                       info.smallest_subnormal, -info.smallest_subnormal * 37,
                       info.tiny * np.float32(0.75), 0.0, -0.0, np.inf, -np.inf],
                      dtype=np.float32)
    n = len(values)
    module = cp.RawModule(code=_FREXP_SCALBN, options=options)
    mant = cp.zeros(n, dtype=cp.float32)
    expo = cp.zeros(n, dtype=cp.int32)
    back = cp.zeros(n, dtype=cp.float32)
    module.get_function("frexp_scalbn")((1,), (32,), (cp.asarray(values), mant, expo, back, np.int32(n)))
    want_m, want_e = np.frexp(values)
    assert cp.asnumpy(mant).tobytes() == want_m.astype(np.float32).tobytes()
    finite = np.isfinite(values)
    assert cp.asnumpy(expo)[finite].tolist() == want_e[finite].tolist()
    if options:  # ftz=false keeps the subnormal results scalbnf rebuilds
        assert cp.asnumpy(back).tobytes() == values.tobytes()


def test_elementwise_output_on_a_strided_view_is_read_write(cp):
    zero_below = cp.ElementwiseKernel("float32 t", "float32 x",
                                      "if (x < t) x = 0.0f;", "zero_below_view")
    host = np.arange(-30, 30, dtype=np.float32).reshape(3, 4, 5) / 7
    field = cp.asarray(host)
    zero_below(np.float32(0.5), field[:, 1:3, 1:4])   # interior: not contiguous
    zero_below(np.float32(0.5), field[:, 0, :])        # one ring row
    want = host.copy()
    for view in (want[:, 1:3, 1:4], want[:, 0, :]):
        view[view < np.float32(0.5)] = 0
    assert cp.asnumpy(field).tobytes() == want.tobytes()


@pytest.mark.parametrize("name", ["maximum", "minimum", "fmax", "fmin", "greater",
                                  "greater_equal", "less", "less_equal", "equal",
                                  "not_equal"])
def test_strict_compare_and_minmax_keep_subnormals(cp, monkeypatch, name):
    monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    info = np.finfo(np.float32)
    x = np.array([info.smallest_subnormal, -info.smallest_subnormal, 3e-39, -0.0,
                  0.0, 2.0, np.nan, -np.inf], dtype=np.float32)
    zero = np.float32(0)
    got = cp.asnumpy(getattr(cp, name)(cp.asarray(x), zero))
    assert got.tobytes() == np.asarray(getattr(np, name)(x, zero)).tobytes()


_NAMED_DEVICE_FIELD = r'''
// GFL's lane pointer (woof.core.gfl_lanes): a class template whose one pointer
// field names its space, with a value type that has its own operator* in scope.
struct Word { float v; };
__device__ Word operator*(Word a, Word b) { return Word{a.v * b.v}; }
template<class T> struct LanePtr {
  T* p __attribute__((annotate("woof_space:device")));
  __device__ LanePtr(T* q) : p(q) {}
  template<class I> __device__ T& operator[](I i) const { return *(T*)((char*)p + (long long)i * 8); }
  __device__ T& operator*() const { return *p; }
  __device__ explicit operator char*() const { return (char*)p; }
};
template<class T> __device__ char* raw(LanePtr<T> q) { return (char*)q.p; }
template<class T> __device__ T& deref(T* q) { T& r = *q; return r; }
__device__ void scale(LanePtr<Word> a, int n) {
  for (int i = 1; i < n; i++) a[i] = a[i] * a[0];
  *a = Word{-1.0f};
  ((float*)raw(a))[1] += 0.5f;
  ((float*)(char*)a)[3] += 0.25f;
  deref(a.p + 5).v += 0.125f;
}
extern "C" __global__ void named_device_field(Word* w, int n) { scale(LanePtr<Word>(w), n); }
'''


def test_struct_field_that_names_device_space_returns_device_references(cp):
    """A device-named pointer field: ``*p``, ``*(T*)...`` and ``*q`` on a parameter (unresolved
    operator calls while an operator* is in scope), a returned ``(char*)q.p`` and
    ``operator char*`` stay device."""
    from woof.backend.translate import translate
    msl = translate(_NAMED_DEVICE_FIELD, unit="named_device_field").msl
    assert "device T& operator*()" in msl and "operator device char*()" in msl
    host = np.array([2, 0, 3, 0, 4, 0, 5, 0], dtype=np.float32)
    w = cp.asarray(host)
    cp.RawKernel(_NAMED_DEVICE_FIELD, "named_device_field")((1,), (1,), (w, np.int32(4)))
    want = host.copy()
    want[2], want[4], want[6] = 6, 8, 10
    want[0] = -1
    want[1] += 0.5
    want[3] += 0.25
    want[5] += 0.125
    assert cp.asnumpy(w).tobytes() == want.tobytes()


_TEMPLATE_POINTER_ARRAY = r'''
template <int N>
__device__ float sum_at(float* const* p, int at) {
    float s = 0.0f;
    for (int c = 0; c < N; ++c) s += p[c][at];
    return s;
}
template <int N>
__device__ void gather(float* a, float* b, float* out, int at) {
    float* x[N];
    x[0] = a;
    x[1] = b;
    for (int c = 0; c < N; ++c) x[c][at] = x[c][at] * 2.0f;
    out[at] = sum_at<N>(x, at);
}
extern "C" __global__ void template_pointer_array(float* a, float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) gather<2>(a, b, out, i);
}
'''


def test_template_sized_local_pointer_array(cp):
    a = np.arange(32, dtype=np.float32)
    b = np.arange(32, dtype=np.float32) * 3.0
    da, db, out = cp.asarray(a), cp.asarray(b), cp.zeros(32, dtype=cp.float32)
    cp.RawKernel(_TEMPLATE_POINTER_ARRAY, "template_pointer_array")((1,), (32,), (da, db, out, np.int32(32)))
    assert cp.asnumpy(out).tobytes() == (2 * a + 2 * b).tobytes()
    assert cp.asnumpy(da).tobytes() == (2 * a).tobytes()


_POINTER_ARRAY_FIELD = r'''
struct Tab { int n; const float* part[2]; float scale; };
extern "C" __global__ void pointer_array_field(const Tab* tp, float* out) {
    const Tab t = *tp;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < t.n) out[i] = t.scale * (t.part[0][i] + t.part[1][i]);
}
'''


def test_struct_field_array_of_pointers(cp):
    import ctypes

    class Tab(ctypes.Structure):
        _fields_ = [("n", ctypes.c_int), ("part", ctypes.c_void_p * 2), ("scale", ctypes.c_float)]
    a = np.arange(32, dtype=np.float32)
    b = np.arange(32, dtype=np.float32) * 3.0
    da, db, out = cp.asarray(a), cp.asarray(b), cp.zeros(32, dtype=cp.float32)
    t = Tab(32, (ctypes.c_void_p * 2)(da.data.ptr, db.data.ptr), 0.5)
    dt = cp.asarray(np.frombuffer(bytes(t), dtype=np.uint8))
    cp.RawKernel(_POINTER_ARRAY_FIELD, "pointer_array_field")((1,), (32,), (dt, out))
    assert cp.asnumpy(out).tobytes() == (np.float32(0.5) * (a + b)).tobytes()


_POINTER_ARRAY_FIELD_GROUP = r'''
struct Tab2 { int n; const float *part[2], scale; };
struct Tail { int n; const float* tail[]; };
extern "C" __global__ void pointer_array_field_group(const Tab2* tp, const Tail* tl, float* out) {
    const Tab2 t = *tp;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < t.n) out[i] = t.scale * (t.part[0][i] + t.part[1][i]) + (float)tl->n;
}
'''


def test_struct_field_array_of_pointers_sharing_a_declaration(cp):
    """``const float *part[2], scale;``: the space qualifies part alone, not the shared decl-specifier
    (which would qualify ``scale`` too); a flexible array of pointers (``tail[]``) is qualified as well."""
    import ctypes

    class Tab2(ctypes.Structure):
        _fields_ = [("n", ctypes.c_int), ("part", ctypes.c_void_p * 2), ("scale", ctypes.c_float)]
    a = np.arange(32, dtype=np.float32)
    b = np.arange(32, dtype=np.float32) * 3.0
    da, db, out = cp.asarray(a), cp.asarray(b), cp.zeros(32, dtype=cp.float32)
    t = Tab2(32, (ctypes.c_void_p * 2)(da.data.ptr, db.data.ptr), 0.5)
    dt = cp.asarray(np.frombuffer(bytes(t), dtype=np.uint8))
    tail = cp.asarray(np.array([7, 0, 0, 0], dtype=np.int32))
    cp.RawKernel(_POINTER_ARRAY_FIELD_GROUP, "pointer_array_field_group")((1,), (32,), (dt, tail, out))
    assert cp.asnumpy(out).tobytes() == (np.float32(0.5) * (a + b) + np.float32(7)).tobytes()


_FAST_TRIG_RINT = r'''
extern "C" __global__ void fast_trig_rint(const float* x, const double* r, float* s, float* c, float* t,
                                         long long* li, long long* lf, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float sv, cv;
    __sincosf(x[i], &sv, &cv);
    s[i] = sv - __sinf(x[i]);
    c[i] = cv;
    t[i] = __tanf(x[i]) - __sinf(x[i]) / __cosf(x[i]);
    li[i] = llrint(r[i]);
    lf[i] = llrintf((float)r[i]);
}
'''


def test_fast_trig_and_llrint(cp):
    x = np.linspace(-1.5, 1.5, 64, dtype=np.float32)
    r = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.49, -3.51] * 8, dtype=np.float64)
    s, c, t = (cp.zeros(64, dtype=cp.float32) for _ in range(3))
    li, lf = cp.zeros(64, dtype=cp.int64), cp.zeros(64, dtype=cp.int64)
    cp.RawKernel(_FAST_TRIG_RINT, "fast_trig_rint")((1,), (64,), (cp.asarray(x), cp.asarray(r), s, c, t, li, lf,
                                                                  np.int32(64)))
    assert np.all(cp.asnumpy(s) == 0.0)          # __sincosf's sine is __sinf's
    # fast approximations: MSL bounds fast::sin/cos to 2^-13 absolute on [-pi, pi] (CUDA's are tighter), and
    # fast::tan is its own approximation, so the tan difference is scaled by tan's derivative 1 + tan^2
    np.testing.assert_allclose(cp.asnumpy(c), np.cos(x.astype(np.float64)), rtol=0, atol=2.0 ** -13)
    assert np.all(np.abs(cp.asnumpy(t)) <= 2.0 ** -13 * (1.0 + np.tan(x.astype(np.float64)) ** 2))
    # round half to even, as CUDA's default rounding mode
    assert cp.asnumpy(li).tolist() == np.rint(r).astype(np.int64).tolist()
    assert cp.asnumpy(lf).tolist() == np.rint(r.astype(np.float32)).astype(np.int64).tolist()
