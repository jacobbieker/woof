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
* A template kernel named by a RawModule name expression (woof.ad's
  ``ad::ad_deterministic_scatter_kernel<float>``) was never instantiated:
  the facade dropped ``name_expressions``, so ``get_function`` found no
  kernel.  Each expression is now an MSL explicit instantiation under a
  host name, and ``get_function`` takes the expression.
* woof.ad's reverse tape lives in a kernel's own storage, and the structs
  pointing at it were typed ``device``: a field set only through a
  constructor (``RevVar``'s ``tape``), a pointer argument of a dependent
  member call (``tape->find_store(p, &i)``), pointer arithmetic a template
  with an ``operator+`` in scope leaves unresolved (``base + i``), and a
  ``T* const*`` field initialised from a local array of pointers
  (``RevSweepGuard{&tape, grad_inputs}``).  A struct only ever declared as
  a local (never a kernel parameter's pointee, a global, a by-value field
  or a cast target) is now pointed at in thread memory, and such a field is
  a thread pointer, not an address table.
* An address kept as an integer in a template's struct (woof.ad's tape seeds
  through ``*reinterpret_cast<const T*>(nd.leaf.global_idx)``) was cast to a
  ``thread`` pointer: the dependent member access had no type, so the cast
  took the local ``nd``'s space.  The field it names is an integer: the
  cast is a device address.
* In an ``--ftz=false`` unit a trait specialised for ``float`` is spelled
  for ``f32s``, but a float literal is MSL's ``float``: ``Dual<f32s>(0.0f)``
  found no constructor (the GFS v17 AD twins under GPUWM_WRF_EXACT=1).  A
  ``float`` twin of such a trait reads the ``f32s`` one.  ``llrintf`` and
  ``__float2ll_rn``/``_rz`` had no ``f32s`` overloads.
* A float argument promoted to a ``double`` parameter beside an overload
  taking a struct (the GFS v17 AD twins' ``glibc_exp(x.v)`` beside
  ``glibc_exp(const Dual&)``) is a standard conversion in CUDA but a
  user-defined one to MSL's ``f64``: the call was ambiguous.  The argument
  is now converted explicitly.
* The regional AD units (woof/ad/regional/families) did not compile on
  Metal.  A compound assignment whose left side has a template-dependent
  type (``r.v += b`` with ``r`` a template parameter) was cast to clang's
  ``<dependent type>`` spelling; a forwarding reference ``T&&`` had no
  address space; a braced aggregate built in a call
  (``ColScalarPtr<T>{&val}``) was not evidence for its field's space, and a
  field seen only holding thread memory was not seeded as such; a field
  initialised from a template-typed name was evidenced as thread memory
  before instantiation; a dependent ``out[k] = col[k]`` found no
  ``operator=`` for a device right side; ``(T*)nullptr`` barred ``T`` from
  thread memory; and a struct held by value in a header struct the unit
  never declares lost its thread placement.
* A reference-to-array-of-pointers parameter (RRFS TEMPO's fast-numerics
  ``tempo_fsed``, ``float* const (&xs)[NF]``) was spelled
  ``thread float* const (&xs)[NF]`` while its calls pass local arrays of
  device pointers: no call matched.  The pointers now take the space of
  the arrays the calls pass, the reference stays thread.
* In an ``--ftz=false`` unit a call to a namespace's function is written
  ``::N::f(...)``.  In the else arm of a conditional written without spaces
  (the Noah-MP runoff split's ``split_mmf(s)?9:split_topo(s)?3:0``) that
  made ``?9:::N::f``, which lexes as ``9 :: :N``, and the unit did not
  compile.  A space now follows a lone colon.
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


def test_an_array_of_pointers_declared_with_plain_arrays_after_it(cp):
    """Upstream 1.2.13's ocean column (pwp.cu): the pointers' space qualified the plain arrays too, and Metal refused it."""
    module = cp.RawModule(code="""
extern "C" __global__ void k(float* a, float* b, float* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= 4) return;
    float *low[2]={a,b},was[2][3],gain[2][3];
    for (int f = 0; f < 2; f++) for (int m = 0; m < 3; m++) { was[f][m] = low[f][i]; gain[f][m] = was[f][m] * m; }
    out[i] = gain[0][2] + gain[1][1];
}""")
    a, b, out = cp.arange(4, dtype=cp.float32), cp.full(4, 10.0, dtype=cp.float32), cp.zeros(4, dtype=cp.float32)
    module.get_function("k")((1, 1, 1), (4, 1, 1), (a, b, out))
    np.testing.assert_array_equal(cp.asnumpy(out), 2.0 * np.arange(4) + 10.0)


_WRITES_THROUGH_A_STRUCT = r'''
struct Inner { float* out; };
struct Work { const float* in; Inner deep; };
extern "C" __global__ void by_address(const Work* w, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = w->in[i];
    for (int k = 0; k < 20000; ++k) v = v * 0.999f + 0.001f;      // long enough for the next operation to overtake it
    w->deep.out[i] = v + 5.0f;
}
extern "C" __global__ void plain(const float* a, float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = a[i];
}
'''


def test_a_kernel_that_writes_through_a_struct_of_addresses_is_finished_before_what_reads_it(cp):
    """GFS v17's radiation: the next array operation read the kernel's outputs before the kernel had written them."""
    import ctypes

    class Work(ctypes.Structure):
        _fields_ = [("in", ctypes.c_void_p), ("out", ctypes.c_void_p)]
    module = cp.RawModule(code=_WRITES_THROUGH_A_STRUCT)
    launched = {name: module.get_function(name) for name in ("by_address", "plain")}
    assert [module._module.unit.kernels[name].indirect for name in launched] == [True, False]
    n = 1 << 18
    a = cp.ones(n, dtype=cp.float32)
    for _ in range(4):
        out = cp.zeros(n, dtype=cp.float32)
        w = cp.asarray(np.frombuffer(bytes(Work(a.data.ptr, out.data.ptr)), dtype=np.uint8).copy())
        launched["by_address"](((n + 63) // 64,), (64,), (w, np.int32(n)))
        np.testing.assert_array_equal(cp.asnumpy((out >= 5.0).astype(cp.int32)), np.ones(n, np.int32))


@pytest.mark.parametrize("name", ["joined_planes", "scalar_pack"])
def test_the_joined_units_name_their_addresses(cp, name):
    """Every kernel of these units that is given addresses is one whose addresses are read from its arguments."""
    from woof.backend.metal.loader import FLAT_ADDRESS_TABLES, translate_unit
    if name == "scalar_pack":
        from woof.core.scalar_pack import unit_source
        from woof.core.dycore_fast import FAST_UNIT_OPTIONS
        source, options = unit_source(), (*FAST_UNIT_OPTIONS, "-DPACK_N=2")
    else:
        from woof.core.kernels import module_source
        source, options = module_source(name), ()
    found = {k for k, sig in translate_unit(name, source, options=options).kernels.items() if sig.indirect}
    assert len(found) >= 4 and found <= FLAT_ADDRESS_TABLES


def test_what_reads_a_joined_kernels_arrays_next_sees_them(cp):
    from woof.core import joined_planes
    if not joined_planes.allowed():
        pytest.skip("the joined kernels are off in this mode")
    n = 1 << 18
    for turn in range(3):
        a, b = (cp.full((4, n // 4), k + turn, cp.float32) for k in (1.0, 5.0))
        x, y = cp.zeros_like(a), cp.zeros_like(b)
        assert joined_planes.copy([x, y], [a, b])
        assert joined_planes.accumulate([x, y], [a, b], 2.0)
        total = x + y
        np.testing.assert_array_equal(cp.asnumpy(total), np.full((4, n // 4), 3.0 * (6.0 + 2 * turn), np.float32))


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
extern "C" __global__ void pointer_array_field_group(const Tab2* tp, float* out) {
    const Tab2 t = *tp;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < t.n) out[i] = t.scale * (t.part[0][i] + t.part[1][i]);
}
'''


def test_a_field_array_of_pointers_does_not_take_the_space_of_its_bound(cp):
    """`woof sensitivity` on Metal: the tape's `const T* store_ptrs[STORE_MAX]` became `constant`, the space of STORE_MAX."""
    module = cp.RawModule(code="""
template <typename T> struct Tape {
    static constexpr int MOST = 4;
    const T* kept[MOST];
    int n;
    __device__ bool holds(const T* p) const { for (int m = 0; m < n; m++) if (kept[m] == p) return true; return false; }
    __device__ void keep(const T* p) { kept[n++] = p; }
};
extern "C" __global__ void k(float* a, const float* given, float* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= 4) return;
    Tape<float> tape; tape.n = 0;
    tape.keep(a + i);
    out[i] = (tape.holds(a + i) ? 1.0f : 2.0f) + (tape.holds(given + i) ? 10.0f : 20.0f) + (tape.holds(a + i + 1) ? 100.0f : 200.0f);
}""")
    a, given, out = cp.arange(5, dtype=cp.float32), cp.arange(5, dtype=cp.float32) + 1, cp.zeros(4, dtype=cp.float32)
    module.get_function("k")((1, 1, 1), (4, 1, 1), (a, given, out))
    np.testing.assert_array_equal(cp.asnumpy(out), np.full(4, 221.0, np.float32))


def test_struct_field_array_of_pointers_sharing_a_declaration(cp):
    """``const float *part[2], scale;``: the space qualifies part alone, not the shared decl-specifier
    (which would qualify ``scale`` too).  (A flexible array member, ``T* f[]``, is qualified the same way, but
    MSL has no flexible array members, so no such unit compiles on Metal.)"""
    import ctypes

    class Tab2(ctypes.Structure):
        _fields_ = [("n", ctypes.c_int), ("part", ctypes.c_void_p * 2), ("scale", ctypes.c_float)]
    a = np.arange(32, dtype=np.float32)
    b = np.arange(32, dtype=np.float32) * 3.0
    da, db, out = cp.asarray(a), cp.asarray(b), cp.zeros(32, dtype=cp.float32)
    t = Tab2(32, (ctypes.c_void_p * 2)(da.data.ptr, db.data.ptr), 0.5)
    dt = cp.asarray(np.frombuffer(bytes(t), dtype=np.uint8))
    cp.RawKernel(_POINTER_ARRAY_FIELD_GROUP, "pointer_array_field_group")((1,), (32,), (dt, out))
    assert cp.asnumpy(out).tobytes() == (np.float32(0.5) * (a + b)).tobytes()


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


_HALF_TURN_LGAMMA = r'''
extern "C" __global__ void half_turn_lgamma(const float* x, float* s, float* c, float* g, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    s[i] = sinpif(x[i]);
    c[i] = cospif(x[i]);
    g[i] = lgammaf(x[i]);
}
'''


def test_half_turns_and_lgammaf(cp):
    """THE BREAKAGE THIS PREVENTS (1.2.12): the hex suites' binary32 sine calls sinpif and cospif and the hail diagnostics
    lgammaf, which the translator did not know: no such suite could start on Metal.

    The sine's argument is held to 1,000 radians, 319 half turns; the hail shapes are alpha + 1 from just above 0."""
    from math import lgamma
    turns = np.linspace(-320.0, 320.0, 4001).astype(np.float32)
    shapes = np.concatenate([np.geomspace(1e-6, 8.0, 3000), np.geomspace(8.0, 1e4, 985), np.linspace(-3.9, -0.1, 16)])
    shapes = shapes.astype(np.float32)
    for x, trig in ((turns, True), (shapes, False)):
        s, c, g = (cp.zeros(x.size, dtype=cp.float32) for _ in range(3))
        cp.RawKernel(_HALF_TURN_LGAMMA, "half_turn_lgamma")((x.size,), (1,), (cp.asarray(x), s, c, g, np.int32(x.size)))
        exact = x.astype(np.float64)
        if trig:
            np.testing.assert_allclose(cp.asnumpy(s), np.sin(np.pi * np.fmod(exact, 2.0)), rtol=0, atol=2.4e-7)
            np.testing.assert_allclose(cp.asnumpy(c), np.cos(np.pi * np.fmod(exact, 2.0)), rtol=0, atol=2.4e-7)
        else:
            np.testing.assert_allclose(cp.asnumpy(g), [lgamma(v) for v in exact], rtol=4e-7, atol=6e-6)


def test_a_unit_in_its_binary32_form_translates():
    """THE BREAKAGE THIS PREVENTS (1.2.12): the text every binary32 unit opens with adds to a binary64 word through a 64-bit
    compare-and-swap, which Apple GPUs do not have: no such unit compiled on Metal."""
    from woof import fp32_source
    from woof.backend import translate
    text = fp32_source.rewrite('extern "C" __global__ void twice(double* a) { a[0] = a[0] * 2.0; }\n')
    assert "atomicAdd(gpuwm_w64*" in text
    left = translate.preprocess(text)
    assert "atomicCAS" not in left and "gpuwm_trig_reduce" in left and "narrow(bits)" in left


@pytest.mark.parametrize("call", ["atomicAdd(a, 1.0)", "atomicCAS((unsigned long long*)a, 0ULL, 1ULL)",
                                  "atomicAdd((unsigned long long*)a, 1ULL)", "atomicAdd(w, 1.0f)"])
def test_a_64_bit_atomic_is_refused_by_name(call):
    """THE BREAKAGE THIS PREVENTS (1.2.12): the translator let a 64-bit atomic through, so the translation gate passed a unit
    that Apple's compiler refuses: Apple GPUs lack the operation."""
    from woof import fp32_source
    from woof.backend import translate
    source = 'extern "C" __global__ void k(double* a, int* n) { %s; atomicAdd(n, 1); }\n'
    if "w," in call:
        source = fp32_source.PRELUDE + source.replace("double* a", "gpuwm_w64* w")
    with pytest.raises(translate.TranslationError, match="atomic"):
        translate.translate(source % call)
    translate.translate(source % "n[1] = 0")


@pytest.mark.parametrize("name", ["atomicMin", "atomicMax", "atomicOr", "atomicAnd", "atomicXor"])
def test_the_64_bit_atomics_metal_has_are_kept(name):
    """RUC's checks gather their failures in 64-bit words; refusing every 64-bit atomic stopped RUC on Metal."""
    from woof.backend import translate
    translate.translate('extern "C" __global__ void k(unsigned long long* a) { %s(a, 1ULL); }\n' % name)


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


_TEMPLATE_KERNEL = r'''
namespace ns {
template <typename T, int K>
__global__ void scaled_copy(const T* x, T* const* outs, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) outs[0][i] = x[i] * (T)K;
}
}
'''


def test_template_kernel_named_by_expression(cp):
    names = ("ns::scaled_copy<float, 2>", "ns::scaled_copy<int, 3>")
    module = cp.RawModule(code=_TEMPLATE_KERNEL, options=("-std=c++17",), name_expressions=names)
    for name, dtype, k in ((names[0], np.float32, 2), (names[1], np.int32, 3)):
        x = cp.asarray(np.arange(40, dtype=dtype))
        out = cp.zeros(40, dtype=dtype)
        table = cp.asarray(np.array([out.data.ptr], dtype=np.uint64))
        module.get_function(name)((1,), (64,), (x, table, np.int32(40)))
        assert cp.asnumpy(out).tolist() == (np.arange(40, dtype=dtype) * k).tolist()


def test_template_kernel_with_a_dependent_scalar_is_refused():
    from woof.backend.translate import TranslationError, translate
    source = ('template <typename T> __global__ void fill(T* x, T v, int n) '
              '{ int i = threadIdx.x; if (i < n) x[i] = v; }')
    with pytest.raises(TranslationError, match="depends on a template parameter"):
        translate(source, unit="dependent_scalar", name_expressions=("fill<float>",))
    with pytest.raises(TranslationError, match="names no kernel"):
        translate(source, unit="unnamed", name_expressions=("other<float>",))
    plain = "namespace ns { __global__ void plain(float* x) { x[threadIdx.x] = 1.0f; } }"
    assert translate(plain, unit="plain", name_expressions=("ns::plain",)).aliases == {"ns::plain": "plain"}


def test_template_kernel_instances_are_distinct_and_defaults_apply():
    """``k<float>`` and ``k<float*>`` are two instances (host names that a
    plain ``\\W+`` spelling would make equal), ``k< float >`` is ``k<float>``
    again, a defaulted parameter may be left out unless the kernel's
    parameters use it, and a parameter pack is refused by name."""
    from woof.backend.translate import TranslationError, translate
    source = ('template <typename T, int B = 64> __global__ void put(T* x, int n) '
              '{ int i = threadIdx.x; if (i < n && i < B) x[i] = T(); }')
    unit = translate(source, unit="instances", name_expressions=("put<float>", "put<float*>", "put< float >"))
    a, b, c = (unit.aliases[e] for e in ("put<float>", "put<float*>", "put< float >"))
    assert a != b and a == c and a in unit.kernels and b in unit.kernels
    assert unit.msl.count(f'[[host_name("{a}")]]') == 1 and unit.msl.count(f'[[host_name("{b}")]]') == 1
    used = 'template <typename T, int B = 4> __global__ void put(T (*x)[B]) { x[0][threadIdx.x] = T(); }'
    with pytest.raises(TranslationError, match="defaulted template parameter|depends on a template"):
        translate(used, unit="default_used", name_expressions=("put<float>",))
    pack = 'template <typename... Ts> __global__ void none(int* x) { x[threadIdx.x] = sizeof...(Ts); }'
    with pytest.raises(TranslationError, match="parameter pack"):
        translate(pack, unit="pack", name_expressions=("none<float>",))


def test_namespace_call_with_a_double_found_by_adl_is_left_alone():
    """``(f)(...)`` (no argument-dependent lookup) is written only for a call
    inside the callee's namespace; a call from outside it that found
    ``ns::f`` through its struct argument keeps the plain spelling."""
    from woof.backend.translate import translate
    source = r'''
__device__ double f(double v) { return v; }
namespace ns {
struct S { double w; };
__device__ double f(double v) { return ::f(v) + 1.0; }
__device__ double f(S s, double v) { return s.w * v; }
__device__ double inner(double v) { return f(v); }
}
__global__ void k(double* x) { ns::S s{2.0}; x[threadIdx.x] = f(s, x[threadIdx.x]) + ns::inner(1.0); }
'''
    msl = translate(source, unit="adl").msl
    assert "(f)(v)" in msl and "f(s, " in msl and "(f)(s" not in msl


_LOCAL_TAPE = r'''
template <typename T> struct Tape;
template <typename T> struct Var {
    T v;
    unsigned id;
    Tape<T>* tape;
    __device__ Var(T x, unsigned i, Tape<T>* t) : v(x), id(i), tape(t) {}
};
template <typename T> struct Tape {
    T vals[8];
    unsigned n;
    __device__ Var<T> make(T x) { vals[n] = x; return Var<T>(x, n++, this); }
    __device__ bool find(T x, unsigned* at) const {
        for (unsigned i = 0; i < n; ++i) if (vals[i] == x) { *at = i; return true; }
        return false;
    }
};
template <typename T> struct Guard {
    Tape<T>* tape;
    T* const* outs;
    unsigned at;
    __device__ ~Guard() { for (unsigned i = 0; i < tape->n; ++i) outs[0][at * 4 + i] = tape->vals[i]; }
};
template <typename T> __device__ Var<T> operator+(const Var<T>& a, const Var<T>& b) {
    return a.tape->make(a.v + b.v);
}
template <typename T> __device__ void put(T* p, T v) { *p = v; }
template <typename T> __device__ void fill(T* base, unsigned i, T v) { put(base + i, v); put(base - i + 3, v); }
template <typename T> __device__ T twice_total(const Var<T>& a) {
    Var<T> b = a.tape->make(a.v * 2);
    unsigned at = 0;
    b.tape->find(b.v, &at);
    return b.tape->vals[0] + b.tape->vals[at];
}
extern "C" __global__ void local_tape(const float* x, float* out, float* rows) {
    Tape<float> tape;
    tape.n = 0;
    float* outs[1] = {rows};
    Guard<float> g{&tape, outs, threadIdx.x};
    Var<float> a = tape.make(x[threadIdx.x]);
    float loc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    fill(loc, 1u, x[threadIdx.x]);
    out[threadIdx.x] = twice_total(a) + loc[1] + loc[2];
}
'''


def test_structs_pointing_at_a_kernel_local_tape(cp):
    x = np.arange(1, 33, dtype=np.float32)
    out, rows = cp.zeros(32, dtype=cp.float32), cp.zeros(128, dtype=cp.float32)
    cp.RawKernel(_LOCAL_TAPE, "local_tape")((1,), (32,), (cp.asarray(x), out, rows))
    assert cp.asnumpy(out).tolist() == (x + np.float32(2) * x + x + x).tolist()
    want = np.zeros((32, 4), dtype=np.float32)
    want[:, 0], want[:, 1] = x, np.float32(2) * x
    assert cp.asnumpy(rows).tolist() == want.ravel().tolist()


def test_local_tape_spaces_in_the_translation():
    from woof.backend.translate import translate
    msl = translate(_LOCAL_TAPE, unit="local_tape").msl.split("// ---- translated unit:", 1)[1]
    assert "thread Tape<T>* tape;" in msl                     # set only by Var's constructor
    assert "bool find(T x, thread unsigned* at)" in msl         # a dependent member call's argument
    assert "void put(thread T* p, T v)" in msl                  # base + i, base - i + 3
    assert "device T* const thread* outs;" in msl               # Guard{&tape, outs}: a local array
    assert "__woof_addr_table" not in msl


_ADDRESS_IN_TEMPLATE = r'''
#include <stdint.h>
template <typename T> struct Node {
    unsigned p1;
    union {
        struct { T w0; T w1; } op;
        struct { uint64_t global_idx; } leaf;
    };
};
template <typename T> struct Book {
    Node<T> nodes[4];
    __device__ T read(unsigned i) const {
        const Node<T> nd = nodes[i];
        return *reinterpret_cast<const T*>(nd.leaf.global_idx);
    }
    __device__ void put(unsigned i, const T* p) { nodes[i].leaf.global_idx = reinterpret_cast<uint64_t>(p); }
};
extern "C" __global__ void address_in_template(const float* x, float* out) {
    Book<float> b;
    b.put(0, x + threadIdx.x);
    out[threadIdx.x] = b.read(0);
}
'''


def test_integer_address_in_a_template_struct_is_a_device_pointer(cp):
    x = np.arange(1, 33, dtype=np.float32)
    out = cp.zeros(32, dtype=cp.float32)
    cp.RawKernel(_ADDRESS_IN_TEMPLATE, "address_in_template")((1,), (32,), (cp.asarray(x), out))
    assert cp.asnumpy(out).tolist() == x.tolist()


_FLOAT_TRAIT = r'''
template <bool B, typename T = void> struct enable_if {};
template <typename T> struct enable_if<true, T> { typedef T type; };
template <typename T> struct is_arith { static constexpr bool value = false; };
template <> struct is_arith<float> { static constexpr bool value = true; };
template <> struct is_arith<int> { static constexpr bool value = true; };
template <typename T> struct Dual {
    T v, d;
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ Dual(U val) : v(static_cast<T>(val)), d(T(0)) {}
};
extern "C" __global__ void float_trait(const float* x, float* out, long long* r) {
    Dual<float> a(0.5f);
    Dual<float> b = Dual<float>(2);
    out[threadIdx.x] = a.v + b.v + x[threadIdx.x];
    r[threadIdx.x] = llrintf(x[threadIdx.x]) + __float2ll_rn(x[threadIdx.x]) * 10 + __float2ll_rz(x[threadIdx.x]) * 100;
}
'''


def test_float_trait_and_integer_conversions_in_an_ftz_false_unit(cp):
    x = np.array([0.5, 1.5, 2.5, -1.7] * 8, dtype=np.float32)
    out, r = cp.zeros(32, dtype=cp.float32), cp.zeros(32, dtype=cp.int64)
    module = cp.RawModule(code=_FLOAT_TRAIT, options=("--ftz=false",))
    module.get_function("float_trait")((1,), (32,), (cp.asarray(x), out, r))
    assert cp.asnumpy(out).tolist() == (np.float32(2.5) + x).tolist()
    want = np.rint(x).astype(np.int64) * 11 + np.trunc(x).astype(np.int64) * 100
    assert cp.asnumpy(r).tolist() == want.tolist()


_PROMOTED_ARGUMENT = r'''
struct D { float v, d; template <typename U> __device__ D(U x) : v((float)x), d(0.0f) {} };
__device__ double gexp(double x) { return x * 2.0; }
namespace nsx {
__device__ double gexp(double x) { return ::gexp(x); }
__device__ D gexp(const D& x) { float v = gexp(x.v); return D(v); }
}
extern "C" __global__ void promoted_argument(const float* x, float* out) {
    out[threadIdx.x] = nsx::gexp(D(x[threadIdx.x])).v + (float)nsx::gexp(x[threadIdx.x] + 1.0f);
}
'''


def test_float_promoted_to_double_beside_a_struct_overload(cp):
    x = np.arange(32, dtype=np.float32)
    out = cp.zeros(32, dtype=cp.float32)
    cp.RawKernel(_PROMOTED_ARGUMENT, "promoted_argument")((1,), (32,), (cp.asarray(x), out))
    assert cp.asnumpy(out).tolist() == (np.float32(4) * x + np.float32(2)).tolist()


_REGIONAL_AD = r"""
template <typename T> struct D { T v, d; __device__ D() : v(0), d(0) {} __device__ D(T a, T b) : v(a), d(b) {} };
template <typename T> struct ORef { T* v; T* d; __device__ D<T> operator=(const D<T>& x) const { *v = x.v; *d = x.d; return x; } };
template <typename T> struct OPtr { T* v; T* d; __device__ ORef<T> operator[](int i) const { return ORef<T>{v + i, d + i}; } };
struct Col { D<double>* p; __device__ D<double>& operator[](int k) const { return p[k]; } };
template <typename P> __device__ void put(P out, Col c, D<double> t) { out[0] = c[1]; out[1] = t; }
template <typename R> __device__ void acc(R& r, double b) { r.v += b; }
template <typename T> __device__ void bump(T&& x) { x = x + 1.0; }
template <typename A> struct SP { A* cell; __device__ A& operator[](int) const { return *cell; } };
template <typename T> struct Cell {
    T val; T* out;
    __device__ Cell(T* o) : val(0), out(o) {}
    __device__ SP<T> ptr() { return SP<T>{&val}; }
    __device__ ~Cell() { *out = val; }
};
template <typename P> __device__ void twice(P p) { p[0] = p[0] + 2.0; }
template <typename T> struct Row { T* p; __device__ T& operator[](int k) const { return p[k]; } };
template <typename T> __device__ T row_sum(const T* x) { T a[2] = {x[0], x[1]}; Row<T> r = Row<T>{a}; return r[0] + r[1]; }
struct Tape { double sum; };
struct Var { Tape* t; double v; __device__ void push() const { t->sum += v; } };
struct Unused { Var held; };
extern "C" __global__ void regional_ad(double* v, double* d, D<double>* ws, double* x) {
    OPtr<double> o{v, d};
    put(o, Col{ws}, D<double>(5.0, 6.0));
    D<double> r(1.0, 0.0);
    acc(r, 2.0);
    double local = r.v;
    bump(local);
    bump(x[0]);
    { Cell<double> c(x + 1); twice(c.ptr()); }
    Tape tape{0.0};
    Tape* none = (Tape*)nullptr;
    Var a{&tape, local};
    a.push();
    x[2] = tape.sum + (none == nullptr ? 10.0 : 0.0) + row_sum(&ws[1].v);
}
"""


def test_regional_ad_constructs(cp):
    """The constructs that kept woof.ad's regional units (pbl_sfclay_noah,
    rrtmgp_rad) from compiling on Metal, in one unit that also runs."""
    v, d, x = cp.zeros(2, dtype=cp.float64), cp.zeros(2, dtype=cp.float64), cp.zeros(3, dtype=cp.float64)
    ws = cp.asarray(np.array([0.0, 0.0, 3.0, 4.0]))
    cp.RawKernel(_REGIONAL_AD, "regional_ad")((1,), (1,), (v, d, ws, x))
    assert cp.asnumpy(v).tolist() == [3.0, 5.0] and cp.asnumpy(d).tolist() == [4.0, 6.0]
    assert cp.asnumpy(x).tolist() == [1.0, 2.0, 21.0]


def test_regional_ad_spaces_in_the_translation():
    from woof.backend.translate import translate
    msl = translate(_REGIONAL_AD, unit="regional_ad").msl.split("// ---- translated unit:", 1)[1]
    assert "<dependent type>" not in msl
    assert "thread T&& x" in msl                                # a forwarding reference
    assert "thread A* cell;" in msl                             # SP<T>{&val}: a braced aggregate in a call
    assert "thread Tape* t;" in msl                             # not barred by (Tape*)nullptr nor by Unused


_REF_POINTER_ARRAY = r'''
template <int N>
__device__ void axpy_all(float* const (&xs)[N], const float* const (&vs)[N], const float (&lims)[N], int at) {
    for (int j = 0; j < N; ++j) xs[j][at] = fminf(xs[j][at] + vs[j][at], lims[j]);
}
extern "C" __global__ void ref_pointer_array(float* a, float* b, const float* va, const float* vb, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float* const xs[2] = {a, b};
    const float* const vs[2] = {va, vb};
    const float ls[2] = {40.0f, 1000.0f};
    axpy_all<2>(xs, vs, ls, i);
    float* const one[1] = {b};
    const float* const vone[1] = {va};
    const float lone[1] = {1.0e9f};
    axpy_all<1>(one, vone, lone, i);
}
'''


def test_reference_to_array_of_pointers_parameter(cp):
    """``float* const (&xs)[N]`` given local arrays of device pointers (the RRFS TEMPO fast-sedimentation
    helper, tempo_fsed): the parameter's pointer elements are device pointers, the reference is thread."""
    a = np.arange(32, dtype=np.float32)
    b = np.arange(32, dtype=np.float32) * 3.0
    va = np.full(32, 2.0, dtype=np.float32)
    vb = np.arange(32, dtype=np.float32) * 0.5
    da, db, dva, dvb = (cp.asarray(x) for x in (a, b, va, vb))
    cp.RawKernel(_REF_POINTER_ARRAY, "ref_pointer_array")((1,), (32,), (da, db, dva, dvb, np.int32(32)))
    assert cp.asnumpy(da).tobytes() == np.minimum(a + va, np.float32(40.0)).tobytes()
    assert cp.asnumpy(db).tobytes() == (np.minimum(b + vb, np.float32(1000.0)) + va).tobytes()


_PBL_THOMAS = r'''
#define KPBL 4
__device__ __noinline__ void thomas_fwd_f32(const int K, const float* a, const float* b, const float* c,
                                            const float* r, float* y) {
    float cp_t[KPBL], dp_t[KPBL];
    cp_t[0] = c[0] / b[0];
    dp_t[0] = r[0] / b[0];
    for (int k = 1; k < K; ++k) {
        float inv = 1.0f / (b[k] - a[k] * cp_t[k - 1]);
        cp_t[k] = c[k] * inv;
        dp_t[k] = (r[k] - a[k] * dp_t[k - 1]) * inv;
    }
    y[K - 1] = dp_t[K - 1];
    for (int k = K - 2; k >= 0; --k) y[k] = dp_t[k] - cp_t[k] * y[k + 1];
}
extern "C" __global__ void pbl_sfclay_fwd_f32(const float* r, float* y) {
    const float a[KPBL] = {0.0f, -0.5f, -0.5f, -0.5f}, b[KPBL] = {2.0f, 2.0f, 2.0f, 2.0f};
    const float c[KPBL] = {-0.5f, -0.5f, -0.5f, 0.0f};
    float rr[KPBL], yy[KPBL];
    for (int k = 0; k < KPBL; ++k) rr[k] = r[k];
    thomas_fwd_f32(KPBL, a, b, c, rr, yy);
    for (int k = 0; k < KPBL; ++k) y[k] = yy[k];
}
'''


def test_rda_pbl_thomas_helper_is_inlined():
    """WOOF-RDA's 4D-Var PBL keeps ``thomas_fwd_f32`` ``__noinline__`` (NVRTC 12.9 on sm_120); Metal's
    out-of-line call gave NaN theta in every column of pbl_sfclay_fwd_f32, so its unit is fully inlined."""
    from woof.backend.translate import translate
    msl = translate(_PBL_THOMAS, unit="pbl_thomas").msl.split("// ---- translated unit:", 1)[1]
    assert "noinline" not in msl
    assert "__attribute__((always_inline)) void thomas_fwd_f32(" in msl


@pytest.mark.parametrize("unit, define", [("thompson", "THOMPSON_KMAX_GENERIC"),
                                          ("thompson_aerosol_sed", "THOMPSON_AA_KMAX_GENERIC")])
def test_only_the_deepest_thompson_fallout_is_built_out_of_line(unit, define):
    """Fully inlined, the 1,024-level fallout crashes Metal's compiler; every shallower capacity
    keeps its fully inlined build."""
    from woof.backend.translate import translate
    from woof.core.kernels import module_source_int_defines
    for cap in (None, 768, 1024):
        source = module_source_int_defines(unit, ((define, cap),) if cap else ())
        msl = translate(source, unit=unit).msl.split("// ---- translated unit:", 1)[1]
        assert ("__attribute__((noinline))" in msl) == (cap == 1024), cap


def test_rda_pbl_forward_theta_is_finite(cp):
    """The 4D-Var PBL forward on synthetic columns: theta finite and the implicit diffusion's (the first
    forward step of the HRRR 4dvar case on Metal refused every cell of rho_theta before the fix)."""
    pbl = pytest.importorskip("woof_rda.engines.fourdvar.pbl_sfclay_lsm_rad_ad")
    nz, nc = 28, 64
    z = (np.arange(1, nz + 1, dtype=np.float32) * 40.0)[:, None] * np.ones((1, nc + 1), np.float32)
    f = lambda a: cp.asarray(np.ascontiguousarray(np.broadcast_to(a, z.shape), dtype=np.float32))  # noqa: E731
    one = lambda v: cp.asarray(np.full(nc + 1, v, np.float32))  # noqa: E731
    out = pbl.PblSfclayF32Adjoint(nz, nc, nc + 1, 25.0).forward(
        f(5.0), f(3.0), f(295.0 + 0.004 * z), f(0.008), f(1.1), f(1.0e5 - 11.0 * z),
        f(((1.0e5 - 11.0 * z) / 1.0e5) ** 0.2857), f(z - 20.0), f(40.0),
        one(297.0), one(0.3), one(0.5), one(1.0), one(0.1), one(1.0))
    theta = cp.asnumpy(out["theta"])[:, :nc]
    assert np.isfinite(theta).all()
    # warm skin under a stable column: the lowest level warms, the top stays near its input
    assert 295.0 < theta[0, 0] < 297.0 and abs(theta[-1, 0] - (295.0 + 0.004 * 1120.0)) < 0.5


_DEPENDENT_OVERLOADS = r"""
template <typename T> struct Du { T v, d; };
__device__ double val(double x) { return x; }
template <typename T> __device__ T val(const Du<T>& x) { return x.v; }
__device__ double mk(double, double v) { return v; }
template <typename T> __device__ Du<T> mk(const Du<T>& x, T v) { return Du<T>{v, x.d * 2.0}; }
template <typename A> __device__ A twice(const A& a) { const double x = val(a); return mk(a, x + x); }
extern "C" __global__ void dependent_overloads(Du<double>* p, double* q) {
    Du<double> loc{q[0], 1.0};
    Du<double> r = twice(p[0]);
    Du<double> s = twice(loc);
    q[1] = r.v + r.d + s.v + s.d + twice(q[0]);
}
"""


def test_dependent_overloaded_call_from_a_device_copy(cp):
    p, q = cp.asarray(np.array([3.0, 5.0])), cp.asarray(np.array([7.0, 0.0]))
    cp.RawKernel(_DEPENDENT_OVERLOADS, "dependent_overloads")((1,), (1,), (p, q))
    assert cp.asnumpy(q).tolist() == [7.0, 46.0]


_WORD_TABLE = r"""
template <typename T> struct Sweep {
    __device__ void put(T* const* outs, int i, T v) const { if (outs && outs[1]) outs[1][i] = v; outs[0][i] = v + 1; }
};
extern "C" __global__ void word_table(const long long* __restrict__ pg, double* x) {
    Sweep<double> s;
    s.put((double* const*)pg, threadIdx.x, x[threadIdx.x]);
}
"""


def test_pointer_table_cast_from_a_buffer_of_address_words(cp):
    a, b, x = cp.zeros(4), cp.zeros(4), cp.asarray(np.arange(4.0))
    pg = cp.asarray(np.array([a.data.ptr, b.data.ptr], dtype=np.int64))
    cp.RawKernel(_WORD_TABLE, "word_table")((1,), (4,), (pg, x))
    assert cp.asnumpy(a).tolist() == [1.0, 2.0, 3.0, 4.0] and cp.asnumpy(b).tolist() == [0.0, 1.0, 2.0, 3.0]


_SLOTTED_TAPE = r"""
template <typename T> struct Tape;
template <typename T> struct V {
    T v;
    unsigned id;
    Tape<T>* tape;
    __device__ V() : v(0), id(0), tape(nullptr) {}
    __device__ V(T x, unsigned i, Tape<T>* t) : v(x), id(i), tape(t) {}
    __device__ V operator-() const;
    __device__ V& operator+=(const V& o);
    template <typename U> __device__ V& operator-=(U s);
};
template <typename T> struct Tape {
    T vals[8];
    unsigned from[8];
    unsigned n;
    __device__ Tape() : n(0) {}
    __device__ V<T> push(T x, unsigned i) { vals[n] = x; from[n] = i; return V<T>(x, n++, this); }
};
template <typename T> __device__ V<T> unary(const V<T>& x, T v) { return x.tape->push(v, x.id); }
template <typename T> __device__ V<T> operator*(T s, const V<T>& x) { return unary(x, s * x.v); }
template <typename T> __device__ V<T> V<T>::operator-() const { return unary(*this, -v); }
template <typename T> __device__ V<T>& V<T>::operator+=(const V<T>& o) { *this = unary(o, v + o.v); return *this; }
template <typename T> template <typename U> __device__ V<T>& V<T>::operator-=(U s) {
    *this = unary(*this, v - T(s));
    return *this;
}
extern "C" __global__ void slotted_tape(const double* x, V<double>* work, double* out) {
    Tape<double> tape;
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    work[t] = tape.push(x[t], 0u);
    V<double> m = -work[t];
    work[t] += 2.0 * m;
    V<double> k = m;
    k += m;
    k -= 1.0;
    out[t] = work[t].v + 10.0 * tape.n + 100.0 * tape.vals[1] + 1000.0 * tape.from[3] + 10000.0 * k.id;
}
"""


def test_kernel_local_tape_held_by_device_values_lives_in_a_slot(cp):
    x = np.arange(1.0, 65.0)
    work, out = cp.zeros(64 * 3, dtype=cp.float64), cp.zeros(64, dtype=cp.float64)
    cp.RawKernel(_SLOTTED_TAPE, "slotted_tape")((2,), (32,), (cp.asarray(x), work, out))
    # push x; -x (from 0); -2x (from 1); x - 2x (from 2); k += m: -2x (from 1, id 4); k -= 1 (id 5)
    assert cp.asnumpy(out).tolist() == (-x + 60.0 - 100.0 * x + 2000.0 + 50000.0).tolist()


def test_slotted_tape_in_the_translation():
    from woof.backend.translate import translate
    unit = translate(_SLOTTED_TAPE, unit="slotted_tape")
    assert unit.globals["__woof_slots_slotted_tape"]["per_thread"] > 0   # the tape's per-thread device slot
    msl = unit.msl.split("// ---- translated unit:", 1)[1]
    assert "__woof_slot_init_tape" in msl
    assert "push(T x, unsigned i) device" in msl                 # a dependent call on a slotted object
    assert "unary(device const V<T>& x" in msl                   # `*this` handed on from a device copy
    assert "thread V<T>& V<T>::operator+=(thread const V<T>& o) {" in msl   # returns *this: the object's space
    assert "device V<T>& V<T>::operator+=(thread const V<T>& o) device {" in msl
    assert "thread V<T>& V<T>::operator-=(U s) {" in msl          # a thread-only member template


def test_slotted_tape_refusals_and_returned_this():
    from woof.backend.translate import TranslationError, translate
    # a slotted local in a for-init clause is not a plain declaration statement
    index = "    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;\n"
    src = _SLOTTED_TAPE.replace("    Tape<double> tape;\n" + index,
                                index + "    for (Tape<double> tape; t < 0u;) {}\n    Tape<double> tape;\n")
    with pytest.raises(TranslationError, match="not a plain declaration statement"):
        translate(src, unit="slot_for")
    # a constructor that keeps its own address cannot be built in thread memory and copied
    src = _SLOTTED_TAPE.replace("__device__ Tape() : n(0) {}", "__device__ Tape() : n(0) { V<T> s(T(0), 0u, this); vals[0] = s.v; }")
    with pytest.raises(TranslationError, match="constructor keeps its own address"):
        translate(src, unit="slot_ctor")
    # `return *this` alone hands out a reference, not the address: nothing is slotted
    plain = r"""
struct Acc { double s; __device__ Acc& operator+=(double x) { s += x; return *this; } };
struct Box { Acc* acc; };
extern "C" __global__ void plain_acc(Box* b, double* out) {
    Acc a{0.0};
    a += out[threadIdx.x];
    out[threadIdx.x] = a.s + b[0].acc->s;
}
"""
    unit = translate(plain, unit="plain_acc")
    assert not any(g.get("per_thread") for g in unit.globals.values())
    assert "__woof_slot_init" not in unit.msl


@pytest.mark.parametrize("unit, macro, levels, default, out_of_line", [
    ("wsm5", "WSM5_KMAX", 128, False, False), ("wsm5", "WSM5_KMAX", 256, False, True),
    ("wdm7", "WDM6_KMAX", 64, False, False), ("wdm7", "WDM6_KMAX", 80, False, True),
    ("wdm7", "WDM6_KMAX", 64, True, True), ("wdm7", "WDM6_KMAX", 80, True, True)])
def test_the_wsm5_and_wdm7_tiers_that_crash_metals_compiler_are_out_of_line(unit, macro, levels, default, out_of_line):
    """Fully inlined, these tiers end Metal's compiler service, and the run with it.  WDM7's default unit (its
    corrections on, the falling layers looked for up to the lid) refused every call fully inlined, so it is out of
    line at every depth; the strict unit builds fully inlined below the 80 tier, as before."""
    from woof.backend.translate import translate
    from woof.core.kernels import _FAST_FIX_DEFINES, module_source_int_defines
    defines = ((macro, levels),) + ((("WDM_HAIL", 1),) if unit == "wdm7" else ())
    if default:     # the battery runs strict, which leaves the corrections out: name the default unit's own
        defines += tuple((name, 1) for name in _FAST_FIX_DEFINES[unit])
    msl = translate(module_source_int_defines(unit, defines), unit=f"{unit}[{levels}]").msl
    assert ("__attribute__((noinline))" in msl.split("// ---- translated unit:", 1)[1]) == out_of_line


def test_a_shared_pointer_array_points_to_device_memory():
    """The column workspace's base pointer sits in __shared__ memory and points into a device buffer."""
    from woof.backend.translate import translate
    msl = translate("""
__shared__ char* base[1];
__device__ char* at(int i) { return base[0] + i; }
extern "C" __global__ void k(char* workspace, int n)
{
    if (threadIdx.x == 0) base[0] = workspace;
    __syncthreads();
    float* a = (float*)at(16 * threadIdx.x);
    if ((int)threadIdx.x < n) a[0] = 1.0f;
}
""", unit="shared_pointer").msl
    assert "device char * threadgroup __woof_sh_0[1];" in msl
    assert "device char * threadgroup* __woof_sh_0" in msl
    assert "threadgroup char *" not in msl


_NESTED_TERNARY = r"""
namespace opts {
__device__ bool mmf(int s) { return s == 5; }
__device__ bool topo(int s) { return s == 1 || s == 2; }
__device__ float half(float v) { return 0.5f * v; }
}
using namespace opts;
extern "C" __global__ void nested_ternary(const int* sel, const float* x, int* io, float* fo, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int s = sel[i];
    int a=mmf(s)?9:topo(s)?3:0,b=mmf(s)?5:topo(s)?3:mmf(s+1)?-1:0;
    float c=mmf(s)?1.5f:topo(s)?2:s>6?half(x[i]):0.25;
    float d=s>3?half(x[i]):topo(s)?1e-3f:mmf(s)?7.0:half(-x[i]);
    io[2 * i] = a;
    io[2 * i + 1] = b;
    fo[2 * i] = c;
    fo[2 * i + 1] = d;
}
"""


def _nested_ternary_reference(sel, x):
    io, fo = [], []
    for s, v in zip(sel, x):
        mmf, topo = s == 5, s in (1, 2)
        io += [9 if mmf else 3 if topo else 0, 5 if mmf else 3 if topo else -1 if s + 1 == 5 else 0]
        h = np.float32(0.5) * v
        fo += [np.float32(1.5) if mmf else np.float32(2) if topo else h if s > 6 else np.float32(0.25),
               h if s > 3 else np.float32(1e-3) if topo else np.float32(7.0) if mmf else np.float32(0.5) * -v]
    return np.array(io, dtype=np.int32), np.array(fo, dtype=np.float32)


@pytest.mark.parametrize("retain", [False, True], ids=["default", "ftz-false"])
def test_nested_ternary_with_namespace_calls_translates(retain):
    """Unspaced nested conditionals whose arms call a namespace's functions:
    the qualified call after a lone ``:`` keeps the colons apart."""
    from woof.backend.translate import translate
    msl = translate(_NESTED_TERNARY, unit="nested_ternary", retain_subnormals=retain).msl
    body = msl.split("// ---- translated unit:", 1)[-1]
    assert ":::" not in body
    if retain:
        assert "?9: ::opts::topo(s)?3:0" in body
        # a cast the double conditional needs wraps the qualified call, not the reverse
        assert "((f64)(::opts::half_w(x[i])))" in body and "::opts::(" not in body


@pytest.mark.parametrize("options", [(), ("--ftz=false",)], ids=["default", "ftz-false"])
def test_nested_ternary_with_namespace_calls_runs(cp, options):
    sel = np.arange(9, dtype=np.int32)
    x = np.linspace(-2.0, 2.0, 9, dtype=np.float32)
    want_i, want_f = _nested_ternary_reference(sel, x)
    module = cp.RawModule(code=_NESTED_TERNARY, options=options)
    io = cp.zeros(2 * sel.size, dtype=cp.int32)
    fo = cp.zeros(2 * sel.size, dtype=cp.float32)
    module.get_function("nested_ternary")((1,), (32,), (cp.asarray(sel), cp.asarray(x), io, fo,
                                                         np.int32(sel.size)))
    assert cp.asnumpy(io).tobytes() == want_i.tobytes()
    assert cp.asnumpy(fo).tobytes() == want_f.tobytes()


_LONG_LONG_IN_A_TEMPLATE = r'''
template<unsigned int P> __device__ __forceinline__ void words(unsigned long long x, unsigned long long* o) {
    constexpr unsigned long long mu = (~0ull / P);
    o[0] = mu;
    o[1] = (x + 0x8000000000000000ull) >> 60;
    o[2] = (0ull - x) >> 60;
    o[3] = ((unsigned long long)P * 0x9E3779B97F4A7C15ull) >> 40;
}
extern "C" __global__ void k(const unsigned long long* x, unsigned long long* o) {
    if (threadIdx.x == 0 && blockIdx.x == 0) words<1179647999u>(x[0], o);
}
'''


def test_a_long_long_literal_in_a_template_has_64_bits(cp):
    """RRTMGP's cloud sampling: Metal gives such a literal 128 bits in a template, and the random draws were others."""
    x, p, word = 0xFEDCBA9876543211, 1179647999, 2**64 - 1
    out = cp.zeros(4, dtype=cp.uint64)
    cp.RawModule(code=_LONG_LONG_IN_A_TEMPLATE).get_function("k")(
        (1,), (1,), (cp.asarray(np.array([x], np.uint64)), out))
    assert [int(v) for v in cp.asnumpy(out)] == [word // p, ((x + 2**63) & word) >> 60, ((-x) & word) >> 60,
                                                 ((p * 0x9E3779B97F4A7C15) & word) >> 40]


def test_only_a_template_changes_its_long_long_literals():
    from woof.backend.translate import long_literals_in_templates
    text = "ulong a = 1ull; template<int N> ulong f(){ return 0xFFull + 2LL + 3u + n9ull; } ulong b = 4ull;"
    assert long_literals_in_templates(text) == text.replace("0xFFull + 2LL", "0xFFul + 2l")
