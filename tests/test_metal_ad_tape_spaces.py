"""Reverse-mode tapes on the MLX backend: the address spaces of woof.ad's constructs.

These are the constructs that kept the generated adjoint units (woof/ad) off Metal.

* A class template's pointer field takes the spaces the kernels give it. A member no
  kernel reaches (a converter, an overload for an object in another space) is not
  evidence: ``RevVar(T, uint32_t, RevTape<T>* t)`` is only ever handed the kernel's
  local tape, so the tape pointer is a thread pointer and RevVar is not space-generic.
  A field no kernel visibly gives anything keeps every space the assumed copies give it:
  the walk does not follow each call into a template (RRFS MYNN's MynnColumn<N> members).
* A construction from numbers (``RevVar<T>(1.0)``, an argument of a template's type
  parameter) holds no data; it takes the tape of the variable handed beside it.
* ``f(this)`` in a method passes a pointer into the space of the object the method's
  copy is qualified for (``record_store(this)``).
* ``__isGlobal`` and its family answer for the pointer's address space.
* A ``--pre-include`` header is included ahead of the unit, as nvcc does.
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
template <class T> struct RevTape {
    T* adj; unsigned n;
    __device__ RevTape(T* a) : adj(a), n(0) {}
    __device__ unsigned push() { adj[n] = T(0); return n++; }
};
template <class T> struct RevVar {
    T v; unsigned idx; RevTape<T>* tape;
    __device__ RevVar() : v(0), idx(0), tape(nullptr) {}
    __device__ RevVar(T x) : v(x), idx(0), tape(nullptr) {}
    __device__ RevVar(T x, unsigned i, RevTape<T>* t) : v(x), idx(i), tape(t) {}
    __device__ RevVar& operator=(const RevVar& o) { v = o.v; idx = o.idx; tape = o.tape; record_store(this); return *this; }
};
template <class T> __device__ void record_store(const RevVar<T>* p) { if (p->tape) p->tape->n += 0; }
template <class T> __device__ RevVar<T> mul(const RevVar<T>& a, const RevVar<T>& b) {
    RevTape<T>* t = a.tape ? a.tape : b.tape;
    return RevVar<T>(a.v * b.v, t ? t->push() : 0u, t);
}
template <class T, class U> __device__ RevVar<T> scale(U s, const RevVar<T>& b) { return mul(RevVar<T>(s), b); }
extern "C" __global__ void tape_spaces(const float* x, float* adj, float* y, unsigned* where) {
    int i = threadIdx.x;
    RevTape<float> tape(adj + 4 * i);
    RevVar<float> a(x[i], tape.push(), &tape);
    RevVar<float> b;
    b = scale(3.0f, a);
    b = mul(b, a);
    y[i] = b.v;
    where[2 * i] = __isGlobal(adj) + 2u * __isLocal(&tape);
    where[2 * i + 1] = tape.n;
}
'''


def test_tape_translates_without_space_generic_structs():
    from woof.backend.translate import translate
    msl = translate(_SOURCE, unit="tape_spaces").msl
    # the tape pointer is the kernel's local tape: a thread pointer, no space parameter
    assert "thread RevTape<T>* tape;" in msl
    assert "RevVar<T, " not in msl and "RevTape<T, " not in msl


def test_operator_reading_a_global_becomes_a_named_function():
    # Metal passes a module global and the thread position as parameters, which an
    # operator spelled as an operator cannot take: it is called as a named function
    from woof.backend.translate import translate
    src = r'''
struct Ctx { float* log; };
__device__ Ctx g_ctx;
struct AV {
    float v;
    __device__ AV(float x) : v(x) {}
    __device__ AV& operator+=(const AV& o) { v += o.v; g_ctx.log[threadIdx.x] += 1.0f; return *this; }
};
extern "C" __global__ void opglob(const float* x, float* y, float* log) {
    if (threadIdx.x == 0) g_ctx.log = log;
    AV a(x[threadIdx.x]);
    a += AV(1.0f);
    y[threadIdx.x] = a.v;
}
'''
    msl = translate(src, unit="opglob").msl
    assert "(a ).__woof_op_add_assign(__woof_tid, __woof_bid, __woof_bdim, __woof_gdim, __woof_g_0,  AV(1.0f));" in msl


def test_pre_include_is_included_ahead_of_the_unit():
    from woof.backend.translate import option_pre_includes
    assert option_pre_includes(("-std=c++17", "--pre-include=a.h", "-include", "b.h",
                                "--pre-include", "c.h")) == ("a.h", "b.h", "c.h")


def test_tape_runs(cp):
    threads = 8
    x = np.linspace(-1.5, 2.0, threads).astype(np.float32)
    dx = cp.asarray(x)
    adj = cp.full(4 * threads, 7.0, dtype=cp.float32)
    y = cp.zeros(threads, dtype=cp.float32)
    where = cp.zeros(2 * threads, dtype=cp.uint32)
    cp.RawKernel(_SOURCE, "tape_spaces")((1,), (threads,), (dx, adj, y, where))
    want = (np.float32(3.0) * x) * x
    assert cp.asnumpy(y).tobytes() == want.astype(np.float32).tobytes()
    w = cp.asnumpy(where).reshape(threads, 2)
    assert (w[:, 0] == 3).all()         # adj is global memory, the tape a local
    assert (w[:, 1] == 3).all()         # three pushes: a, scale, mul
    a = cp.asnumpy(adj).reshape(threads, 4)
    assert (a[:, :3] == 0).all() and (a[:, 3] == 7).all()


_TEMPLATE_PATH = r'''
template <class T> struct OptRef {
    T* ptr;
    __device__ explicit OptRef(T* p) : ptr(p) {}
    __device__ OptRef& operator=(T v) { *ptr = v; return *this; }
};
template <int N> struct Col {
    __device__ void diag(OptRef<float> a, float v) { a = v * N; }
    __device__ void run(float* out) {
        float local = 0.0f;
        diag(OptRef<float>(&local), 2.0f);
        diag(OptRef<float>(out + 1), local);
        out[0] = local;
    }
};
template <int N> __device__ void column(float* out) { Col<N> c; c.run(out + 2 * threadIdx.x); }
extern "C" __global__ void template_path(float* out) { column<1>(out); }
'''


def test_field_reached_through_a_template_keeps_both_spaces():
    from woof.backend.translate import translate
    msl = translate(_TEMPLATE_PATH, unit="template_path").msl
    # OptRef is handed a local and a buffer: space-generic, not a device field fed a thread pointer
    assert "OptRef<float, 0>" in msl and "OptRef<float, 1>" in msl


def test_field_reached_through_a_template_runs(cp):
    out = cp.zeros(2 * 4, dtype=cp.float32)
    cp.RawKernel(_TEMPLATE_PATH, "template_path")((1,), (4,), (out,))
    assert (cp.asnumpy(out).reshape(4, 2) == np.float32(2.0)).all()


_POINTER_ARRAY_FIELD = r'''
struct Ptrs { float* ps[2]; int n; };
__device__ float firsts(const Ptrs& q) { return q.ps[0][0] + q.ps[1][0]; }
extern "C" __global__ void pointer_array_field(const float* x, float* out) {
    float a[1] = {x[threadIdx.x]}, b[1] = {2.0f * x[threadIdx.x]};
    Ptrs q; q.ps[0] = a; q.ps[1] = b; q.n = 2;
    out[threadIdx.x] = firsts(q);
}
'''


def test_a_thread_pointer_stored_into_a_pointer_array_field_makes_it_thread():
    # `q.ps[k] = a` gives the elements of an array-of-pointers field the stored
    # pointer's space, as `q.p = a` does a pointer field
    from woof.backend.translate import translate
    msl = translate(_POINTER_ARRAY_FIELD, unit="pointer_array_field").msl
    assert "struct Ptrs { thread float* ps[2]; int n; };" in msl


def test_a_pointer_array_field_holding_thread_pointers_runs(cp):
    x = np.arange(1, 9, dtype=np.float32)
    out = cp.zeros(8, dtype=cp.float32)
    cp.RawKernel(_POINTER_ARRAY_FIELD, "pointer_array_field")((1,), (8,), (cp.asarray(x), out))
    assert cp.asnumpy(out).tolist() == (3.0 * x).tolist()


_AD_HEADER_CONSTRUCTS = r'''
template <bool B, class T = void> struct enable_if {};
template <class T> struct enable_if<true, T> { typedef T type; };
template <class T> struct is_arith { static const bool value = true; };
template <class T> struct D {
    T v;
    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) > sizeof(T))>::type>
    __device__ operator D<U>() const { return D<U>{static_cast<U>(v)}; }
    template <typename U, typename = typename enable_if<is_arith<U>::value && (sizeof(U) > sizeof(T))>::type>
    __device__ D<U> widen() const { return D<U>{static_cast<U>(v)}; }
};
template <class T> struct Guard { T* const* grad_inputs; int n; };
template <class T> __device__ T first(const Guard<T>& g) { return g.grad_inputs ? g.grad_inputs[0][0] : T(0); }
using scalar_t = float;
template <typename A, typename = typename enable_if<is_arith<A>::value>::type>
__device__ scalar_t root(A x) { if constexpr (sizeof(scalar_t) == 8) return ::sqrt((double)x); else return ::sqrtf((float)x); }
extern "C" __global__ void ad_header_constructs(float* const* tab, float* out) {
    D<float> d{out[threadIdx.x]};
    Guard<float> g{tab, 1};
    out[threadIdx.x] = (float)d.widen<double>().v + first(g) + root(out[threadIdx.x]);
}
'''


def test_woof_ad_header_constructs_translate():
    # the attribute goes after a template parameter list whose default compares
    # sizes in parentheses; a class template's `T* const*` field keeps T in its table
    # type; f64 returned through a typedef of float is converted explicitly (f32s)
    from woof.backend.translate import translate
    msl = translate(_AD_HEADER_CONSTRUCTS, unit="ad_header_constructs", retain_subnormals=True).msl
    body = msl.split("// ---- translated unit: ad_header_constructs", 1)[1]
    assert "(sizeof(U) > sizeof(T))>::type>" in body
    assert "__attribute__((always_inline)) D<U> widen() const" in body
    assert "type-parameter" not in body and "__woof_addr_table<device T*> grad_inputs" in body
    assert "return ((scalar_t)(::sqrt((f64)x)));" in body
