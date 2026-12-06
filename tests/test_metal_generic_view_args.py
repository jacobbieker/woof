"""Space-generic structs passed as array arguments on the MLX backend.

These are the constructs that kept TEMPO's fast float32 column (woof/core/tempo_fast.py)
and RRFS MYNN v6.1.1's fast unit (woof/hex/mpasphys/rrfs/mynn_fast_v611.py) off Metal.

* A view struct (one pointer field) received as ``const S&`` binds by value. The
  parameter takes the space of the data the argument holds.
* A view built by a factory that returns a local (``S v; v.data = ...; return v;``),
  or that views a program-scope value, names the space it hands back.
* A view local declared over ``nullptr`` and given data later takes the data's space.
* A struct holding no pointer is converted to a view of its own storage (TEMPO's
  ``TCol<T>::operator TSP<T>()``). That storage is in the object's space: the
  conversion, its ``reinterpret_cast`` and the view it builds take the object's
  space in each copy of the method.
* ``flag ? S<T>(col) : S<T>(nullptr)``: the null arm takes the other arm's space.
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
template<class T, int R> struct Arr {
    T* data = nullptr;
    int lo[R], stride[R];
    template<class... I> __device__ T& operator()(I... ix) const {
        int i[] = {int(ix)...}; int o = 0;
        for (int d = 0; d < R; ++d) o += (i[d] - lo[d]) * stride[d];
        return data[o];
    }
};
__device__ float zero_slot = 0.0f;
__device__ Arr<float, 1> col_view(const Arr<float, 2>& a, int i) {
    Arr<float, 1> v;
    v.data = a.data ? &a(i, 0) : nullptr;
    v.lo[0] = 0; v.stride[0] = a.stride[1];
    return v;
}
__device__ Arr<float, 1> zero_view() {
    Arr<float, 1> v;
    v.data = &zero_slot;
    v.lo[0] = 0; v.stride[0] = 0;
    return v;
}
__device__ float total(Arr<float, 1> x, Arr<float, 1> loc, Arr<float, 1> z, Arr<float, 2> absent, int n) {
    float s = absent.data ? 1000.0f : 0.0f;
    for (int k = 0; k < n; ++k) { loc(k) = x(k) * 2.0f + z(k); s += loc(k); x(k) = loc(k) + 1.0f; }
    return s;
}
template<class T> struct View {
    T* p; int s;
    __device__ View() : p(nullptr), s(1) {}
    __device__ View(decltype(nullptr)) : p(nullptr), s(1) {}
    __device__ View(T* q, int st) : p(q), s(st) {}
    __device__ T& operator[](int k) const { return p[k * s]; }
};
template<class T> struct Col {
    T raw[4];
    __device__ operator View<T>() { return View<T>(raw, 1); }
};
template<class T> struct Bytes {
    alignas(4) unsigned char raw[16];
    __device__ T& operator[](int k) { return *reinterpret_cast<T*>(raw + 4 * k); }
    __device__ operator View<T>() { return View<T>(&(*this)[0], 1); }
};
struct Work { Col<float> c; Col<float> spare; Bytes<float> b; };
__device__ float sum4(View<float> a, View<float> b) {
    float s = 0.0f;
    for (int k = 0; k < 4; ++k) s += a[k] + (b.p ? b[k] : 0.0f);
    return s;
}
__device__ float views(Work& w, bool both, float* extra) {
    View<float> saved = nullptr;
    if (both) saved = w.spare;
    for (int k = 0; k < 4; ++k) { w.c.raw[k] = k + 1.0f; w.spare.raw[k] = 10.0f; w.b[k] = 100.0f * k; }
    float local[4] = {0.5f, 0.5f, 0.5f, 0.5f};
    View<float> mine(local, 1);
    View<float> far(extra, 1);
    Bytes<float> lb;
    for (int k = 0; k < 4; ++k) lb[k] = 0.25f;
    return sum4(w.c, both ? View<float>(w.spare) : View<float>(nullptr)) + sum4(mine, saved)
         + sum4(far, nullptr) + sum4(w.b, nullptr) + sum4(lb, nullptr);
}
extern "C" __global__ void generic_views(float* p, Work* works, float* extra, float* out, int n) {
    int i = threadIdx.x;
    Arr<float, 2> f; f.data = p; f.lo[0] = 0; f.lo[1] = 0; f.stride[0] = n; f.stride[1] = 1;
    float buf[8];
    Arr<float, 1> x{};
    Arr<float, 1> loc{};
    Arr<float, 2> absent{};
    loc.data = buf; loc.lo[0] = 0; loc.stride[0] = 1;
    x = col_view(f, i);
    Arr<float, 1> z = zero_view();
    out[i] = total(x, loc, z, absent, n);
    out[blockDim.x + i] = views(works[i], i % 2 == 1, extra + 4 * i);
}
'''


def test_generic_views_translate_with_their_data_spaces():
    from woof.backend.translate import translate
    msl = translate(_SOURCE, unit="generic_views").msl
    # the const-reference view binds by value in the space of its data
    assert "col_view(const Arr<float, 2, 1>/* & */ a, int i)" in msl
    # a conversion of the object's own storage: one copy per object space
    assert "operator View<T, 0>()" in msl and "operator View<T, 1>() device" in msl
    assert "reinterpret_cast<device T*>(raw + 4 * k)" in msl
    # ... also through `(*this)[0]`, a subscript of the dependent object in the class template
    assert "return View<T, 0>(&(*this)[0], 1)" in msl and "return View<T, 1>(&(*this)[0], 1)" in msl
    assert "reinterpret_cast<thread T*>(raw + 4 * k)" in msl
    assert "View<float, 1>(w.spare) : View<float, 1>(nullptr)" in msl


def test_generic_views_run(cp):
    threads, n = 8, 6
    rng = np.random.default_rng(7)
    p = rng.standard_normal(threads * n).astype(np.float32)
    extra = rng.standard_normal(threads * 4).astype(np.float32)
    dp, dextra = cp.asarray(p), cp.asarray(extra)
    works = cp.zeros(threads * 12, dtype=cp.float32)
    out = cp.zeros(2 * threads, dtype=cp.float32)
    cp.RawKernel(_SOURCE, "generic_views")((1,), (threads,), (dp, works, dextra, out, np.int32(n)))
    rows = p.reshape(threads, n)
    loc = rows * np.float32(2.0)
    want_total = np.zeros(threads, dtype=np.float32)
    for i in range(threads):
        s = np.float32(0.0)
        for k in range(n):
            s = np.float32(s + loc[i, k])
        want_total[i] = s
    both = (np.arange(threads) % 2 == 1)
    want_views = np.empty(threads, dtype=np.float32)
    for i in range(threads):
        s = np.float32(10.0 + (40.0 if both[i] else 0.0))
        s = np.float32(s + np.float32(2.0 + (40.0 if both[i] else 0.0)))
        far = np.float32(0.0)
        for k in range(4):
            far = np.float32(far + extra[4 * i + k])
        s = np.float32(s + far)
        s = np.float32(s + np.float32(600.0))
        s = np.float32(s + np.float32(1.0))
        want_views[i] = s
    got = cp.asnumpy(out)
    assert got[:threads].tobytes() == want_total.tobytes()
    assert got[threads:].tobytes() == want_views.tobytes()
    assert cp.asnumpy(dp).tobytes() == (loc + np.float32(1.0)).reshape(-1).tobytes()
    w = cp.asnumpy(works).reshape(threads, 12)
    assert w[:, 0:4].tobytes() == np.tile(np.float32([1, 2, 3, 4]), (threads, 1)).tobytes()
    assert w[:, 8:12].tobytes() == np.tile(np.float32([0, 100, 200, 300]), (threads, 1)).tobytes()


_POINTER_VIEW = r'''
template<class T> struct PView {
    T* p; int s;
    __device__ T& operator[](int i) const { return p[i * s]; }
    template<class... A> __device__ T& operator()(A... a) const { int v[] = {int(a)...}; return (*this)[v[0]]; }
};
__device__ void bump(float& x) { x += 1.0f; }
extern "C" __global__ void pointer_view(float* q) {
    PView<float> v; v.p = q; v.s = 1;
    bump(v(threadIdx.x));
}
'''


def test_a_member_handing_out_a_pointer_fields_data_is_not_own_storage():
    # urban BEP's BepArray::operator() returns (*this)[i], whose operator[] returns p[i]:
    # the reference is into the data's space, not the local view's
    from woof.backend.translate import translate
    msl = translate(_POINTER_VIEW, unit="pointer_view").msl
    assert "bump(device float& x)" in msl


_REVIEW_CASES = r'''
template<class T> struct View {
    T* p; int s;
    __device__ View(T* q, int st) : p(q), s(st) {}
    __device__ T& operator[](int k) const { return p[k * s]; }
};
template<class A, class B> struct Pair { A a; B b; };
__constant__ float table[4] = {1.0f, 2.0f, 3.0f, 4.0f};
struct Tag {
    int n;
    __device__ View<const float> look() const { return View<const float>(table, 1); }
};
struct Own {
    float raw[4];
    __device__ View<float> get() { return View<float>(&raw[0], 1); }
};
__device__ float first(View<const float> v) { return v[0]; }
__device__ float sum(View<float> v) { return v[0] + v[1]; }
extern "C" __global__ void review_cases(float* out, Own* owns) {
    int i = threadIdx.x;
    Tag t; t.n = i;
    Pair<float, float> pairs[2];
    View<Pair<float, float>> pv(pairs, 1);
    pv[0].a = 1.0f;
    Own mine; mine.raw[0] = 1.0f; mine.raw[1] = 2.0f;
    out[i] = first(t.look()) + pv[0].a + sum(mine.get()) + sum(owns[i].get());
}
'''


def test_review_cases_translate():
    from woof.backend.translate import translate
    msl = translate(_REVIEW_CASES, unit="review_cases").msl
    # `>>` closing two lists: the space argument is the outer view's
    assert "View<Pair<float, float>, 0> pv(pairs, 1)" in msl
    # a plain struct handing out a view of constant data: the data's space, not the object's
    assert "View<const float, 2> look()" in msl
    # a view of the object's own storage: one space argument, the object's, in each copy
    assert "View<float, 0> get()" in msl and "View<float, 1> get() device" in msl


def test_review_cases_run(cp):
    threads = 4
    out = cp.zeros(threads, dtype=cp.float32)
    owns = cp.asarray(np.tile(np.float32([10, 20, 0, 0]), threads))
    cp.RawKernel(_REVIEW_CASES, "review_cases")((1,), (threads,), (out, owns))
    # table[0] + pairs[0].a + (1 + 2) + (10 + 20)
    assert (cp.asnumpy(out) == np.float32(35.0)).all()


_ALIAS_REF = r'''
template<class T> struct View {
    T* p; int s;
    __device__ T& operator[](int k) const { return p[k * s]; }
};
using V = View<float>;
__device__ float first(const V& v) { return v[0]; }
extern "C" __global__ void alias_ref(float* out) {
    float local[2] = {1.0f, 2.0f};
    V a; a.p = local; a.s = 1;
    V b; b.p = out; b.s = 1;
    out[threadIdx.x] = first(a) + first(b);
}
'''


def test_a_const_reference_spelled_through_an_alias_binds_by_value():
    from woof.backend.translate import translate
    msl = translate(_ALIAS_REF, unit="alias_ref").msl
    assert "first(const View<float, 0>/* & */ v)" in msl and "first(const View<float, 1>/* & */ v)" in msl
