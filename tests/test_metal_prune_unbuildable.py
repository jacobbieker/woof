"""The Metal translation drops what no kernel reaches and Metal cannot build.

A function no kernel reaches that calls a math builtin the prelude lacks
(binary64 ``asinh``: woof.ad's primal-math wrappers ``p_asinh(double)``
beside ``p_asinh(float)``) is dropped, with the unreached functions that call
it; a reached one is refused by name.  Pruning never removes a function a
kernel reaches: checked against the space analysis's own record of the calls
from each kernel, on woof.ad's generated units.
"""

from pathlib import Path

import pytest

@pytest.fixture(autouse=True)
def _libclang():
    """The translator's typed front end is the gpu-mlx extra's libclang; a CPU-only environment lacks it."""
    pytest.importorskip("clang.cindex")


_SOURCE = r'''
__device__ double unused_asinh(double x) { return ::asinh(x); }
__device__ double calls_unused(double x) { return unused_asinh(x) + 1.0; }
__device__ float used_sinhf(float x) { return ::sinhf(x); }
extern "C" __global__ void prune_k(const float* x, float* y) {
    y[threadIdx.x] = used_sinhf(x[threadIdx.x]);
}
'''


def _capture(monkeypatch):
    import woof.backend.translate as T
    seen = {}
    run = T._Rewriter.run

    def capturing(self):
        out = run(self)
        seen["pruned"] = {usr: fn.spelling for usr, fn in self.pruned.items()}
        seen["spaces"] = self.spaces
        seen["kernels"] = list(self._kernel_cursors)
        return out
    monkeypatch.setattr(T._Rewriter, "run", capturing)
    return seen


def test_unreached_function_calling_a_missing_builtin_is_dropped(monkeypatch):
    from woof.backend.translate import translate
    seen = _capture(monkeypatch)
    msl = translate(_SOURCE, unit="prune_k").msl
    assert sorted(seen["pruned"].values()) == ["calls_unused", "unused_asinh"]
    body = msl.split("// ---- translated unit: prune_k", 1)[1]
    assert "unused_asinh" not in body and "calls_unused" not in body
    assert "used_sinhf" in body


def test_reached_function_calling_a_missing_builtin_is_refused_by_name():
    from woof.backend.translate import TranslationError, translate
    src = _SOURCE.replace("used_sinhf(x[threadIdx.x])", "(float)calls_unused(x[threadIdx.x])")
    with pytest.raises(TranslationError, match=r"prune_r: line \d+: asinh\(f64\) has no Metal implementation, "
                                               r"and 'unused_asinh', which calls it, is reached from a kernel"):
        translate(src, unit="prune_r")


def test_a_builtin_a_prelude_macro_defines_is_not_missing(monkeypatch):
    # f32s.h defines expf(f32s), logf(f32s), ... through WOOF_F32S_VENDOR1(exp); a unit that
    # keeps subnormals calls them on f32s
    from woof.backend.translate import translate
    seen = _capture(monkeypatch)
    src = r'''
__device__ float lg(float x) { return ::logf(x) + ::expf(x) + ::log10f(x) + ::tanhf(x); }
extern "C" __global__ void prune_m(const float* x, float* y) { y[threadIdx.x] = lg(x[threadIdx.x]); }
'''
    msl = translate(src, unit="prune_m", retain_subnormals=True).msl
    assert seen["pruned"] == {}
    assert "f32s lg(f32s x)" in msl


def test_a_call_a_template_leaves_unresolved_counts_as_reached():
    # the kernel reaches Col<N>::diag only through a dependent member call
    # (RRFS MYNN's MynnColumn<N>): diag is reached, so it is refused, not dropped
    from woof.backend.translate import TranslationError, translate
    src = r'''
template <int N> struct Col {
    __device__ double diag(double v) { return ::asinh(v) * N; }
    __device__ void run(float* out) { out[0] = (float)diag(out[0]); }
};
template <int N> __device__ void column(float* out) { Col<N> c; c.run(out + threadIdx.x); }
extern "C" __global__ void prune_t(float* out) { column<1>(out); }
'''
    with pytest.raises(TranslationError, match=r"asinh\(f64\) has no Metal implementation"):
        translate(src, unit="prune_t")


def _ad_units():
    import woof.ad.kernels as K
    rows = []
    for stem in ("coriolis_map", "diffusion"):
        rows.append((f"generated/{stem}_ad", K.GENERATED_DIR / f"{stem}_ad.cu", stem))
    from woof.ad.gfs_v17 import after_microphysics as AM
    rows.append((f"gfs_v17/{AM.STEM}_ad", AM.GENERATED / f"{AM.STEM}_ad.cu", None))
    return rows


@pytest.mark.parametrize("name,path,stem", _ad_units(), ids=lambda v: v if isinstance(v, str) else "")
def test_pruning_never_removes_a_function_a_kernel_reaches(monkeypatch, name, path, stem):
    """The space analysis records each call it follows from a kernel
    (instance_calls); no function in that closure is pruned."""
    import woof.ad.kernels as K
    from woof.backend.metal.loader import translate_unit
    if stem is None:
        from woof.ad.gfs_v17 import after_microphysics as AM
        opts = tuple(K.forward_options("gfs_mp_post")) + ("-diag-suppress=177,550,549",
                                                          f"--pre-include={AM.GLIBC64}")
        opts += (f"-I{K.HEADER_DIR}", "-DAD_REAL=double")
    else:
        try:
            opts = tuple(K.forward_options(stem))
        except Exception:           # a stem with no registered forward (as woof.ad's own loader)
            opts = ("-std=c++17",)
        opts += (f"-I{K.HEADER_DIR}", "-DAD_REAL=double")
    monkeypatch.setenv("WOOF_METAL_TRANSLATION_DIR", "off")
    seen = _capture(monkeypatch)
    translate_unit(name, Path(path).read_text(), options=opts)
    spaces = seen["spaces"]
    reached, work = set(), [(k.get_usr(), ()) for k in seen["kernels"]]
    while work:
        key = work.pop()
        if key in reached:
            continue
        reached.add(key)
        work.extend(spaces.instance_calls.get(key, ()))
    reached_usrs = {usr for usr, _ in reached}
    assert reached_usrs, "the space analysis followed no kernel"
    assert not reached_usrs & set(seen["pruned"]), \
        sorted(seen["pruned"][u] for u in reached_usrs & set(seen["pruned"]))
    if stem is None:
        # the twin's binary64 wrappers Metal lacks (p_asinh(double), ...) are what goes
        assert "p_asinh" in seen["pruned"].values()


def test_an_unreached_double_atomic_and_global_dependent_call_are_dropped(monkeypatch):
    # woof.ad's ad_atomic_add(double*, double) beside the float one, and RevWide<T>'s
    # `::asinh(x.v)`: Metal has no binary64 atomicAdd, and no global asinh in a unit that
    # flushes, so neither builds; no kernel reaches them
    from woof.backend.translate import translate
    seen = _capture(monkeypatch)
    src = r'''
__device__ void add_f(float* a, float v) { atomicAdd(a, v); }
__device__ void add_d(double* a, double v) { atomicAdd(a, v); }
namespace w { template <class T> struct Wide { T v; };
template <class T> __device__ Wide<T> asinh(const Wide<T>& x) { return Wide<T>{::asinh(x.v)}; } }
extern "C" __global__ void prune_a(float* y) { add_f(y, 1.0f); }
'''
    msl = translate(src, unit="prune_a").msl
    assert sorted(seen["pruned"].values()) == ["add_d", "asinh"]
    body = msl.split("// ---- translated unit: prune_a", 1)[1]
    assert "add_d" not in body and "::asinh" not in body and "add_f" in body


def test_a_reached_double_atomic_is_refused_by_name():
    from woof.backend.translate import TranslationError, translate
    src = r'''
__device__ void add_d(double* a, double v) { atomicAdd(a, v); }
extern "C" __global__ void prune_ad(double* y) { add_d(y, 1.0); }
'''
    with pytest.raises(TranslationError, match=r"atomicAdd\(f64\) has no Metal implementation, "
                                               r"and 'add_d', which calls it, is reached from a kernel"):
        translate(src, unit="prune_ad")


def test_a_reached_builtin_call_does_not_reach_definitions_of_its_name(monkeypatch):
    # the kernel calls the float builtin asinh (metal::asinh); RevWide<T>'s asinh beside it,
    # which no kernel calls, is still dropped
    from woof.backend.translate import translate
    seen = _capture(monkeypatch)
    src = r'''
namespace w { template <class T> struct Wide { T v; };
template <class T> __device__ Wide<T> asinh(const Wide<T>& x) { return Wide<T>{::asinh(x.v)}; } }
extern "C" __global__ void prune_b(float* y) { y[threadIdx.x] = asinh(y[threadIdx.x]); }
'''
    msl = translate(src, unit="prune_b").msl
    assert sorted(seen["pruned"].values()) == ["asinh"]
    assert "::asinh" not in msl.split("// ---- translated unit: prune_b", 1)[1]


def test_a_reached_function_template_specialization_is_refused():
    from woof.backend.translate import TranslationError, translate
    src = r'''
template <class T> __device__ T sh(T x) { return ::asinh(x); }
extern "C" __global__ void prune_s(double* y) { y[threadIdx.x] = sh<double>(y[threadIdx.x]); }
'''
    with pytest.raises(TranslationError, match=r"asinh\(dependent\) has no Metal implementation, "
                                               r"and 'sh', which calls it, is reached from a kernel"):
        translate(src, unit="prune_s")
