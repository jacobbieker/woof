"""The opt-in native macOS maths (WOOF_MAC_NATIVE_LIBM=1, woof.core.mac_native_libm).

CPU tier, and one Metal test of f64_native_bind.h.  The opt-in trades the glibc/CUDA words woof reproduces on macOS for Apple's libm on the host and Metal's
own maths on the GPU.  THE BREAKAGE THIS PREVENTS: a run with the opt-in whose receipt or files read as exact, an
exact-mode run that silently took the native maths, and a default translation that moved by a single byte.
"""
import importlib.util

import pytest

from woof.backend import translate as tr
from woof.core import mac_native_libm as nl

DARWIN = {"WOOF_MAC_NATIVE_LIBM": "1"}


def test_the_opt_in_is_off_unless_named_and_only_on_macos():
    assert not nl.requested({})
    assert not nl.requested({nl.VARIABLE: "0"})
    assert nl.requested(DARWIN)
    assert nl.active(DARWIN, "darwin")
    assert not nl.active(DARWIN, "linux")
    assert not nl.active({}, "darwin")
    with pytest.raises(ValueError, match=nl.VARIABLE):
        nl.requested({nl.VARIABLE: "maybe"})


def test_exact_mode_refuses_the_opt_in_by_name():
    with pytest.raises(nl.NativeLibmRefusal, match=nl.VARIABLE):
        nl.refuse_exact_mode("exact", DARWIN, "darwin")
    with pytest.raises(nl.NativeLibmRefusal, match="GPUWM_WRF_EXACT"):
        nl.refuse_exact_mode(None, {**DARWIN, "GPUWM_WRF_EXACT": "1"}, "darwin")
    nl.refuse_exact_mode("correct", DARWIN, "darwin")
    nl.refuse_exact_mode("exact", {}, "darwin")          # off: nothing to refuse


def test_receipts_and_files_say_not_exact_only_with_the_opt_in():
    assert nl.receipt({}, "darwin") is None
    assert nl.output_attributes({}, "darwin") == {}
    block = nl.receipt(DARWIN, "darwin")
    assert block["label"] == nl.LABEL == "not exact: native macOS libm" and block["exact"] is False
    assert nl.output_attributes(DARWIN, "darwin") == {nl.ATTRIBUTE: nl.LABEL}
    request = {"operation": "write", "global_attrs": {"a": 1}, "global_attribute_order": ["a"]}
    assert nl.stamp_write_request(request, {}, "darwin") is request
    stamped = nl.stamp_write_request(request, DARWIN, "darwin")
    assert stamped["global_attrs"] == {"a": 1, nl.ATTRIBUTE: nl.LABEL}
    assert stamped["global_attribute_order"] == ["a", nl.ATTRIBUTE]
    assert request["global_attrs"] == {"a": 1}
    empty = {"operation": "write", "global_attrs": {}}       # a stream that writes no global attributes
    assert nl.stamp_write_request(empty, DARWIN, "darwin") is empty


def test_physics_mode_exact_is_refused_with_the_opt_in(monkeypatch):
    from woof.hex import correct_mode as hex_mode
    from woof import correct_mode
    monkeypatch.setattr(nl, "active", lambda *a, **k: True)
    with pytest.raises(hex_mode.CorrectModeRefusal, match=nl.VARIABLE):
        hex_mode.validate("exact", ())
    assert hex_mode.validate("correct", ()) == ("correct", ())
    with pytest.raises(ValueError, match=nl.VARIABLE):
        correct_mode.resolve("exact")
    assert correct_mode.run_receipt({})["mac_native_libm"]["label"] == nl.LABEL


def test_tempo_rust_keeps_the_glibc_overlay_unless_the_opt_in_alone_is_on(monkeypatch):
    from woof.core import tempo_rust
    monkeypatch.delenv("WOOF_TEMPO_GLIBC_TABLES", raising=False)
    monkeypatch.setattr(nl, "active", lambda *a, **k: False)
    assert not tempo_rust._native_libm_fields()
    monkeypatch.setattr(nl, "active", lambda *a, **k: True)
    assert tempo_rust._native_libm_fields()
    monkeypatch.setenv("WOOF_TEMPO_GLIBC_TABLES", "/glibc")
    assert not tempo_rust._native_libm_fields()          # glibc's words win


GLIBC_LIKE = """
typedef float real;
inline float gfk_log(float x) {
    unsigned int ix = __float_as_uint(x);
    if (ix == 0u) { return -1.0f / 0.0f; }
    return (float)(x * 2.0f);
}
inline __attribute__((noinline)) real mynn_glibc_powf(real x, real y) { return x + y; }
inline double glibc_exp(double x){return x;}
inline float hailcast_glibc_exp(double a) { return (float)a; }
inline float gfk_exp(float x);
"""


def test_native_routes_return_the_libm_operation_keeping_signatures():
    out = tr.native_routes(GLIBC_LIKE, "df64")
    assert "inline float gfk_log(float x) { return ::logf(x); }" in out
    assert "real mynn_glibc_powf(real x, real y) { return ::powf(x, y); }" in out
    assert "inline double glibc_exp(double x){ return ::exp(x); }" in out
    assert "inline float hailcast_glibc_exp(double a) { return (float)a; }" in out   # mixed types: kept
    assert "inline float gfk_exp(float x);" in out                                    # a declaration: kept
    soft = tr.native_routes(GLIBC_LIKE, "soft")
    assert "inline double glibc_exp(double x){return x;}" in soft                     # binary64 needs df64
    assert tr.native_routes("int f(int x) { return x; }") == "int f(int x) { return x; }"
    unclosed = "inline float gfk_log(float x) { return x;"
    assert tr.native_routes(unclosed) == unclosed


def test_the_native_prelude_and_vendored_libm_selection():
    assert tr.NATIVE_BIND.read_text() not in tr.prelude(contract=False, f64="df64")
    assert tr.NATIVE_BIND.read_text() in tr.prelude(contract=False, f64="df64", native=True)
    with pytest.raises(ValueError):
        tr.prelude(contract=False, f64="soft", native=True)
    cosh = "__device__ double f(double x) { return cosh(x); }"
    assert tr.compose(cosh, None, "df64") != cosh
    assert tr.compose(cosh, None, "df64", native=True) == cosh
    erf = "__device__ double f(double x) { return erf(x) + cosh(x); }"
    composed = tr.compose(erf, None, "df64", native=True)
    assert "wlm_erf(x); }" in composed and "double cosh(double x) { return wlm_cosh(x); }" not in composed


def test_the_loader_takes_df64_and_the_native_translation_only_with_the_opt_in(monkeypatch):
    from woof.backend.metal import loader
    monkeypatch.setattr(nl, "active", lambda *a, **k: False)
    assert not loader.native_libm("df64")
    monkeypatch.setattr(nl, "active", lambda *a, **k: True)
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    assert loader.native_libm("df64") and not loader.native_libm("soft")
    assert loader.f64_mode("u", "", ()) == "df64"
    monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    with pytest.raises(nl.NativeLibmRefusal):
        loader.native_libm("df64")


_BIND_KERNEL = r'''
extern "C" __global__ void bind(const double* x, const double* u, const float* f, double* out, float* outf, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[0 * n + i] = cosh(x[i]);
    out[1 * n + i] = sinh(x[i]);
    out[2 * n + i] = asin(u[i]);
    out[3 * n + i] = acos(u[i]);
    outf[0 * n + i] = log1pf(f[i]);
    outf[1 * n + i] = cbrtf(f[i]);
}
'''


@pytest.mark.skipif(importlib.util.find_spec("mlx") is None, reason="needs mlx (Apple silicon)")
def test_the_native_bind_functions_on_metal(monkeypatch):
    """f64_native_bind.h on the GPU: cosh and sinh across the binary64 range (past exp's overflow at 709.78),
    asin and acos on [-1, 1], log1pf and cbrtf, against NumPy."""
    from woof import backend
    if backend.active() != "mlx":
        pytest.skip("runs under WOOF_BACKEND=mlx")          # either numerics mode: the opt-in takes df64 in both
    import numpy as np
    import cupy as cp
    from woof.backend.metal import loader
    monkeypatch.setenv(nl.VARIABLE, "1")
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    assert tr.NATIVE_MARK.strip() in loader.translate_unit("native_bind_probe", _BIND_KERNEL).msl
    rng = np.random.default_rng(11)
    n = 4096
    x = np.concatenate([rng.uniform(-30.0, 30.0, n - 8), [0.0, -0.0, 1e-300, 0.25, 709.5, -709.9, 710.4, 711.0]])
    u = np.concatenate([rng.uniform(-1.0, 1.0, n - 5), [1.0, -1.0, 0.0, 1 - 2.0 ** -40, -0.5]])
    f = np.concatenate([rng.uniform(-0.9, 1e4, n - 3), [0.0, 1e-7, -0.5]]).astype(np.float32)
    out, outf = cp.zeros(4 * n, dtype=cp.float64), cp.zeros(2 * n, dtype=cp.float32)
    cp.RawKernel(_BIND_KERNEL, "bind")(((n + 127) // 128,), (128,),
                                        (cp.asarray(x), cp.asarray(u), cp.asarray(f), out, outf, np.int32(n)))
    got, gotf = cp.asnumpy(out).reshape(4, n), cp.asnumpy(outf).reshape(2, n)
    with np.errstate(over="ignore"):
        want = [np.cosh(x), np.sinh(x), np.arcsin(u), np.arccos(u)]
    for g, w in zip(got, want):
        finite = np.isfinite(w)
        assert np.array_equal(g[~finite], w[~finite])
        rel = np.abs(g[finite] - w[finite]) / np.maximum(np.abs(w[finite]), 1e-300)
        assert rel.max() < 2.0 ** -40, rel.max()
    for g, w in zip(gotf, [np.log1p(f.astype(np.float64)), np.cbrt(f.astype(np.float64))]):
        assert np.all(np.abs(g.astype(np.float64) - w) <= np.abs(np.spacing(w.astype(np.float32))))   # 1 ulp
