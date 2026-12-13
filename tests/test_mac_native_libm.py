"""The opt-in native macOS maths (WOOF_MAC_NATIVE_LIBM=1, woof.core.mac_native_libm).

CPU tier.  The opt-in trades the glibc/CUDA words woof reproduces on macOS for Apple's libm on the host and Metal's
own maths on the GPU.  THE BREAKAGE THIS PREVENTS: a run with the opt-in whose receipt or files read as exact, an
exact-mode run that silently took the native maths, and a default translation that moved by a single byte.
"""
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
