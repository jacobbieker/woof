"""Metal builds MPAS v8.4.2 WSM6's units with large functions out of line, strict and fast.

Breakage this prevents: a strict-numerics (WOOF_HEX_NUMERICS=strict) hex MPAS suite forecast with a WSM6 suite
(mesoscale_reference) sat in Metal's compiler for 45 min to 5 h building the fully inlined WSM6 unit and never
reached its first microphysics step; the fast unit (``-DHEX_NUMERICS_FAST=1``) never finished its cold build.  The
translator builds a unit known by wsm6_columns or wsm6_start_radar with the size policy
(Translator.INLINE_POLICY_BY_KERNEL) in both modes; other units keep the default (every function inlined).
Translation only: needs clang (the mlx environment), no Metal device.
"""
import importlib.util

import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("clang") is None, reason="needs libclang (mlx env)")

_BIG = " ".join(f"x = x * 1.0001f + {i}.0f;" for i in range(80))      # over INLINE_TOKENS


def _source(kernel):
    return ("__device__ float big(float x) {" + _BIG + " return x;}\n"
            "__device__ float small(float x) { return x + 1.0f; }\n"
            f'extern "C" __global__ void {kernel}(float* a) {{ a[0] = big(small(a[0])); }}\n')


def _attributes(kernel, defines, head=""):
    from woof.backend import translate as T
    msl = T.translate(head + _source(kernel), unit=f"strict_policy_{kernel}", defines=defines).msl
    body = msl.split(f"translated unit: strict_policy_{kernel}", 1)[1]
    out = {}
    for line in body.splitlines():
        for name in ("big", "small"):
            if f" {name}(" in line and "__attribute__" in line:
                out[name] = "noinline" if "noinline" in line else "always_inline"
    return out


@pytest.fixture(autouse=True)
def _no_overrides(monkeypatch, tmp_path):
    from woof.backend import translate as T
    for name in T.INLINE_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(T.TRANSLATION_DIR_ENV, str(tmp_path))


@pytest.mark.parametrize("kernel", ["wsm6_columns", "wsm6_start_radar"])
def test_strict_wsm6_unit_keeps_large_functions_out_of_line(kernel):
    assert _attributes(kernel, ()) == {"big": "noinline", "small": "always_inline"}


@pytest.mark.parametrize("kernel", ["wsm6_columns", "wsm6_start_radar"])
def test_fast_wsm6_unit_keeps_large_functions_out_of_line(kernel):
    assert _attributes(kernel, ("HEX_NUMERICS_FAST=1",)) == {"big": "noinline", "small": "always_inline"}


@pytest.mark.parametrize("defines", [(), ("HEX_NUMERICS_FAST=1",)])
@pytest.mark.parametrize("kernel", ["gfl_lane_columns", "gfl_columns", "nssl_sizes"])
def test_grell_freitas_and_rrfs_nssl_keep_large_functions_out_of_line(kernel, defines):
    """Fully inlined, a first forecast waited up to an hour (Grell-Freitas) or 17 min (NSSL) for Metal's compiler."""
    assert _attributes(kernel, defines) == {"big": "noinline", "small": "always_inline"}


def test_other_strict_units_are_fully_inlined_as_before():
    assert _attributes("thompson_columns_probe", ()) == {"big": "always_inline", "small": "always_inline"}


@pytest.mark.parametrize("macro", ["BAND_OPEN_TOP", "BAND_FALL_LEVEL"])
def test_wdm7s_band_units_keep_large_functions_out_of_line(macro):
    """Fully inlined, WDM7 with a band's open top refused good columns on Metal; the plain unit is built as before."""
    out_of_line = {"big": "noinline", "small": "always_inline"}
    assert _attributes("wdm7_column", (macro + "=1",)) == out_of_line
    assert _attributes("wdm7_column", (), head=f"#define {macro} 1\n") == out_of_line      # as the loader gives it
    assert _attributes("wdm7_column", ()) == {"big": "always_inline", "small": "always_inline"}
