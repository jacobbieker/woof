"""woof/backend/metal/workarounds.py: the Metal-only source rewrites apply to the units they name.

Host only (no Metal device).  The Metal gate of the Noah rewrite is tests/test_noah_wrf_hydro_parity.py
under WOOF_BACKEND=mlx (0 ULP against WRF -DWRF_HYDRO on every graded column).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from woof.backend.metal import workarounds
from woof.core import kernels as K


def test_noah_unit_takes_the_sstep_rewrite():
    source = K.module_source("noah")
    rewritten = workarounds.apply(source)
    assert rewritten != source
    assert "    for (int k = 0; k < NSOIL; ++k) smc[k] = sm[k];\n" in rewritten
    # the rewrite touches noah_sstep only: every other line of the unit is kept
    assert len(rewritten.splitlines()) == len(source.splitlines()) + 2


def test_the_ua_unit_rewrites_only_the_sstep_that_carries_the_marker():
    source = K.module_source("noah_ua")
    assert source.count("__device__ static void noah_sstep(") == 2
    rewritten = workarounds.apply(source)
    assert rewritten.count("smc[k] = sm[k];") == 1
    assert len(rewritten.splitlines()) == len(source.splitlines()) + 2


@pytest.mark.parametrize("unit", ["noah_init", "noah_seaice_options", "pxlsm_init"])
def test_every_unit_that_prepends_noah_takes_the_rewrite(unit):
    rewritten = workarounds.apply(K.module_source(unit))
    assert rewritten.count("smc[k] = sm[k];") == 1


def test_units_without_the_marker_are_unchanged():
    source = K.module_source("wsm6")
    assert workarounds.apply(source) == source


@pytest.mark.parametrize("twin", ["noah_column_tl", "noah_column_ad"])
def test_the_generated_noah_gradients_are_left_as_they_stand(twin):
    """They carry the marker with their own types; refusing them stopped every regional Noah gradient on Metal."""
    source = (Path(K.__file__).parents[2] / "ad/regional/families/pbl_sfclay_noah/generated" / f"{twin}.cu").read_text()
    assert "noah_wplus_up(s0, wplus, smcmax, -zsoil[0], 0, infxs1rt);" in source
    assert workarounds.apply(source) == source


def test_a_drifted_unit_is_refused_by_name():
    source = K.module_source("noah").replace("        smc[k] = fmaxf(fminf(stot, smcmax), 0.02f);\n",
                                             "        smc[k] = fmaxf(fminf(stot, smcmax), 0.02f); // edited\n")
    with pytest.raises(workarounds.WorkaroundDrift, match="noah_sstep local SMC"):
        workarounds.apply(source)


def test_translate_unit_applies_the_rewrites():
    pytest.importorskip("clang.cindex")   # libclang, the translator's front end (the gpu-mlx extra)
    from woof.backend.metal import loader
    unit = loader.translate_unit("noah", K.module_source("noah"), options=K.module_options("noah"))
    assert "smc[k] = sm[k];" in unit.msl


def test_the_radiation_adjoint_has_one_type_in_both_arms():
    """1.2.12 narrows the unit to binary32 and Metal refused float against f64 (``woof sensitivity`` did not start)."""
    from pathlib import Path
    import woof.ad
    unit = Path(woof.ad.__file__).parent / "regional/families/rrtmgp_rad/rrtmgp_rte_ad.cu"
    source = unit.read_text()
    rewritten = workarounds.apply(source)
    assert rewritten.count("static_cast<decltype(z.v)>(exp(-z.v))") == 1
    assert rewritten.replace("static_cast<decltype(z.v)>(exp(-z.v))", "exp(-z.v)") == source


@pytest.mark.parametrize("strict", [False, True])
def test_cam_absorption_workers_keep_the_header_in_device_memory(monkeypatch, strict):
    """CAM's fast image copies the absorption header into a thread-space local, which gave its scratch frame
    pointers in two address spaces on Metal; the rewrite puts the strict image's workspace header back, and the
    strict image (which never had the local) is left as it stands."""
    from woof import numerics
    monkeypatch.setattr(numerics, "is_strict", lambda: strict)
    source = K.module_source_int_defines(
        "cam3_emissivity", (("CAM_LEVELS", 36), ("CAM_LONGWAVE_MODE", 1), ("CAM_SHORTWAVE_MODE", 1)))
    rewritten = workarounds.apply(source)
    assert "private_state" not in rewritten
    header = ("CamState* state=(CamState*)(workspace+thread*CAM_ABS_WORK_BYTES);\n"
              "*state=*(const CamState*)(parents+column*CAM_WORK_BYTES);")
    assert rewritten.count(header) == 1
    if strict:
        assert rewritten == source
    else:
        assert rewritten != source
        assert rewritten.replace(header, "") == source.replace(
            "CamState private_state=*(const CamState*)(parents+column*CAM_WORK_BYTES);\n"
            "CamState* state=&private_state;", "")


@pytest.mark.parametrize("unit,ordinary", [("noah", True), ("gd", True), ("noah_mosaic", False), ("ysu", False)])
def test_noah_and_grell_devenyi_keep_the_ordinary_math_on_metal(monkeypatch, unit, ordinary):
    """Named breakages: Noah's fast form came out of the Metal compiler without the liquid water of layers 2 to 4;
    Grell-Devenyi's heating moved by 2 % of its largest value."""
    from woof import backend
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("WOOF_NOAH_RAIN_LIMIT", "0")
    plain = K.module_source(unit, fast_libm=False)
    for name, keeps in (("cuda", False), ("mlx", ordinary)):
        monkeypatch.setattr(backend, "_active", name)
        assert (K.module_source(unit, fast_libm=True) == plain) is keeps, name


@pytest.mark.parametrize("asked", ["WOOF_REGIONAL_FAST_LIBM", "GPUWM_FWD_SPEED", "WOOF_FWD_SPEED_ALL"])
def test_the_fast_math_is_off_on_metal_unless_it_is_asked_for(monkeypatch, capsys, asked):
    """Named breakage: on by default it gave wrong numbers in two schemes on Metal, without an error."""
    from woof import backend, numerics
    from woof.core import regional_speed as rs
    for name in rs.RECORDED_ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv(rs.FAST_DEFAULTS_ENV, "1")
    monkeypatch.setattr(numerics, "_mode", "fast")                    # the tests above fixed it to strict
    monkeypatch.setattr(rs, "_LIBM_NOTED", False)
    for name, on in (("cuda", True), ("mlx", False)):
        monkeypatch.setattr(backend, "_active", name)
        assert rs.fast_libm_enabled() is on, name
        assert (rs.FAST_LIBM_ENV in rs.fast_defaults_on()) is on, name
        assert rs.les_fast_libm_enabled() is on, name
    assert "experimental" not in capsys.readouterr().err
    monkeypatch.setenv(asked, "1")
    assert rs.fast_libm_enabled() and rs.fast_libm_enabled()
    assert capsys.readouterr().err.count("experimental on Metal") == 1
