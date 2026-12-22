"""W09 correct-mode definitions for reads upstream leaves undefined; exact mode refuses each.

OB3: RRTMG-SW aod5503d with aer_angexp_opt 1/2 (module_ra_rrtmg_sw_aerosols.F:278-286): tau = aod5503d * the
2-D path's band rate. OB4: RRTMG-SW one-level ozone table at that level's pressure (module_ra_rrtmg_vinterp.F:
148-170): the level's ozone. OB5: MYNN ddmf_jpl qcn (bl_mynn_subroutines.F90:7585-7589): 0.
Fixtures (w09_fixtures/*.npz, uint32 words) let torch-hex gate each word for word; WOOF_W09_WRITE_FIXTURES=1
rewrites them.
"""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "w09_fixtures"


def _cp():
    import woof.backend  # noqa: F401  (installs the facade)
    import cupy as cp
    return cp


def _words(cp, arrays):
    return {k: np.ascontiguousarray(cp.asnumpy(v)).view(np.uint32) for k, v in arrays.items()}


def _gate(name, words):
    path = FIXTURES / f"{name}.npz"
    if os.environ.get("WOOF_W09_WRITE_FIXTURES") == "1":
        FIXTURES.mkdir(exist_ok=True)
        np.savez_compressed(path, **words)
    pinned = np.load(path)
    assert sorted(pinned.files) == sorted(words)
    differing = {k: int(np.count_nonzero(pinned[k] != words[k])) for k in words}
    assert not any(differing.values()), differing


@pytest.fixture(scope="module")
def sw():
    cp = _cp()
    from woof.core.rrtmg_sw import load_sw_tables
    from woof.hex.mpasphys.rrtmg_sw_v842 import MPASShortwave
    return cp, MPASShortwave(tables=load_sw_tables())


def _ob3_inputs(cp):
    nc, nz = 5, 7
    rng = np.random.default_rng(20261221)
    p = np.linspace(1.0e5, 2.0e4, nz, dtype=np.float32)[None].repeat(nc, 0)
    up = lambda a, t=np.float32: cp.asarray(np.asarray(a, t))
    aod3 = rng.uniform(1.0e-4, 0.05, (nc, nz)).astype(np.float32)
    ang = rng.uniform(-0.5, 3.0, nc).astype(np.float32)
    ang[0] = 1.0                                          # the rate's log branch
    return dict(p=up(p), t=up(np.full((nc, nz), 280.0)), qv=up(np.full((nc, nz), 1.0e-3)),
                dz=up(np.full((nc, nz), 500.0)), ht=up(np.zeros(nc)), aer_type=up(np.ones(nc), np.int32),
                aod5503d=up(aod3), angexp2d=up(ang),
                # supplied so the ssa/asy column diagnostics are written: every returned word is defined
                aerssa2d=up(np.zeros(nc)), aerasy2d=up(np.zeros(nc)))


def test_ob3_exact_refuses_and_correct_mode_spreads_the_3d_aod(sw):
    cp, engine = sw
    from woof.hex.errors import ConfigurationRefusal
    x = _ob3_inputs(cp)
    args = [x.pop(k) for k in ("p", "t", "qv", "dz", "ht", "aer_type")]
    for angopt in (1, 2):
        with pytest.raises(ConfigurationRefusal, match="OB3"):
            engine.aerosol_optics(*args, aod_opt=1, angexp_opt=angopt, **x)
    words = {}
    for angopt in (1, 2):
        out = engine.aerosol_optics(*args, aod_opt=1, angexp_opt=angopt, corrections=("OB3",), **x)
        tau = cp.asnumpy(out["tauaer"])[:, :, :7]
        assert np.isfinite(tau).all() and (tau > 0).all()
        words.update({f"angexp{angopt}/{k}": v for k, v in _words(cp, out).items()})
    # aer_angexp_opt 3 is defined upstream: OB3 leaves it alone.
    same = [engine.aerosol_optics(*args, aod_opt=1, angexp_opt=3, corrections=c, **x) for c in ((), ("OB3",))]
    assert all(np.array_equal(cp.asnumpy(same[0][k]).view(np.uint32), cp.asnumpy(same[1][k]).view(np.uint32))
               for k in same[0])
    _gate("ob3_rrtmg_sw_aerosol", words)


def _ob4_call(cp, engine, level_shift, corrections):
    sys.path.insert(0, str(HERE))
    import test_mpas_rrtmg_spectral_output as spec
    call = spec._sw_call(cp, engine, "none")
    sounding = call.pools["radiation_sw_input"]
    sounding["controls"]["o3input"] = 2
    p = cp.asnumpy(sounding["p3d"])
    level = np.float32(p[5, 0]) / np.float32(100.0)       # mpas_sw_prep: layer pressure p3d / 100 in hPa
    level = np.nextafter(level, np.float32(np.inf)) if level_shift else level
    call.pools["atm_input"]["pin"] = cp.asarray(np.array([level], np.float32))
    call.pools["diag_physics"]["o3clim"] = cp.full((1, spec.NC + 1), 3.0e-7, dtype=cp.float32)
    return SimpleNamespace(pools=call.pools, options=call.options, itimestep=1, time_seconds=0.0,
                           corrections=frozenset(corrections)), spec


def test_ob4_one_level_ozone_table_exact_refuses_and_correct_mode_takes_the_level(sw):
    cp, engine = sw
    from woof.hex.errors import UndefinedReadRefusal
    from woof.hex.mpasphys.rrtmg_sw_v842 import shortwave_slot
    call, spec = _ob4_call(cp, engine, False, ())
    with pytest.raises(UndefinedReadRefusal, match="OB4"):
        shortwave_slot(call)
    call, spec = _ob4_call(cp, engine, False, {"OB4"})
    shortwave_slot(call)
    words = _words(cp, {k: v for k, v in spec._host(call.pools).items()})
    assert all(np.isfinite(v.view(np.float32)).all() for v in words.values())
    # Off the level both modes run the upstream arithmetic: identical words.
    off = []
    for corrections in ((), {"OB4"}):
        c, _ = _ob4_call(cp, engine, True, corrections)
        shortwave_slot(c)
        off.append(_words(cp, spec._host(c.pools)))
    assert all(np.array_equal(off[0][k], off[1][k]) for k in off[0])
    _gate("ob4_rrtmg_sw_one_level_ozone", words)


def test_ob5_text_and_activation():
    from woof.hex.mpasphys import bl_mynn_v842 as m
    from woof.hex.mpasphys.driver_v842 import correct_source, resolve_namelist
    exact = correct_source(m.MYNN_MODULE_CUDA, m.MYNN_TEXT_CORRECTIONS, (), "t")
    fixed = correct_source(m.MYNN_MODULE_CUDA, m.MYNN_TEXT_CORRECTIONS, ("OB5",), "t")
    assert exact == m.MYNN_MODULE_CUDA and "float qcn = 0.f;" in fixed and "float qcn = 0.f;" not in exact
    text = ("&physics config_physics_suite='convection_permitting' config_pbl_scheme='bl_mynn' {} /")
    on = resolve_namelist(text.format("config_mynn_edmf_dd=1"), default_backend="hex-cuda", physics_mode="correct")
    off = resolve_namelist(text.format(""), default_backend="hex-cuda", physics_mode="correct")
    assert "OB5" in on.corrections and "OB5" not in off.corrections
    no_edmf = resolve_namelist(text.format("config_mynn_edmf=0 config_mynn_edmf_dd=1"), default_backend="hex-cuda",
                               physics_mode="correct")
    assert "OB5" not in no_edmf.corrections


@pytest.mark.gpu  # MYNN does not compile on the host backend
def test_ob5_ddmf_words_match_the_fixture():
    cp = _cp()
    import woof.backend
    if woof.backend.active() == "host":
        pytest.skip("MYNN does not compile on the host backend")
    sys.path.insert(0, str(HERE / "mpas_mynn_v842"))
    import test_mynn_rp7_pressure_thickness as rp7
    from woof.hex.mpasphys import bl_mynn_v842 as m
    from woof.hex.mpasphys import resources_build as rb
    driver = m.MynnBlDriver(shared_math_source=rb.mynn_maths(rb._vendored_maths()))
    fields, constants = rp7._column(cp)
    driver.run(fields, constants, options=m.MynnOptions(edmf_dd=1, tkebudget=1),
               corrections=frozenset({"RP1", "RP7", "OB5"}))
    words = _words(cp, {k: v for k, v in fields.items()
                        if hasattr(v, "dtype") and k != "errmsg" and v.dtype.itemsize == 4})
    _gate("ob5_mynn_ddmf_qcn", words)
