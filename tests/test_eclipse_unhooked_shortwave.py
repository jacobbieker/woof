"""Correct-mode finding FQ32: the eclipse dims the shortwave schemes WRF hands no obscuration.

WRF 4.8.1's radiation_driver (module_radiation_driver.F) passes ``obscur``
to SWRAD, GSFCSWRAD, goddardrad and RRTMG_SWRAD only.  CAM (ra_sw_physics =
3), FLG (7), RRTMG-K (14) and GFDL Eta (99) take none, so WRF radiates the
full sun under the shadow there.  WOOF's driver dims them after the call
(woof.eclipse_windows.EclipseRadiation.apply); that is the correction, on
in correct mode.  Exact mode (``eclipse_dims_every_shortwave = False``, or
``--physics-correct-skip FQ32``) leaves their words as the scheme computed
them: the same words as the run without an eclipse.

THE BREAKAGE THIS PREVENTS
--------------------------
* Exact mode dimming a scheme WRF does not dim (its words would not be WRF's).
* The key reaching a scheme WRF does dim (Dudhia, GSFC, Goddard, RRTMG):
  those keep their eclipse in both modes.
* Correct mode moving away from the dimming every earlier release applied.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu

from woof import correct_mode
from woof.eclipse_windows import undimmed_shortwave

KEY = "eclipse_dims_every_shortwave"


def _cfg(sw, on, lw=None, eclipse=1):
    return SimpleNamespace(ra_physics=0, ra_lw_physics=sw if lw is None else lw,
                           ra_sw_physics=sw, ra_sw_eclipse=eclipse, **{KEY: on})


def test_the_scope_is_the_schemes_wrf_hands_no_obscur():
    assert correct_mode.ECLIPSE_UNHOOKED_SW == (3, 7, 14, 99)
    assert correct_mode.FINDING_BY_KEY[KEY] == "FQ32"
    for sw in (3, 7, 14, 99):
        assert correct_mode.key_in_scope(KEY, {"ra_sw_physics": sw, "ra_sw_eclipse": 1})
        assert not correct_mode.key_in_scope(KEY, {"ra_sw_physics": sw, "ra_sw_eclipse": 0})
        # the aggregate spelling names the same scheme
        assert correct_mode.key_in_scope(KEY, {"ra_physics": sw, "ra_sw_physics": -1})
        # a header written before the key ran the dimming there
        assert correct_mode.absent_value(KEY, {"ra_sw_physics": sw}) is True
        assert undimmed_shortwave(_cfg(sw, False)) is True
        assert undimmed_shortwave(_cfg(sw, True)) is False
    for sw in (0, 1, 2, 4, 5, 90):
        assert not correct_mode.key_in_scope(KEY, {"ra_sw_physics": sw, "ra_sw_eclipse": 1})
        assert correct_mode.absent_value(KEY, {"ra_sw_physics": sw}) is False
        assert undimmed_shortwave(_cfg(sw, False, lw=1 if sw else 0)) is False


def test_exact_mode_and_the_skip_leave_the_dimming_off():
    assert correct_mode.resolve("exact").settings[KEY] is False
    assert correct_mode.resolve("correct").settings[KEY] is True
    assert correct_mode.resolve("correct", ["FQ32"]).settings[KEY] is False


#: Per-scheme settings the scheme itself requires (RRTMG-K: WRF's O3DATA
#: profile ozone and a microphysics with cloud species).
_SCHEME = {3: {}, 7: {}, 14: dict(o3input=2), 99: {}}


def _radiate(cp, sw, *, on, eclipse=1):
    """One radiation call at Dallas inside the 2024-04-08 eclipse window, on
    the small full-physics state of test_restart._physics_state (Morrison,
    SFCLAY/Noah/YSU, mixed land/water, a cloud layer).  ``cp`` is the device
    module the test imported."""
    from test_eclipse_composed_radiation import LAT, LON, START
    from woof.config import RunConfig
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.moist import init_moist_balanced
    from woof.core.physics import _prepare_atmosphere, initialize_physics
    from woof.core.state import adopt_wrf_theta_carrier

    cfg = RunConfig(nx=6, ny=4, nz=16, dx=2000.0, dy=2000.0, ztop=16000.0,
                    dt=10.0, run_seconds=600.0, time_step_sound=4, moist=True,
                    mp_physics=10, sf_sfclay_physics=1, sf_surface_physics=2,
                    bl_pbl_physics=1, cu_physics=0, ra_physics=0,
                    ra_lw_physics=sw, ra_sw_physics=sw, ra_sw_eclipse=eclipse,
                    **_SCHEME[sw], **{KEY: on})
    coord = make_vertical_coord(cfg.nz)
    base = make_base_state(coord, lambda z: 298.0 + 0.004 * np.asarray(z, np.float64),
                           p_surf=cfg.p_surf, ztop=cfg.ztop)
    state = init_moist_balanced(cfg, coord, base,
                                lambda z: 0.011 * np.exp(-np.asarray(z, np.float64) / 2400.0))
    state.qc[2:6] = cp.float32(4.e-4)
    adopt_wrf_theta_carrier(state)
    landmask = np.ones((cfg.ny, cfg.nx), np.float64)
    landmask[:, -1] = 0.0
    tsk = np.where(landmask == 1.0, 299.0, 296.0)
    soil_t = np.stack([tsk - 0.5, tsk - 1.0, tsk - 1.5, tsk - 2.0])
    soil_m = np.full((4, cfg.ny, cfg.nx), 0.31)
    soil_m[:, landmask == 0.0] = 1.0
    driver = initialize_physics(
        state, cfg, landmask=landmask, tsk=tsk, soil_temperature=soil_t,
        soil_moisture=soil_m, liquid_moisture=soil_m,
        ivgtyp=np.where(landmask, 10, 17), isltyp=np.where(landmask, 6, 14),
        vegfra=55.0, tmn=286.0, swdown=450.0, glw=310.0, pblh=700.0,
        radiation_start_time=START,
        radiation_latitude=np.full((cfg.ny, cfg.nx), LAT),
        radiation_longitude=np.full((cfg.ny, cfg.nx), LON))
    obscur = None
    if eclipse:
        assert driver.eclipse is not None, "the run window must contain the eclipse"
        assert not getattr(driver.radiation_callable, "native_eclipse", False)
        driver.eclipse.update(state, cfg, driver.radiation_callable)
        obscur = cp.asnumpy(driver.eclipse.geometry.obscuration).copy()
    else:
        assert driver.eclipse is None
    driver._run_radiation(_prepare_atmosphere(state), state, cfg)
    names = ("swdown", "gsw", "swddir", "swddif", "swddni", "rswtoa", "swupt",
             "swdnt", "swupb", "swdnb", "swuptc", "swdntc", "swupbc", "swdnbc")
    out = {name: cp.asnumpy(driver.fields[name]).copy()
           for name in names if name in driver.fields}
    out["rthratensw"] = cp.asnumpy(driver.rthratensw).copy()
    out["rthraten"] = cp.asnumpy(driver.rthraten).copy()
    ecobsc = cp.asnumpy(driver.fields["ecobsc"]).copy() if eclipse else None
    return out, obscur, ecobsc


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("sw", (3, 7, 14, 99))
def test_exact_mode_is_the_undimmed_scheme_and_correct_mode_dims(sw):
    """Exact mode: every shortwave word equals the no-eclipse run's (WRF's
    driver hands these schemes no obscur, so its fluxes are the scheme's
    own).  Correct mode: SWDOWN is that times 1 - obscur, as before FQ32."""
    if sw == 3:
        from woof.core.cam3 import metal_refusal
        if metal_refusal() is not None:
            pytest.skip("strict-numerics CAM radiation is refused on Metal by name (woof/core/cam3.py)")
    import cupy as cp
    clear, _, _ = _radiate(cp, sw, on=False, eclipse=0)
    exact, obscur, ecobsc = _radiate(cp, sw, on=False)
    corrected, obscur_c, _ = _radiate(cp, sw, on=True)
    assert 0.3 < float(obscur.min()) and float(obscur.max()) < 0.97, obscur
    assert obscur_c.tobytes() == obscur.tobytes()
    # The obscuration is still published (WRF copies obscur out either way).
    assert ecobsc.tobytes() == obscur.tobytes()
    # on the domain's (ny, nx), also for FLG, whose adapter holds flat columns
    assert ecobsc.shape == clear["swdown"].shape
    assert set(exact) == set(clear) and {"swdown", "rthratensw"} <= set(exact)
    for name in clear:
        assert exact[name].tobytes() == clear[name].tobytes(), name
    day = clear["swdown"] > 0.0
    assert day.all(), "every column is sunlit at this time and place"
    ratio = corrected["swdown"][day] / clear["swdown"][day]
    np.testing.assert_allclose(ratio, 1.0 - obscur[day], rtol=2e-5)
