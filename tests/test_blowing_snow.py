"""Blowing-snow sublimation (opt-in ``blowing_snow = "dery-yau"``).

Not WRF: woof's own code, written from Dery & Yau (2001, 2002), Rogers &
Yau (1989) and Li & Pomeroy (1997) (woof/core/blowing_snow.py).

* the float64 paper formulas: the sanity value (about 2.8 mm/day at -10 C,
  RHi 0.7, U10 15 m/s), the clamp and the threshold;
* the run door: off by default, refused with a land surface other than
  Noah-MP and in exact mode, admitted with a warning otherwise;
* on the GPU (CUDA or Metal), the kernel against the float64 reference on a
  grid of (U10, T, RHi, p), zero below the threshold, mass conservation
  (snow lost = vapour flux x dt = ACBSSUB), the energy split (lh + hfx
  unchanged, lh rise = Ls x qfx rise), the 0.1 kg m-2 cap, the no-layer
  path, and water/sea-ice columns left alone.
"""
from __future__ import annotations

import itertools
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from woof.core import blowing_snow as bs


def test_sanity_value_at_minus_ten():
    qs = float(bs.sublimation_rate_reference(15.0, 263.15, 0.7, 101325.0))
    assert qs == pytest.approx(2.86, abs=0.02)


def test_rate_grows_with_wind_and_dryness():
    slow = bs.sublimation_rate_reference(10.0, 263.15, 0.7, 101325.0)
    fast = bs.sublimation_rate_reference(20.0, 263.15, 0.7, 101325.0)
    moist = bs.sublimation_rate_reference(15.0, 263.15, 0.95, 101325.0)
    dry = bs.sublimation_rate_reference(15.0, 263.15, 0.6, 101325.0)
    assert fast > slow > 0.0 and dry > moist >= 0.0


def test_clamped_at_zero():
    # Far outside the fit (calm, saturated) the cubic is negative.
    raw = bs.sublimation_rate_reference(np.linspace(0, 40, 81), 253.15, 0.999,
                                        80000.0)
    assert np.all(raw >= 0.0)


def test_li_pomeroy_threshold():
    assert float(bs.threshold_li_pomeroy(263.15)) == pytest.approx(
        9.43 - 1.8 + 0.33)
    assert float(bs.threshold_li_pomeroy(263.15, wet=True)) == 9.9


# ---------------------------------------------------------------------------
# The run door
def test_off_by_default():
    from woof.config import RunConfig
    assert RunConfig.__dataclass_fields__["blowing_snow"].default == "off"


def _cfg(lsm=4, value="dery-yau", corrected=True):
    from woof import correct_mode
    keys = {key: corrected for c in correct_mode.CORRECTIONS for key in c.keys}
    return SimpleNamespace(blowing_snow=value, sf_surface_physics=lsm, **keys)


def test_refused_without_noahmp():
    from woof.config import ConfigurationRefused, _validate_blowing_snow
    with pytest.raises(ConfigurationRefused, match="sf_surface_physics = 4"):
        _validate_blowing_snow(_cfg(lsm=2))


def test_refused_in_exact_mode():
    from woof.config import ConfigurationRefused, _validate_blowing_snow
    with pytest.raises(ConfigurationRefused, match="exact mode"):
        _validate_blowing_snow(_cfg(corrected=False))


def test_refused_unknown_value():
    from woof.config import ConfigurationRefused, _validate_blowing_snow
    with pytest.raises(ConfigurationRefused, match="choices"):
        _validate_blowing_snow(_cfg(value="pbsm"))


def test_admitted_with_noahmp_in_correct_mode():
    from woof import correct_mode
    from woof.config import _validate_blowing_snow
    if correct_mode.STRICT:
        pytest.skip("a strict WRF process refuses it by design")
    _validate_blowing_snow(_cfg())
    _validate_blowing_snow(_cfg(lsm=2, value="off", corrected=False))


# ---------------------------------------------------------------------------
# The kernel, on the device
DT = 60.0


def _fields(cp, *, u, t, rhi, p, isnow=-1, ice=50.0, liq=0.0, dz=0.2,
            xland=1.0, xice=0.0, snowh=None, snow=None):
    n = len(u)
    shape = (1, n)
    t = np.asarray(t, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    q2 = np.asarray(rhi) * bs.qsi_dery_yau(t, p)
    snice = np.zeros((3, 1, n))
    snliq = np.zeros((3, 1, n))
    zsnso = np.zeros((7, 1, n))
    top = isnow + 3
    if isnow < 0:
        snice[top:, 0, :] = ice
        snliq[top, 0, :] = liq
        depth = 0.0
        for s in range(top, 3):
            depth -= dz
            zsnso[s, 0, :] = depth
        for k, zsoil in enumerate((-0.1, -0.4, -1.0, -2.0)):
            zsnso[3 + k, 0, :] = depth + zsoil
    layers = max(-isnow, 0)
    sneqv = ice * layers + liq if snow is None else snow
    depth_total = dz * layers if snowh is None else snowh
    f = {
        "snow": np.full(shape, sneqv), "snowh": np.full(shape, depth_total),
        "isnowxy": np.full(shape, isnow, dtype=np.int32),
        "snicexy": snice, "snliqxy": snliq, "zsnsoxy": zsnso,
        "t2": t.reshape(shape), "q2": q2.reshape(shape),
        "psfc": p.reshape(shape),
        "u10": np.asarray(u, dtype=np.float64).reshape(shape),
        "v10": np.zeros(shape), "xland": np.full(shape, xland),
        "xice": np.full(shape, xice), "qfx": np.full(shape, 1.0e-6),
        "hfx": np.full(shape, -20.0), "lh": np.full(shape, 2.5),
    }
    return {k: cp.asarray(np.ascontiguousarray(
        v, dtype=np.int32 if k == "isnowxy" else np.float32)) for k, v in f.items()}


def _host(fields):
    return {k: np.asarray(v.get() if hasattr(v, "get") else v,
                          dtype=np.float64) for k, v in fields.items()}


@requires_gpu
@pytest.mark.gpu
def test_kernel_matches_the_float64_reference():
    import cupy as cp
    grid = list(itertools.product(
        (8.0, 11.0, 15.0, 20.0, 25.0), (243.15, 253.15, 263.15, 271.15),
        (0.5, 0.7, 0.9), (70000.0, 85000.0, 101325.0)))
    u, t, rhi, p = (np.array(c) for c in zip(*grid))
    f = _fields(cp, u=u, t=t, rhi=rhi, p=p)
    before = _host(f)
    bs.step(f, dt=DT)
    after = _host(f)
    # The float32 inputs as the kernel sees them.
    t32 = before["t2"][0]
    p32 = before["psfc"][0]
    rhi32 = before["q2"][0] / bs.qsi_dery_yau(t32, p32)
    u32 = before["u10"][0]
    want = bs.sublimation_rate_reference(u32, t32, rhi32, p32) * DT / 86400.0
    want = np.where(u32 > bs.threshold_li_pomeroy(t32), want, 0.0)
    got = after["acbssub"][0]
    assert np.count_nonzero(want) > len(grid) // 2
    np.testing.assert_allclose(got, want, rtol=2e-4, atol=1e-9)


@requires_gpu
@pytest.mark.gpu
def test_zero_below_threshold_and_off_saturation():
    import cupy as cp
    ut = float(bs.threshold_li_pomeroy(263.15))
    f = _fields(cp, u=[ut - 0.05, ut - 1.0, 15.0, 15.0, 15.0],
                t=[263.15, 263.15, 263.15, 274.0, 263.15],
                rhi=[0.7, 0.7, 1.02, 0.7, 0.7], p=[101325.0] * 5)
    before = _host(f)
    bs.step(f, dt=DT)
    after = _host(f)
    np.testing.assert_array_equal(after["acbssub"][0, :4], 0.0)
    for name in ("snow", "snicexy", "qfx", "hfx", "lh"):
        np.testing.assert_array_equal(after[name][..., :4], before[name][..., :4])
    assert after["acbssub"][0, 4] > 0.0


@requires_gpu
@pytest.mark.gpu
def test_wet_snow_uses_the_wet_threshold():
    import cupy as cp
    f = _fields(cp, u=[9.5, 10.5], t=[263.15] * 2, rhi=[0.7] * 2,
                p=[101325.0] * 2, liq=1.0)
    bs.step(f, dt=DT)
    got = _host(f)["acbssub"][0]
    assert got[0] == 0.0 and got[1] > 0.0


@requires_gpu
@pytest.mark.gpu
def test_mass_and_energy_close():
    import cupy as cp
    f = _fields(cp, u=[12.0, 18.0, 25.0], t=[258.15, 263.15, 268.15],
                rhi=[0.6, 0.7, 0.8], p=[90000.0, 95000.0, 101325.0],
                isnow=-2, ice=30.0, dz=0.1)
    before = _host(f)
    bs.step(f, dt=DT)
    after = _host(f)
    dm = after["acbssub"][0]
    assert np.all(dm > 0.0)
    lost = before["snow"][0] - after["snow"][0]
    # float32 differences of a 60 kg m-2 pack: a few ulp of 60
    np.testing.assert_allclose(lost, dm, rtol=0, atol=1e-5)
    top = 1  # isnow = -2: the top layer is slot 1
    np.testing.assert_allclose(
        before["snicexy"][top, 0] - after["snicexy"][top, 0], dm, rtol=0,
        atol=5e-6)
    np.testing.assert_array_equal(after["snicexy"][2], before["snicexy"][2])
    dq = after["qfx"][0] - before["qfx"][0]
    np.testing.assert_allclose(dq * DT, dm, rtol=1e-4)
    dlh = after["lh"][0] - before["lh"][0]
    dhfx = after["hfx"][0] - before["hfx"][0]
    np.testing.assert_allclose(dlh, bs.LS * dq, rtol=1e-4)
    np.testing.assert_allclose(dlh + dhfx, 0.0, atol=1e-4)
    # Thickness at the layer's ice density, and every interface below rises.
    ddz = before["snowh"][0] - after["snowh"][0]
    np.testing.assert_allclose(ddz, 0.1 * dm / 30.0, rtol=1e-3, atol=1e-7)
    for s in range(top, 7):
        np.testing.assert_allclose(after["zsnsoxy"][s, 0] - before["zsnsoxy"][s, 0],
                                   ddz, rtol=1e-3, atol=1e-6)


@requires_gpu
@pytest.mark.gpu
def test_cap_keeps_a_tenth_and_no_layer_path():
    import cupy as cp
    # A long step against a thin top layer: capped at its ice less 0.1.
    f = _fields(cp, u=[25.0], t=[263.15], rhi=[0.5], p=[101325.0],
                ice=0.15, dz=0.001)
    bs.step(f, dt=86400.0)
    after = _host(f)
    assert after["snicexy"][2, 0, 0] == pytest.approx(0.1, abs=1e-6)
    assert after["acbssub"][0, 0] == pytest.approx(0.05, abs=1e-6)
    # No layers: SNEQV and SNOWH fall in proportion.
    f = _fields(cp, u=[20.0], t=[263.15], rhi=[0.7], p=[101325.0], isnow=0,
                snow=2.0, snowh=0.02)
    bs.step(f, dt=DT)
    after = _host(f)
    dm = after["acbssub"][0, 0]
    assert dm > 0.0
    assert after["snow"][0, 0] == pytest.approx(2.0 - dm, rel=1e-6)
    assert after["snowh"][0, 0] == pytest.approx(0.02 * (2.0 - dm) / 2.0, rel=1e-5)


@requires_gpu
@pytest.mark.gpu
def test_water_sea_ice_and_bare_columns_untouched():
    import cupy as cp
    for kwargs in (dict(xland=2.0), dict(xice=0.9), dict(isnow=0, snow=0.05)):
        f = _fields(cp, u=[20.0], t=[263.15], rhi=[0.6], p=[101325.0], **kwargs)
        before = _host(f)
        bs.step(f, dt=DT)
        after = _host(f)
        assert after["acbssub"][0, 0] == 0.0
        for name in before:
            np.testing.assert_array_equal(after[name], before[name])


# ---------------------------------------------------------------------------
# Short Noah-MP forecasts with it on: the WRF route and hex R1
_START = __import__("datetime").datetime(2026, 1, 15, 12, 0, 0)


def _cold_wrf_route(blowing_snow, *, nx=5, ny=3):
    """A cold, dry, windy Noah-MP case over a 30 cm snowpack (land columns,
    the last column water), the dycore stepping it."""
    import cupy as cp
    from woof.config import RunConfig
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.moist import init_moist_balanced
    from woof.core.physics import DECLARED_CONSTANT_GLW_WM2, initialize_physics
    cfg = RunConfig(nx=nx, ny=ny, nz=30, dx=3000.0, dy=3000.0, ztop=16000.0,
                    dt=12.0, run_seconds=0.0, time_step_sound=4, moist=True,
                    mp_physics=6, sf_sfclay_physics=1, sf_surface_physics=4,
                    bl_pbl_physics=1, bldt=0.0, ra_physics=0,
                    blowing_snow=blowing_snow)
    coord = make_vertical_coord(cfg.nz, stretch=2.0)
    base = make_base_state(coord, lambda z: 262.0 + 0.004 * np.asarray(z, np.float64),
                           p_surf=cfg.p_surf, ztop=cfg.ztop)
    state = init_moist_balanced(cfg, coord, base,
                                lambda z: 0.0008 + 0.0 * np.asarray(z, np.float64))
    state.u[...] = cp.float32(24.0)
    landmask = np.ones((ny, nx))
    landmask[:, -1] = 0.0
    land = landmask == 1.0
    tsk = np.where(land, 258.0, 272.0)
    soil_t = np.stack([tsk - 0.5, tsk, tsk + 1.0, tsk + 2.0])
    soil_m = np.where(land[None], 0.25, 1.0) * np.ones((4, ny, nx))
    driver = initialize_physics(
        state, cfg, landmask=landmask, tsk=tsk, soil_temperature=soil_t,
        soil_moisture=soil_m, liquid_moisture=soil_m,
        ivgtyp=np.where(land, 10, 17), isltyp=np.where(land, 6, 14),
        vegfra=20.0, tmn=272.0, swdown=0.0, glw=DECLARED_CONSTANT_GLW_WM2,
        pblh=500.0, snow=np.where(land, 90.0, 0.0),
        snow_depth=np.where(land, 0.30, 0.0), xice=0.0,
        noahmp_start_time=_START,
        noahmp_latitude=np.full((ny, nx), 60.0),
        noahmp_longitude=np.full((ny, nx), 10.0))
    return state, cfg, driver


@requires_gpu
@pytest.mark.gpu
def test_wrf_route_noahmp_forecast_with_blowing_snow():
    import cupy as cp
    from woof.core.dycore import stability_report, step
    runs = {}
    for choice in ("off", "dery-yau"):
        state, cfg, driver = _cold_wrf_route(choice)
        for _ in range(6):
            step(state, cfg)
            assert not stability_report(state, cfg)["nan"]
        runs[choice] = (cfg, {k: cp.asnumpy(v).copy() for k, v in driver.fields.items()
                              if k in ("snow", "snowh", "qfx", "lh", "hfx", "acbssub",
                                       "snicexy", "u10", "t2")})
    off, on = runs["off"][1], runs["dery-yau"][1]
    assert "acbssub" not in off            # off allocates nothing
    land = (slice(None), slice(0, -1))
    acc = on["acbssub"]
    assert np.all(np.isfinite(acc)) and float(acc[land].min()) > 0.0, (
        on["u10"], on["t2"])
    np.testing.assert_array_equal(acc[:, -1], 0.0)
    # The pack lost about what blew off (Noah-MP's own surface
    # sublimation moves with the changed state, so not to round-off).
    lost = off["snow"][land] - on["snow"][land]
    assert float(lost.min()) > 0.5 * float(acc[land].min())
    for name in ("snow", "snowh", "qfx", "lh", "hfx", "snicexy"):
        assert np.all(np.isfinite(on[name])), name


@requires_gpu
@pytest.mark.gpu
def test_hex_r1_noahmp_forecast_with_blowing_snow():
    import cupy as cp
    import mpas_column_physics_cases as cases
    from woof.core import mpas_column_suite as suite
    ncol = 6
    seams = {}
    for choice in ("off", "dery-yau"):
        physics = dict(suite.MPAS_DEFAULT_PHYSICS, blowing_snow=choice)
        extra = {"tsk": np.full(ncol, 258.0, np.float32),
                 "tmn": np.full(ncol, 268.0, np.float32),
                 "snow": np.full(ncol, 90.0, np.float32),
                 "snow_depth": np.full(ncol, 0.30, np.float32),
                 "soil_temperature": np.full((4, ncol), 260.0, np.float32)}
        seam = cases.build(physics, ncol=ncol, extra_surface=extra)
        fields, species = cases.profile(cp, seam.plan, ncol)
        z = 0.5 * (fields["z_interface"][:-1] + fields["z_interface"][1:])
        exner = (fields["pressure"] / 1.0e5) ** (287.0 / 1004.0)
        theta = ((262.0 - 0.004 * z) / exner).astype(cp.float32)
        species["qv"][...] = cp.float32(0.0008)
        u = cp.full_like(fields["u"], 24.0)
        for _ in range(4):
            seam.run_phase1(
                dt=cases.DT, u=u, v=fields["v"], theta=theta,
                pressure=fields["pressure"],
                pressure_interface=fields["pressure_interface"],
                z_interface=fields["z_interface"], w=fields["w"],
                rho_dry=fields["rho_dry"], species=species)
            seam.run_phase2(
                theta=theta, pressure=fields["pressure"],
                z_interface=fields["z_interface"], w=fields["w"],
                rho_dry=fields["rho_dry"], species=species)
            assert bool(cp.all(cp.isfinite(theta)))
        seams[choice] = {k: cp.asnumpy(v).copy() for k, v in seam._driver.fields.items()
                         if k in ("snow", "acbssub", "qfx", "u10", "t2")}
    off, on = seams["off"], seams["dery-yau"]
    assert "acbssub" not in off
    assert float(on["acbssub"].min()) > 0.0, (on["u10"], on["t2"])
    assert float((off["snow"] - on["snow"]).min()) > 0.0
