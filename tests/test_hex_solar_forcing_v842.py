"""solar_tsi_opt and alb_sol on the MPAS v8.4.2 suite route (woof.hex.mpasphys.solar_forcing_v842).

* the keys are the WRF route's, judged by its own checks; off, however it is spelled, is the route as before;
* a TSI series that misses the run is refused before the first step, and a call's words are scaled by the WRF
  route's own rule (SolarVariability.scale), the zenith cosine excepted;
* the sun-angle albedo runs before the shortwave slot and brackets Noah alone; its words are the source-pinned
  Fortran's host twin's (tests/test_solar_albedo.py) at the shortwave call's own cosine.
"""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from tests.conftest import requires_gpu
from tests.test_hex_swint_v842 import _driver, _layout, _Provider, _route, NC
from woof.hex.mpasphys import solar_forcing_v842 as sf

F = np.float32


def _csv(tmp_path):
    path = tmp_path / "tsi.csv"
    path.write_text("date,tsi\n2026-06-20,1360.0\n2026-06-21,1361.0\n2026-06-22,1363.0\n")
    return path


def test_the_keys_select_the_forcing(tmp_path):
    plain = _route([])
    for off in (["solar_tsi_opt=0"], ["alb_sol=0"], ["alb_sol=0", "solar_tsi_opt=0"]):
        assert _route(off).receipt() == plain.receipt()
    assert plain.solar_tsi is None and "solar_tsi" not in plain.receipt() and not sf.packages(plain)
    path = _csv(tmp_path)
    on = _route(["solar_tsi_opt=1", f"solar_tsi_source={path}", "solar_tsi_mode=relative"])
    assert on.receipt()["solar_tsi"] == dict(solar_tsi_opt=1, solar_tsi_source=str(path), solar_tsi_mode="relative")
    albedo = _route(["alb_sol=1", "swint_opt=1"])
    assert str(albedo.service_backends["solar_albedo"]) == str(albedo.service_backends["swint_sw"]) == "hex-cuda"


@pytest.mark.parametrize("physics, message", [
    (["solar_tsi_opt=1"], "needs solar_tsi_source"),
    (["solar_tsi_source=x.csv"], "would do nothing"),
    (["solar_tsi_opt=1", "solar_tsi_source=x.csv", "solar_tsi_mode=other"], "must be 'absolute'"),
    (["solar_tsi_opt=1", "solar_tsi_source=x.csv", "swint_opt=2"], "FARMS recomputes"),
    (["solar_tsi_opt=1", "solar_tsi_source=x.csv", "config_radt_sw_scheme=off"], "RRTMG shortwave"),
    (["alb_sol=2"], "sun-angle"),
    (["alb_sol=1", "config_alb_sol_backend=off"], "give one of them"),
    (["alb_sol=1", "config_radt_sw_scheme=off"], "RRTMG shortwave's calls"),
    (["alb_sol=1", "config_sfc_albedo=.false."], "config_sfc_albedo = true"),
])
def test_what_the_forcing_cannot_serve_is_refused(physics, message):
    with pytest.raises(ValueError, match=message):
        _route(physics)


def test_an_eclipse_goes_with_the_forcing_but_not_with_a_shortwave_formed_between_calls(tmp_path):
    """The eclipse dims RRTMG's solar input and the TSI factor scales its output, so the two multiply."""
    on = _route(["solar_tsi_opt=1", f"solar_tsi_source={_csv(tmp_path)}", "alb_sol=1", "ra_sw_eclipse=1"])
    assert on.solar_tsi is not None and on.wrf_radiation.eclipse
    assert str(on.service_backends["solar_albedo"]) == "hex-cuda"
    for physics, service in (("swint_opt=1", "swint_sw"), ("swint_opt=2", "farms_sw"),
                             ("couple_farms=.true.", "farms_")):
        extra = ["swint_opt=2"] if service == "farms_" else []
        with pytest.raises(ValueError, match=service):
            _route(["ra_sw_eclipse=1", physics, *extra])


def test_mpas_own_shortwave_is_refused(tmp_path):
    native = "config_radt_sw_backend=native-cpu"
    assert str(_route([native]).backends["radiation_sw"]) == "native-cpu"
    with pytest.raises(ValueError, match="needs radiation_sw on hex-cuda"):
        _route(["solar_tsi_opt=1", f"solar_tsi_source={_csv(tmp_path)}", native])
    with pytest.raises(ValueError, match="alb_sol=1 needs radiation_sw on hex-cuda"):
        _route(["alb_sol=1", native])


def _session(path, stop, mode="absolute"):
    stamp = lambda text: SimpleNamespace(stamp=lambda: text)
    clock = SimpleNamespace(start_time=stamp("2026-06-21_00:00:00"), stop_time=stamp(stop))
    return SimpleNamespace(config=SimpleNamespace(solar_tsi=sf.TsiConfig(str(path), mode)),
                           native=SimpleNamespace(clock_state=clock))


def test_the_series_is_read_on_mpas_clock_and_must_cover_the_run(tmp_path):
    from woof.spacewx.solar_irradiance import SolarForcingError
    path = _csv(tmp_path)
    session = _session(path, "2026-06-22_12:00:00")
    held = sf.variability(session)
    assert held is sf.variability(session) and held.start_time == datetime(2026, 6, 21)
    assert held.factor(12 * 3600.0) == pytest.approx(1361.0 / 1370.0)
    assert held.factor(24 * 3600.0) == pytest.approx(1362.0 / 1370.0)
    with pytest.raises(SolarForcingError, match="outside"):
        sf.variability(_session(path, "2026-06-25_00:00:00"))
    assert sf.variability(SimpleNamespace(config=SimpleNamespace())) is None
    native = SimpleNamespace(config=session.config, native=SimpleNamespace())
    with pytest.raises(ValueError, match="ported framework's clock"):
        sf.variability(native)


def test_a_gap_inside_the_run_is_refused_at_the_start(tmp_path):
    """Both ends of the run are covered; the days between are not."""
    from woof.spacewx.solar_irradiance import SolarForcingError
    path = tmp_path / "gap.csv"
    path.write_text("2026-06-20,1360.0\n2026-06-21,1361.0\n2026-06-25,1363.0\n2026-06-26,1363.0\n")
    for stop in ("2026-06-25_12:00:00", "2026-06-26_06:00:00"):
        with pytest.raises(SolarForcingError, match="4-day gap"):
            sf.variability(_session(path, stop))
    assert sf.variability(_session(path, "2026-06-21_12:00:00")).factor(0.0) > 0     # a gap after the run



def test_a_resumed_run_takes_the_straight_runs_irradiance(tmp_path):
    """A continuation's call.time_seconds runs on from the original start; the factor is the MPAS clock's instant."""
    from woof.hex.mpasphys.framework_calendar_v842 import PhysicsClock
    path, stop = _csv(tmp_path), "2026-06-22_12:00:00"

    def at(start, steps):
        clock = PhysicsClock(start=start, stop=stop, dt=600.0)
        for _ in range(steps):
            clock.advance()
        session = SimpleNamespace(config=_session(path, stop).config, native=SimpleNamespace(clock_state=clock))
        since_original_start = (datetime.strptime(start, "%Y-%m-%d_%H:%M:%S") - datetime(2026, 6, 21)).total_seconds()
        call = SimpleNamespace(time_seconds=since_original_start + steps * 600.0)
        return sf.call_factor(session, call)

    assert at("2026-06-21_00:00:00", 144 + 6) == at("2026-06-22_00:00:00", 6) != at("2026-06-21_00:00:00", 6)


def test_correct_modes_own_sun_is_not_lowered_twice(tmp_path):
    """RP14's sun is 1361 W m-2, not MPAS's 1370: an absolute series of 1361 leaves it as it is."""
    session, stop = _session(_csv(tmp_path), "2026-06-22_12:00:00"), 12 * 3600.0
    session.native.clock_state.elapsed = stop
    assert sf.call_factor(session, SimpleNamespace(corrections=())) == pytest.approx(1361.0 / 1370.0)
    assert sf.call_factor(session, SimpleNamespace(corrections=("RP14",))) == pytest.approx(1.0)


def test_a_calls_words_are_scaled_as_the_wrf_route_scales_them(tmp_path):
    from woof.core.physics import RadiationResult
    held = sf.variability(_session(_csv(tmp_path), "2026-06-22_12:00:00"))
    rng = np.random.default_rng(1)
    row = lambda: rng.uniform(0, 1000, 50).astype(F)
    out = dict(swdnb=row(), gsw=row(), swddir=row(), swddif=row(), rthratensw=row() * F(1e-7), coszr=row(),
               taod5502d=row())
    wrf = RadiationResult(rthratensw=out["rthratensw"].copy(), rthratenlw=None, glw=None, swdown=out["swdnb"].copy(),
                          gsw=out["gsw"].copy(), swddir=out["swddir"].copy(), swddif=out["swddif"].copy())
    got = sf.scale_shortwave(out, held.factor(3600.0))
    held.scale(wrf, 3600.0)
    for name, want in dict(swdnb=wrf.swdown, gsw=wrf.gsw, swddir=wrf.swddir, swddif=wrf.swddif,
                           rthratensw=wrf.rthratensw, coszr=out["coszr"], taod5502d=out["taod5502d"]).items():
        assert np.array_equal(got[name], want), name
    assert not np.array_equal(got["swdnb"], out["swdnb"])


def test_the_albedo_runs_before_the_shortwave_and_brackets_noah_alone():
    plain, on = _driver({})(), _driver({"config_alb_sol_backend": "hex-cuda", "config_radt_sw_backend": "hex-cuda"})()
    for step, (ops, before) in enumerate(zip(on, plain)):
        assert ("solar_albedo" in ops) == ("radiation_sw" in ops) == (step == 0)
        if step == 0:
            assert ops[ops.index("solar_albedo") + 1] == "allocate_radiation_sw"
        start, stop = ops.index("solar_albedo_land"), ops.index("solar_albedo_land_end")
        assert "land_surface" in ops[start:stop] and "seaice" not in ops[start:stop]
        assert [op for op in ops if not op.startswith("solar_albedo")] == before


def test_slope_radiation_and_the_albedo_bracket_noah_together():
    """slope_rad moves swdnb and gsw, alb_sol the background: both are in place for Noah, and both are put back."""
    services = {"config_alb_sol_backend": "hex-cuda", "config_radt_sw_backend": "hex-cuda"}
    for ops in _driver(services, topo_shortwave={"slope_rad": 1, "topo_shading": 0, "shadlen": 25000.0})():
        noah = ops.index("land_surface")
        for before, after in (("solar_albedo_land", "solar_albedo_land_end"), ("topo_sw_adjust", "topo_sw_restore")):
            assert ops.index(before) < noah < ops.index(after)


def test_the_background_is_restart_state_only_with_the_service():
    from woof.hex.mpasphys.moving_v842 import carried_rows
    off, on = _layout(), _layout("&hex_mpasphys\n config_alb_sol_backend='hex-cuda'\n/\n")
    names = lambda layout: {(row["pool"], row["name"]) for row in layout.fields}
    assert names(on) ^ names(off) == {("diag_physics", sf.BACKGROUND)}
    assert sf.BACKGROUND in {row["name"] for row in carried_rows(on)}


@requires_gpu
@pytest.mark.gpu
def test_the_albedo_words_are_the_forks_and_noah_gets_the_background():
    import cupy as cp
    from woof.core.solar_albedo import update_solar_albedo_host
    rng = np.random.default_rng(11)
    provider = _Provider(cp, rng)
    n = provider.pools["mesh"]["latCell"].size
    diag = provider.pools["diag_physics"]
    background = rng.uniform(0.08, 0.75, n).astype(F)
    diag[sf.BACKGROUND] = cp.zeros(n, dtype=cp.float32)
    diag[sf.BACKGROUND][NC:] = -7.0
    sfc = provider.pools["sfc_input"] = dict(
        sfc_albbck=cp.asarray(background), xland=cp.asarray(np.where(rng.random(n) < 0.7, 1, 2).astype(F)),
        snow=cp.asarray(np.where(rng.random(n) < 0.2, 5, 0).astype(F)),
        xice=cp.asarray(np.where(rng.random(n) < 0.1, 1, 0).astype(F)),
        ivgtyp=cp.asarray(rng.integers(1, 22, n).astype(np.int32)))
    provider.pools["scalar_state"] = {"dt_radtsw": F(1800.0)}
    provider.native.get_text_field = lambda pool, name: "MODIFIED_IGBP_MODIS_NOAH   "
    session = SimpleNamespace(device_pools=provider)
    calls = sf.SolarAlbedoService(session).callbacks()
    host = {name: cp.asnumpy(value[:NC]) for name, value in sfc.items()}
    twin = dict(host, albedo=cp.asnumpy(diag["sfc_albedo"][:NC]), albbck=host["sfc_albbck"],
                albsol=np.zeros(NC, F), albbcksol=np.zeros(NC, F))
    lit = 0
    for step, seconds in enumerate((0.0, 1800.0, 21600.0, 43200.0)):
        if step == 2:       # a resumed run: a new service on the carried words does not start the background again
            calls = sf.SolarAlbedoService(session).callbacks()
        twin["albedo"] = cp.asnumpy(diag["sfc_albedo"][:NC])
        if step:
            twin["albsol"] = twin["albedo"].copy()
        cosine = cp.asnumpy(provider.cosine(seconds + 900.0))
        update_solar_albedo_host(twin, cosine, initialize=step == 0)
        calls["solar_albedo"](SimpleNamespace(time_seconds=seconds))
        for name, want in ((sf.BACKGROUND, twin["albbcksol"]), ("sfc_albedo", twin["albsol"])):
            assert np.array_equal(cp.asnumpy(diag[name][:NC]), want), (step, name)
        lit += int((twin["albbcksol"] != host["sfc_albbck"]).sum())
        calls["solar_albedo_land"](None)
        assert np.array_equal(cp.asnumpy(sfc["sfc_albbck"][:NC]), twin["albbcksol"])
        calls["solar_albedo_land_end"](None)
        assert np.array_equal(cp.asnumpy(sfc["sfc_albbck"]), background)
        assert (cp.asnumpy(diag[sf.BACKGROUND][NC:]) == -7.0).all()
    assert lit > 50


@requires_gpu
@pytest.mark.gpu
def test_the_albedo_cosine_is_the_shortwave_calls_own():
    """farms_mpas_coszen at the interval's middle against mpas_sw_prep's statements (radians to degrees and back)."""
    import cupy as cp
    provider = _Provider(cp, np.random.default_rng(2))
    lat = cp.asnumpy(provider.pools["mesh"]["latCell"][:NC]).astype(np.float64)
    lon = cp.asnumpy(provider.pools["mesh"]["lonCell"][:NC]).astype(np.float64)
    rad = np.pi / 180
    declin = np.arcsin(np.sin(23.5 * rad) * np.sin(360 / 365 * (171.5 - 80) * rad))
    angle = 15 * ((7200 + 900) / 3600 + lon / rad / 15 - 12) * rad
    want = np.sin(lat) * np.sin(declin) + np.cos(lat) * np.cos(declin) * np.cos(angle)
    assert np.abs(cp.asnumpy(provider.cosine(7200.0 + 900.0)) - want).max() < 2e-5
