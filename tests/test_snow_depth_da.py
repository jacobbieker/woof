"""Snow-depth DA (woof/ingest/snow_depth_da.py): the OI, its QC, and the opt-in seams."""

from __future__ import annotations

import json
import math
from argparse import Namespace
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from woof.ingest import snow_depth_da as da
from woof.obs import snow_ice_verif as verif

VALID = datetime(2026, 2, 1, 12, tzinfo=timezone.utc)
SB2, SO2 = da.PARAMS["sigma_b_m"] ** 2, da.PARAMS["sigma_o_m"] ** 2


def _grid(n=41, step=0.1, lat0=60.0, lon0=10.0):
    lat, lon = np.meshgrid(lat0 + step * (np.arange(n) - n // 2), lon0 + step * (np.arange(n) - n // 2),
                           indexing="ij")
    return lat, lon


def _obs(lat, lon, depth, elev=None, sid=None, times=None):
    lat = np.atleast_1d(np.asarray(lat, float))
    n = lat.size
    return {"station_id": np.asarray(sid if sid is not None else [f"s{i}" for i in range(n)]),
            "lat": lat, "lon": np.atleast_1d(np.asarray(lon, float)),
            "elev": np.atleast_1d(np.asarray(elev if elev is not None else np.zeros(n), float)),
            "time": np.asarray(times if times is not None else [np.datetime64("2026-02-01T12:00:00")] * n,
                               dtype="datetime64[s]"),
            "snow_depth": np.atleast_1d(np.asarray(depth, float)),
            "weather": np.full(n, np.nan), "ptype": np.full(n, -1, np.int8)}


def _reader(wis2):
    calls = []

    def read(start, end, bbox):
        calls.append((start, end, bbox))
        return wis2
    read.calls = calls
    return read


def _analyse(lat, lon, b, obs, **kw):
    o = da.nearest_per_station(obs, VALID)
    return da.analyse(lat=lat, lon=lon, elev=kw.pop("elev", np.zeros_like(lat)), land=kw.pop("land", np.ones(lat.shape, bool)),
                      depth_b=b, obs=o, spacing_m=kw.pop("spacing_m", 11000.0), **kw)


def test_the_taper_and_correlation():
    c = 0.5 * da.PARAMS["cutoff_m"]
    assert da.gaspari_cohn(0.0, c) == 1.0
    assert da.gaspari_cohn(2 * c, c) == pytest.approx(0.0, abs=1e-15)
    assert da.gaspari_cohn(3 * c, c) == 0.0
    r = np.linspace(0.0, 2 * c, 401)
    g = da.gaspari_cohn(r, c)
    assert np.all(np.diff(g) <= 1e-15) and np.all(g >= -1e-15)
    # Continuous at z = 1 (the two branches agree).
    assert da.gaspari_cohn(c * (1 - 1e-9), c) == pytest.approx(da.gaspari_cohn(c * (1 + 1e-9), c), abs=1e-8)
    assert da.correlation(0.0, 0.0) == 1.0
    L, h = da.PARAMS["length_m"], da.PARAMS["height_m"]
    assert da.correlation(L, 0.0) == pytest.approx(2 * math.exp(-1) * float(da.gaspari_cohn(L, c)))
    assert da.correlation(0.0, h) == pytest.approx(math.exp(-1))


def test_one_observation_gives_the_textbook_increment():
    lat, lon = _grid()
    b = np.full(lat.shape, 0.10)
    obs = _obs(60.0, 10.0, 0.20)
    a, inc, receipt = _analyse(lat, lon, b, obs)
    centre = (20, 20)
    gain = SB2 / (SB2 + SO2)
    assert inc[centre] == pytest.approx(gain * 0.10, rel=1e-12)
    assert a[centre] == pytest.approx(0.10 + gain * 0.10, rel=1e-12)
    # Elsewhere: the gain times the correlation at the cell's distance.
    p0 = da._unit(60.0, 10.0)
    r = da._arc_m(np.linalg.norm(da._unit(lat, lon) - p0, axis=-1))
    assert np.allclose(inc, gain * 0.10 * da.correlation(r, 0.0), rtol=1e-12, atol=1e-16)
    assert receipt["counts"]["used"] == 1 and receipt["analysis"] == "oi"
    json.dumps(receipt, allow_nan=False)


def test_two_observations_match_a_dense_oi():
    lat, lon = _grid()
    rng = np.random.default_rng(3)
    b = rng.uniform(0.0, 0.3, lat.shape)
    elev = rng.uniform(0.0, 600.0, lat.shape)
    obs = _obs([59.5, 60.3, 60.31], [9.6, 10.4, 10.35], [0.25, 0.05, 0.07], elev=[100.0, 300.0, 350.0])
    a, inc, receipt = _analyse(lat, lon, b, obs, elev=elev)
    # Brute force: H is the nearest cell, B and R dense.
    cells = da._unit(lat, lon).reshape(-1, 3)
    pts = da._unit(obs["lat"], obs["lon"])
    near = np.argmin(np.linalg.norm(cells[None] - pts[:, None], axis=-1), axis=1)
    d = obs["snow_depth"] - b.ravel()[near]
    rij = da._arc_m(np.linalg.norm(pts[:, None] - pts[None], axis=-1))
    big = SB2 * da.correlation(rij, obs["elev"][:, None] - obs["elev"][None]) + SO2 * np.eye(3)
    w = np.linalg.solve(big, d)
    rc = da._arc_m(np.linalg.norm(cells[:, None] - pts[None], axis=-1))
    ref = SB2 * (da.correlation(rc, elev.ravel()[:, None] - obs["elev"][None]) @ w)
    assert np.allclose(inc.ravel(), ref, rtol=0, atol=1e-12)
    assert np.all(a >= 0.0) and receipt["counts"]["used"] == 3


def test_quality_control_and_water_and_land_masks():
    lat, lon = _grid()
    b = np.full(lat.shape, 0.10)
    elev = np.zeros(lat.shape)
    land = np.ones(lat.shape, bool)
    land[:, :5] = False
    obs = _obs([60.0, 60.1, 60.2, 60.0, 70.0, 59.9],
               [10.0, 10.1, 10.2, 9.9, 10.0, 10.1],
               [0.12, 30.0, 0.13, 3.0, 0.1, 0.11],
               elev=[0.0, 0.0, 2000.0, 0.0, 0.0, np.nan])
    a, inc, receipt = _analyse(lat, lon, b, obs, elev=elev, land=land)
    c = receipt["counts"]
    assert (c["used"], c["rejected_gross"], c["rejected_elevation"], c["rejected_first_guess"],
            c["outside_domain"], c["rejected_no_elevation"]) == (1, 1, 1, 1, 1, 1)
    assert np.all(inc[~land] == 0.0) and np.all(a[~land] == b[~land])


def test_depth_never_goes_negative_and_water_follows_density():
    lat, lon = _grid()
    b = np.full(lat.shape, 0.05)
    obs = _obs(60.0, 10.0, 0.0)
    a, _, _ = _analyse(lat, lon, b, obs)
    assert np.all(a >= 0.0)
    depth_b = np.array([0.0, 0.005, 0.5, 0.3])
    swe_b = np.array([0.0, 1.0, 150.0, 60.0])
    depth_a = np.array([0.2, 0.1, 0.6, 0.3])
    w = da.water_from_depth(depth_a, depth_b, swe_b)
    assert w == pytest.approx([40.0, 20.0, 180.0, 60.0])


def test_nearest_report_per_station_wins():
    obs = _obs([60, 60, 60, 61], [10, 10, 10, 11], [0.1, 0.2, np.nan, 0.4], sid=["a", "a", "a", "b"],
               times=["2026-02-01T10:00", "2026-02-01T13:00", "2026-02-01T12:00", "2026-02-01T09:00"])
    o = da.nearest_per_station(obs, VALID)
    assert list(o["station_id"]) == ["a", "b"] and list(o["depth"]) == [0.2, 0.4]


def test_choices_default_off_and_validated(monkeypatch):
    monkeypatch.delenv(da.ENV, raising=False)
    assert da.choice() == ("off", "default")
    monkeypatch.setenv(da.ENV, "OI")
    assert da.choice() == ("oi", da.ENV)
    monkeypatch.setenv(da.ENV, "enkf")
    with pytest.raises(ValueError):
        da.choice()
    monkeypatch.delenv(da.HEX_ENV, raising=False)
    assert da.resolve_hex_choice(None) == ("off", "default")
    assert da.resolve_hex_choice("oi") == ("oi", "--snow-da")


class _Grid:
    def __init__(self, lat, lon):
        self._ll = (lat, lon)

    def latlon_mass(self):
        return self._ll


def test_wrf_seam_off_by_default_and_on_changes_land_near_stations(monkeypatch):
    lat, lon = _grid()
    context = SimpleNamespace(latitude=lat, longitude=lon, valid_time=VALID)
    fields = {"SNOW": np.full(lat.shape, 20.0), "SNOWH": np.full(lat.shape, 0.1),
              "LANDMASK": np.ones(lat.shape)}
    monkeypatch.delenv(da.ENV, raising=False)
    reader = _reader(_obs(60.0, 10.0, 0.2))
    out, receipt = da.apply_snow_da(fields, context=context, terrain=np.zeros(lat.shape), reader=reader)
    assert out is fields and receipt == {"analysis": "off", "chosen_by": "default"} and not reader.calls
    monkeypatch.setenv(da.ENV, "oi")
    out, receipt = da.apply_snow_da(fields, context=context, terrain=np.zeros(lat.shape), reader=reader)
    assert receipt["analysis"] == "oi" and receipt["chosen_by"] == da.ENV
    assert out["SNOWH"][20, 20] > 0.1 and out["SNOW"][20, 20] == pytest.approx(out["SNOWH"][20, 20] * 200.0)
    start, end, _ = reader.calls[0]
    assert (end - start).total_seconds() == 2 * 3600 * da.PARAMS["window_h"]


def test_wrf_seam_survives_an_unreadable_store(monkeypatch):
    lat, lon = _grid()
    context = SimpleNamespace(latitude=lat, longitude=lon, valid_time=VALID)
    fields = {"SNOW": np.zeros(lat.shape), "SNOWH": np.zeros(lat.shape)}
    monkeypatch.setenv(da.ENV, "oi")

    def broken(*a):
        raise OSError("no network")
    out, receipt = da.apply_snow_da(fields, context=context, terrain=np.zeros(lat.shape), reader=broken)
    assert out is fields and receipt["analysis"].startswith("none: ") and "no network" in receipt["analysis"]


def test_the_land_surface_seam_runs_it_and_records_the_receipt(monkeypatch):
    import inspect
    from woof.ingest import ruc_soil

    source = inspect.getsource(ruc_soil.preprocess_land_surface_soil)
    assert "apply_snow_da(" in source and '"snow_da": snow_da_receipt' in source
    assert source.index("apply_snow_da(") > source.index("apply_observed_sea_ice(")


def test_settings_are_in_the_prepared_start_key(monkeypatch):
    from woof.ingest import surface_start_env as env

    assert {da.ENV, da.HEX_ENV} <= set(env.ENV_NAMES)
    monkeypatch.delenv(da.ENV, raising=False)
    off = env.material()
    monkeypatch.setenv(da.ENV, "oi")
    assert env.material() != off and env.material()[da.ENV] == "oi"


def _mpas_file(path, netCDF4, lat, lon, land, snow=2.0, snowh=0.01):
    from woof.hex import observed_snow_start as oss

    with netCDF4.Dataset(path, "w") as d:
        d.sphere_radius = 1.0
        d.config_start_time = "2026-02-01_12:00:00"
        d.createDimension("Time", None)
        d.createDimension("nCells", lat.size)
        for name, values in (("latCell", np.radians(lat)), ("lonCell", np.radians(lon)),
                             ("areaCell", np.full(lat.size, 1.0e8 / oss.EARTH_RADIUS_M ** 2)),
                             ("ter", np.zeros(lat.size))):
            d.createVariable(name, "f8", ("nCells",))[:] = values
        d.createVariable("landmask", "i4", ("nCells",))[:] = land.astype(int)
        for name, values in (("xice", np.zeros(lat.size)), ("snow", np.full(lat.size, snow)),
                             ("snowh", np.full(lat.size, snowh)), ("snowc", np.zeros(lat.size))):
            d.createVariable(name, "f4", ("Time", "nCells"))[0, :] = values


def test_hex_door_off_touches_nothing_and_on_applies_the_oi(tmp_path, monkeypatch):
    netCDF4 = pytest.importorskip("netCDF4")
    from woof.hex import init_door

    lat, lon = (a.ravel() for a in _grid(n=15))
    land = np.ones(lat.size, bool)
    land[0] = False
    path = tmp_path / "init.nc"
    _mpas_file(path, netCDF4, lat, lon, land)
    before = path.read_bytes()
    for name in ("WOOF_HEX_SNOW_ANALYSIS", "WOOF_HEX_SNOW_COVER", da.HEX_ENV):
        monkeypatch.delenv(name, raising=False)
    args = dict(snow_analysis=None, snow_cover=None, start_time="2026-02-01_12:00:00")
    assert init_door._observed_snow(Namespace(**args, snow_da=None), path)["choice"] == "off"
    assert path.read_bytes() == before
    import woof.obs.snow_ice_verif as verif
    monkeypatch.setattr(verif, "read_wis2_snow", _reader(_obs(60.0, 10.0, 0.2)))
    receipt = init_door._observed_snow(Namespace(**args, snow_da="oi"), path)
    json.dumps(receipt, default=str)
    assert receipt["snow_da"]["analysis"] == "oi"
    with netCDF4.Dataset(path) as d:
        snowh, snow, snowc = (np.asarray(d[n][0]) for n in ("snowh", "snow", "snowc"))
    centre = int(np.argmin((lat - 60.0) ** 2 + (lon - 10.0) ** 2))
    assert snowh[centre] > 0.06 and snow[0] == 2.0 and snowc[centre] == 1.0
    # The background density (2 kg m-2 at 1 cm = 200 kg m-3) carries the water.
    assert snow[centre] == pytest.approx(200.0 * snowh[centre], rel=1e-5)


def test_file_step_on_mpas_and_wrf_files(tmp_path, monkeypatch):
    netCDF4 = pytest.importorskip("netCDF4")
    lat2, lon2 = _grid(n=15)
    reader = _reader(_obs(60.0, 10.0, 0.2))
    mpas = tmp_path / "restart.nc"
    _mpas_file(mpas, netCDF4, lat2.ravel(), lon2.ravel(), np.ones(lat2.size, bool), snow=0.0, snowh=0.0)
    receipt = da.apply_file(mpas, reader=reader)
    assert receipt["kind"] == "mpas" and receipt["analysis"] == "oi" and receipt["valid_time"] == "2026-02-01T12:00Z"
    wrf = tmp_path / "wrfinput_d01"
    with netCDF4.Dataset(wrf, "w") as d:
        d.createDimension("Time", None)
        d.createDimension("DateStrLen", 19)
        d.createDimension("south_north", 15)
        d.createDimension("west_east", 15)
        t = d.createVariable("Times", "S1", ("Time", "DateStrLen"))
        t.set_auto_chartostring(False)
        t[0, :] = np.array(list("2026-02-01_12:00:00"), "S1")
        for name, values in (("XLAT", lat2), ("XLONG", lon2), ("SNOW", np.zeros(lat2.shape)),
                             ("SNOWH", np.zeros(lat2.shape)), ("HGT", np.zeros(lat2.shape)),
                             ("LANDMASK", np.ones(lat2.shape)), ("XICE", np.zeros(lat2.shape)),
                             ("SNOWC", np.zeros(lat2.shape))):
            d.createVariable(name, "f4", ("Time", "south_north", "west_east"))[0] = values
    receipt = da.apply_file(wrf, reader=reader)
    assert receipt["kind"] == "wrf" and receipt["analysis"] == "oi"
    with netCDF4.Dataset(wrf) as d:
        assert float(d["SNOWH"][0, 7, 7]) > 0.06 and float(d["SNOWC"][0, 7, 7]) == 1.0
    with pytest.raises(ValueError):
        other = tmp_path / "other.nc"
        netCDF4.Dataset(other, "w").close()
        da.apply_file(other, reader=reader)


def test_cli_is_registered():
    import argparse
    from woof.obs.cli import register_cli

    parser = argparse.ArgumentParser()
    register_cli(parser.add_subparsers(dest="cmd"))
    args = parser.parse_args(["obs", "snowda", "apply", "x.nc", "--valid", "2026-02-01T12:00Z"])
    assert args.func is da._cli and args.file == "x.nc"


def test_a_real_pack_over_bare_background_is_used_and_bad_positions_are_gross():
    lat, lon = _grid()
    b = np.zeros(lat.shape)
    obs = _obs([60.0, np.nan, 95.0], [10.0, 10.0, 10.0], [0.3, 0.2, 0.2])
    a, inc, receipt = _analyse(lat, lon, b, obs)
    assert receipt["counts"]["used"] == 1 and receipt["counts"]["rejected_gross"] == 2
    assert a[20, 20] == pytest.approx(SB2 / (SB2 + SO2) * 0.3, rel=1e-12)


def test_stations_without_an_id_are_not_merged():
    obs = _obs([60, 61], [10, 11], [0.1, 0.2], sid=["", ""])
    assert da.nearest_per_station(obs, VALID)["depth"].size == 2


def test_the_file_step_refuses_a_layered_noahmp_state(tmp_path):
    netCDF4 = pytest.importorskip("netCDF4")
    path = tmp_path / "wrfrst"
    with netCDF4.Dataset(path, "w") as d:
        d.createDimension("x", 2)
        for name in ("XLAT", "XLONG", "SNOW", "SNOWH", "HGT", "LANDMASK", "ISNOW"):
            d.createVariable(name, "f4", ("x",))
    with pytest.raises(ValueError, match="layered Noah-MP"):
        da.apply_file(path, VALID, reader=_reader(_obs(60.0, 10.0, 0.2)))


def test_a_box_reaching_a_pole_takes_every_longitude():
    assert da._bbox(np.array([88.0, 89.0]), np.array([10.0, 20.0]), 2.25)[2:] == (-180.0, 180.0)


def _wrf_planes(n=15):
    lat, lon = _grid(n=n)
    zero = np.zeros(lat.shape, np.float32)
    return {"XLAT": lat.astype(np.float32), "XLONG": lon.astype(np.float32), "HGT": zero.copy(),
            "LANDMASK": np.ones(lat.shape, np.float32), "XICE": zero.copy(), "SNOW": zero.copy(),
            "SNOWH": zero.copy(), "SNOWC": zero.copy()}


def test_cycle_door_analyses_without_touching_its_input_and_a_resume_reuses_it(tmp_path):
    raw = _wrf_planes()
    before = {name: value.copy() for name, value in raw.items()}
    reader = _reader(_obs(60.0, 10.0, 0.2))
    planes, receipt, arrays = da.wrf_door({1: raw}, {1: VALID}, reader=reader)
    assert all(np.array_equal(raw[n], before[n]) for n in raw)
    assert sorted(planes[1]) == ["SNOW", "SNOWC", "SNOWH"] and planes[1]["SNOWH"].dtype == np.float32
    assert planes[1]["SNOWH"][7, 7] > 0.06 and planes[1]["SNOWC"][7, 7] == 1.0
    domain = receipt["domains"]["d01"]
    assert domain["analysis"] == "oi" and domain["valid_time"] == "2026-02-01T12:00Z"
    saved = tmp_path / da.WRF_SAVED
    np.savez(saved, **arrays)

    def unreadable(*a):
        raise AssertionError("a resume reads no observation")
    again, receipt_again, _ = da.wrf_door({1: raw}, {1: VALID}, saved=saved, reader=unreadable)
    assert receipt_again == receipt
    assert all(np.array_equal(again[1][n], planes[1][n]) for n in planes[1])
    other = dict(raw, SNOWH=raw["SNOWH"] + np.float32(0.5))
    with pytest.raises(ValueError, match="resume"):
        da.wrf_door({1: other}, {1: VALID}, saved=saved, reader=unreadable)


def test_cycle_door_names_an_empty_window_and_refuses_what_it_cannot_analyse(capsys):
    raw = _wrf_planes()
    planes, receipt, _ = da.wrf_door({1: raw}, {1: VALID}, reader=_reader(_obs([], [], [])))
    assert planes[1] == {}
    assert receipt["domains"]["d01"]["analysis"].startswith("none: no SYNOP snow-depth report within")
    assert "warning: snow DA: no SYNOP snow-depth report" in capsys.readouterr().err
    with pytest.raises(ValueError, match="ISNOW"):
        da.wrf_door({1: dict(raw, ISNOW=raw["SNOW"])}, {1: VALID}, reader=_reader(_obs(60.0, 10.0, 0.2)))
    del raw["SNOWH"]
    with pytest.raises(ValueError, match="SNOWH"):
        da.wrf_door({1: raw}, {1: VALID}, reader=_reader(_obs(60.0, 10.0, 0.2)))


@pytest.mark.parametrize("valid, words", [(datetime(2026, 12, 1, tzinfo=timezone.utc), "STALE"),
                                          (datetime(2026, 1, 1, tzinfo=timezone.utc), "begins after")])
def test_a_store_that_does_not_reach_the_start_is_named(monkeypatch, valid, words):
    monkeypatch.setattr(da, "coverage", lambda: (datetime(2026, 10, 6, tzinfo=timezone.utc),
                                                datetime(2026, 11, 9, tzinfo=timezone.utc)))
    assert words in da._coverage_note(valid, 3.0)


def test_the_wrf_input_door_takes_the_flag_off_by_default():
    import argparse

    from woof.da.analysis_door import add_snow_da_argument

    parser = argparse.ArgumentParser()
    add_snow_da_argument(parser)
    assert parser.parse_args([]).snow_da is None and parser.parse_args(["--snow-da", "oi"]).snow_da == "oi"


def test_wrf_input_preparation_binds_the_analysis_and_a_restart_reuses_it(tmp_path, monkeypatch):
    """The door's preparation: off adds nothing; on analyses before land use, records, keys and resumes."""
    from datetime import timedelta
    from types import MappingProxyType

    import woof.obs.snow_ice_verif as verif
    from test_prepared_document_recovery import _source
    from woof import wrfinput_forecast
    from woof.core import landuse
    from woof.ingest import wrfinput, wrfinput_nest_initial
    from woof.static import projection

    text, report, exp, namelist, _ = _source(tmp_path, monkeypatch)
    boundary = tmp_path / "wrfbdy_d01"
    boundary.write_bytes(b"boundary input")
    inputs = {}
    for domain in exp.domains:
        inputs[domain.grid_id] = tmp_path / f"wrfinput_d{domain.grid_id:02d}"
        inputs[domain.grid_id].write_bytes(b"state input")
    run = SimpleNamespace(toml_text=text, namelist_input=namelist, wrfbdy_path=boundary, wrfinput_paths=inputs,
                          substitution_report=report,
                          coverage=SimpleNamespace(coverage_seconds=exp.run_seconds, times=(exp.start_time,),
                                                   end=exp.start_time + timedelta(seconds=exp.run_seconds),
                                                   forcing_interval_seconds=3600.))
    attrs = dict(MMINLU="MODIFIED_IGBP_MODIS_NOAH", NUM_LAND_CAT=21, ISWATER=17, ISLAKE=21, ISICE=15,
                 ISURBAN=13, ISOILWATER=14, CEN_LAT=60., USE_THETA_M=0)
    raw = _wrf_planes()
    raw.update({n: np.zeros(raw["XLAT"].shape, np.float32)
                for n in ("LU_INDEX", "ISLTYP", "TSLB", "SST", "MAPFAC_M", "MAPFAC_U", "MAPFAC_V", "F", "E")})
    monkeypatch.setattr(wrfinput, "read_wrfinput", lambda path, **kw: wrfinput.RestoredDomain(
        path=path, raw=MappingProxyType(raw), dimensions={}, global_attributes=attrs, mapped_variables=(),
        auxiliary_variables=()))
    monkeypatch.setattr(wrfinput, "read_wrfbdy", lambda *a, **kw: object())
    monkeypatch.setattr(wrfinput_nest_initial, "nest_input_start",
                        lambda restored, parent, **kw: SimpleNamespace(restored=restored, receipt={}))
    monkeypatch.setattr(wrfinput_nest_initial, "feed_back_file_fields", lambda parent, nest, **kw: parent)
    seen = []
    monkeypatch.setattr(landuse, "initialize_landuse", lambda *a, **kw: seen.append(kw["snow"]) or object())
    monkeypatch.setattr(projection, "grids_from_projection_config", lambda exp: [object() for _ in exp.domains])
    reader = _reader(_obs(60.0, 10.0, 0.2, times=[np.datetime64(exp.start_time.replace(tzinfo=None), "s")]))
    monkeypatch.setattr(verif, "read_wis2_snow", reader)

    off = wrfinput_forecast.prepare_wrf_run(run, tmp_path / "off" / "input")
    assert not reader.calls and "snow_da" not in json.loads(off.artifact_paths["preparation_receipt"].read_text())
    assert not list(off.prepared_root.glob("*.npz"))
    seen.clear()

    on = wrfinput_forecast.prepare_wrf_run(run, tmp_path / "on" / "input", snow_da="oi")
    receipt = json.loads(on.artifact_paths["preparation_receipt"].read_text())
    assert receipt["snow_da"]["domains"]["d01"]["analysis"] == "oi"
    assert "snow_da" in receipt["source_files"] and "snow_da" in on.artifact_paths
    assert on.domains[0].restored.raw["SNOWH"][7, 7] > 0.06 and seen[0][7, 7] > 0.0
    assert raw["SNOWH"][7, 7] == 0.0

    def unreadable(*a):
        raise AssertionError("a resume reads no observation")
    monkeypatch.setattr(verif, "read_wis2_snow", unreadable)
    # As the door resumes: a claimed output is not empty, so the resume prepares into segment-001,
    # and a second resume starts from a checkpoint of that segment.
    from woof.stage_reuse import claim_run_output
    out = tmp_path / "on"
    for _ in range(2):
        checkpoint = out / "gpuwmrst_d01"
        checkpoint.write_bytes(b"checkpoint")
        claim = claim_run_output(tmp_path / "on", resume=checkpoint)
        claim.close()
        assert claim.path != out
        again = wrfinput_forecast.prepare_wrf_run(run, claim.path / "input", snow_da="oi", resume=checkpoint)
        assert json.loads(again.artifact_paths["preparation_receipt"].read_text()) == receipt
        assert again.artifact_paths["snow_da"].parent == claim.path / "input"
        assert again.authority_sha256["snow_da"] == on.authority_sha256["snow_da"]
        out = claim.path
    with pytest.raises(ValueError, match="checkpoint"):
        wrfinput_forecast.prepare_wrf_run(run, tmp_path / "fresh" / "input", snow_da="oi",
                                          resume=tmp_path / "fresh" / "gpuwmrst_d01")
    with pytest.raises(ValueError):
        wrfinput_forecast.prepare_wrf_run(run, tmp_path / "on" / "input")


def _land_fixture():
    """Made-up reports laid out like ``wis2.icechunk`` ``land/reports``, not in time order."""
    xr = pytest.importorskip("xarray")
    nan = np.nan
    times = np.array(["2020-01-02T00", "2020-01-01T00", "2020-01-02T00", "2020-01-03T00", "2020-01-02T00",
                      "2099-01-01T00"], "datetime64[ns]")
    columns = {"station_id": np.array(["a", "a", "a", "b", "c", "z"]), "latitude": [60.0, 60.0, 60.0, 61.0, nan, 62.0],
               "longitude": [10.0] * 6, "station_elevation": [100.0] * 6, "time": times,
               "snow_depth": [0.1, 0.5, 0.2, 0.3, 0.4, 9.0], "present_weather": [nan] * 6,
               "update_sequence_number": [0, 0, 1, 0, 0, 0]}
    return xr.Dataset({k: ("obs", np.asarray(v)) for k, v in columns.items()})


def test_wis2_snow_reader_on_a_local_fixture(monkeypatch):
    ds = _land_fixture()
    monkeypatch.setattr(verif, "_wis2_land", lambda snapshot=None: ds)
    rows = verif.read_wis2_snow(datetime(2020, 1, 1, 21), datetime(2020, 1, 2, 3))
    assert rows["station_id"].tolist() == ["a"]        # the correction wins; no position, no report
    assert rows["snow_depth"].tolist() == [0.2]
    # rows far apart in the store are read chunk by chunk and keep their order
    ds["station_id"].encoding["preferred_chunks"] = {"obs": 2}
    got = verif._columns_at(ds, ("station_id", "snow_depth"), np.array([0, 3, 4]))
    assert got["station_id"].tolist() == ["a", "b", "c"] and got["snow_depth"].tolist() == [0.1, 0.3, 0.4]
    with pytest.warns(UserWarning, match=r"wis2\.icechunk .*no report.*2020-01-03T00:00:00"):
        assert not verif.read_wis2_snow(datetime(2021, 1, 1), datetime(2021, 1, 2))["station_id"].size
