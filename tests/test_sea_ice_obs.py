"""Observed sea ice at the start (woof/ingest/sea_ice_obs.py, woof/hex/observed_sea_ice_start.py)."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.ingest import sea_ice_obs as sio

netCDF4 = pytest.importorskip("netCDF4")
from conftest import requires_netcdf_bridge  # noqa: E402

START = datetime(2025, 1, 15, 12, tzinfo=timezone.utc)
HUGHES = dict(a=6378273.0, b=6356889.44891)


def _row(analysis, hemisphere):
    return next(r for r in sio.load_sources() if r.analysis == analysis and r.hemisphere == hemisphere)


def test_every_row_names_its_licence_and_citation():
    rows = sio.load_sources()
    assert {(r.analysis, r.hemisphere) for r in rows} == {
        ("osisaf", "north"), ("osisaf", "south"), ("nsidc", "north"), ("nsidc", "south")}
    for row in rows:
        assert row.licence and "doi:10." in row.citation
    assert all("CC BY 4.0" in r.licence for r in rows if r.analysis == "osisaf")
    assert _row("osisaf", "north").urls(START.date()) == (
        "https://thredds.met.no/thredds/fileServer/osisaf/met.no/ice/conc/2025/01/"
        "ice_conc_nh_polstere-100_multi_202501151200.nc",)


@pytest.mark.parametrize("true_lat,lon0", [(70.0, -45.0), (-70.0, 0.0)])
def test_the_projection_is_true_to_scale_at_its_standard_parallel(true_lat, lon0):
    grid = sio.PolarGrid(true_lat=true_lat, central_lon=lon0, x=np.zeros(2), y=np.zeros(2), **HUGHES)
    pole = 90.0 if true_lat > 0 else -90.0
    assert np.allclose(grid.project(pole, 10.0), (0.0, 0.0), atol=1e-6)
    x, y = grid.project(true_lat, lon0)
    assert abs(x) < 1e-6 and (y < 0 if true_lat > 0 else y > 0)
    # 0.01 degree of longitude along the standard parallel: the ellipsoid's parallel arc there
    x1, y1 = grid.project(true_lat, lon0 + 0.005)
    x0, y0 = grid.project(true_lat, lon0 - 0.005)
    phi = math.radians(abs(true_lat))
    e2 = 1.0 - (HUGHES["b"] / HUGHES["a"]) ** 2
    arc = HUGHES["a"] * math.cos(phi) / math.sqrt(1.0 - e2 * math.sin(phi) ** 2) * math.radians(0.01)
    assert math.isclose(math.hypot(x1 - x0, y1 - y0), arc, rel_tol=1e-6)


def _write_polar(path: Path, *, hemisphere, osi: bool, values):
    """A small OSI SAF or NSIDC shaped file: ice where x < 0 (values[0]), open water where x >= 0."""
    n = 41
    step_km = 10.0 if osi else 25.0
    axis_km = (np.arange(n) - n // 2) * step_km
    with netCDF4.Dataset(path, "w") as d:
        xn, yn = ("xc", "yc") if osi else ("x", "y")
        d.createDimension("time", 1)
        d.createDimension(yn, n)
        d.createDimension(xn, n)
        xv = d.createVariable(xn, "f8", (xn,))
        yv = d.createVariable(yn, "f8", (yn,))
        xv.units = yv.units = "km" if osi else "meters"
        scale = 1.0 if osi else 1000.0
        xv[:] = axis_km * scale
        yv[:] = axis_km[::-1] * scale
        gm = d.createVariable("Polar_Stereographic_Grid" if osi else "crs", "i4")
        gm.grid_mapping_name = "polar_stereographic"
        gm.semi_major_axis = HUGHES["a"]
        if osi:
            gm.semi_minor_axis = HUGHES["b"]
        else:
            gm.inverse_flattening = 298.279411123064
        north = hemisphere == "north"
        gm.straight_vertical_longitude_from_pole = -45.0 if north else 0.0
        gm.standard_parallel = 70.0 if north else -70.0
        gm.latitude_of_projection_origin = 90.0 if north else -90.0
        gm.false_easting = 0.0
        gm.false_northing = 0.0
        name = "ice_conc" if osi else "cdr_seaice_conc"
        var = d.createVariable(name, "i2" if osi else "u1", ("time", yn, xn),
                               fill_value=np.int16(-999) if osi else np.uint8(255))
        var.scale_factor = 0.01
        var.add_offset = 0.0
        var.grid_mapping = gm.name
        field = np.where((np.arange(n) - n // 2)[None, :] < 0, values[0], values[1]) * np.ones((n, 1))
        field[n // 2 + 3:, :] = values[2]          # a band of flags (land, or NSIDC's 2.54)
        var[0] = np.ma.masked_invalid(field)


def _cache(tmp_path, monkeypatch, *, osi=True, values=(100.0, 0.0, np.nan)):
    monkeypatch.setenv(sio.CACHE_ENV, str(tmp_path))
    row = next(r for r in sio.load_sources() if r.analysis == ("osisaf" if osi else "nsidc")
               and r.hemisphere == "north" and r.valid_from <= START.date())
    target = tmp_path / row.id / Path(row.urls(START.date())[0]).name
    target.parent.mkdir(parents=True)
    _write_polar(target, hemisphere="north", osi=osi, values=values)
    return row


def _points():
    # On the north grid's x axis (y = 0 is lon -45 +- 90): x < 0 is lon -135, x > 0 is lon 45, near the pole.
    lat = np.array([89.0, 89.0, 89.9, 89.0])
    lon = np.array([-135.0, 45.0, -135.0, -45.0])
    return lat, lon


@requires_netcdf_bridge
@pytest.mark.parametrize("osi", [True, False])
def test_observed_fraction_on_points(tmp_path, monkeypatch, osi):
    values = (100.0, 0.0, np.nan) if osi else (1.0, 0.0, 2.54)
    _cache(tmp_path, monkeypatch, osi=osi, values=values)
    lat, lon = _points()

    def no_network(*_a, **_k):
        raise AssertionError("the cached file must be used")

    start = sio.observed_sea_ice(START, lat, lon, cell_width_m=1000.0, source="osisaf" if osi else "nsidc",
                                 opener=no_network)
    assert start.fraction[0] == 1.0 and start.fraction[1] == 0.0
    # 89 N on lon -45 lies in the flagged band (y < 0 rows below the centre): not covered
    assert np.isnan(start.fraction[3])
    north = start.receipt["hemispheres"]["north"]
    assert north["points_covered"] == 3 and north["sha256"] and north["licence"]
    assert (start.thickness_m == sio.NORTH_PRIOR_M).all()


@requires_netcdf_bridge
def test_a_wide_cell_averages_its_footprint(tmp_path, monkeypatch):
    _cache(tmp_path, monkeypatch)
    grid = sio.PolarGrid(true_lat=70.0, central_lon=-45.0, x=np.zeros(2), y=np.zeros(2), **HUGHES)
    # the point at x = 0 (the ice edge), 30 km wide: pixels -1, 0, +1 -> one ice, two water
    start = sio.observed_sea_ice(START, np.array([90.0 - 1e-9]), np.array([0.0]), cell_width_m=30000.0,
                                 source="osisaf")
    assert grid.project(90.0, 0.0)[0] == pytest.approx(0.0, abs=1e-3)
    assert start.fraction[0] == pytest.approx(1.0 / 3.0)


def test_thickness_ladder_prefers_the_start_then_the_hemisphere():
    lat = np.array([80.0, 80.0, -70.0, -70.0])
    own = np.array([2.5, np.nan, 0.0, 1.2])
    thickness, code = sio.thickness_ladder(lat, own)
    assert thickness.tolist() == [2.5, 1.0, 0.5, 1.2]
    assert code.tolist() == [sio.THICKNESS_SOURCE, sio.THICKNESS_PRIOR, sio.THICKNESS_PRIOR, sio.THICKNESS_SOURCE]


def test_unreadable_analysis_leaves_every_point_uncovered(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(sio.CACHE_ENV, str(tmp_path))
    from urllib.error import URLError

    def offline(*_a, **_k):
        raise URLError("offline")

    start = sio.observed_sea_ice(START, np.array([80.0, -70.0]), np.array([0.0, 0.0]), cell_width_m=1e4,
                                 source="nsidc", opener=offline)
    assert np.isnan(start.fraction).all()
    assert set(start.receipt["hemispheres"]) == {"north", "south"}
    assert "keep the start's own ice" in capsys.readouterr().err


def _context(lat, lon):
    return SimpleNamespace(valid_time=START.replace(tzinfo=None), latitude=lat, longitude=lon)


def test_the_wrf_route_seam_is_off_unless_the_run_defaults_it_on(monkeypatch):
    monkeypatch.delenv(sio.FIELDS_ENV, raising=False)
    fields = {"XICE": np.zeros((2, 2))}
    ctx = _context(np.zeros((2, 2)), np.zeros((2, 2)))
    out, receipt = sio.apply_observed_sea_ice(fields, context=ctx)
    assert out is fields and receipt == {"analysis": "off"}
    monkeypatch.setenv(sio.FIELDS_ENV, "ims")
    with pytest.raises(ValueError, match="must be one of"):
        sio.field_choice()
    monkeypatch.setenv(sio.FIELDS_ENV, "off")           # the opt-out beats the default
    out, receipt = sio.apply_observed_sea_ice(fields, context=ctx, default_on=True)
    assert out is fields and receipt == {"analysis": "off"}


def test_default_on_follows_the_correct_mode_prognostic_ice(monkeypatch):
    from woof import correct_mode

    monkeypatch.setattr(correct_mode, "STRICT", False)
    assert sio.default_on_for(SimpleNamespace(seaice_prognostic=True)) is True
    assert sio.default_on_for(SimpleNamespace(seaice_prognostic=False)) is False   # physics.mode = exact
    monkeypatch.setattr(correct_mode, "STRICT", True)                              # GPUWM_WRF_EXACT=1
    assert sio.default_on_for(SimpleNamespace(seaice_prognostic=True)) is False


def test_the_default_fetches_nothing_for_a_domain_without_polar_sea(monkeypatch):
    monkeypatch.delenv(sio.FIELDS_ENV, raising=False)
    monkeypatch.setattr(sio, "observed_sea_ice", lambda *a, **k: pytest.fail("no fetch for a tropical sea"))
    fields = {"XICE": np.zeros((2, 2))}
    out, receipt = sio.apply_observed_sea_ice(fields, context=_context(np.full((2, 2), 10.0), np.zeros((2, 2))),
                                              landmask=np.zeros((2, 2)), default_on=True)
    assert out is fields and "poleward of 35" in receipt["analysis"]


def test_the_default_falls_back_osisaf_then_nsidc_then_the_forcings_ice(monkeypatch, capsys):
    monkeypatch.delenv(sio.FIELDS_ENV, raising=False)
    calls = []

    def observe(valid_time, lat, lon, *, cell_width_m, source):
        calls.append(source)
        fraction = np.full(np.shape(lat), np.nan if source == "osisaf" else 0.8)
        return sio.SeaIceStart(fraction=fraction, thickness_m=np.ones(np.shape(lat)),
                               thickness_source=np.zeros(np.shape(lat), np.int8),
                               receipt={"analysis": source, "hemispheres": {}})

    monkeypatch.setattr(sio, "observed_sea_ice", observe)
    lat = np.full((2, 2), 80.0)
    fields = {"SEAICE": np.zeros((2, 2), np.float32)}
    out, receipt = sio.apply_observed_sea_ice(fields, context=_context(lat, np.zeros((2, 2))),
                                              landmask=np.zeros((2, 2)), default_on=True)
    assert calls == ["osisaf", "nsidc"] and receipt["analysis"] == "nsidc"
    assert receipt["by_default"] and receipt["fell_back_from"] == ["osisaf"]
    assert np.allclose(out["SEAICE"], 0.8)
    # No analysis at all: the forcing's ice stays, with a logged note, and nothing raises.
    monkeypatch.setattr(sio, "observed_sea_ice", lambda v, la, lo, *, cell_width_m, source: sio.SeaIceStart(
        fraction=np.full(np.shape(la), np.nan), thickness_m=np.ones(np.shape(la)),
        thickness_source=np.zeros(np.shape(la), np.int8), receipt={"analysis": source, "hemispheres": {}}))
    out, receipt = sio.apply_observed_sea_ice(fields, context=_context(lat, np.zeros((2, 2))),
                                              landmask=np.zeros((2, 2)), default_on=True)
    assert out is fields and receipt["sea_cells_covered"] == 0
    assert "keeps the forcing's ice" in capsys.readouterr().err


@requires_netcdf_bridge
def test_the_wrf_route_seam_writes_sea_cells_only(tmp_path, monkeypatch):
    _cache(tmp_path, monkeypatch)
    monkeypatch.setenv(sio.FIELDS_ENV, "osisaf")
    lat = np.array([[89.0, 89.0], [89.0, 89.0]])
    lon = np.array([[-135.0, 45.0], [-135.0, -135.0]])
    landmask = np.array([[0.0, 0.0], [1.0, 0.0]])
    lake = np.array([[False, False], [False, True]])
    fields = {"SEAICE": np.zeros((2, 2), np.float32), "SKINTEMP": np.full((2, 2), 275.0, np.float32)}
    out, receipt = sio.apply_observed_sea_ice(fields, context=_context(lat, lon), landmask=landmask,
                                              lake_mask=lake)
    assert out["SEAICE"].tolist() == [[1.0, 0.0], [0.0, 0.0]] and out["SEAICE"].dtype == np.float32
    assert out["SKINTEMP"][0, 0] == np.float32(271.4) and out["SKINTEMP"][0, 1] == 275.0
    assert out["SKINTEMP"][1, 1] == 275.0                  # a lake keeps its own ice and skin
    assert receipt["sea_cells"] == 2 and receipt["cells_newly_ice_at_half"] == 1


def test_hex_patch_rewrites_only_the_seaice_records(tmp_path):
    from woof.hex.gfs_v17_builder import met_records, read_met_slab, write_met
    from woof.hex.observed_sea_ice_start import patch_met

    ice = write_met(tmp_path / "ice.met", "SEAICE", "fraction", "ice", "2025-01-15_12:00:00", [200100.0],
                    60.0, 10.0, 0.0, 90.0, np.full((1, 3, 4), 0.25))
    other = write_met(tmp_path / "t.met", "TT", "K", "t", "2025-01-15_12:00:00", [200100.0],
                      60.0, 10.0, 0.0, 90.0, np.full((1, 3, 4), 250.0))
    met = tmp_path / "FILE"
    met.write_bytes(other.read_bytes() + ice.read_bytes())

    def observe(valid_time, lat, lon, *, cell_width_m, source):
        assert source == "osisaf" and lat.shape == (3, 4)
        assert cell_width_m == pytest.approx(10.0 * 111194.9)
        fraction = np.where(lat >= 70.0, 0.9, np.nan)
        return sio.SeaIceStart(fraction=fraction, thickness_m=np.ones(lat.shape),
                               thickness_source=np.ones(lat.shape, np.uint8), receipt={"stub": True})

    out = tmp_path / "patched.met"
    receipt = patch_met(met, out, valid_time=START, analysis="osisaf", observe=observe)
    assert receipt["applied"] and receipt["records"][0]["points_covered"] == 8
    recs = {r.field: r for r in met_records(out)}
    assert np.allclose(read_met_slab(out, recs["SEAICE"]), [[0.25] * 4, [0.9] * 4, [0.9] * 4])
    assert (read_met_slab(out, recs["TT"]) == 250.0).all()
    assert out.stat().st_size == met.stat().st_size


def test_hex_patch_without_a_seaice_record_writes_nothing(tmp_path):
    from woof.hex.gfs_v17_builder import write_met
    from woof.hex.observed_sea_ice_start import patch_met, resolve_choice

    met = write_met(tmp_path / "t.met", "TT", "K", "t", "2025-01-15_12:00:00", [200100.0],
                    60.0, 10.0, 0.0, 90.0, np.full((1, 3, 4), 250.0))
    receipt = patch_met(met, tmp_path / "out.met", valid_time=START, analysis="nsidc",
                        observe=lambda *a, **k: pytest.fail("nothing to observe"))
    assert receipt["applied"] is False and not (tmp_path / "out.met").exists()
    assert resolve_choice(None)[0] == "off"


def test_thickness_prior_is_the_default_and_the_constant_restores_the_old_start(monkeypatch):
    from woof.ocean import seaice

    cfg = SimpleNamespace(seaice_initial_thickness=1.0)
    monkeypatch.delenv(seaice.THICKNESS_ENV, raising=False)
    assert seaice.thickness_prior_choice(cfg) == "hemisphere" and seaice.thickness_prior_receipt() is None
    # A run that names its own constant keeps it; so does the opt-out and a strict WRF process.
    assert seaice.thickness_prior_choice(SimpleNamespace(seaice_initial_thickness=0.7)) == "constant"
    monkeypatch.setenv(seaice.THICKNESS_ENV, "constant")
    assert seaice.thickness_prior_choice(cfg) == "constant"
    monkeypatch.setenv(seaice.THICKNESS_ENV, "hemisphere")
    assert seaice.thickness_prior_receipt()["north_m"] == 1.0
    monkeypatch.setenv(seaice.THICKNESS_ENV, "osisaf")
    with pytest.raises(ValueError, match="must be one of"):
        seaice.thickness_prior_choice()
    from woof import correct_mode
    monkeypatch.delenv(seaice.THICKNESS_ENV, raising=False)
    monkeypatch.setattr(correct_mode, "STRICT", True)
    assert seaice.thickness_prior_choice(cfg) == "constant"


def test_hex_patch_keeps_the_forcings_land(tmp_path):
    from woof.hex.gfs_v17_builder import met_records, read_met_slab, write_met
    from woof.hex.observed_sea_ice_start import patch_met

    ice = write_met(tmp_path / "ice.met", "SEAICE", "fraction", "ice", "2025-01-15_12:00:00", [200100.0],
                    60.0, 10.0, 0.0, 90.0, np.zeros((1, 3, 4)))
    landsea = np.zeros((1, 3, 4))
    landsea[0, 2, 0] = 1.0
    land = write_met(tmp_path / "ls.met", "LANDSEA", "fraction", "land", "2025-01-15_12:00:00", [200100.0],
                     60.0, 10.0, 0.0, 90.0, landsea)
    met = tmp_path / "FILE"
    met.write_bytes(land.read_bytes() + ice.read_bytes())

    def observe(valid_time, lat, lon, *, cell_width_m, source):
        return sio.SeaIceStart(fraction=np.full(lat.shape, 0.7), thickness_m=np.ones(lat.shape),
                               thickness_source=np.ones(lat.shape, np.uint8), receipt={})

    out = tmp_path / "patched.met"
    receipt = patch_met(met, out, valid_time=START, analysis="osisaf", observe=observe)
    assert receipt["records"][0]["land_mask"] == "LANDSEA" and receipt["records"][0]["points_covered"] == 11
    seaice = read_met_slab(out, {r.field: r for r in met_records(out)}["SEAICE"])
    assert seaice[2, 0] == 0.0 and np.allclose(np.delete(seaice.ravel(), 8), 0.7)


def test_the_footprint_mean_is_exact_next_to_ice():
    probe = sio.PolarGrid(a=6378137.0, b=6356752.3, true_lat=70.0, central_lon=-45.0,
                          x=np.arange(2) * 1.0, y=np.arange(2) * 1.0)
    px, py = probe.project(np.array([80.0]), np.array([0.0]))
    # The point lands on column 20, row 20 of a 10 km grid.
    grid = sio.PolarGrid(a=6378137.0, b=6356752.3, true_lat=70.0, central_lon=-45.0,
                         x=px[0] + (np.arange(60) - 20) * 10000.0, y=py[0] + (np.arange(60) - 20) * 10000.0)
    for value in (0.1, 0.3, 0.7):  # values whose float running sums leave residues
        fraction = np.full((60, 60), value)
        fraction[:, 17:24] = 0.0
        mean, found = sio.sample_on_points(fraction, grid, np.array([80.0]), np.array([0.0]), 50000.0)
        assert found.all() and mean[0] == 0.0
        fraction[:, 17:24] = 1.0
        mean, _ = sio.sample_on_points(fraction, grid, np.array([80.0]), np.array([0.0]), 50000.0)
        assert mean[0] == 1.0
