"""Opt-in observed snow on a hex start (woof/hex/observed_snow_start.py)."""

from __future__ import annotations

from argparse import Namespace
from datetime import datetime, timezone
import json

import numpy as np
import pytest

from woof.hex import observed_snow_start as oss
from woof.ingest import snow_analysis as sa

from test_snow_analysis import RES, X0, Y0, cached, _tar  # noqa: F401 - the shared SNODAS fixture

START = datetime(2023, 4, 27, 12, tzinfo=timezone.utc)


def _cells():
    # Six land cells on the synthetic raster (500 west of pixel 20, 100 east), one sea-ice cell,
    # one water cell and one off the raster.
    lat = np.array([39.85, 39.85, 39.80, 39.80, 39.85, 39.85, 39.85, 45.0])
    lon = np.array([-109.95, -109.95, -109.70, -109.70, -109.80, -109.95, -109.95, -100.0])
    land = np.array([1, 1, 1, 1, 1, 0, 0, 1], bool)
    return lat, lon, land


def test_the_default_is_off_and_the_environment_can_opt_in(monkeypatch):
    monkeypatch.delenv(oss.ENV, raising=False)
    assert oss.resolve_choice(None) == ("off", "default")
    monkeypatch.setenv(oss.ENV, "SNODAS")
    assert oss.resolve_choice(None) == ("snodas", oss.ENV)
    assert oss.resolve_choice("off") == ("off", "--snow-analysis")
    monkeypatch.setenv(oss.ENV, "ims")
    with pytest.raises(ValueError, match="must be one of"):
        oss.resolve_choice(None)


def test_cell_spacing_is_the_hexagon_centre_distance():
    side = 3000.0
    area = 1.5 * np.sqrt(3.0) * side ** 2          # a regular hexagon, Earth metres
    assert np.isclose(oss.cell_spacing_m([area], 6371229.0)[0], side * np.sqrt(3.0))
    unit = area / oss.EARTH_RADIUS_M ** 2
    assert np.isclose(oss.cell_spacing_m([unit], 1.0)[0], side * np.sqrt(3.0))


def test_covered_land_takes_the_analysis_and_the_init_rules(cached):
    lat, lon, land = _cells()
    n = lat.size
    snow = np.full(n, 3.0, np.float32)
    snowh = snow * np.float32(0.005)
    snowc = np.zeros(n, np.float32)
    spacing = np.full(n, 3000.0)
    spacing[1] = 1.0                                 # a cell smaller than a pixel: the nearest pixel
    out_snow, out_snowh, out_snowc, receipt = oss.overlay_snow(
        lat_deg=lat, lon_deg=lon, spacing_m=spacing, land=land, snow=snow, snowh=snowh,
        snowc=snowc, valid_time=START)
    assert receipt["analysis"] == "snodas-conus" and receipt["analysis_time"] == "2023-04-27T06Z"
    assert receipt["land_cells_covered"] == 5
    assert np.allclose(out_snow[[0, 1]], 500.0) and np.allclose(out_snowh[[0, 1]], 1.0)
    assert np.allclose(out_snow[[2, 3]], 100.0)
    assert np.all(out_snowc[:5] == 1.0)
    # water, sea ice and the cell off the raster keep the init exactly
    for i in (5, 6, 7):
        assert out_snow[i] == snow[i] and out_snowh[i] == snowh[i] and out_snowc[i] == snowc[i]
    assert out_snow.dtype == np.float32


def test_a_per_cell_footprint_matches_the_structured_one_at_one_width(cached):
    lat, lon, _ = _cells()
    row = sa.load_rules()["analyses"][0]
    path = cached / "snodas-conus" / "SNODAS_20230427.tar"
    import tarfile
    with tarfile.open(path) as archive:
        values, head = sa.read_nohrsc_member(archive, sa._fill(row["members"]["snow_water"], sa.analysis_time(row, START)))
    inside = lat < 44
    a, fa = sa.sample_footprint(values, head, lat[inside], lon[inside], 3300.0)
    b, fb = sa.sample_footprint_cells(values, head, lat[inside], lon[inside], np.full(inside.sum(), 3300.0))
    assert np.array_equal(fa, fb)
    assert np.allclose(a[fa], b[fb], rtol=0, atol=1e-12)


def test_the_cap_and_cover_threshold_follow_rw_mpas_init(tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_SNOW_ANALYSIS_CACHE", str(tmp_path))
    swe = np.full((30, 40), 3000, np.int16)          # 3000 mm water
    swe[:, 20:] = 5                                  # 5 mm: below the cover flag
    depth = np.full((30, 40), 9000, np.int16)
    depth[:, 20:] = 20
    (tmp_path / "snodas-conus").mkdir()
    _tar(tmp_path / "snodas-conus" / "SNODAS_20230427.tar", swe, depth)
    lat = np.array([39.85, 39.80])
    lon = np.array([-109.95, -109.70])
    snow, snowh, snowc, receipt = oss.overlay_snow(
        lat_deg=lat, lon_deg=lon, spacing_m=1000.0, land=np.ones(2, bool), snow=np.zeros(2),
        snowh=np.zeros(2), snowc=np.ones(2), valid_time=START)
    assert snow[0] == oss.SNOW_WATER_CAP_KG_M2 and np.isclose(snowh[0], 9.0 * 2000.0 / 3000.0)
    assert receipt["cells_capped"] == 1
    assert snowc.tolist() == [1.0, 0.0]


def test_an_unreadable_analysis_leaves_the_init(tmp_path, monkeypatch):
    monkeypatch.setenv("WOOF_SNOW_ANALYSIS_CACHE", str(tmp_path))

    def offline(*_args, **_kwargs):
        raise OSError("offline")

    monkeypatch.setattr(sa, "_fetch", offline)
    lat, lon, land = _cells()
    snow = np.ones(lat.size)
    out = oss.overlay_snow(lat_deg=lat, lon_deg=lon, spacing_m=3000.0, land=land, snow=snow,
                           snowh=snow, snowc=snow, valid_time=START)
    assert out[0] is snow and out[3]["analysis"].startswith("none: snodas-conus")


def test_the_init_door_writes_the_overlay_and_off_touches_nothing(cached, tmp_path, monkeypatch):
    netCDF4 = pytest.importorskip("netCDF4")
    from woof.hex import init_door

    lat, lon, land = _cells()
    path = tmp_path / "init.nc"
    with netCDF4.Dataset(path, "w") as d:
        d.sphere_radius = 1.0
        d.createDimension("Time", None)
        d.createDimension("nCells", lat.size)
        for name, values in (("latCell", np.radians(lat)), ("lonCell", np.radians(lon)),
                             ("areaCell", np.full(lat.size, 9.0e6 / oss.EARTH_RADIUS_M ** 2))):
            d.createVariable(name, "f8", ("nCells",))[:] = values
        d.createVariable("landmask", "i4", ("nCells",))[:] = (land | (np.arange(lat.size) == 6)).astype(int)
        xice = np.zeros(lat.size)
        xice[6] = 1.0
        for name, values in (("xice", xice), ("snow", np.full(lat.size, 2.0)), ("snowh", np.full(lat.size, 0.01)),
                             ("snowc", np.zeros(lat.size))):
            d.createVariable(name, "f4", ("Time", "nCells"))[0, :] = values
    before = path.read_bytes()
    monkeypatch.delenv(oss.ENV, raising=False)
    off = init_door._observed_snow(Namespace(snow_analysis=None, start_time="2023-04-27_12:00:00"), path)
    assert off == {"choice": "off", "chosen_by": "default"} and path.read_bytes() == before
    receipt = init_door._observed_snow(Namespace(snow_analysis="snodas", start_time="2023-04-27_12:00:00"), path)
    json.dumps(receipt, allow_nan=False)
    assert receipt["chosen_by"] == "--snow-analysis" and receipt["land_cells_covered"] == 5
    with netCDF4.Dataset(path) as d:
        snow = np.asarray(d["snow"][0])
    assert np.allclose(snow[[0, 1]], 500.0) and snow[6] == 2.0 and snow[7] == 2.0


@pytest.mark.parametrize("named,reason", [("off", "--snow-analysis=off"), ("snodas", "--snow-analysis=snodas")])
def test_the_analysis_is_laid_once(tmp_path, monkeypatch, named, reason):
    """The start's own analysis stands aside where --snow-analysis lays it as published, or asks for none."""
    from woof.hex import numerics, snow_analysis
    monkeypatch.setattr(numerics, "keeps_original", lambda: None)
    monkeypatch.delenv(snow_analysis.ENV, raising=False)
    record = snow_analysis.observed_snow(tmp_path / "absent.nc", "2023-04-27_12:00:00", named=named)
    assert record["applied"] is False and record["reason"].startswith(reason)
