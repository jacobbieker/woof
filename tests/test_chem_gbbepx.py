"""GBBEPx, the smoke set's default fire source (synthetic only, no network).

The daily 0.1 degree flux files are made kg per source cell per hour,
served to every hour of their day, read 28 h after the day starts, and
injected with the Freitas plume of their MeanFRP under a diurnal cycle
peaked in local solar time.  Fixtures are made-up grids and fluxes.
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof import chem_table, chem_source_netcdf as source
from woof.chem_table import default_sources
from woof.config import RunConfig

UTC = timezone.utc


def _cfg(**overrides):
    values = dict(nx=12, ny=10, nz=6, dx=3000.0, dy=3000.0, ztop=12000.0,
                  dt=18.0, run_seconds=60.0)
    values.update(overrides)
    return RunConfig(**values)


def _row():
    return chem_table.catalog().sources["gbbepx"]


def test_gbbepx_is_the_smoke_default_and_a_named_fire_source_keeps_it_out():
    row = _row()
    assert row.role == "fire_emission" and row.credential is None
    assert row.time["cadence_s"] == 86400
    assert default_sources(["smoke"], ()) == ("gbbepx",)
    assert default_sources(["smoke"], ("rave-3km",)) == ("rave-3km",)
    assert default_sources(["gocart_primary", "anthro_pm", "smoke"], ()) == (
        "edgar-v81", "gbbepx")
    assert _cfg(chem_sets="smoke").chem_sources == "gbbepx"
    assert _cfg(chem_sets="smoke", chem_sources="rave-3km").chem_sources == "rave-3km"


def test_two_fire_sources_on_one_row_are_refused():
    from woof.core.chem_fire import refusal

    reason = refusal(_cfg(chem_sets="smoke", chem_sources="rave-3km,gbbepx"))
    assert reason and "enable one fire source" in reason
    assert refusal(_cfg(chem_sets="smoke")) is None


def _name(day, creation, version="v5r0"):
    return (f"GBBEPx-all01GRID_{version}_blend_s{day}0000000_e{day}2359590_"
            f"c{creation}.nc")


def test_a_daily_listing_serves_every_hour_of_its_day_from_the_newest_file():
    row = _row()
    older, newer = _name("20300102", "203001030105310"), _name("20300102", "203001030341000")
    other = _name("20300101", "203001020056000", "v4r0")
    text = "".join(f'<a href="{n}">f</a>' for n in
                   (older, newer, other, "../" + newer, "https://invalid/" + newer))
    entries = source.parse_listing(text, row.grid["listing"], 86400)
    day = datetime(2030, 1, 2, tzinfo=UTC)
    assert all(entries[day + timedelta(hours=h)] == newer for h in range(24))
    assert entries[day - timedelta(hours=1)] == other
    assert len(entries) == 48


def test_the_newest_hour_is_the_last_hour_of_the_newest_posted_day():
    from woof.core.chem_fire import newest_source_hour, trailing_window

    latency = _row().time["latency_s"]
    day = datetime(2030, 1, 2, tzinfo=UTC)
    # 28 h after a day starts its file is read; one hour earlier it is not.
    assert newest_source_hour(day + timedelta(hours=28), latency, 86400) == \
        day + timedelta(hours=23)
    assert newest_source_hour(day + timedelta(hours=27), latency, 86400) == \
        day - timedelta(hours=1)
    posted = [day - timedelta(days=1) + timedelta(hours=h) for h in range(72)]
    window = trailing_window(day + timedelta(hours=30), posted, latency, 86400)
    assert window == tuple(day + timedelta(hours=h) for h in range(24))
    # Hourly rows keep their old clock.
    start = datetime(2030, 1, 2, 6, 40, tzinfo=UTC)
    assert newest_source_hour(start, 7348.0) == datetime(2030, 1, 2, 4, tzinfo=UTC)


def test_the_diurnal_peak_is_local_solar_and_continues_the_gsl_bands():
    from woof.core.chem_fire import diurnal_factor

    peak = _row().variables["PM25"]["fire"]["diurnal_peak_local_solar_hour"]
    lon = np.array([-107.5, -92.5, 15.0, 100.0, 170.0])
    day = datetime(2030, 6, 1, tzinfo=UTC)
    hours = [day + timedelta(minutes=30 + 60 * h) for h in range(24)]
    local = np.stack([diurnal_factor(np, lon, when, peak) for when in hours])
    np.testing.assert_allclose(local.mean(axis=0), 1.0, rtol=2e-3)
    peak_utc = (peak - lon / 15.0) % 24.0
    argmax = local.argmax(axis=0)
    assert np.all(np.abs(((argmax + 0.5 - peak_utc + 12.0) % 24.0) - 12.0) <= 1.0)
    # At GSL band centres the local-solar peak is the band's own.
    bands = np.stack([diurnal_factor(np, lon[:2], when) for when in hours])
    np.testing.assert_allclose(local[:, :2], bands, rtol=1e-4, atol=1e-4)


def test_cell_areas_of_a_global_grid_sum_to_the_sphere():
    lat, lon = np.meshgrid(-90.0 + 0.5 * np.arange(361), -180.0 + 0.5 * np.arange(720),
                           indexing="ij")
    area = source.cell_area_m2(lat, lon)
    radius = source.CELL_AREA_EARTH_RADIUS_M
    assert float(area.sum()) == pytest.approx(4.0 * np.pi * radius ** 2, rel=1e-12)
    # Polar rows are half cells.
    assert area[0, 0] == pytest.approx(area[1, 0] * (1 - np.cos(np.radians(0.25)))
                                       / (np.cos(np.radians(0.25)) - np.cos(np.radians(0.75))),
                                       rel=1e-9)


def _require_rust():
    from woof import netcdf_bridge, obs_regrid_bridge as bridge
    from woof.io import nc_writer_bridge as writer
    try:
        bridge._sum_library()
        writer.load()
        netcdf_bridge.resolve_netcdf_bin()
    except (RuntimeError, OSError) as error:
        pytest.skip(f"Rust NetCDF writer/decoder and cell-sum library required: {error}")
    return writer


def _write_daily(path, day, flux, frp, lat, lon):
    writer = _require_rust()
    schema = writer.ClassicSchema()
    t = schema.def_dim("Time", 1)
    y = schema.def_dim("Latitude", lat.size)
    x = schema.def_dim("Longitude", lon.size)
    arrays = {}
    for name, dims, values, units in [
            ("Time", [t], np.array([0.0]), f"days since {day:%Y-%m-%d} 12:00:00"),
            ("Latitude", [y], lat, "degrees_north"),
            ("Longitude", [x], lon, "degrees_east"),
            ("PM2.5", [t, y, x], flux[None], "kg s-1 m-2"),
            ("MeanFRP", [t, y, x], frp[None], "MW")]:
        var = schema.def_var(name, "f8", dims)
        schema.put_var_attr(var, "units", units)
        arrays[var] = values
    with schema.create(path) as tape:
        for var, values in arrays.items():
            tape.write_var(var, values)


def test_float32_axes_are_rebuilt_exactly_and_uneven_axes_refused():
    exact = -90.0 + 0.1 * np.arange(1801)
    rebuilt = source._regular_axis(exact.astype(np.float32), "latitude")
    assert np.all(np.diff(rebuilt) == pytest.approx(0.1, abs=1e-12))
    assert np.max(np.abs(rebuilt - exact)) < 1e-5
    uneven = exact.copy()
    uneven[900] += 0.03
    with pytest.raises(source.EmissionSourceError, match="not equally spaced"):
        source._regular_axis(uneven, "latitude")
    with pytest.raises(source.EmissionSourceError, match="not equally spaced"):
        source._regular_axis(exact[::-1], "latitude")


def test_a_daily_flux_file_becomes_hourly_cell_mass_on_the_model_grid(tmp_path):
    day = datetime(2030, 1, 2, tzinfo=UTC)
    lat = 10.0 + 0.1 * np.arange(8)
    lon = 20.0 + 0.1 * np.arange(9)
    flux = np.zeros((8, 9))
    flux[3, 4] = 2.0e-9
    flux[5, 2] = 1.0e-9
    frp = np.where(flux > 0, 40.0, -9999.0)
    flux = np.where(flux > 0, flux, -9999.0)
    path = tmp_path / "daily.nc"
    _write_daily(path, day, flux, frp, lat, lon)
    row = _row()
    # A 3 km model lattice over the inner part of the made-up grid.
    mlat, mlon = np.meshgrid(10.12 + 0.027 * np.arange(18), 20.12 + 0.027 * np.arange(22),
                             indexing="ij")
    fields, receipts = source.ingest(
        row, path, ["PM25", "MeanFRP"], latitude=mlat, longitude=mlon,
        map_factors=np.ones(mlat.shape), dx_m=3000.0, max_distance_m=3000.0,
        valid_hour=day + timedelta(hours=17))
    glat, glon = np.meshgrid(lat, lon, indexing="ij")
    area = source.cell_area_m2(glat, glon)
    want = 3600.0 * (2.0e-9 * area[3, 4] + 1.0e-9 * area[5, 2])
    assert receipts["PM25"]["units"] == "kg"
    assert receipts["PM25"]["total_source_mass"] == pytest.approx(want, rel=1e-12)
    assert float(fields["PM25"].sum()) == pytest.approx(want, rel=1e-9)
    assert float(fields["MeanFRP"].max()) == 40.0
    with pytest.raises(source.EmissionSourceError, match="outside the period"):
        source.ingest(row, path, ["PM25"], latitude=mlat, longitude=mlon,
                      map_factors=np.ones(mlat.shape), dx_m=3000.0,
                      max_distance_m=3000.0, valid_hour=day + timedelta(days=1))


def test_a_domain_across_the_date_line_keeps_a_reach_window(tmp_path):
    day = datetime(2030, 1, 2, tzinfo=UTC)
    lat = -89.0 + 2.0 * np.arange(90)
    lon = -180.0 + 2.0 * np.arange(180)
    flux = np.full((90, 180), -9999.0)
    frp = np.full((90, 180), -9999.0)
    iy = int(np.argmin(np.abs(lat - 61.0)))
    for ix in (0, 179):                 # either side of the date line
        flux[iy, ix], frp[iy, ix] = 1.0e-9, 30.0
    path = tmp_path / "global.nc"
    _write_daily(path, day, flux, frp, lat, lon)
    mlat, mlon = np.meshgrid(58.0 + 0.5 * np.arange(13),
                             174.0 + 0.5 * np.arange(25), indexing="ij")
    mlon = (mlon + 180.0) % 360.0 - 180.0
    fields, receipts = source.ingest(
        _row(), path, ["PM25", "MeanFRP"], latitude=mlat, longitude=mlon,
        map_factors=np.ones(mlat.shape), dx_m=50000.0, max_distance_m=50000.0,
        valid_hour=day + timedelta(hours=3))
    receipt = receipts["PM25"]
    assert receipt["window"] is not None
    assert receipt["window"][3] - receipt["window"][2] < 30
    assert receipt["unreachable_mass"] == pytest.approx(0.0, abs=1e-12 * receipt["total_source_mass"])
    assert float(fields["PM25"].sum()) == pytest.approx(receipt["total_source_mass"], rel=1e-9)
    # touch: a model column both fire cells reach sees both fires' power
    assert 30.0 <= float(fields["MeanFRP"].max()) <= 60.0
    axis, roll = source._seam_opposite(lon, mlon)
    assert 0 < roll < lon.size and axis[0] == pytest.approx(lon[roll])
    assert np.allclose(np.diff(axis), 2.0)
    regional, none = source._seam_opposite(20.0 + 0.1 * np.arange(9), mlon)
    assert none == 0 and regional[0] == 20.0


def test_a_daily_file_is_ingested_once_for_all_its_hours():
    from woof.chem_emission_frames import EmissionFrames

    table = chem_table.load_sets(("smoke",), ("gbbepx",))
    ingested = []

    def fetch(row, hour, cache):
        return Path(f"{row.name}-{hour:%Y%m%d}.nc"), {}

    def ingest(row, path, fields, **_):
        ingested.append(path.name)
        return ({name: np.full((2, 3), 1.0) for name in fields},
                {name: {} for name in fields})

    frames = EmissionFrames(table, latitude=np.zeros((2, 3)), longitude=np.zeros((2, 3)),
                            map_factors=np.ones((2, 3)), dx_m=3000.0,
                            reference_time=datetime(2030, 1, 3, 6, tzinfo=UTC),
                            fetch=fetch, ingest=ingest, prefetch=False)
    day = datetime(2030, 1, 2, tzinfo=UTC)
    for h in range(24):
        frames.at("gbbepx", "PM25", day + timedelta(hours=h))
        frames.at("gbbepx", "MeanFRP", day + timedelta(hours=h))
    assert ingested == ["gbbepx-20300102.nc"]
    frames.at("gbbepx", "PM25", day + timedelta(days=1))
    assert ingested == ["gbbepx-20300102.nc", "gbbepx-20300103.nc"]
