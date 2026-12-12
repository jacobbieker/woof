"""CMORPH CDR precipitation: the rw_precip rows, the Python loader and the remap.

The offline tests write small synthetic files in the CMORPH CDR's own layout
(netCDF-4, int16 rates with ``scale_factor`` and ``missing_value``, CLOSED
time bounds ``[t, t + 1799]``) into the fetch cache, so ``rw_precip fetch``
answers from the cache and no request leaves the machine (the archive is a
loopback address that refuses).  The live smoke fetches one public 0.25-degree
hourly file (about 230 kB) and checks the decode against netCDF4.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from woof.obs import cmorph
from woof.obs.frontdoor import PRECIP
from woof.obs.obspack import read_geo_pack, read_grid_pack

TITLE = ("NOAA Climate Data Record (CDR) of CPC Morphing Technique (CMORPH) "
         "High-Resolution Global Precipitation Estimates")
LOOPBACK = "http://127.0.0.1:9"


def _binary() -> Path:
    found = PRECIP.find()
    if found is None:
        pytest.skip("rw_precip is not built (cargo build --release -p rw-obs --bin rw_precip)")
    ok, evidence = PRECIP.probe(found)
    if not ok:
        pytest.skip(f"rw_precip is stale: {evidence}")
    return found


def _write_halfhour(path: Path, hour_epoch: int, rates_mm_hr, *, closed=True,
                    version="Version 1.0") -> None:
    """Two half-hour records of ``rates_mm_hr`` (shape 2 x ny x nx)."""

    netCDF4 = pytest.importorskip("netCDF4")
    rates = np.asarray(rates_mm_hr, dtype=np.float64)
    _, ny, nx = rates.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.title = TITLE
        ds.product_version = version
        ds.time_coverage_resolution = "PT30M"
        ds.createDimension("time", 2)
        ds.createDimension("lat", ny)
        ds.createDimension("lon", nx)
        ds.createDimension("nv", 2)
        units = "seconds since 1970-01-01 00:00:00 0:00"
        time = ds.createVariable("time", "i4", ("time",))
        time.units = units
        bounds = ds.createVariable("time_bounds", "i4", ("time", "nv"))
        bounds.units = units
        starts = np.array([hour_epoch, hour_epoch + 1800])
        time[:] = starts
        bounds[:] = np.stack([starts, starts + (1799 if closed else 1800)], axis=1)
        lat = ds.createVariable("lat", "f8", ("lat",))
        lat.units = "degrees_north"
        lat[:] = -30.0 + 0.25 * np.arange(ny)
        lon = ds.createVariable("lon", "f8", ("lon",))
        lon.units = "degrees_east"
        lon[:] = 20.0 + 0.25 * np.arange(nx)
        var = ds.createVariable("cmorph", "i2", ("time", "lat", "lon"), zlib=True)
        var.set_auto_maskandscale(False)
        var.units = "mm/hr"
        var.missing_value = np.int16(-999)
        var.scale_factor = np.float32(0.01)
        raw = np.where(np.isnan(rates), -999, np.rint(rates * 100.0)).astype(np.int16)
        var[:] = raw


def _cache_object(cache: Path, stamp: str) -> Path:
    day = f"{stamp[:4]}/{stamp[4:6]}/{stamp[6:8]}"
    return cache / f"data/30min/8km/{day}/CMORPH_V1.0_ADJ_8km-30min_{stamp}.nc"


EPOCH_2026020912 = 1770638400


def test_an_hour_of_half_hours_decodes_and_accumulates_from_the_cache(tmp_path):
    binary = _binary()
    rates = np.zeros((2, 4, 5))
    rates[0, 1, 2] = 4.0     # 4 mm/hr for the first half hour -> 2 mm
    rates[1, 1, 2] = 1.0     # 1 mm/hr for the second -> 0.5 mm
    rates[1, 3, 4] = np.nan  # missing in one half hour -> missing in the total
    cache = tmp_path / "cache"
    _write_halfhour(_cache_object(cache, "2026020912"), EPOCH_2026020912, rates)
    window = cmorph.prepare_window(
        "cmorph-cdr-v1-8km-30min", "2026-02-09T12:00:00Z", "2026-02-09T13:00:00Z",
        bbox=(19.0, -31.0, 22.0, -28.0), cache_dir=cache, out_dir=tmp_path / "out",
        archive=LOOPBACK, binary=binary)
    assert window.fetch_record["cache_hits"] == 1
    assert len(window.periods) == 2
    first = read_grid_pack(window.periods[0])
    assert first.meta["accumulation_start"] == "2026-02-09T12:00:00"
    assert first.meta["valid_time"] == "2026-02-09T12:30:00"
    total = read_grid_pack(window.total)
    assert total.meta["accumulation_seconds"] == 3600
    values = total.array("values")
    valid = total.array("valid").astype(bool)
    assert values[1, 2] == pytest.approx(2.5, abs=1e-6)
    assert not valid[3, 4] and valid.sum() == valid.size - 1
    latitude, longitude = read_geo_pack(window.geometry)
    assert latitude[0, 0] == -30.0 and longitude[0, 0] == 20.0
    source = cmorph.precipitation_source(window, totals=True)
    assert source.intervals == {"2026-02-09T13:00:00": "2026-02-09T12:00:00"}


def test_half_open_bounds_and_a_different_version_are_refused(tmp_path):
    binary = _binary()
    rates = np.ones((2, 3, 4))
    for name, kwargs in (("open", {"closed": False}), ("version", {"version": "Version 0.x"})):
        cache = tmp_path / name
        _write_halfhour(_cache_object(cache, "2026020912"), EPOCH_2026020912, rates, **kwargs)
        with pytest.raises(RuntimeError, match="rw_precip decode-hdf"):
            cmorph.prepare_window(
                "cmorph-cdr-v1-8km-30min", "2026-02-09T12:00:00Z", "2026-02-09T12:30:00Z",
                bbox=(19.0, -31.0, 22.0, -28.0), cache_dir=cache,
                out_dir=tmp_path / f"{name}-out", archive=LOOPBACK, binary=binary)


def test_a_window_off_the_period_boundaries_is_refused_before_any_request(tmp_path):
    binary = _binary()
    with pytest.raises(RuntimeError, match="whole number"):
        cmorph.prepare_window(
            "cmorph-cdr-v1-0.25deg-hourly", "2026-02-09T12:30:00Z", "2026-02-09T14:00:00Z",
            bbox=(16.0, -35.0, 33.0, -22.0), cache_dir=tmp_path / "c",
            out_dir=tmp_path / "o", archive=LOOPBACK, binary=binary)
    with pytest.raises(ValueError, match="unknown CMORPH product"):
        cmorph.prepare_window("cmorph-raw", "2026-02-09T12:00:00Z", "2026-02-09T13:00:00Z",
                              bbox=(16.0, -35.0, 33.0, -22.0), cache_dir=tmp_path,
                              out_dir=tmp_path)


def test_regrid_keeps_missing_and_out_of_box_cells_invalid(tmp_path):
    binary = _binary()
    rates = np.full((2, 4, 5), 2.0)
    rates[0, 0, 0] = np.nan
    cache = tmp_path / "cache"
    _write_halfhour(_cache_object(cache, "2026020912"), EPOCH_2026020912, rates)
    window = cmorph.prepare_window(
        "cmorph-cdr-v1-8km-30min", "2026-02-09T12:00:00Z", "2026-02-09T12:30:00Z",
        bbox=(19.0, -31.0, 22.0, -28.0), cache_dir=cache, out_dir=tmp_path / "out",
        archive=LOOPBACK, binary=binary)
    assert cmorph.source_spacing_m(window.geometry) == pytest.approx(27_800.0, rel=0.01)
    # A model grid at 0.1 degree over the box and 1.5 degrees beyond its east edge.
    lat, lon = np.meshgrid(-30.0 + 0.1 * np.arange(8), 20.0 + 0.1 * np.arange(30),
                           indexing="ij")
    values, valid, _ = cmorph.regrid_to_grid(
        window.total, window.geometry, destination_latitude=lat,
        destination_longitude=lon, method="nearest")
    assert not valid[0, 0], "a missing CMORPH cell must not become a model value"
    assert valid[4, 10] and values[4, 10] == pytest.approx(1.0, abs=1e-6)
    assert not valid[:, lon[0] > 21.25].any(), "cells past the decoded box stay invalid"


@pytest.mark.network
@pytest.mark.skipif(os.environ.get("WOOF_NETWORK_TESTS") != "1",
                    reason="live network smoke; set WOOF_NETWORK_TESTS=1")
@pytest.mark.parametrize("product, start, end", [
    ("cmorph-cdr-v1-0.25deg-hourly", "2026-02-09T12:00:00Z", "2026-02-09T13:00:00Z"),
    ("cmorph-cdr-v1-8km-30min", "2026-02-09T12:30:00Z", "2026-02-09T13:00:00Z"),
    ("cmorph-cdr-v1-0.25deg-daily", "2026-02-09T00:00:00Z", "2026-02-10T00:00:00Z"),
])
def test_live_file_decodes_exactly_as_netcdf4_reads_it(tmp_path, product, start, end):
    binary = _binary()
    netCDF4 = pytest.importorskip("netCDF4")
    window = cmorph.prepare_window(
        product, start, end, bbox=(16.0, -35.0, 33.0, -22.0), cache_dir=tmp_path / "cache",
        out_dir=tmp_path / "out", binary=binary)
    (entry,) = window.fetch_record["files"]
    pack = read_grid_pack(window.total)
    grid = pack.meta["grid"]
    record = 1 if product.endswith("30min") else 0
    with netCDF4.Dataset(entry["path"]) as ds:
        ds.set_auto_maskandscale(False)
        var = ds["cmorph"]
        raw = var[record, grid["j_start"]:grid["j_start"] + grid["ny"],
                  grid["i_start"]:grid["i_start"] + grid["nx"]].astype(np.float64)
        scale = float(var.scale_factor)
    per_period = {"cmorph-cdr-v1-8km-30min": 0.5}.get(product, 1.0)
    valid = pack.array("valid").astype(bool)
    assert np.array_equal(valid, raw != -999)
    assert np.array_equal(pack.array("values")[valid], raw[valid] * scale * per_period)
