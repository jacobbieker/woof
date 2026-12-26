"""IMS snow-cover correction at the start (opt-in): woof/ingest/snow_cover.py."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import observed_snow_start as hex_snow
from woof.ingest import lake_ice
from woof.ingest import snow_cover as sc

START = datetime(2025, 1, 15, 12)


def _fake_observation(tmp_path):
    row = lake_ice.load_lake_ice_sources()[1]  # ims-4km
    path = tmp_path / "ims2025015_00UTC_4km_v1.3.asc.gz"
    path.write_bytes(b"\x1f\x8b")
    return lake_ice.ObservedLakeIce(row, path, "0" * 64, datetime(2025, 1, 15), "https://example/ims")


def _codes_from(table):
    """A fake sample_ims_codes: ``table`` maps a point's latitude to (snow, bare) pixel counts."""

    calls = []

    def sample(path, lat, lon, *, radius):
        calls.append(int(radius))
        counts = np.zeros((lat.size, 5), dtype=np.uint32)
        for i, value in enumerate(lat):
            snow, bare = table.get(round(float(value), 3), (0, 0))
            counts[i, 4], counts[i, 2] = snow, bare
        return counts, np.zeros(lat.size, np.uint8), {"dimension": 6144, "rows_read": 6144, "off_grid": 0}

    return sample, calls


def test_default_is_off_and_env_is_validated(monkeypatch):
    monkeypatch.delenv(sc.ENV, raising=False)
    assert sc.choice() == ("off", "default")
    monkeypatch.setenv(sc.ENV, "IMS")
    assert sc.choice() == ("ims", sc.ENV)
    monkeypatch.setenv(sc.ENV, "nohrsc")
    with pytest.raises(ValueError, match="must be one of"):
        sc.choice()
    monkeypatch.delenv(hex_snow.COVER_ENV, raising=False)
    assert hex_snow.resolve_cover_choice(None) == ("off", "default")
    assert hex_snow.resolve_cover_choice("ims") == ("ims", "--snow-cover")


def test_the_rule_is_snow2mdl_with_the_starts_depth_rule():
    snow = np.array([0.0, 4.0, 30.0, 25.0, 50.0, 7.0, 3.0])
    depth = np.array([0.0, 0.02, 0.01, 0.2, 0.3, 0.035, 0.0])
    cover = np.array([0.9, 0.5, 0.6, 0.7, 0.2, np.nan, 0.49])
    land = np.array([True, True, True, True, True, False, True])
    new_snow, new_depth, raised, removed = sc.correct(snow, depth, cover, land)
    # bare cell raised to 0.05 m and 10 kg/m2 (5:1); thin pack raised; a dense thin pack keeps its water
    assert new_depth[:3].tolist() == [0.05, 0.05, 0.05]
    assert new_snow[:3].tolist() == [10.0, 10.0, 30.0]
    # deep enough: untouched; cover < 50 %: cleared; not land/unseen: untouched
    assert (new_snow[3], new_depth[3]) == (25.0, 0.2)
    assert (new_snow[4], new_depth[4]) == (0.0, 0.0)
    assert (new_snow[5], new_depth[5]) == (7.0, 0.035)
    assert raised.tolist() == [True, True, True, False, False, False, False]
    assert removed.tolist() == [False, False, False, False, True, False, True]


def test_points_are_read_by_window_radius(monkeypatch, tmp_path):
    sample, calls = _codes_from({50.0: (9, 0), 51.0: (1, 3), 52.0: (0, 0)})
    monkeypatch.setattr(lake_ice, "sample_ims_codes", sample)
    lat = np.array([50.0, 51.0, 52.0])
    cover, land, read = sc.sample_cover(Path("x"), 4000.0, lat, np.zeros(3), np.array([3000.0, 60000.0, 3000.0]))
    assert sorted(calls) == [0, 7]
    assert read["window_radius_pixels"] == [0, 7]
    assert land.tolist() == [True, True, False]
    assert cover[:2].tolist() == [1.0, 0.25] and np.isnan(cover[2])


def _context(lat, lon):
    return SimpleNamespace(latitude=lat, longitude=lon, valid_time=START)


def test_wrf_seam_is_off_by_default_and_returns_the_same_fields(monkeypatch):
    monkeypatch.delenv(sc.ENV, raising=False)
    fields = {"SNOW": np.ones((2, 2))}
    out, receipt = sc.apply_snow_cover(fields, context=_context(np.full((2, 2), 50.0), np.zeros((2, 2))))
    assert out is fields and receipt == {"analysis": "off", "chosen_by": "default"}


def test_wrf_seam_corrects_land_only_and_records_the_source(monkeypatch, tmp_path):
    monkeypatch.setenv(sc.ENV, "ims")
    lat = np.array([[60.0, 60.5], [61.0, 61.5]])
    lon = np.array([[10.0, 10.5], [10.0, 10.5]])
    sample, _ = _codes_from({60.0: (5, 0), 60.5: (0, 5), 61.0: (5, 0), 61.5: (5, 0)})
    monkeypatch.setattr(lake_ice, "sample_ims_codes", sample)
    observation = _fake_observation(tmp_path)
    monkeypatch.setattr(lake_ice, "acquire_observed_lake_ice", lambda *a, **k: (observation, []))
    fields = {"SNOW": np.array([[0.0, 40.0], [0.0, 0.0]], np.float32),
              "SNOWH": np.array([[0.0, 0.2], [0.0, 0.0]], np.float32),
              "LANDMASK": np.array([[1, 1], [0, 1]], np.float32),
              "SEAICE": np.array([[0, 0], [0, 1]], np.float32)}
    out, receipt = sc.apply_snow_cover(fields, context=_context(lat, lon))
    assert out["SNOW"].tolist() == [[10.0, 0.0], [0.0, 0.0]]
    assert out["SNOWH"].tolist() == [[0.05, 0.0], [0.0, 0.0]]
    assert receipt["provider"] == "ims-4km" and "US Government" in receipt["licence"]
    assert receipt["land_cells"] == 2 and receipt["cells_raised_to_min_depth"] == 1
    assert receipt["cells_snow_removed"] == 1 and receipt["replaced"] == "SNOW"
    assert receipt["rule"]["cover_threshold"] == 0.5


def test_wrf_seam_falls_back_when_nothing_can_be_read(monkeypatch, capsys):
    monkeypatch.setenv(sc.ENV, "ims")
    monkeypatch.setattr(lake_ice, "acquire_observed_lake_ice", lambda *a, **k: (None, ["u: HTTP 404"]))
    fields = {"SNOW": np.zeros((1, 2))}
    out, receipt = sc.apply_snow_cover(fields, context=_context(np.full((1, 2), 50.0), np.zeros((1, 2))))
    assert out is fields and "HTTP 404" in receipt["analysis"]
    assert "forcing's snow stays" in capsys.readouterr().err


def test_southern_hemisphere_reads_nothing(monkeypatch):
    monkeypatch.setenv(sc.ENV, "ims")
    monkeypatch.setattr(lake_ice, "acquire_observed_lake_ice",
                        lambda *a, **k: pytest.fail("IMS is not asked for a southern domain"))
    fields = {"SNOW": np.zeros((1, 2))}
    out, receipt = sc.apply_snow_cover(fields, context=_context(np.full((1, 2), -40.0), np.zeros((1, 2))))
    assert out is fields and "Northern Hemisphere" in receipt["analysis"]


def test_hex_overlay_sets_snowc_caps_and_leaves_water_and_the_south(monkeypatch, tmp_path):
    sample, _ = _codes_from({45.0: (4, 0), 46.0: (0, 4), 47.0: (4, 0)})
    monkeypatch.setattr(lake_ice, "sample_ims_codes", sample)
    observation = _fake_observation(tmp_path)
    monkeypatch.setattr(lake_ice, "acquire_observed_lake_ice", lambda *a, **k: (observation, []))
    lat = np.array([45.0, 46.0, 47.0, 48.0, -45.0])
    land = np.array([True, True, True, False, True])
    snow = np.array([0.0, 50.0, 2500.0, 0.0, 0.0], np.float32)
    snowh = np.array([0.0, 0.25, 0.01, 0.0, 0.0], np.float32)
    snowc = np.array([0.0, 1.0, 1.0, 0.0, 0.0], np.float32)
    s, h, c, receipt = hex_snow.overlay_cover(
        lat_deg=lat, lon_deg=np.zeros(5), spacing_m=np.full(5, 15000.0), land=land,
        snow=snow, snowh=snowh, snowc=snowc, valid_time=START, chosen_by="--snow-cover")
    assert s.tolist() == [10.0, 0.0, 2000.0, 0.0, 0.0]
    assert c.tolist() == [1.0, 0.0, 1.0, 0.0, 0.0]
    assert h[0] == pytest.approx(0.05) and h[1] == 0.0
    assert h[2] == pytest.approx(0.05 * 2000.0 / 2500.0)  # raised, then capped keeping density
    assert s.dtype == np.float32 and snow[0] == 0.0  # inputs untouched, dtype kept
    assert receipt["choice"] == "ims" and receipt["land_cells_seen"] == 3
    assert receipt["cells_raised_to_min_depth"] == 2 and receipt["cells_snow_removed"] == 1


def test_hex_overlay_without_northern_land_reads_nothing(monkeypatch):
    monkeypatch.setattr(lake_ice, "acquire_observed_lake_ice",
                        lambda *a, **k: pytest.fail("not asked"))
    snow = np.zeros(2)
    s, h, c, receipt = hex_snow.overlay_cover(
        lat_deg=np.array([-50.0, 10.0]), lon_deg=np.zeros(2), spacing_m=3000.0,
        land=np.array([True, False]), snow=snow, snowh=snow, snowc=snow, valid_time=START)
    assert s is snow and receipt["analysis"].startswith("none")


def test_the_init_door_runs_cover_then_off_touches_nothing(monkeypatch, tmp_path):
    netCDF4 = pytest.importorskip("netCDF4")
    import json
    from argparse import Namespace

    from woof.hex import init_door

    sample, _ = _codes_from({45.0: (4, 0), 46.0: (0, 4)})
    monkeypatch.setattr(lake_ice, "sample_ims_codes", sample)
    observation = _fake_observation(tmp_path)
    monkeypatch.setattr(lake_ice, "acquire_observed_lake_ice", lambda *a, **k: (observation, []))
    monkeypatch.delenv(hex_snow.ENV, raising=False)
    monkeypatch.delenv(hex_snow.COVER_ENV, raising=False)
    lat = np.array([45.0, 46.0, 47.0])
    path = tmp_path / "init.nc"
    with netCDF4.Dataset(path, "w") as d:
        d.sphere_radius = 1.0
        d.createDimension("Time", None)
        d.createDimension("nCells", 3)
        for name, values in (("latCell", np.radians(lat)), ("lonCell", np.zeros(3)),
                             ("areaCell", np.full(3, 9.0e6 / hex_snow.EARTH_RADIUS_M ** 2))):
            d.createVariable(name, "f8", ("nCells",))[:] = values
        d.createVariable("landmask", "i4", ("nCells",))[:] = [1, 1, 0]
        for name, values in (("snow", [0.0, 40.0, 5.0]), ("snowh", [0.0, 0.2, 0.0]), ("snowc", [0.0, 1.0, 0.0])):
            d.createVariable(name, "f4", ("Time", "nCells"))[0, :] = values
    before = path.read_bytes()
    off = init_door._observed_snow(Namespace(snow_analysis=None, snow_cover=None,
                                             start_time="2025-01-15_12:00:00"), path)
    assert off == {"choice": "off", "chosen_by": "default"} and path.read_bytes() == before
    receipt = init_door._observed_snow(Namespace(snow_analysis=None, snow_cover="ims",
                                                 start_time="2025-01-15_12:00:00"), path)
    json.dumps(receipt, allow_nan=False)
    assert receipt["choice"] == "off" and receipt["snow_cover"]["chosen_by"] == "--snow-cover"
    with netCDF4.Dataset(path) as d:
        assert d["snow"][0].tolist() == [10.0, 0.0, 5.0]
        assert d["snowc"][0].tolist() == [1.0, 0.0, 0.0]


def test_wrf_seam_leaves_cells_south_of_the_equator(monkeypatch, tmp_path):
    monkeypatch.setenv(sc.ENV, "ims")
    sample, _ = _codes_from({1.0: (5, 0), -1.0: (5, 0)})
    monkeypatch.setattr(lake_ice, "sample_ims_codes", sample)
    observation = _fake_observation(tmp_path)
    monkeypatch.setattr(lake_ice, "acquire_observed_lake_ice", lambda *a, **k: (observation, []))
    fields = {"SNOW": np.zeros((1, 2)), "SNOWH": np.zeros((1, 2)), "LANDMASK": np.ones((1, 2))}
    out, receipt = sc.apply_snow_cover(fields, context=_context(np.array([[1.0, -1.0]]), np.zeros((1, 2))))
    assert out["SNOW"].tolist() == [[10.0, 0.0]] and receipt["land_cells"] == 1
