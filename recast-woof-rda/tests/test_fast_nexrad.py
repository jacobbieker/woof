"""The fast engine at the WSR-88Ds outside the lower 48 (fork; "RDA anywhere" item A9): the Level II site table,
the any-WSR-88D region and recipe on the fork's backgrounds, the hex-init dealiasing first guess, and surface
observations from WIS2 or PrepBUFR where the IEM ASOS states do not reach.  Upstream's CONUS tables, recipes and
paths are unchanged."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from unittest import mock

import netCDF4 as nc
import numpy as np
import pytest

from woof_rda import area as rda_area
from woof_rda import cli, coverage, regions
from woof_rda.config import load_and_validate_config, verify_config_sha256
from woof_rda.configs import CONFIGS_DIR, FORK_RECIPES
from woof_rda.engines.fast import cycle_driver
from woof_rda.errors import MissingDataError, RefusedInputError
from woof_rda.obs import build_cycle_obs as bco
from woof_rda.obs import nexrad_sites as ns
from woof_rda.obs.init_wind_bg import Z_LEVELS_M, build_init_wind_bg, wind_bg_from_init
from woof_rda.obs.radar_3d_obs_builder import WindBackground3D

UTC = dt.timezone.utc
OUTLYING = {"PABC", "PACG", "PAEC", "PAHG", "PAIH", "PAKC", "PAPD", "PHKI", "PHKM", "PHMO", "PHWA", "TJUA", "PGUA",
            "RKJK", "RKSG", "RODN"}
RECIPE = "fast_nexrad_2026-12-15.yaml"


def test_the_site_table():
    assert len(ns.NEXRAD_SITES) == 144 and not OUTLYING & set(ns.NEXRAD_SITES)
    assert set(ns.OUTLYING_SITES) == OUTLYING
    assert ns.ALL_SITES == {**ns.NEXRAD_SITES, **ns.OUTLYING_SITES}
    for lat, lon, alt in ns.OUTLYING_SITES.values():
        assert -90 < lat < 90 and -180 <= lon <= 180 and 0 < alt < 1500
    # the lower 48 searches upstream's table; elsewhere every site
    assert ns.sites_for_box(-92.2, -81.3, 29.5, 36.9) is ns.NEXRAD_SITES
    assert ns.sites_for_box(-156.5, -154.5, 18.8, 20.5) is ns.ALL_SITES
    assert ns.find_covering_radars_for_box(-156.5, -154.5, 18.8, 20.5) == []
    hi = [r[0] for r in ns.find_covering_radars_for_box(-156.5, -154.5, 18.8, 20.5, sites=ns.ALL_SITES)]
    assert hi[:2] == ["PHWA", "PHKM"] or set(hi[:2]) == {"PHWA", "PHKM"}
    assert {r[0] for r in ns.find_covering_radars(13.4, 144.8, 100.0, sites=ns.ALL_SITES)} == {"PGUA"}


def test_the_recipe_is_locked_and_admits_the_fork_backgrounds():
    assert FORK_RECIPES[("fast", regions.NEXRAD_REGION)] == RECIPE
    verify_config_sha256(CONFIGS_DIR / RECIPE, strict_builtin=True)
    cfg, path, _ = load_and_validate_config("fast", background="gfs", config_arg=RECIPE)
    assert path.name == RECIPE and cfg["region"] == "nexrad" and cfg["observations"]["locator"] == "spherical"
    assert sorted(cfg["backgrounds"]) == ["gfs", "ifs", "ifs-0p1"]
    assert regions.resolve(cfg, "fast") is regions.BUILTIN["nexrad"]
    for src in ("ifs", "ifs-0p1"):
        load_and_validate_config("fast", background=src, config_arg=RECIPE)
    with pytest.raises(RefusedInputError, match="BACKGROUND MISMATCH"):
        load_and_validate_config("fast", background="hrrr", config_arg=RECIPE)
    with pytest.raises(RefusedInputError, match="BACKGROUND MISMATCH"):
        load_and_validate_config("fast", background="gfs", config_arg="fast_2026-12-07.yaml")
    # upstream's fast default is unchanged
    _, up, _ = load_and_validate_config("fast", background="hrrr")
    assert up.name == "fast_2026-12-07.yaml"


def test_the_cli_routes_a_fork_background_to_the_recipe():
    seen = []
    with mock.patch.object(cycle_driver, "main", side_effect=lambda argv: seen.append(list(argv)) or 0):
        assert cli.main(["run", "--engine", "fast", "--background", "gfs", "--gpus", "0", "--out-dir", "o"]) == 0
        assert cli.main(["run", "--engine", "fast", "--gpus", "0", "--out-dir", "o"]) == 0
        # the recipe named without --background starts from its own background
        assert cli.main(["run", "--engine", "fast", "--config", RECIPE, "--gpus", "0", "--out-dir", "o"]) == 0
    fork, up, named = seen
    assert named[named.index("--background") + 1] == "gfs"
    assert Path(fork[fork.index("--config") + 1]).name == RECIPE
    assert fork[fork.index("--background") + 1] == "gfs"
    assert Path(up[up.index("--config") + 1]).name == "fast_2026-12-07.yaml" and "--background" not in up


def test_the_driver_background():
    up = {"start_analysis": {}}
    assert cycle_driver._fork_background(up, None) is None
    assert cycle_driver._fork_background(up, "hrrr") is None
    with pytest.raises(RefusedInputError, match="HRRR only"):
        cycle_driver._fork_background(up, "gfs")
    fork = {"background": "gfs", "backgrounds": ["gfs", "ifs", "ifs-0p1"]}
    assert cycle_driver._fork_background(fork, None) == "gfs"
    assert cycle_driver._fork_background(fork, "IFS") == "ifs"
    with pytest.raises(RefusedInputError, match="BACKGROUND MISMATCH"):
        cycle_driver._fork_background(fork, "hrrr")


def test_the_nexrad_region():
    p = regions.BUILTIN["nexrad"]
    cov = regions.assert_domain_and_radars(19.6, -155.5, (-156.5, -154.5, 18.8, 20.5), p)
    assert {r[0] for r in cov} >= {"PHWA", "PHKM"}
    assert regions.assert_domain_and_radars(18.2, -66.3, (-67.3, -65.3, 17.5, 19.0), p)[0][0] == "TJUA"
    with pytest.raises(MissingDataError, match="NO RADAR IN RANGE.*Guam"):
        regions.assert_domain_and_radars(-30.0, 25.0, (24.0, 26.0, -31.0, -29.0), p)
    # a region mapping with NEXRAD searches the lower-48 table only, as before
    custom = regions.from_mapping({"name": "hawaii", "lat_bounds_deg": [15, 25], "lon_bounds_deg": [-162, -152],
                                   "radar_network": "nexrad", "min_covering_radars": 1, "radar_max_range_km": 230,
                                   "refusal_reason": "Hawaii only.", "engines": ["4dvar"]})
    with pytest.raises(MissingDataError, match="NO RADAR IN RANGE"):
        regions.assert_domain_and_radars(19.6, -155.5, (-156.5, -154.5, 18.8, 20.5), custom)
    # the CONUS profile keeps upstream's lower-48 refusal
    with pytest.raises(RefusedInputError, match="outside lower-48 CONUS"):
        regions.assert_domain_and_radars(19.6, -155.5, (-156.5, -154.5, 18.8, 20.5), regions.CONUS)


def test_coverage():
    hi = coverage.report(rda_area.parse("circle:19.6,-155.5,150"))["engines"]["fast"]
    assert hi["runs"] and hi["recipe"] == RECIPE and "PHWA" in hi["radars"]
    conus = coverage.report(rda_area.parse("circle:35.0,-97.0,100"))
    assert conus["engines"]["fast"]["runs"] and "recipe" not in conus["engines"]["fast"]
    assert conus["radar"] == "NEXRAD (fast engine, CONUS recipe)"
    far = coverage.report(rda_area.parse("circle:-30.0,25.0,100"))["engines"]["fast"]
    assert not far["runs"] and "Guam" in far["reason"]


def _write_init(path: Path, u: float, v: float) -> None:
    lat, lon = np.meshgrid(np.arange(17.0, 23.01, 0.25), np.arange(-158.0, -153.99, 0.25), indexing="ij")
    n, nz = lat.size, 5
    zgrid = np.tile(np.array([0.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0]), (n, 1))
    with nc.Dataset(str(path), "w") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("nCells", n)
        ds.createDimension("nVertLevels", nz)
        ds.createDimension("nVertLevelsP1", nz + 1)
        ds.createDimension("StrLen", 64)
        ds.createVariable("latCell", "f8", ("nCells",))[:] = np.radians(lat.ravel())
        ds.createVariable("lonCell", "f8", ("nCells",))[:] = np.radians(lon.ravel() % 360.0)
        ds.createVariable("zgrid", "f8", ("nCells", "nVertLevelsP1"))[:] = zgrid
        uz = ds.createVariable("uReconstructZonal", "f4", ("Time", "nCells", "nVertLevels"))
        uz[0] = np.tile(u * np.arange(1, nz + 1, dtype=np.float32), (n, 1))
        vm = ds.createVariable("uReconstructMeridional", "f4", ("Time", "nCells", "nVertLevels"))
        vm[0] = np.full((n, nz), v, dtype=np.float32)
        xt = ds.createVariable("xtime", "S1", ("Time", "StrLen"))
        xt[0] = nc.stringtochar(np.array(["2026-08-01_00:00:00".ljust(64)], dtype="S64"))[0]


def test_the_init_first_guess(tmp_path):
    init = tmp_path / "init.nc"
    _write_init(init, u=2.0, v=-3.0)
    bg = wind_bg_from_init(init, (-156.5, -154.5, 18.8, 20.5))
    assert bg.source == "hex_init_2026-08-01_00:00:00_3D"
    assert bg.u_grid.shape == (Z_LEVELS_M.size, bg.lats.size, bg.lons.size)
    assert bg.lats[0] == pytest.approx(17.3) and bg.lons[0] == pytest.approx(-158.0)
    assert np.allclose(bg.v_grid, -3.0)
    k500, k1500 = int(np.where(Z_LEVELS_M == 500.0)[0][0]), int(np.where(Z_LEVELS_M == 1500.0)[0][0])
    assert np.allclose(bg.u_grid[0], 2.0) and np.allclose(bg.u_grid[k500], 2.0)  # held below the lowest midpoint
    assert np.allclose(bg.u_grid[k1500], 4.0)  # the second layer's midpoint
    assert np.allclose(bg.u_grid[-1], 10.0)
    path = build_init_wind_bg(init, (-156.5, -154.5, 18.8, 20.5), tmp_path)
    assert ":" not in path.name and np.allclose(WindBackground3D.from_npz(path).v_grid, -3.0)
    with pytest.raises(ValueError, match="W < E"):
        wind_bg_from_init(init, (179.0, -179.0, 18.0, 20.0))
    with pytest.raises(ValueError, match="does not cover the box"):
        wind_bg_from_init(init, (-156.5, -150.0, 18.8, 20.5))


def _write_dense(path: Path) -> None:
    np.savez(path, family=np.array(["land", "ocean", "land", "sonde"], dtype=object),
             station=np.array(["land:91285", "ocean:51004", "land:91190", "sonde:91285"], dtype=object),
             lat=np.array([19.7, 17.5, 20.9, 19.7]), lon=np.array([-155.1, -152.4, -156.4, -155.1]),
             elev_m=np.array([11.0, np.nan, np.nan, 11.0]), epoch=np.full(4, 1.7e9),
             T2m_k=np.array([299.0, 298.0, 300.0, 299.0]), qv2m=np.full(4, 0.015), u10=np.full(4, 2.0),
             v10=np.full(4, 1.0), psfc_pa=np.full(4, 101000.0))


def test_surface_rows_from_npz(tmp_path):
    p = tmp_path / "surface_dense_x.npz"
    _write_dense(p)
    rows = bco.surface_rows_from_npz(p)
    # the sonde is not a surface family; the land station without an elevation is dropped; the buoy is at sea level
    assert [r["sid"] for r in rows] == ["91285", "51004"] and rows[1]["elev"] == 0.0


def test_the_surface_source(tmp_path, monkeypatch):
    t0 = dt.datetime(2026, 8, 1, 1, 0, tzinfo=UTC)
    iem = mock.Mock(return_value={"fetch_mode": "iem"})
    monkeypatch.setattr(bco, "fetch_and_build_surface_obs", iem)
    # a box over a lower-48 state takes upstream's IEM fetch untouched
    assert bco.build_surface_obs(None, tmp_path, t0, 60, 29.5, 36.9, -92.2, -81.3) == {"fetch_mode": "iem"}
    calls = []

    def rows_from(src, out_dir, t0_dt, window_min, bounds, gdas):
        calls.append(src)
        if src == "wis2":
            raise MissingDataError("no WIS2 archive for this day")
        return ([{"sid": "91285", "lat": 19.7, "lon": -155.1, "elev": 11.0, "t": t0.timestamp() - 600,
                  "tk": 299.0, "q": 0.015, "u": 2.0, "v": 1.0, "ps": 101000.0}], {"missing": None})

    monkeypatch.setattr(bco, "_surface_rows_from", rows_from)
    rec = bco.build_surface_obs(None, tmp_path, t0, 60, 18.8, 20.5, -156.5, -154.5)
    assert calls == ["wis2", "prepbufr"] and rec["surface_source"] == "prepbufr"
    assert rec["surface_sources_tried"]["wis2"].startswith("failed: no WIS2 archive")
    assert iem.call_count == 1
    with pytest.raises(ValueError, match="unknown surface source"):
        bco.build_surface_obs(None, tmp_path, t0, 60, 18.8, 20.5, -156.5, -154.5, source="madis")
    none = bco.build_surface_obs(None, tmp_path / "n", t0, 60, 18.8, 20.5, -156.5, -154.5, source="none")
    assert none["surface_source"] == "none"


def test_build_obs_takes_an_area_or_bounds(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(bco, "build_archive_cycle_obs", lambda **kw: seen.update(kw) or {})
    base = ["build_cycle_obs", "--t0", "2026-08-01T01:00:00Z", "--out-dir", str(tmp_path)]
    monkeypatch.setattr("sys.argv", base)
    with pytest.raises(RefusedInputError, match="exactly one"):
        bco.main()
    monkeypatch.setattr("sys.argv", base + ["--area", "box:-156.5,-154.5,18.8,20.5", "--surface-source", "wis2"])
    assert bco.main() == 0
    assert seen["bounds_wesn"] == pytest.approx((-156.5, -154.5, 18.8, 20.5)) and seen["wind_bg_init"] is None
    assert seen["surface_source"] == "wis2"
    rec = tmp_path / "mesh_receipt.json"
    rec.write_text(json.dumps({"init_nc": str(tmp_path / "missing.nc")}), encoding="utf-8")
    monkeypatch.setattr("sys.argv", base + ["--bounds", "-156.5,-154.5,18.8,20.5", "--mesh-receipt", str(rec)])
    with pytest.raises(RefusedInputError, match="is missing"):
        bco.main()
    init = tmp_path / "init.nc"
    init.write_bytes(b"")
    rec.write_text(json.dumps({"init_nc": str(init)}), encoding="utf-8")
    assert bco.main() == 0 and seen["wind_bg_init"] == init
    monkeypatch.setattr("sys.argv", base + ["--bounds", "-156.5,-154.5,18.8,20.5", "--mesh-receipt", str(rec),
                                            "--live-chunks"])
    with pytest.raises(RefusedInputError, match="archive builds"):
        bco.main()
