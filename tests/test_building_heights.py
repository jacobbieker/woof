"""``woof buildings``: the non-ODbL default height chain and the ODbL gate."""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from woof.static import building_heights as bh
from woof.static import buildings as b
from woof.static import buildings_domain as bd

#: Edinburgh, the validation city (Old Town).
EDI_LAT, EDI_LON = 55.9486, -3.1999
NX = NY = 20
DX = 50.0


def _grid(tmp_path, lat=EDI_LAT, lon=EDI_LON, nx=NX, dx=DX):
    from woof.static.projection import grids_from_wps_namelist
    path = tmp_path / "namelist.wps"
    path.write_text(
        "&share\n wrf_core = 'ARW',\n max_dom = 1,\n/\n&geogrid\n"
        " parent_id = 1,\n parent_grid_ratio = 1,\n i_parent_start = 1,\n"
        f" j_parent_start = 1,\n e_we = {nx + 1},\n e_sn = {nx + 1},\n"
        f" dx = {dx},\n dy = {dx},\n map_proj = 'lambert',\n"
        f" ref_lat = {lat},\n ref_lon = {lon},\n truelat1 = 30.0,\n"
        f" truelat2 = 60.0,\n stand_lon = {lon},\n/\n")
    return grids_from_wps_namelist(path)[-1]


def _geojson(tmp_path, grid, height=10.0):
    lat, lon = grid.ij_to_latlon(np.array([10.0]), np.array([10.0]))
    lat, lon = float(np.ravel(lat)[0]), float(np.ravel(lon)[0])
    d = 40.0 / 111_195.0
    e = d / np.cos(np.radians(lat))
    ring = [[lon - e, lat - d], [lon + e, lat - d], [lon + e, lat + d],
            [lon - e, lat + d], [lon - e, lat - d]]
    path = tmp_path / "fp.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"height": height},
         "geometry": {"type": "Polygon", "coordinates": [ring]}}]}))
    return path


# --------------------------------------------------------------------------
# Licences
# --------------------------------------------------------------------------

def test_odbl_sources_are_exactly_overture_microsoft_osm():
    assert bh.ODBL_SOURCES == {"overture", "microsoft", "osm"}
    for key in ("scotland-lidar", "ea-lidar", "gem15-ndsm", "ghsl-built-h",
                "3dbag", "google-open-buildings"):
        row = b.BUILDING_SOURCES[key]
        assert row["license_id"] in ("CC-BY-4.0", "OGL-UK-3.0"), key
        assert row["attribution"] and row["license_url"], key


def test_odbl_needs_the_opt_in_and_names_the_attribution():
    assert bh.require_odbl_opt_in({"gem15-ndsm", "user"}, False) == []
    with pytest.raises(bh.OdblRefusal, match="--allow-odbl") as err:
        bh.require_odbl_opt_in({"osm", "user"}, False)
    assert "OpenStreetMap contributors" in str(err.value)
    lines = bh.require_odbl_opt_in({"osm", "overture"}, True)
    assert len(lines) == 2 and all("ODbL" in line for line in lines)


def test_odbl_footprints_are_refused_without_the_opt_in(tmp_path):
    grid = _grid(tmp_path)
    fp = _geojson(tmp_path, grid)
    for source in sorted(bh.ODBL_SOURCES):
        with pytest.raises(bh.OdblRefusal):
            bd.build_domain_buildings(grid, tmp_path / "x.nc",
                                      footprints=[(fp, source)],
                                      heights="none")
    with pytest.raises(bh.OdblRefusal):
        bd.build_domain_buildings(grid, tmp_path / "x.nc", heights="none",
                                  overture="latest")
    path, receipt = bd.build_domain_buildings(
        grid, tmp_path / "x.nc", footprints=[(fp, "osm")], heights="none",
        allow_odbl=True)
    assert receipt["odbl_attribution"] == [
        b.BUILDING_SOURCES["osm"]["attribution"]]
    import netCDF4
    with netCDF4.Dataset(path) as ds:
        assert "OpenStreetMap contributors" in ds.attribution
    # Non-ODbL footprints need no opt-in and carry no ODbL line.
    _, receipt = bd.build_domain_buildings(
        grid, tmp_path / "y.nc", footprints=[(fp, "user")], heights="none")
    assert "odbl_attribution" not in receipt


def test_cli_refuses_odbl_without_the_flag(tmp_path, capsys):
    from woof.cli import main
    grid = _grid(tmp_path)
    fp = _geojson(tmp_path, grid)
    nl = str(tmp_path / "namelist.wps")
    out = str(tmp_path / "o.nc")
    assert main(["buildings", "--namelist", nl, "--output", out,
                 "--heights", "none", "--footprints", f"{fp}:osm"]) == 2
    assert "--allow-odbl" in capsys.readouterr().err
    assert main(["buildings", "--namelist", nl, "--output", out,
                 "--heights", "none", "--footprints", f"{fp}:osm",
                 "--allow-odbl"]) == 0
    assert main(["buildings", "--namelist", nl, "--output", out,
                 "--no-gem15", "--heights", "ghsl", "--footprints",
                 str(fp)]) == 2
    assert "conflicts" in capsys.readouterr().err


def test_heights_choice_defaults():
    assert bd._resolve_heights(None, True) == "auto"
    assert bd._resolve_heights(None, False) == "none"
    with pytest.raises(ValueError, match="unknown heights"):
        bd._resolve_heights("osm", True)


# --------------------------------------------------------------------------
# National Grid tiles
# --------------------------------------------------------------------------

@pytest.mark.parametrize("e, n, name", [
    (325_500, 673_400, "NT27"),     # Edinburgh
    (530_000, 180_000, "TQ38"),     # London
    (340_000, 1_010_000, "HY41"),   # Orkney
    (90_000, 10_000, "SV91"),       # Scilly
])
def test_os_square(e, n, name):
    assert bh.os_square(e, n) == name
    e0, n0 = bh.square_origin(name)
    assert e0 <= e < e0 + 10_000 and n0 <= n < n0 + 10_000


def test_srsp_pairs_take_the_newest_phase_and_need_both_models():
    lat = bh.Lattice(bh.BNG, 325_000.0, 674_000.0, 2.0, 1000, 1000)
    listing = {
        "lidar/phase-5/dsm/27700/gridded/NT27": [
            "lidar/phase-5/dsm/27700/gridded/NT27SE_50CM_DSM_PHASE5.tif",
            "lidar/phase-5/dsm/27700/gridded/NT27NE_50CM_DSM_PHASE5.tif"],
        "lidar/phase-5/dtm/27700/gridded/NT27": [
            "lidar/phase-5/dtm/27700/gridded/NT27SE_50CM_DTM_PHASE5.tif"],
        "lidar/phase-3/dsm/27700/gridded/NT27": [
            "lidar/phase-3/dsm/27700/gridded/NT27SE_50CM_DSM_PHASE3.tif"],
        "lidar/phase-3/dtm/27700/gridded/NT27": [
            "lidar/phase-3/dtm/27700/gridded/NT27SE_50CM_DTM_PHASE3.tif"],
    }
    pairs = bh.srsp_tile_pairs(lat, list_keys=lambda p: listing.get(p, []))
    assert [(p[0], p[1]) for p in pairs] == [("phase-5", "NT27SE"),
                                            ("phase-3", "NT27SE")]
    assert pairs[0][2] == (325_000, 670_000, 330_000, 675_000)


def test_ea_request_names_the_last_return_dsm():
    url = bh._ea_request("dsm", (530_000, 180_000, 532_000, 182_000), 2.0)
    assert "LZ_DSM_1m" in url and "SCALEFACTOR=0.5" in url
    assert "subset=E(530000.000,532000.000)" in url


# --------------------------------------------------------------------------
# GHSL sub-pixels
# --------------------------------------------------------------------------

def test_ghsl_cells_keep_built_area_and_height():
    h = np.array([[12.0, 0.0], [np.nan, 30.0]], np.float32)
    s = np.array([[2500.0, 4000.0], [100.0, 10_000.0]], np.float32)
    r = bh.ghsl_height_raster(h, s, 0.0, 200.0)
    assert r.shape == (20, 20) and r.px == 10.0
    first = r.height[:10, :10]
    assert (first == 12.0).sum() == 25 and (first == 0).sum() == 75
    # The 25 built sub-pixels are one compact block about the centre.
    rows, cols = np.nonzero(first)
    assert np.ptp(rows) <= 5 and np.ptp(cols) <= 5
    assert 3 <= rows.mean() <= 6 and 3 <= cols.mean() <= 6
    assert (r.height[:10, 10:] == 0).all()      # built without a height
    assert np.isnan(r.height[10:, :10]).all()   # unknown
    assert (r.height[10:, 10:] == 30.0).all()   # fully built


# --------------------------------------------------------------------------
# The chain, with every source replaced so nothing touches the network
# --------------------------------------------------------------------------

def _scotland(monkeypatch, *, west_half_only=False, calls=None):
    def fake(lattice, cache_root, *, offline=False):
        if calls is not None:
            calls.append("scotland-lidar")
        dtm = np.full((lattice.rows, lattice.cols), 50.0, np.float32)
        dsm = dtm.copy()
        r, c = lattice.rows // 2, lattice.cols // 2
        dsm[r - 20:r + 20, c - 20:c + 20] += 18.0   # one 40 x 40 px block
        if west_half_only:
            dsm[:, c - 25:] = np.nan
        return dict(dsm=dsm, dtm=dtm), dict(source="scotland-lidar")
    monkeypatch.setattr(bh, "fetch_scotland_lidar", fake)

    def no_ea(*a, **k):
        raise AssertionError("Edinburgh is outside the English box")
    monkeypatch.setattr(bh, "fetch_ea_lidar", no_ea)


def _gem15(tmp_path, monkeypatch, grid, calls, height=9.0):
    rasterio = pytest.importorskip("rasterio")
    from pyproj import Transformer
    from rasterio.transform import from_origin
    lat, lon = grid.ij_to_latlon(np.array([10.0]), np.array([10.0]))
    crs = "EPSG:32630"
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(
        float(np.ravel(lon)[0]), float(np.ravel(lat)[0]))
    n, px = 160, 15.0
    paths = {}
    for name in ("dsm", "dtm"):
        data = np.full((n, n), 40.0, np.float32)
        if name == "dsm":
            data += height    # buildings everywhere: easy to spot
        path = tmp_path / f"g-{name}.tif"
        with rasterio.open(path, "w", driver="GTiff", height=n, width=n,
                           count=1, dtype="float32", crs=crs,
                           transform=from_origin(x - n * px / 2,
                                                 y + n * px / 2, px,
                                                 px)) as dst:
            dst.write(data, 1)
        paths[f"gem15-{name}"] = path

    class Fetched:
        def __init__(self, path):
            self.path = path

        def receipt(self):
            return {"path": self.path.name}

    def fake(bbox, root, source_id, **kw):
        calls.append(source_id)
        return (Fetched(paths[source_id]),), {}
    from woof.static import gem15
    monkeypatch.setattr(gem15, "fetch_gem15_windows", fake)


def _ghsl(monkeypatch, calls):
    def fake(bbox, cache_root, *, offline=False, max_pixels=0):
        calls.append("ghsl")
        lat = bh.lattice_over(bbox, bh.GHSL_CRS, 100.0, max_pixels=10**7)
        h = np.full((lat.rows, lat.cols), 6.0, np.float32)
        s = np.full_like(h, 5000.0)
        return (bh.ghsl_height_raster(h, s, lat.x0, lat.y0),
                dict(source="ghsl-built-h"))
    monkeypatch.setattr(bh, "fetch_ghsl", fake)


def test_auto_takes_national_lidar_alone_where_it_covers(tmp_path,
                                                         monkeypatch):
    grid = _grid(tmp_path)
    calls = []
    _scotland(monkeypatch, calls=calls)
    _gem15(tmp_path, monkeypatch, grid, calls)
    _ghsl(monkeypatch, calls)
    path, receipt = bd.build_domain_buildings(
        grid, tmp_path / "bld.nc", cache_root=tmp_path / "c",
        resolution_m=2.0)
    assert calls == ["scotland-lidar"]
    morph = b.read_product(path)
    assert morph.sources == ("scotland-lidar",)
    assert np.nanmax(morph.mean_height) == pytest.approx(18.0)
    assert receipt["heights"] == "auto"
    assert [t["tier"] for t in receipt["height_chain"]] == ["national-lidar"]
    import netCDF4
    with netCDF4.Dataset(path) as ds:
        assert "Open Government Licence" in ds.attribution
        assert "ODbL" not in ds.attribution


def test_auto_fills_lidar_holes_from_gem15_then_ghsl(tmp_path, monkeypatch):
    grid = _grid(tmp_path)
    calls = []
    _scotland(monkeypatch, west_half_only=True, calls=calls)
    _gem15(tmp_path, monkeypatch, grid, calls)
    _ghsl(monkeypatch, calls)
    path, receipt = bd.build_domain_buildings(
        grid, tmp_path / "bld.nc", cache_root=tmp_path / "c",
        resolution_m=2.0)
    # GEM-15's windows cover the whole lattice: GHSL is never needed.
    assert calls == ["scotland-lidar", "gem15-dsm", "gem15-dtm"]
    morph = b.read_product(path)
    assert morph.sources == ("gem15-ndsm", "scotland-lidar")
    assert [t["tier"] for t in receipt["height_chain"]] == [
        "national-lidar", "gem15"]
    # East of the lidar edge the cells hold GEM-15's 9 m everywhere.
    east = morph.mean_height[:, -3:]
    assert np.allclose(east[morph.lambda_p[:, -3:] > 0], 9.0)


def test_auto_goes_to_ghsl_where_gem15_is_excluded(tmp_path, monkeypatch):
    grid = _grid(tmp_path, lat=39.9, lon=116.4)   # Beijing
    calls = []
    _ghsl(monkeypatch, calls)

    def no_gem(*a, **k):
        raise AssertionError("GEM-15 excludes China")
    from woof.static import gem15
    monkeypatch.setattr(gem15, "fetch_gem15_windows", no_gem)
    path, receipt = bd.build_domain_buildings(grid, tmp_path / "bld.nc",
                                              cache_root=tmp_path / "c")
    assert calls == ["ghsl"]
    assert "gem15" in receipt["height_chain_skipped"]
    morph = b.read_product(path)
    assert morph.sources == ("ghsl-built-h",)
    assert np.nanmean(morph.lambda_p) == pytest.approx(0.5, abs=0.05)


def test_gem15_alone_keeps_the_older_default(tmp_path, monkeypatch):
    grid = _grid(tmp_path)
    calls = []
    _scotland(monkeypatch, calls=calls)
    _gem15(tmp_path, monkeypatch, grid, calls)
    _ghsl(monkeypatch, calls)
    path, _ = bd.build_domain_buildings(grid, tmp_path / "bld.nc",
                                        heights="gem15",
                                        cache_root=tmp_path / "c")
    assert calls == ["gem15-dsm", "gem15-dtm"]
    assert b.read_product(path).sources == ("gem15-ndsm",)


def test_user_ndsm_comes_first(tmp_path, monkeypatch):
    rasterio = pytest.importorskip("rasterio")
    from pyproj import Transformer
    from rasterio.transform import from_origin
    grid = _grid(tmp_path)
    calls = []
    _scotland(monkeypatch, calls=calls)
    _ghsl(monkeypatch, calls)
    lat, lon = grid.ij_to_latlon(np.array([10.0]), np.array([10.0]))
    x, y = Transformer.from_crs("EPSG:4326", bh.BNG, always_xy=True
                                ).transform(float(np.ravel(lon)[0]),
                                            float(np.ravel(lat)[0]))
    n = 1200
    files = []
    for name, add in (("dsm", 30.0), ("dtm", 0.0)):
        data = np.full((n, n), 20.0, np.float32)
        data[580:620, 580:620] += add
        path = tmp_path / f"u-{name}.tif"
        with rasterio.open(path, "w", driver="GTiff", height=n, width=n,
                           count=1, dtype="float32", crs=bh.BNG,
                           transform=from_origin(x - n / 2, y + n / 2, 1.0,
                                                 1.0)) as dst:
            dst.write(data, 1)
        files.append(path)
    spec = f"{files[0]},{files[1]}"
    assert bd.parse_ndsm_spec(spec) == (files[0], files[1], "lidar-ndsm")
    assert bd.parse_ndsm_spec(spec + ":lidar-ndsm")[2] == "lidar-ndsm"
    path, receipt = bd.build_domain_buildings(
        grid, tmp_path / "bld.nc", cache_root=tmp_path / "c",
        ndsm=[(files[0], files[1], "lidar-ndsm")], resolution_m=2.0)
    # The user's models win every pixel they know; the lidar keeps the
    # margin of the box beyond them.
    assert calls == ["scotland-lidar"]
    morph = b.read_product(path)
    assert "lidar-ndsm" in morph.sources
    assert np.nanmax(morph.mean_height) == pytest.approx(30.0)
    assert receipt["height_chain"][0]["tier"] == "ndsm"
    with pytest.raises(ValueError, match="not with --heights gem15"):
        bd.build_domain_buildings(grid, tmp_path / "x.nc", heights="gem15",
                                  ndsm=[(files[0], files[1], "lidar-ndsm")])


def test_a_lidar_lattice_too_big_falls_through_under_auto(tmp_path,
                                                         monkeypatch):
    grid = _grid(tmp_path)
    calls = []
    _scotland(monkeypatch, calls=calls)
    _gem15(tmp_path, monkeypatch, grid, calls)
    monkeypatch.setattr(bd, "MAX_LATTICE_PIXELS", 1000)
    path, receipt = bd.build_domain_buildings(grid, tmp_path / "bld.nc",
                                              cache_root=tmp_path / "c")
    assert "coarser" in receipt["height_chain_skipped"]["national-lidar"]
    assert b.read_product(path).sources == ("gem15-ndsm",)


def test_offline_without_a_cache_falls_through_with_a_note(tmp_path,
                                                          monkeypatch):
    grid = _grid(tmp_path)
    calls = []
    _gem15(tmp_path, monkeypatch, grid, calls)
    _ghsl(monkeypatch, calls)
    path, receipt = bd.build_domain_buildings(
        grid, tmp_path / "bld.nc", cache_root=tmp_path / "c", offline=True,
        resolution_m=2.0)
    assert "not in the cache" in receipt["height_chain_skipped"][
        "national-lidar"]
    assert b.read_product(path).sources == ("gem15-ndsm",)
    with pytest.raises(bh.HeightSourceRefusal, match="not in the cache"):
        bd.build_domain_buildings(grid, tmp_path / "x.nc",
                                  heights="scotland-lidar",
                                  cache_root=tmp_path / "c", offline=True)


# --------------------------------------------------------------------------
# Live: Edinburgh (WOOF_NETWORK_TESTS=1)
# --------------------------------------------------------------------------

def _live():
    if os.environ.get("WOOF_NETWORK_TESTS") != "1":
        pytest.skip("live download smoke needs WOOF_NETWORK_TESTS=1")
    pytest.importorskip("rasterio")


@pytest.mark.network
def test_live_edinburgh_scottish_lidar(tmp_path):
    _live()
    grid = _grid(tmp_path, nx=12, dx=50.0)
    path, receipt = bd.build_domain_buildings(
        grid, tmp_path / "edi.nc", heights="scotland-lidar",
        cache_root=tmp_path / "c", resolution_m=2.0)
    morph = b.read_product(path)
    assert morph.sources == ("scotland-lidar",)
    built = morph.lambda_p > 0
    # The Old Town is dense: most cells hold buildings of a few storeys.
    assert built.mean() > 0.5
    assert 0.15 < float(np.mean(morph.lambda_p[built])) < 0.9
    assert 6.0 < float(np.nanmedian(morph.mean_height[built])) < 30.0
    tiles = receipt["national_lidar"]["scotland-lidar"]["tiles"]
    assert tiles and all(t["tile"].startswith("NT27") for t in tiles)


@pytest.mark.network
def test_live_edinburgh_ghsl(tmp_path):
    _live()
    grid = _grid(tmp_path, nx=12, dx=50.0)
    path, receipt = bd.build_domain_buildings(
        grid, tmp_path / "edi.nc", heights="ghsl", cache_root=tmp_path / "c")
    morph = b.read_product(path)
    assert morph.sources == ("ghsl-built-h",)
    assert receipt["ghsl"]["built_cells"] > 0
    assert 3.0 < float(np.nanmax(morph.mean_height)) < 60.0
