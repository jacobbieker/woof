"""aer_opt = 2 on hex: the auxinput15 records remapped to the mesh cells (host)."""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import aerosol_inputs as ai
from woof.hex.errors import ConfigurationRefusal
from woof.hex.hydro_remap import grid_cells

START = datetime(2026, 10, 3, 18, 0)


def _cfg(tmp_path, interval=3600):
    return SimpleNamespace(
        aer_aod550_opt=2, aer_angexp_opt=1, aer_ssa_opt=1, aer_asy_opt=1,
        aer_auxinput15=str(tmp_path / "aux_d<domain>_<date>.nc"),
        aer_auxinput15_interval=interval, grid_id=1)


def _write(path, aod, *, corners=True, lat0=30.0, lon0=-100.0, n=6):
    import netCDF4

    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("Time", 1)
        ds.createDimension("south_north", n)
        ds.createDimension("west_east", n)
        ds.createDimension("south_north_stag", n + 1)
        ds.createDimension("west_east_stag", n + 1)
        ds.createVariable("AOD5502D", "f4", ("Time", "south_north", "west_east"))[:] = aod
        lat_c, lon_c = np.meshgrid(lat0 + np.arange(n + 1.0), lon0 + np.arange(n + 1.0), indexing="ij")
        if corners:
            ds.createVariable("XLAT_C", "f8", ("south_north_stag", "west_east_stag"))[:] = lat_c
            ds.createVariable("XLONG_C", "f8", ("south_north_stag", "west_east_stag"))[:] = lon_c
        else:
            ds.createVariable("XLAT", "f8", ("Time", "south_north", "west_east"))[:] = lat_c[:-1, :-1] + 0.5
            ds.createVariable("XLONG", "f8", ("Time", "south_north", "west_east"))[:] = lon_c[:-1, :-1] + 0.5


def _mesh_cells():
    # 3 x 2 cells of 1 x 2 degrees inside the grid (lat 31-34, lon -99..-95)
    lat_c, lon_c = np.meshgrid(31.0 + np.arange(4.0), -99.0 + 2.0 * np.arange(3.0), indexing="ij")
    return grid_cells(lat_c, lon_c)


def test_the_records_the_run_reads_follow_the_file_interval(tmp_path):
    cfg = _cfg(tmp_path)
    assert ai.run_offsets(cfg, 3600.0) == [0.0]
    assert ai.run_offsets(cfg, 3601.0) == [0.0, 3600.0]
    assert ai.run_offsets(cfg, 3 * 3600.0) == [0.0, 3600.0, 7200.0]
    with pytest.raises(ConfigurationRefusal, match="positive aer_auxinput15_interval"):
        ai.run_offsets(_cfg(tmp_path, 0), 3600.0)


@pytest.mark.parametrize("corners", [True, False])
def test_a_record_is_remapped_conservatively_onto_the_cells(tmp_path, corners):
    pytest.importorskip("woof.netcdf_bridge")
    rng = np.random.default_rng(1)
    for hour in (0, 1):
        stamp = (START + timedelta(hours=hour)).strftime("%Y-%m-%d_%H:%M:%S")
        _write(str(tmp_path / f"aux_d01_{stamp}.nc"),
               rng.uniform(0.1, 0.5, (1, 6, 6)) * (1 + hour), corners=corners)
    cfg = _cfg(tmp_path)
    try:
        frames, offsets = ai.stage_user_aerosol(
            cfg, START, mesh=None, run_seconds=7200.0, cells=_mesh_cells())
    except ModuleNotFoundError:
        pytest.skip("the Rust NetCDF bridge is not built")
    assert frames.shape == (2, 1, 6) and frames.dtype == np.float32
    assert offsets.tolist() == [0.0, 3600.0]
    stamp = START.strftime("%Y-%m-%d_%H:%M:%S")
    import netCDF4

    grid = np.asarray(netCDF4.Dataset(str(tmp_path / f"aux_d01_{stamp}.nc"))["AOD5502D"][0], float)
    # Mesh cell (r, c) holds grid row r+1 and columns 2c+1..2c+2 (aligned on meridians).
    want = np.array([grid[r + 1, 1 + 2 * c: 3 + 2 * c].mean()
                     for r in range(3) for c in range(2)])
    got = frames[0, 0]
    # A 2-degree great-circle edge sags off the two 1-degree parallels it spans,
    # so the cell takes a sliver of its neighbours' rows: agreement to 1e-3.
    np.testing.assert_allclose(got, want, rtol=1e-3)
    assert np.all(np.isfinite(frames))


def test_a_mesh_larger_than_the_file_grid_is_refused(tmp_path):
    pytest.importorskip("woof.netcdf_bridge")
    _write(str(tmp_path / f"aux_d01_{START.strftime('%Y-%m-%d_%H:%M:%S')}.nc"),
           np.full((1, 6, 6), 0.2))
    lat_c, lon_c = np.meshgrid(28.0 + np.arange(4.0), -99.0 + 2.0 * np.arange(3.0), indexing="ij")
    try:
        with pytest.raises(ConfigurationRefusal, match="does not cover the mesh"):
            ai.stage_user_aerosol(_cfg(tmp_path), START, mesh=None, run_seconds=3600.0,
                                  cells=grid_cells(lat_c, lon_c))
    except ModuleNotFoundError:
        pytest.skip("the Rust NetCDF bridge is not built")


def test_a_constant_record_remaps_to_the_same_constant(tmp_path):
    pytest.importorskip("woof.netcdf_bridge")
    _write(str(tmp_path / f"aux_d01_{START.strftime('%Y-%m-%d_%H:%M:%S')}.nc"),
           np.full((1, 6, 6), 0.37))
    try:
        frames, _ = ai.stage_user_aerosol(_cfg(tmp_path), START, mesh=None,
                                          run_seconds=3600.0, cells=_mesh_cells())
    except ModuleNotFoundError:
        pytest.skip("the Rust NetCDF bridge is not built")
    np.testing.assert_allclose(frames, np.float32(0.37), rtol=1e-6)


def _write_records(path, records):
    """An auxinput15 file whose XLAT/XLONG carry one plane per record (as WRF writes them)."""
    import netCDF4

    n = 6
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("Time", len(records))
        ds.createDimension("south_north", n)
        ds.createDimension("west_east", n)
        ds.createVariable("AOD5502D", "f4", ("Time", "south_north", "west_east"))[:] = 0.2
        lat = ds.createVariable("XLAT", "f8", ("Time", "south_north", "west_east"))
        lon = ds.createVariable("XLONG", "f8", ("Time", "south_north", "west_east"))
        for t, shift in enumerate(records):
            lat_c, lon_c = np.meshgrid(30.5 + np.arange(n) + shift, -99.5 + np.arange(float(n)),
                                       indexing="ij")
            lat[t], lon[t] = lat_c, lon_c


def test_a_multi_record_coordinate_takes_its_one_grid(tmp_path):
    pytest.importorskip("netCDF4")
    one, two = str(tmp_path / "one.nc"), str(tmp_path / "two.nc")
    _write_records(one, [0.0])
    _write_records(two, [0.0, 0.0])
    for got, want in zip(ai.grid_corners(two), ai.grid_corners(one)):
        np.testing.assert_array_equal(got, want)
    moved = str(tmp_path / "moved.nc")
    _write_records(moved, [0.0, 0.5])
    with pytest.raises(ConfigurationRefusal, match="differs between the file's records"):
        ai.grid_corners(moved)


def test_a_global_grid_covers_the_sphere(tmp_path):
    """Its two edges are one meridian and its end rows reach the poles, so a global mesh is covered; an interior
    corner is the one a regional cut of the same grid gives."""
    netCDF4 = pytest.importorskip("netCDF4")
    from woof.hex.hydro_remap import grid_cells

    def write(path, lats, lons):
        with netCDF4.Dataset(path, "w") as ds:
            ds.createDimension("south_north", len(lats))
            ds.createDimension("west_east", len(lons))
            lat, lon = np.meshgrid(lats, lons, indexing="ij")
            ds.createVariable("XLAT", "f8", ("south_north", "west_east"))[:] = lat
            ds.createVariable("XLONG", "f8", ("south_north", "west_east"))[:] = lon
        return str(path)

    lats, lons = np.arange(-85.0, 90.0, 10.0), np.arange(-175.0, 180.0, 10.0)
    globe = ai.grid_corners(write(tmp_path / "globe.nc", lats, lons))
    cells = grid_cells(*globe, radius_m=1.0)
    cells.validate()
    assert abs(cells.area.sum() - 4 * np.pi) < 1e-12
    assert (cells.counts.reshape(18, 36)[[0, -1]] == 3).all() and (cells.counts == 4).sum() == 16 * 36
    cut = ai.grid_corners(write(tmp_path / "cut.nc", lats[4:12], lons[5:20]))
    for whole, part in zip(globe, cut):
        np.testing.assert_array_equal(whole[5:12, 6:20], part[1:-1, 1:-1])


def test_the_cells_come_from_the_files_own_coordinates(tmp_path):
    """The suite route's mesh arrays are rounded to binary32, whose polygons no longer have the file's areas."""
    netCDF4 = pytest.importorskip("netCDF4")
    from woof.hex.hydro_remap import DEFAULT_RADIUS_M, mesh_cells
    made = _mesh_cells()
    xyz = made.vertices.reshape(-1, 3)
    angles = lambda v: (np.arcsin(v[:, 2]), np.arctan2(v[:, 1], v[:, 0]))
    n, (lat, lon), (lat_v, lon_v) = len(made.counts), angles(made.centers), angles(xyz)
    whole = dict(latCell=lat, lonCell=lon, latVertex=lat_v, lonVertex=lon_v, areaCell=made.area,
                 nEdgesOnCell=made.counts.astype("i4"), verticesOnCell=np.arange(4 * n, dtype="i4").reshape(n, 4) + 1)
    path = tmp_path / "grid.nc"
    with netCDF4.Dataset(path, "w") as ds:
        for name, size in (("nCells", n), ("nVertices", 4 * n), ("maxEdges", 4)):
            ds.createDimension(name, size)
        for name, value in whole.items():
            dims = ("nVertices",) if name.endswith("Vertex") else ("nCells", "maxEdges")[:value.ndim]
            ds.createVariable(name, value.dtype, dims)[:] = value
    running = SimpleNamespace(n_cells=n, attrs={}, arrays={
        **{name: value.astype("f4") if value.dtype == np.float64 else value for name, value in whole.items()},
        "verticesOnCell": whole["verticesOnCell"] - 1})
    assert np.abs(mesh_cells(running).area / made.area - 1.0).max() > np.finfo(np.float32).eps
    np.testing.assert_allclose(ai.file_cells(path, running).area, made.area, rtol=1e-12)
    with netCDF4.Dataset(path, "a") as ds:      # areas on the file's own sphere
        ds.sphere_radius = 6371220.0
        ds["areaCell"][:] = whole["areaCell"] * (6371220.0 / DEFAULT_RADIUS_M) ** 2
    assert ai.file_cells(path, running).radius_m == 6371220.0
    running.arrays["latCell"] = running.arrays["latCell"][::-1]
    with pytest.raises(ValueError, match="latCell is not the running mesh's"):
        ai.file_cells(path, running)


@pytest.mark.parametrize("radius", [6371229.0, 6371220.0])
def test_the_mesh_files_sphere_does_not_change_the_aerosol(tmp_path, radius):
    pytest.importorskip("woof.netcdf_bridge")
    aod = np.random.default_rng(3).uniform(0.1, 0.5, (1, 6, 6))
    _write(str(tmp_path / f"aux_d01_{START:%Y-%m-%d_%H:%M:%S}.nc"), aod)
    lat_c, lon_c = np.meshgrid(31.0 + np.arange(4.0), -99.0 + 2.0 * np.arange(3.0), indexing="ij")
    staged = lambda r: ai.stage_user_aerosol(_cfg(tmp_path), START, mesh=None, run_seconds=3600.0,
                                             cells=grid_cells(lat_c, lon_c, radius_m=r))[0]
    np.testing.assert_allclose(staged(radius), staged(6371229.0), rtol=1e-6)


def test_a_grid_that_overlaps_itself_is_not_a_globe():
    from woof.hex.moving_remap import sphere_xyz

    def wraps(lons):
        lat, lon = np.meshgrid(np.arange(-85.0, 90.0, 10.0), lons, indexing="ij")
        return ai._wraps(lat, sphere_xyz(np.radians(lat), np.radians(lon)))
    assert wraps(np.arange(0.0, 360.0, 10.0)) and wraps(np.arange(0.0, 360.0, 120.0))
    assert not wraps(np.arange(0.0, 371.0, 10.0))       # one column east of the first
    assert not wraps(np.arange(0.0, 361.0, 10.0)) and not wraps(np.arange(0.0, 350.0, 10.0))


def test_a_global_files_own_corners_cover_the_sphere(tmp_path):
    netCDF4 = pytest.importorskip("netCDF4")
    lat, lon = np.meshgrid(np.arange(-90.0, 91.0, 10.0), np.arange(-180.0, 181.0, 10.0), indexing="ij")
    with netCDF4.Dataset(tmp_path / "globe.nc", "w") as ds:
        ds.createDimension("south_north_stag", 19)
        ds.createDimension("west_east_stag", 37)
        for name, value in (("XLAT_C", lat), ("XLONG_C", lon)):
            ds.createVariable(name, "f4", ("south_north_stag", "west_east_stag"))[:] = value
    cells = grid_cells(*ai.grid_corners(tmp_path / "globe.nc"), radius_m=1.0)
    cells.validate()
    assert abs(cells.area.sum() - 4 * np.pi) < 1e-12 and (cells.counts == 3).sum() == 72
