"""The MPAS-Ocean v8.4.2 global initial state (``woof.hex.mpas_ocean.global_init_v842``, X1/H1).

Synthetic sources with known answers on an analytic spherical mesh (``graded_sphere_mesh``):

- the remap: a point lands in the cell whose geodesic polygon holds it (on a full mesh, the nearest
  centre: an MPAS cell is its generator's Voronoi region); on a culled mesh a point in a culled cell
  is dropped, never pulled into a coastal cell;
- the bathymetry cell mean over the wet part and the wet fraction (a half-land sphere);
- v8.4.2's reference levels (60layerPHC), minimum levels, the depth clamp, ``maxLevelCell``, the
  partial bottom cells and the layer thicknesses (v8.4.2's kernels, on the device: host, Metal,
  CUDA);
- ``ocn_init_interpolation_linear_vert`` against a literal transcription of the Fortran loop;
- the land fill (neighbours, the level above, the nearest cell) and the UNESCO potential
  temperature (its published check value);
- the whole build and the init file written and read back through ``stream_io_v842``.

The real Hurricane Ian init (``slow``, opt-in, skipped without the cached ETOPO 2022 and GOFS 3.1
files and the 120 km ocean mesh, see ``tools/fetch_mpas_ocean_init_data.py``) checks its physics
(no NaN, T/S ranges, the Loop Current's warm water and its 26 C isotherm depth) and that ``woof
hex ocean run`` and the E3SM-coupled ``HybridOcean`` take it and step 10 steps stably.

THE BREAKAGES THESE PREVENT
---------------------------
1. Land bathymetry or land "temperatures" pulled into coastal ocean cells by a nearest-centre
   remap on a culled mesh (the culled neighbour's area counted for the coastal cell).
2. A level count or partial bottom cell that is not v8.4.2's (``maxLevelCell`` one off at a level
   boundary, the minimum-depth clamp at the wrong level).
3. A vertical interpolation that extrapolates below the analysis' deepest level (v8.4.2 holds the
   end values) or reads the levels upside down.
4. In-situ temperature handed to an EOS that takes potential temperature (0.5 K warm at depth).
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest

from woof.hex.mpas_ocean import global_init_v842 as gi

LAT = np.linspace(-89.75, 89.75, 360)
LON = np.linspace(-179.75, 179.75, 720)


@pytest.fixture(scope="module")
def mesh():
    from woof.hex.graded_mesh import graded_sphere_mesh
    return graded_sphere_mesh(level=3, zoom=1.0, radius=1.0, dtype=np.float64)


@pytest.fixture(scope="module")
def geom(mesh):
    return gi.CellGeometry.from_arrays(mesh.arrays, one_based=False)


def _culled(mesh, keep):
    """The kept cells' geometry (renumbered neighbours; every vertex kept)."""
    a = mesh.arrays
    new = np.full(keep.shape[0], -1)
    new[keep] = np.arange(int(keep.sum()))
    coc = np.asarray(a["cellsOnCell"])[keep]
    coc = np.where(coc >= 0, new[np.maximum(coc, 0)], -1)
    arrays = {k: np.asarray(a[k])[keep] for k in ("latCell", "lonCell", "nEdgesOnCell", "verticesOnCell",
                                                  "areaCell")}
    arrays.update(cellsOnCell=coc, latVertex=a["latVertex"], lonVertex=a["lonVertex"])
    return gi.CellGeometry.from_arrays(arrays, one_based=False), new


# ---------------------------------------------------------------- the remap


def test_every_point_lands_in_its_voronoi_cell(geom):
    rng = np.random.default_rng(1)
    lat = np.rad2deg(np.arcsin(rng.uniform(-1, 1, 20000)))
    lon = rng.uniform(-180, 180, 20000)
    cell = gi.sample_cells(geom, lat, lon)
    _, nearest = geom.tree().query(gi._xyz(np.deg2rad(lat), np.deg2rad(lon)))
    assert (cell >= 0).all()
    assert np.array_equal(cell, nearest)


def test_a_culled_cell_keeps_its_points(mesh, geom):
    keep = np.asarray(mesh.arrays["latCell"]) < 0.2
    part, new = _culled(mesh, keep)
    rng = np.random.default_rng(2)
    lat = np.rad2deg(np.arcsin(rng.uniform(-1, 1, 20000)))
    lon = rng.uniform(-180, 180, 20000)
    full = gi.sample_cells(geom, lat, lon)
    got = gi.sample_cells(part, lat, lon)
    want = np.where(keep[full], new[full], -1)
    assert np.array_equal(got, want)
    assert (got < 0).sum() > 1000


def test_bathymetry_mean_is_over_the_wet_part(geom):
    lon2 = np.broadcast_to(LON[None, :], (LAT.size, LON.size))
    elevation = np.where(lon2 > 0.0, 250.0, -2000.0).astype(np.float32)
    depth, frac = gi.bathymetry_cell_means(geom, gi.Bathymetry(LAT, LON, elevation), block=1)
    lon_c = np.rad2deg(geom.lon)
    wet = np.isfinite(depth)
    np.testing.assert_allclose(depth[wet], 2000.0, rtol=1e-12)
    # the cells far from the 0 and 180 meridians (and the poles, where cells span many degrees of
    # longitude): wholly wet or wholly dry
    mid = np.abs(np.rad2deg(geom.lat)) < 70
    west = (lon_c < -20) & (lon_c > -160) & mid
    east = (lon_c > 20) & (lon_c < 160) & mid
    assert (frac[west] == 1.0).all() and (frac[east] == 0.0).all() and not wet[east].any()
    straddle = (frac > 0) & (frac < 1)
    assert straddle.sum() > 10
    # the wet fraction is the cos-lat weighted share of the cell's points west of 0
    s = gi._grid_sampling(geom, LAT, LON)
    lon_p = np.broadcast_to(LON[None, :], (LAT.size, LON.size)).ravel()[s.point]
    w_all = np.bincount(s.cell, weights=s.weight, minlength=geom.n_cells)
    w_wet = np.bincount(s.cell, weights=s.weight * (lon_p <= 0), minlength=geom.n_cells)
    np.testing.assert_allclose(frac, w_wet / w_all, rtol=1e-12, atol=1e-15)


def test_block_mean_is_the_weighted_mean_of_its_points():
    lat = np.array([-1.5, -0.5, 0.5, 1.5])
    lon = np.array([10.0, 11.0, 12.0, 13.0])
    z = np.array([[-1, -2, 3, 4], [-5, -6, -7, 8], [1, 1, 1, 1], [-1, -1, -1, -1]], np.float32)
    blat, blon, tot, wet_w, wet_sum = gi._block_mean(lat, lon, z, 2)
    np.testing.assert_allclose(blat, [-1.0, 1.0])
    np.testing.assert_allclose(blon, [10.5, 12.5])
    w = np.cos(np.deg2rad(lat))
    np.testing.assert_allclose(tot[0, 0], 2 * w[0] + 2 * w[1])
    np.testing.assert_allclose(wet_w[0, 1], w[1])
    np.testing.assert_allclose(wet_sum[0, 0], (-3) * w[0] + (-11) * w[1])
    np.testing.assert_allclose(wet_sum[1, 0], (-2) * w[3])


def test_a_cell_smaller_than_the_grid_takes_the_nearest_point(geom):
    coarse_lat = np.linspace(-80, 80, 9)
    coarse_lon = np.linspace(-160, 160, 9)
    s = gi._grid_sampling(geom, coarse_lat, coarse_lon)
    assert s.nearest_only > 0
    assert np.bincount(s.cell, minlength=geom.n_cells).min() >= 1


# ---------------------------------------------------------------- vertical


def test_60layer_phc_reference_levels_and_minimum_levels():
    ref = gi.reference_levels("60layerPHC")
    assert ref.shape == (60,)
    np.testing.assert_allclose(ref[:4], [5.0, 15.0, 25.0, 35.0], rtol=1e-14)
    assert ref[-1] == 5375.0
    assert gi.minimum_levels(ref, 15.0) == 3
    assert gi.minimum_levels(ref, 14.9) == 2


def test_model_topography_is_v842s_loop():
    ref = gi.reference_levels("60layerPHC")
    obs = np.array([np.nan, 3.0, 15.0, 25.0, 25.0001, 34.0, 5375.0, 9000.0])
    bd, mlc = gi.model_topography(obs, ref)
    np.testing.assert_array_equal(bd, [25.0, 25.0, 25.0, 25.0, 25.0001, 34.0, 5375.0, 5375.0])
    np.testing.assert_array_equal(mlc, [3, 3, 3, 3, 4, 4, 60, 60])
    for d, k in zip(bd, mlc):
        assert ref[k - 1] >= d and (k == 1 or ref[k - 2] < d)


def test_smooth_topography_is_v842s_pass(geom):
    ref = gi.reference_levels("60layerPHC")
    n = geom.n_cells
    mlc = np.full(n, 10, np.int32)
    mlc[7] = 30                                  # a pit: raised to one below its deepest neighbour
    nb = geom.cells_on_cell[20, :geom.n_edges_on_cell[20]]
    mlc[20], mlc[nb[0]] = 40, 25                 # deeper than all neighbours: to 26
    bd = ref[mlc - 1].copy()
    got_bd, got = gi.smooth_topography(bd, mlc, ref, geom.cells_on_cell, geom.n_edges_on_cell)
    want = mlc.copy()
    want[7], want[20] = 11, 26
    np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(got_bd, ref[want - 1])
    # the pass is Jacobi (every cell sees the unsmoothed neighbours), and a cell without neighbours
    # (all culled: v8.4.2's nCells+1, maxLevelCell -1) goes to one level, as v8.4.2 does
    lone = np.full_like(geom.cells_on_cell, -1)
    _, one = gi.smooth_topography(bd, mlc, ref, lone, geom.n_edges_on_cell)
    np.testing.assert_array_equal(one, 1)


def test_partial_bottom_cells_and_layers_on_the_device():
    ref = gi.reference_levels("60layerPHC")
    bd = np.array([25.2, 25.5, 30.0, 35.0, 4000.0])
    _, mlc = gi.model_topography(bd, ref)
    cols = gi.vertical_columns(bd, mlc, ref, options=gi.InitOptions())
    # minBottomDepth = 35 - 0.9 * 10 = 26, its mid with 25 is 25.5 (v8.4.2's partial_cell)
    np.testing.assert_array_equal(cols["maxLevelCell"], [3, 4, 4, 4, mlc[-1]])
    np.testing.assert_allclose(cols["bottomDepth"], [25.0, 26.0, 30.0, 35.0, 4000.0])
    lt = cols["layerThickness"]
    np.testing.assert_allclose(lt.sum(axis=1), cols["bottomDepth"], rtol=1e-13)
    np.testing.assert_allclose(lt[2, :4], [5.0, 10.0, 10.0, 5.0])
    np.testing.assert_array_equal(cols["restingThickness"], lt)
    z_top = np.concatenate([np.zeros((5, 1)), -np.cumsum(lt, axis=1)[:, :-1]], axis=1)
    lev = np.arange(60)[None, :] < cols["maxLevelCell"][:, None]
    np.testing.assert_allclose(np.where(lev, cols["zMid"], 0), np.where(lev, z_top - 0.5 * lt, 0), atol=1e-12)
    full = gi.vertical_columns(bd, mlc, ref, options=gi.InitOptions(pbc_alteration_type="full_cell"))
    np.testing.assert_allclose(full["bottomDepth"], ref[full["maxLevelCell"] - 1])
    ssh = np.full(5, 0.5)
    stretched = gi.vertical_columns(bd, mlc, ref, options=gi.InitOptions(), ssh=ssh)
    np.testing.assert_allclose(stretched["layerThickness"].sum(axis=1), cols["bottomDepth"] + 0.5, rtol=1e-13)
    np.testing.assert_array_equal(stretched["restingThickness"], lt)


def _linear_vert_loop(in_z, in_f, out_z, n_out):
    """mpas_ocn_init_interpolation.F:133-150, as written."""
    n_in = len(in_z)
    out = np.full(len(out_z), np.nan)
    for o in range(n_out):
        z = out_z[o]
        if z >= in_z[0]:
            k, frac = 0, 0.0
        elif z <= in_z[n_in - 1]:
            k, frac = n_in - 2, 1.0
        else:
            for k in range(n_in - 1):
                if z >= in_z[k + 1]:
                    break
            frac = (z - in_z[k]) / (in_z[k + 1] - in_z[k])
        out[o] = (1.0 - frac) * in_f[k] + frac * in_f[k + 1]
    return out


def test_linear_vert_is_the_fortran_loop():
    rng = np.random.default_rng(3)
    in_z = -np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 60.0,
                      70.0, 80.0, 90.0, 100.0, 125.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0, 500.0, 600.0,
                      700.0, 800.0, 900.0, 1000.0, 1250.0, 1500.0, 2000.0, 2500.0, 3000.0, 4000.0, 5000.0])
    n_col = 50
    in_f = rng.normal(size=(in_z.size, n_col))
    out_z = -np.sort(rng.uniform(-10.0, 5600.0, size=(60, n_col)), axis=0)
    out_z[0, :3] = [0.0, 1.0, in_z[5]]          # at, above, exactly on a level
    out_z[-1, 3] = in_z[-1]
    n_out = rng.integers(1, 61, n_col)
    got = gi.linear_vert(in_z, in_f, out_z, n_out)
    for c in range(n_col):
        want = _linear_vert_loop(in_z, in_f[:, c], out_z[:, c], n_out[c])
        np.testing.assert_array_equal(got[:, c], want)
    # one input level: the column takes it
    np.testing.assert_array_equal(gi.linear_vert(in_z[:1], in_f[:1, :2], out_z[:, :2])[:, 0], in_f[0, 0])


# ---------------------------------------------------------------- fill, temperature, mask


def test_land_fill(geom):
    n = geom.n_cells
    lat = np.rad2deg(geom.lat)
    values = np.vstack([np.full(n, 7.0), np.full(n, 3.0), np.full(n, 1.0)])
    have = np.ones((3, n), bool)
    have[0] = lat < 60          # a polar cap without water on the top level: neighbours fill it
    have[1] = lat < 60
    have[1, :] = False          # nothing on the middle level: the level above
    have[2] = lat < -30         # the bottom level: neighbours from the south
    filled, counts = gi.fill_missing(values, have, geom)
    np.testing.assert_array_equal(filled[0], 7.0)
    np.testing.assert_array_equal(filled[1], 7.0)
    np.testing.assert_array_equal(filled[2], 1.0)
    assert counts["neighbours"] > 0 and counts["above"] == n
    # a neighbour mean: one missing cell between known values
    v = np.arange(n, dtype=float)[None, :]
    h = np.ones((1, n), bool)
    h[0, 5] = False
    got, _ = gi.fill_missing(v, h, geom)
    nb = geom.cells_on_cell[5, :geom.n_edges_on_cell[5]]
    assert got[0, 5] == pytest.approx(np.mean(nb.astype(float)))


def test_land_fill_nearest_for_an_unreached_basin(mesh):
    keep = np.ones(mesh.arrays["latCell"].shape[0], bool)
    geom = gi.CellGeometry.from_arrays(mesh.arrays, one_based=False)
    # cut every neighbour link: no flood can reach; each cell takes its nearest filled one
    cut = gi.CellGeometry(geom.lat, geom.lon, geom.n_edges_on_cell, np.full_like(geom.cells_on_cell, -1),
                          geom.vertices_on_cell, geom.lat_vertex, geom.lon_vertex, geom.area)
    v = np.where(geom.lat > 0, 2.0, -2.0)[None, :]
    h = (np.abs(geom.lat) > 0.3)[None, :]
    got, counts = gi.fill_missing(v, h, cut)
    assert counts["nearest"] == int((~h).sum()) and keep.all()
    assert np.isfinite(got).all() and set(np.unique(got)) <= {2.0, -2.0}


def test_potential_temperature_check_value():
    # UNESCO 1983 (Fofonoff and Millard), the published check value: S 40, T68 40 C, 10000 dbar -> 36.89073
    assert gi.theta_unesco(40.0, 40.0, 10000.0, 0.0) == pytest.approx(36.89073, abs=1e-5)
    assert gi.potential_temperature(35.0, 20.0, 0.0, 30.0) == pytest.approx(20.0, abs=1e-12)
    # deep water is colder as potential temperature (about 0.2 K at 4 km for 1.5 C water)
    theta = gi.potential_temperature(34.7, 1.5, 4000.0, 0.0)
    assert 1.15 < theta < 1.35
    # Saunders (1981): about 1.0 dbar per metre plus the compression
    assert gi.pressure_from_depth(1000.0, 45.0) == pytest.approx(1010.0, abs=3.0)


def test_ocean_cell_mask_follows_the_atmosphere_and_drops_lakes(mesh, geom):
    lat, lon = np.rad2deg(geom.lat), np.rad2deg(geom.lon)
    land = (lon > 0).astype(np.int32)
    lake = (np.abs(lat - 40) < 12) & (np.abs(lon - 90) < 12)
    land[lake] = 0
    ocean = gi.ocean_cell_mask(cells_on_cell=geom.cells_on_cell, n_edges_on_cell=geom.n_edges_on_cell,
                               landmask=land, one_based=False)
    assert lake.sum() > 0 and not ocean[lake].any()
    np.testing.assert_array_equal(ocean[~lake], land[~lake] == 0)
    depth = np.where(lon < 0, 3000.0, np.nan)
    depth[lake] = 100.0
    by_depth = gi.ocean_cell_mask(cells_on_cell=geom.cells_on_cell, n_edges_on_cell=geom.n_edges_on_cell,
                                  bottom_depth_observed=depth, one_based=False)
    np.testing.assert_array_equal(by_depth, lon < 0)


def test_edge_normal_velocity():
    u = np.array([[1.0, 1.0], [3.0, 3.0], [5.0, 5.0]])
    v = np.zeros((3, 2))
    mlc = np.array([2, 1, 2])
    coe = np.array([[0, 1], [0, 2], [2, -1]])
    ang = np.array([0.0, math.pi / 3, 0.0])
    un = gi.edge_normal_velocity(u, v, mlc, coe, ang)
    np.testing.assert_allclose(un, [[2.0, 0.0], [1.5, 1.5], [0.0, 0.0]])


# ---------------------------------------------------------------- the build and the file


def _analysis(*, kind="potential"):
    depth = np.array([0.0, 10.0, 50.0, 100.0, 300.0, 1000.0, 2000.0, 3000.0])
    lat2 = np.broadcast_to(LAT[:, None], (LAT.size, LON.size))
    t = (26.0 - 0.006 * depth)[:, None, None] - 0.0 * lat2[None]
    s = np.full_like(t, 35.0)
    t = np.where(np.abs(lat2) > 70.0, np.nan, t)          # no analysis water poleward of 70
    s = np.where(np.isnan(t), np.nan, s)
    ssh = (0.3 + 0.0 * lat2).astype(np.float32)
    return gi.Analysis(LAT, LON, depth, t.astype(np.float32), s.astype(np.float32), ssh=ssh,
                       u=np.ones_like(t, np.float32), v=np.zeros_like(t, np.float32), temperature_kind=kind)


def _bathymetry():
    lat2 = np.broadcast_to(LAT[:, None], (LAT.size, LON.size))
    return gi.Bathymetry(LAT, LON, np.where(lat2 > 30.0, -2500.0, -4500.0).astype(np.float32))


def test_build_known_profile(geom):
    out = gi.build(geom, _bathymetry(), _analysis(), options=gi.InitOptions(bathymetry_block=1))
    mlc, zmid = out["maxLevelCell"], out["zMid"]
    lev = np.arange(60)[None, :] < mlc[:, None]
    want = np.where(-zmid >= 3000.0, 26.0 - 0.006 * 3000.0, 26.0 + 0.006 * zmid)
    np.testing.assert_allclose(np.where(lev, out["temperature"], 0), np.where(lev, want, 0), atol=2e-5)
    np.testing.assert_allclose(out["salinity"][lev], 35.0, rtol=1e-6)
    assert (out["temperature"][~lev] == 0).all() and (out["salinity"][~lev] == 0).all()
    np.testing.assert_allclose(out["layerThickness"].sum(axis=1), out["bottomDepth"], rtol=1e-12)
    lat_c = np.rad2deg(geom.lat)
    np.testing.assert_allclose(out["bottomDepth"][lat_c > 40.0], 2500.0, rtol=1e-12)
    np.testing.assert_allclose(out["bottomDepth"][lat_c < 20.0], 4500.0, rtol=1e-12)
    assert (out["ssh"] == 0).all()
    r = out["report"]
    assert r["temperature_fill"]["neighbours"] > 0 and r["cells_clamped_to_minimum_depth"] == 0


def test_build_in_situ_analysis_is_converted(geom):
    pot = gi.build(geom, _bathymetry(), _analysis(), options=gi.InitOptions(bathymetry_block=1))
    ins = gi.build(geom, _bathymetry(), _analysis(kind="in_situ"), options=gi.InitOptions(bathymetry_block=1))
    deep = (ins["maxLevelCell"] == pot["maxLevelCell"]) & (pot["maxLevelCell"] > 50)
    k = 50
    assert (ins["temperature"][deep, k] < pot["temperature"][deep, k] - 0.05).all()
    np.testing.assert_allclose(ins["temperature"][:, 0], pot["temperature"][:, 0], atol=2e-3)


def test_build_analysis_ssh_is_zero_mean_and_stretches(geom):
    out = gi.build(geom, _bathymetry(), _analysis(), options=gi.InitOptions(bathymetry_block=1, ssh="analysis"))
    assert abs(np.sum(out["ssh"] * geom.area)) < 1e-12 * np.sum(geom.area)
    np.testing.assert_allclose(out["layerThickness"].sum(axis=1), out["bottomDepth"] + out["ssh"], rtol=1e-12)


def _write_mesh(mesh, path: Path) -> None:
    """The analytic mesh as an MPAS mesh file (1-based connectivity, global ids)."""
    import netCDF4
    a, d = mesh.arrays, mesh.dimensions
    n, ne, nv = int(d["nCells"]), int(d["nEdges"]), int(d["nVertices"])
    me = int(np.asarray(a["edgesOnCell"]).shape[1])
    me2 = int(np.asarray(a["edgesOnEdge"]).shape[1])
    with netCDF4.Dataset(path, "w") as ds:
        for k, v in (("nCells", n), ("nEdges", ne), ("nVertices", nv), ("maxEdges", me), ("maxEdges2", me2),
                     ("vertexDegree", 3), ("TWO", 2)):
            ds.createDimension(k, v)
        for k, v in (("on_a_sphere", "YES"), ("sphere_radius", float(mesh.attrs.get("sphere_radius", 1.0))),
                     ("is_periodic", "NO"), ("x_period", 0.0), ("y_period", 0.0), ("mesh_spec", "1.1")):
            ds.setncattr(k, v)
        conn = {"cellsOnCell": ("nCells", "maxEdges"), "edgesOnCell": ("nCells", "maxEdges"),
                "verticesOnCell": ("nCells", "maxEdges"), "cellsOnEdge": ("nEdges", "TWO"),
                "verticesOnEdge": ("nEdges", "TWO"), "cellsOnVertex": ("nVertices", "vertexDegree"),
                "edgesOnVertex": ("nVertices", "vertexDegree"), "edgesOnEdge": ("nEdges", "maxEdges2")}
        for name, dims in conn.items():
            ds.createVariable(name, "i4", dims)[:] = np.asarray(a[name]) + 1
        for name, dim in (("nEdgesOnCell", "nCells"), ("nEdgesOnEdge", "nEdges")):
            ds.createVariable(name, "i4", (dim,))[:] = np.asarray(a[name])
        for ids, size, dim in (("indexToCellID", n, "nCells"), ("indexToEdgeID", ne, "nEdges"),
                               ("indexToVertexID", nv, "nVertices")):
            ds.createVariable(ids, "i4", (dim,))[:] = np.arange(1, size + 1)
        for name in ("latCell", "lonCell", "xCell", "yCell", "zCell", "areaCell"):
            ds.createVariable(name, "f8", ("nCells",))[:] = np.asarray(a[name])
        for name in ("latEdge", "lonEdge", "xEdge", "yEdge", "zEdge", "dcEdge", "dvEdge"):
            ds.createVariable(name, "f8", ("nEdges",))[:] = np.asarray(a[name])
        ds.createVariable("angleEdge", "f8", ("nEdges",))[:] = np.zeros(ne)
        ds.createVariable("weightsOnEdge", "f8", ("nEdges", "maxEdges2"))[:] = np.asarray(a["weightsOnEdge"])
        for name in ("latVertex", "lonVertex", "xVertex", "yVertex", "zVertex", "areaTriangle"):
            ds.createVariable(name, "f8", ("nVertices",))[:] = np.asarray(a[name])
        ds.createVariable("kiteAreasOnVertex", "f8", ("nVertices", "vertexDegree"))[:] = np.asarray(
            a["kiteAreasOnVertex"])
        ds.createVariable("meshDensity", "f8", ("nCells",))[:] = np.ones(n)


def test_init_file_round_trip(mesh, tmp_path):
    from woof.hex.mpas_ocean import stream_io_v842 as sio
    mesh_path = tmp_path / "mesh.nc"
    _write_mesh(mesh, mesh_path)
    out = tmp_path / "init.nc"
    options = gi.InitOptions(bathymetry_block=1)
    report = gi.build_init_file(mesh_path=mesh_path, bathymetry=_bathymetry(), analysis=_analysis(), out_path=out,
                                start_time="2022-09-24_00:00:00", options=options)
    assert report["sphere_radius"] == gi.MPAS_A_SPHERE_RADIUS
    config = sio.default_config()
    config["config_start_time"] = "2022-09-24_00:00:00"
    pools, geometry = sio.read_input(out, config=config, precision="r8")
    assert geometry["mesh:sphere_radius"] == gi.MPAS_A_SPHERE_RADIUS
    geom = gi.CellGeometry.from_arrays(mesh.arrays, one_based=False)
    want = gi.build(geom, _bathymetry(), _analysis(), options=options)
    m, n = pools["mesh"], geom.n_cells
    np.testing.assert_array_equal(m["maxLevelCell"][:n], want["maxLevelCell"])
    np.testing.assert_array_equal(m["bottomDepth"][:n], want["bottomDepth"])
    np.testing.assert_array_equal(m["refBottomDepth"], want["refBottomDepth"])
    np.testing.assert_array_equal(pools["state"]["layerThickness"][:n], want["layerThickness"])
    np.testing.assert_array_equal(pools["verticalMesh"]["restingThickness"][:n], want["restingThickness"])
    tr = pools["tracers"]
    np.testing.assert_array_equal(tr["activeTracers"][:n, :, tr["index_temperature"] - 1], want["temperature"])
    np.testing.assert_array_equal(tr["activeTracers"][:n, :, tr["index_salinity"] - 1], want["salinity"])
    np.testing.assert_allclose(m["areaCell"][:n], np.asarray(mesh.arrays["areaCell"]) * gi.MPAS_A_SPHERE_RADIUS ** 2,
                               rtol=1e-15)
    np.testing.assert_allclose(m["fCell"][:n], 2 * gi.OMEGA * np.sin(geom.lat), rtol=1e-15)
    assert (pools["state"]["normalVelocity"] == 0).all()


def _write_atm_init(path: Path, landmask, xice, xtime: str = "2022-09-24_00:00:00") -> None:
    """An MPAS-A init's surface fields the coupled cull reads."""
    import netCDF4
    n = landmask.shape[0]
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("nCells", n)
        ds.createDimension("StrLen", 64)
        ds.createVariable("landmask", "i4", ("nCells",))[:] = landmask
        ds.createVariable("xice", "f4", ("Time", "nCells"))[0] = xice
        ds.createVariable("xtime", "S1", ("Time", "StrLen"))[0] = np.frombuffer(xtime.ljust(64).encode(), "S1")


def test_coupled_ocean_culls_land_lakes_and_ice_and_carries_its_cell_map(mesh, tmp_path):
    """X1's door file: the atmosphere mesh culled (cull_v842) to its connected, ice-free water, the init on it,
    and the cell map in the init; the coupled run's copy mapper comes from that file alone."""
    from woof.hex.coupled import hex_atmosphere as ha
    from woof.hex.mpas_ocean import cull_v842
    from woof.hex.mpas_ocean import stream_io_v842 as sio
    mesh_path = tmp_path / "atm.grid.nc"
    _write_mesh(mesh, mesh_path)
    geom = gi.CellGeometry.from_arrays(mesh.arrays, one_based=False)
    lat, lon = np.rad2deg(geom.lat), np.rad2deg(geom.lon)
    land = (lon > 0).astype(np.int32)
    lake = (np.abs(lat - 40) < 12) & (np.abs(lon - 90) < 12)
    land[lake] = 0
    xice = np.where((lat < -60) & (lon < 0), 0.7, 0.0).astype(np.float32)
    init_path = tmp_path / "atm.init.nc"
    _write_atm_init(init_path, land, xice)
    report = gi.build_coupled_ocean(atm_grid=mesh_path, atm_init=init_path, out_dir=tmp_path / "ocean",
                                    bathymetry=_bathymetry(), analysis=_analysis(),
                                    options=gi.InitOptions(bathymetry_block=1))
    keep = (land == 0) & ~lake & (xice == 0)
    assert report["ocean_cells"] == int(keep.sum()) and report["dropped_for_sea_ice"] == int(
        ((xice > 0) & (land == 0)).sum()) > 0
    assert report["start_time"] == "2022-09-24_00:00:00"
    variables, attributes, _ = sio.read_mesh_file(report["init"], (ha.CELL_MAP_VARIABLE,))
    np.testing.assert_array_equal(variables[ha.CELL_MAP_VARIABLE], np.flatnonzero(keep))
    assert int(attributes[ha.CELL_MAP_ATTRIBUTE]) == keep.shape[0]
    # the culled mesh is cull_v842's, word for word
    m, a = cull_v842.read_mesh(mesh_path)
    culled = cull_v842.cull_mesh(m, (~keep).astype(np.int32), attributes=a)
    written, _, _ = sio.read_mesh_file(report["mesh"], ("cellsOnCell", "areaCell"))
    np.testing.assert_array_equal(written["cellsOnCell"], culled.fields["cellsOnCell"])
    mapper = ha.mapper_from_init(report["init"], keep.shape[0])
    np.testing.assert_array_equal(mapper.ocean_cells, np.flatnonzero(keep))
    with pytest.raises(ha.MpasOceanRefusal, match="culled from this atmosphere"):
        ha.mapper_from_init(report["init"], keep.shape[0] + 1)
    plain = tmp_path / "plain.nc"
    gi.build_init_file(mesh_path=mesh_path, bathymetry=_bathymetry(), analysis=_analysis(), out_path=plain,
                       start_time="2022-09-24_00:00:00", options=gi.InitOptions(bathymetry_block=1))
    assert ha.mapper_from_init(plain, keep.shape[0]).identity
    # the land's runoff map (X3-b): every land cell to an ocean cell, its area the ocean's units
    from woof.hex.coupled import runoff_map
    src, tgt, area = runoff_map.read(report["init"])
    np.testing.assert_array_equal(src, np.flatnonzero(land == 1))
    assert report["runoff_sources"] == src.size and tgt.min() >= 0 and tgt.max() < keep.sum()
    ocean_area = np.asarray(sio.read_mesh_file(report["init"], ("areaCell",))[0]["areaCell"]).reshape(-1)
    assert area.min() > 0.0 and 0.1 < area.mean() / ocean_area.mean() < 10.0
    assert runoff_map.read(plain) is None
    # a rebuild on the culled mesh (another start) carries the cell map and runoff map from the first init
    rebuilt = tmp_path / "rebuilt.nc"
    rep = gi.build_init_file(mesh_path=report["mesh"], bathymetry=_bathymetry(), analysis=_analysis(),
                             out_path=rebuilt, start_time="2022-09-25_00:00:00",
                             options=gi.InitOptions(bathymetry_block=1), coupled_from=report["init"])
    assert rep["coupled_from"] == sorted((ha.CELL_MAP_VARIABLE, runoff_map.SOURCE_VARIABLE,
                                          runoff_map.TARGET_VARIABLE, runoff_map.AREA_VARIABLE))
    np.testing.assert_array_equal(ha.mapper_from_init(rebuilt, keep.shape[0]).ocean_cells, np.flatnonzero(keep))
    for got, want in zip(runoff_map.read(rebuilt), (src, tgt, area)):
        np.testing.assert_array_equal(got, want)
    with pytest.raises(gi.ConfigurationRefusal, match="no woofAtmosphereCell"):
        gi.build_init_file(mesh_path=report["mesh"], bathymetry=_bathymetry(), analysis=_analysis(),
                           out_path=tmp_path / "x.nc", start_time="2022-09-24_00:00:00",
                           options=gi.InitOptions(bathymetry_block=1), coupled_from=plain)
    with pytest.raises(gi.ConfigurationRefusal, match="areaCell"):
        gi.carry_coupled_variables(report["init"], plain)


def test_coupled_keep_mask_drops_water_cut_off_by_ice(mesh):
    """A water cell whose every neighbour is iced is not the main ocean: kept, it would have no ocean
    neighbour and v8.4.2's smoothing would make it one level deep (refused by the advection)."""
    geom = gi.CellGeometry.from_arrays(mesh.arrays, one_based=False)
    lon = np.rad2deg(geom.lon)
    land = (lon > 0).astype(np.int32)
    coc, ne = np.asarray(geom.cells_on_cell), np.asarray(geom.n_edges_on_cell)
    pocket = next(int(c) for c in np.flatnonzero(land == 0) if (land[coc[c, :ne[c]]] == 0).all())
    xice = np.zeros(land.shape[0], np.float32)
    xice[coc[pocket, :ne[pocket]]] = 0.5
    keep = gi.coupled_keep_mask(cells_on_cell=coc + 1, n_edges_on_cell=ne, landmask=land, xice=xice)
    assert not keep[pocket]
    assert keep.sum() == ((land == 0) & (xice == 0)).sum() - 1
    # every kept cell has a kept neighbour
    assert all(keep[coc[c, :ne[c]]].any() for c in np.flatnonzero(keep))


# ---------------------------------------------------------------- the real Ian init (slow, opt-in)


CACHE = Path(os.environ.get("WOOF_MPAS_OCEAN_INIT_CACHE", Path.home() / ".cache/woof/mpas_ocean_init"))
IAN_MESH = Path(os.environ.get("WOOF_X1_OCEAN_MESH", CACHE / "meshes/x1.40962.ocean.nc"))
IAN_BATHY = CACHE / "etopo/etopo2022_60s_surface.npz"
IAN_ANALYSIS = CACHE / "hycom/gofs31_2022092400_global_s3.npz"
IAN_START = "2022-09-24_00:00:00"

#: a forward namelist for the 120 km global ocean (KPP on, GM off, split explicit, z-star)
IAN_NAMELIST = """
&run_modes
    config_ocean_run_mode = 'forward'
/
&time_management
    config_do_restart = .false.
    config_start_time = '2022-09-24_00:00:00'
    config_run_duration = '0000_05:00:00'
/
&time_integration
    config_dt = '00:30:00'
    config_time_integrator = 'split_explicit'
/
&ALE_vertical_grid
    config_vert_coord_movement = 'uniform_stretching'
/
&hmix
    config_hmix_scaleWithMesh = .false.
/
&hmix_del2
    config_use_mom_del2 = .false.
/
&hmix_del4
    config_use_mom_del4 = .true.
    config_mom_del4 = 1.0e14
    config_mom_del4_div_factor = 1.0
/
&mesoscale_eddy_parameterization
    config_use_standardGM = .false.
/
&cvmix
    config_use_cvmix = .true.
    config_use_cvmix_background = .true.
    config_cvmix_background_diffusion = 1.0e-5
    config_cvmix_background_viscosity = 1.0e-4
    config_use_cvmix_convection = .true.
    config_use_cvmix_shear = .true.
    config_use_cvmix_kpp = .true.
/
&forcing
    config_use_bulk_wind_stress = .true.
    config_use_bulk_thickness_flux = .true.
/
&eos
    config_eos_type = 'jm'
/
&pressure_gradient
    config_pressure_gradient_type = 'Jacobian_from_TS'
/
&split_explicit_ts
    config_btr_dt = '0000_00:01:00'
/
&ocean_constants
    config_density0 = 1026.0
/
"""


def _ian_inputs():
    missing = [p for p in (IAN_MESH, IAN_BATHY, IAN_ANALYSIS) if not p.exists()]
    if missing:
        pytest.skip("the cached Ian inputs are missing (tools/fetch_mpas_ocean_init_data.py; the culled mesh): "
                    + ", ".join(map(str, missing)))


@pytest.fixture(scope="module")
def ian_init(tmp_path_factory):
    _ian_inputs()
    out = tmp_path_factory.mktemp("ian") / "init.nc"
    report = gi.build_init_file(mesh_path=IAN_MESH, bathymetry=gi.load_bathymetry(IAN_BATHY),
                                analysis=gi.load_analysis(IAN_ANALYSIS), out_path=out, start_time=IAN_START)
    return out, report


def _ian_pools(path):
    from woof.hex.mpas_ocean import stream_io_v842 as sio
    config = sio.default_config()
    config["config_start_time"] = IAN_START
    return sio.read_input(path, config=config, precision="r8")


@pytest.mark.slow
def test_ian_init_physics(ian_init):
    path, report = ian_init
    pools, _ = _ian_pools(path)
    m, tr = pools["mesh"], pools["tracers"]
    n = int(m["nCells"])
    mlc = m["maxLevelCell"][:n]
    lev = np.arange(60)[None, :] < mlc[:, None]
    t = tr["activeTracers"][:n, :, tr["index_temperature"] - 1]
    s = tr["activeTracers"][:n, :, tr["index_salinity"] - 1]
    lt = pools["state"]["layerThickness"][:n]
    for a in (t, s, lt, m["bottomDepth"][:n]):
        assert np.isfinite(a).all()
    assert (mlc >= 3).all() and (lt[lev] > 0).all()
    assert -2.5 < t[lev].min() and t[lev].max() < 34.0
    assert 0.0 < s[lev].min() and s[lev].max() < 45.0       # the Bothnian Bay (about 3) to the Persian Gulf (42)
    lat, lon = np.rad2deg(m["latCell"][:n]), (np.rad2deg(m["lonCell"][:n]) + 180.0) % 360.0 - 180.0
    # the Gulf of Mexico on 24 Sep 2022: the Loop Current's warm water (SST > 28 C) and the 26 C isotherm deep
    gulf = (lat > 21.5) & (lat < 29.0) & (lon > -97.0) & (lon < -81.5)
    assert gulf.sum() >= 15
    assert t[gulf, 0].mean() > 28.0
    zmid = -np.cumsum(lt, axis=1) + 0.5 * lt

    def d26(c):
        col = t[c, :mlc[c]]
        below = np.flatnonzero(col < 26.0)
        if below.size == 0:
            return -zmid[c, mlc[c] - 1]
        k = below[0]
        if k == 0:
            return 0.0
        z0, z1 = -zmid[c, k - 1], -zmid[c, k]
        return z0 + (col[k - 1] - 26.0) / (col[k - 1] - col[k]) * (z1 - z0)

    depths = np.array([d26(c) for c in np.flatnonzero(gulf)])
    assert depths.max() > 90.0, depths.max()           # the Loop Current: D26 of order 100-150 m
    tropics = (np.abs(lat) < 10)
    assert t[tropics, 0].mean() > 26.0
    assert t[np.abs(lat) > 65, 0].mean() < 6.0
    assert report["cells"] == n


@pytest.mark.slow
def test_ian_init_runs_ten_steps(ian_init, tmp_path):
    from woof.hex.mpas_ocean import run_v842
    from woof.hex.mpas_ocean import stream_io_v842 as sio
    path, _ = ian_init
    namelist = tmp_path / "namelist.ocean"
    namelist.write_text(IAN_NAMELIST, encoding="utf-8")
    run_v842.run(namelist=namelist, input=path, out=tmp_path / "out", n_steps=10)
    names = ("layerThickness", "normalVelocity", "temperature", "salinity", "ssh")
    got, _, _ = sio.read_mesh_file(tmp_path / "out" / "output.nc", names)      # of 12.5 GB of output
    assert set(got) == set(names) and got["layerThickness"].shape[0] == 11     # the start and 10 steps
    for name in names:
        assert np.isfinite(got[name]).all(), name
    assert np.abs(got["normalVelocity"][-1]).max() < 3.0
    assert np.abs(got["ssh"][-1]).max() < 3.0


@pytest.mark.slow
def test_ian_init_takes_the_hybrid_ocean_window(ian_init):
    import cupy as cp

    from woof.hex.coupled.hybrid_ocean import HybridOcean
    from woof.hex.mpas_ocean import mesh_init_v842
    from woof.hex.mpas_ocean import stream_io_v842 as sio
    from woof.hex.mpas_ocean import vmix_v842
    from woof.verify import e3sm_hybrid_ocean_oracle as oracle
    from woof.verify.e3sm_hybrid_ocean_oracle import O2X_FIELDS, X2O_FIELDS
    path, _ = ian_init
    namelist = Path(os.environ.get("TMPDIR", "/tmp")) / f"ian_namelist_{os.getpid()}.ocean"
    namelist.write_text(IAN_NAMELIST, encoding="utf-8")
    try:
        config = sio.read_namelist(namelist)
    finally:
        namelist.unlink()
    host, geometry = sio.read_input(path, config=config, precision="r8")
    configs = {**config, **geometry, "diagnostics:simulationStartTime": host["diagnostics"]["simulationStartTime"],
               "package:thicknessFilterActive": False, vmix_v842.DEFAULT_REAL_8: True,
               "config_land_ice_flux_mode": "off", "config_glc_thermal_forcing_coupling_mode": "off",
               "package:frazilIceActive": False, **{knob: False for knob in oracle.LOGICAL_CONFIGS}}
    # E3SM's import and export fields that v8.4.2's forward stream does not carry (the coupled
    # driver's to supply; as e3sm_hybrid_ocean_oracle sets them, no sea ice and no land ice)
    n = int(host["mesh"]["nCells"])
    f = host["forcing"]
    f.setdefault("iceFraction", np.zeros(n + 1))
    f.setdefault("avgTotalFreshWaterTemperatureFlux", np.zeros(n + 1))
    for name in (*oracle._MISSING_1D, *oracle._MISSING_2D, *dict(oracle._LAND_ICE_IMPORT), "seaIceEnergy"):
        f.setdefault(name, None)
    for k, name in enumerate(oracle._DIMS):
        f.setdefault(name, (2, 1, 2, 1, 2)[k])
    for k, name in enumerate(oracle._BL_DIMS):
        host["diagnostics"].setdefault(name, (1, 2, 1, 2)[k])
    pools = sio.device_pools(host)
    mesh_init_v842.mesh_fields(mesh=pools["mesh"], vertical_mesh=pools["verticalMesh"], configs=configs)
    ocean = HybridOcean(pools=pools, configs=configs, x2o_fields=X2O_FIELDS, o2x_fields=O2X_FIELDS,
                        ocn_cpl_dt=10 * 1800)
    o2x = cp.asnumpy(ocean.run_window(cp.zeros((ocean.n_cells_solve, ocean.idx.nx2o), np.float64)))
    assert np.isfinite(o2x).all()
    sst = o2x[:, ocean.idx.o("So_t")]
    assert 270.0 < sst.min() and sst.max() < 308.0
    v = cp.asnumpy(pools["state"]["normalVelocity"])[:int(host["mesh"]["nEdges"])]  # less the garbage edge
    assert np.isfinite(v).all() and np.abs(v).max() < 3.0


def test_fetch_tool_rebuilds_a_cached_analysis_that_lacks_velocity(tmp_path):
    """``--velocity`` must not be satisfied by a cached at-rest npz (the tool once returned it
    unchanged, so an analysis start silently came out at rest)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "fetch_mpas_ocean_init_data", Path(__file__).resolve().parents[1] / "tools" / "fetch_mpas_ocean_init_data.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    rest, wet = tmp_path / "rest.npz", tmp_path / "wet.npz"
    np.savez(rest, temperature=np.zeros(1))
    np.savez(wet, temperature=np.zeros(1), u=np.zeros(1), v=np.zeros(1))
    assert not tool._cached_analysis(tmp_path / "absent.npz", False)
    assert tool._cached_analysis(rest, False) and not tool._cached_analysis(rest, True)
    assert tool._cached_analysis(wet, False) and tool._cached_analysis(wet, True)
